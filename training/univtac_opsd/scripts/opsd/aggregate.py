#!/usr/bin/env python3
"""Build the dataset of one on-policy OPSD round: demonstrations plus recorded rollouts.

SimpleTouch's UniVTAC loader reads <root>/<task>/clean/<i>.hdf5 for a contiguous range
of integers and checks every file against the episode list in the normalisation
statistics file. So a round is a directory of symbolic links plus a derived statistics
file; no SimpleTouch code is changed:

    <output>/round.json                         what is in the round, and where it came from
    <output>/train/<task>/clean/{0..N-1}.hdf5   demonstrations first, then the training rollouts by seed
    <output>/train/norm_stats.json
    <output>/heldout/<task>/clean/{0..M-1}.hdf5 rollouts held out by seed (never trained on)
    <output>/heldout/norm_stats.json

The derived norm_stats.json carries the teacher's statistics unchanged (the frozen
teacher and the student initialised from it must keep seeing inputs normalised the way
the teacher was trained) and replaces only the episode list with this round's files.
settings.validate_training_config checks that the statistics equal the teacher's.

The loader stacks the decoded frames of different episodes into one batch, so every file
of a round must hold images of the demonstrations' size. The evaluator renders larger ones
(640x360 and 400x300 on SimpleTouch's frozen runtime, where the published demonstrations
hold 480x270 and 320x240). A rollout recorded at another size is therefore not linked but
copied into the round with its images shrunk; the recorded file stays as it is.

The episode list records each file's size and mtime, which the loader compares at
start-up. Build the round on the training machine, after the rollouts have arrived.

    python scripts/opsd/aggregate.py build --task insert_hole --demos $DATA_ROOT --demo-episodes 0-49 \
        --rollouts /path/to/rollouts/insert_hole --teacher-norm-stats $TEACHER/norm_stats.json \
        --heldout 20 --output /path/to/rounds/insert_hole_r1
    python scripts/opsd/aggregate.py plan --round /path/to/rounds/insert_hole_r1 --micro-batch 8 --gpus 1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shlex
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

ROUND_MANIFEST = "round.json"
KEPT_RESULTS = ("success", "failed")
GLOBAL_BATCH = 64
IMAGE_LEAVES = ("rgb", "rgb_marker")  # the JPEG streams of a demonstration and of a recorded rollout


@dataclass(frozen=True)
class Episode:
    kind: str  # "demo" or "rollout"
    source: str
    frames: int
    seed: int | None = None
    result: str | None = None
    tag: str | None = None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def statistics_digest(document: dict) -> str:
    """Digest of the statistics alone (state/actions mean, std, quantiles), ignoring the metadata."""
    payload = document.get("norm_stats", document)
    if not isinstance(payload, dict) or not {"state", "actions"} <= set(payload):
        raise ValueError("Not a UniVTAC normalisation statistics document")
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def parse_range(text: str) -> tuple[int, int]:
    first, _, last = text.partition("-")
    first, last = int(first), int(last or first)
    if first < 0 or last < first:
        raise ValueError(f"Invalid episode range {text!r}")
    return first, last


def _stream_lengths(file) -> dict[str, int]:
    import h5py

    lengths: dict[str, int] = {}
    file.visititems(lambda name, item: lengths.update({name: int(item.shape[0])}) if isinstance(item, h5py.Dataset) else None)
    return lengths


def read_demo(path: Path) -> Episode:
    import h5py

    with h5py.File(path, "r") as file:
        return Episode(kind="demo", source=str(Path(path).resolve()), frames=int(file["embodiment/joint"].shape[0]))


def read_rollout(path: Path, task: str) -> Episode:
    """One recorded episode, checked: scored by the evaluator, right task, aligned streams."""
    import h5py

    with h5py.File(path, "r") as file:
        attributes = dict(file.attrs)
        lengths = _stream_lengths(file)
    for name in ("seed", "result", "task", "frames"):
        if name not in attributes:
            raise ValueError(f"{path} is not a recorded rollout (no {name!r} attribute)")
    result = str(attributes["result"])
    if result not in KEPT_RESULTS:
        raise ValueError(f"{path}: result {result!r}; only scored episodes {KEPT_RESULTS} are used")
    if str(attributes["task"]) != task:
        raise ValueError(f"{path} was recorded for task {attributes['task']!r}, not {task!r}")
    frames = int(attributes["frames"])
    for name in ("embodiment/joint", "observation/head/rgb", "rollout/action"):
        if name not in lengths:
            raise ValueError(f"{path} has no {name}")
    for sensor in ("left_gsmini", "right_gsmini"):
        if not any(name.startswith(f"tactile/{sensor}/") for name in lengths):
            raise ValueError(f"{path} has no tactile/{sensor} stream; the teacher could not label it")
    if set(lengths.values()) != {frames} or frames < 1:
        raise ValueError(f"{path}: stream lengths {sorted(set(lengths.values()))} do not match frames={frames}")
    tag = attributes.get("tag")
    return Episode(
        kind="rollout", source=str(Path(path).resolve()), frames=frames, seed=int(attributes["seed"]),
        result=result, tag=None if tag is None else str(tag),
    )


def scan_rollouts(directories: list[Path], task: str) -> list[Episode]:
    """All recorded episodes of the given directories, by seed. A seed may appear only once."""
    episodes: dict[int, Episode] = {}
    for directory in directories:
        directory = Path(directory)
        if (directory / task).is_dir():
            directory = directory / task
        paths = sorted(directory.glob("*.hdf5"))
        if not paths:
            raise FileNotFoundError(f"No recorded episodes in {directory}")
        for path in paths:
            episode = read_rollout(path, task)
            if episode.seed in episodes:
                raise ValueError(f"Seed {episode.seed} was recorded twice: {episodes[episode.seed].source} and {path}")
            episodes[episode.seed] = episode
    return [episodes[seed] for seed in sorted(episodes)]


def _decode_image(encoded):
    """One stored JPEG as the loader decodes it: the numeric channel order of the file, no swap."""
    import cv2
    import numpy as np

    if isinstance(encoded, np.ndarray) and encoded.dtype == np.uint8:
        buffer = encoded.reshape(-1)
    else:
        buffer = np.frombuffer(bytes(encoded), dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("A stored frame is not a JPEG image")
    return image


def _encode_image(image) -> bytes:
    """The recorder's and UniVTAC's encoding (collect/recorder.py encode_jpeg): the array as it is."""
    import cv2

    ok, encoded = cv2.imencode(".jpg", image)
    if not ok:
        raise ValueError("JPEG encoding failed")
    data = encoded.tobytes()
    if data.endswith(b"\x00"):  # fixed-length HDF5 strings drop trailing NULs
        raise ValueError("JPEG stream ends in a NUL byte")
    return data


def _dataset_names(file) -> list[str]:
    import h5py

    names: list[str] = []
    file.visititems(lambda name, item: names.append(name) if isinstance(item, h5py.Dataset) else None)
    return names


def image_shapes(path: Path) -> dict[str, tuple[int, int]]:
    """(height, width) of every JPEG stream of an episode file, read from its first frame."""
    import h5py

    shapes: dict[str, tuple[int, int]] = {}
    with h5py.File(path, "r") as file:
        for name in _dataset_names(file):
            if name.rsplit("/", 1)[-1] in IMAGE_LEAVES and file[name].shape[0]:
                height, width = _decode_image(file[name][0]).shape[:2]
                shapes[name] = (int(height), int(width))
    return shapes


def demo_image_shapes(demos: list[Episode]) -> dict[str, tuple[int, int]]:
    """The image sizes of the demonstrations, which every file of the round must have."""
    reference: dict[str, tuple[int, int]] = {}
    for episode in demos:
        shapes = image_shapes(Path(episode.source))
        if not reference:
            reference = shapes
        elif shapes != reference:
            raise ValueError(f"{episode.source} holds images of sizes {shapes}; the first demonstration, {reference}")
    if "observation/head/rgb" not in reference:
        raise ValueError("The demonstrations hold no head camera image")
    return reference


def resize_plan(path: Path, reference: dict[str, tuple[int, int]]) -> dict[str, tuple[int, int]]:
    """The JPEG streams of a rollout that are not the demonstrations' size, with the size they have.

    Streams the demonstrations do not hold are left alone: a loader set up for the
    demonstrations never reads them.
    """
    native: dict[str, tuple[int, int]] = {}
    for stream, (height, width) in image_shapes(path).items():
        if stream not in reference or reference[stream] == (height, width):
            continue
        target_height, target_width = reference[stream]
        sizes = f"{stream} is {width}x{height}, the demonstrations hold {target_width}x{target_height}"
        if height * target_width != width * target_height:
            raise ValueError(f"{path}: {sizes}: another aspect ratio, which resizing alone cannot bring together")
        if height < target_height:
            raise ValueError(f"{path}: {sizes}; only shrinking a rollout is supported")
        native[stream] = (height, width)
    return native


def convert_rollout(
    source: Path, destination: Path, reference: dict[str, tuple[int, int]], native: dict[str, tuple[int, int]],
) -> None:
    """Write a copy of a recorded episode whose images have the demonstrations' sizes.

    Every frame of the streams in native is decoded, shrunk by area averaging (the closest
    to rendering at the smaller size) and encoded again as the recorder does. All other
    streams and the attributes are copied unchanged, and the sizes the images had are kept
    in the attribute resized_from. source is only read.
    """
    import cv2
    import h5py

    destination = Path(destination)
    temporary = destination.with_name(f"{destination.name}.tmp{os.getpid()}")
    try:
        with h5py.File(source, "r") as old, h5py.File(temporary, "w") as new:
            for name in _dataset_names(old):
                parent, _, leaf = name.rpartition("/")
                group = new.require_group(parent) if parent else new
                if name not in native:
                    old.copy(old[name], group, name=leaf)
                    continue
                height, width = reference[name]
                frames = []
                for index in range(old[name].shape[0]):
                    image = _decode_image(old[name][index])
                    if tuple(image.shape[:2]) != tuple(native[name]):
                        raise ValueError(f"{source}: frame {index} of {name} is not {native[name]} like its first frame")
                    frames.append(_encode_image(cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)))
                group.create_dataset(leaf, data=frames, dtype=f"S{max(len(frame) for frame in frames)}")
            for key, value in old.attrs.items():
                new.attrs[key] = value
            new.attrs["resized_from"] = json.dumps({name: list(shape) for name, shape in sorted(native.items())})
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def choose_heldout(seeds: list[int], count: int, rng_seed: int = 0) -> list[int]:
    """count seeds, the same for the same seed list and rng_seed."""
    seeds = sorted(set(seeds))
    if not 0 <= count <= len(seeds):
        raise ValueError(f"Cannot hold out {count} of {len(seeds)} rollouts")
    return sorted(random.Random(rng_seed).sample(seeds, count))


def earlier_round(manifest_path: Path) -> dict:
    """What the next round must respect of a round: its held-out seeds and the rollout seeds it trained on.

    Both are cumulative (a round carries its predecessor's over), so the latest round is enough.
    """
    manifest = json.loads(Path(manifest_path).read_text())
    return {
        "heldout_seeds": sorted(int(seed) for seed in manifest["heldout_seeds"]),
        "trained_seeds": sorted(
            int(episode["seed"]) for episode in manifest["splits"]["train"]["episodes"] if episode["kind"] == "rollout"
        ),
    }


def place_split(
    root: Path, task: str, episodes: list[Episode], reference: dict[str, tuple[int, int]],
    resize: dict[str, dict[str, tuple[int, int]]],
) -> list[Path]:
    """<root>/<task>/clean/<i>.hdf5 for every episode, in order.

    A link to the source, or for the sources listed in resize (resize_plan() of each) a copy
    with the images shrunk. Every file placed is checked to hold the demonstrations' sizes.
    """
    directory = Path(root) / task / "clean"
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(f"Refusing to build into the non-empty directory {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    files, copies = [], sum(bool(resize.get(episode.source)) for episode in episodes)
    for index, episode in enumerate(episodes):
        path = directory / f"{index}.hdf5"
        native = resize.get(episode.source)
        if native:
            convert_rollout(Path(episode.source), path, reference, native)
            done = sum(not file.is_symlink() for file in files) + 1
            if done == copies or done % 20 == 0:
                print(f"{Path(root).name}: shrunk the images of {done}/{copies} rollouts", file=sys.stderr, flush=True)
        else:
            path.symlink_to(episode.source)
        wrong = {stream: shape for stream, shape in image_shapes(path).items() if reference.get(stream, shape) != shape}
        if wrong:
            raise ValueError(f"{path} ({episode.source}) holds images of sizes {wrong}; the demonstrations, {reference}")
        files.append(path)
    return files


def episode_records(links: list[Path], episodes: list[Episode]) -> list[dict]:
    records = []
    for index, (link, episode) in enumerate(zip(links, episodes)):
        stat = Path(link).stat()  # follows the link, as the loader does
        records.append({
            "episode": index, "frames": int(episode.frames),
            "size_bytes": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns),
        })
    return records


def derive_norm_stats(teacher_stats: Path, records: list[dict]) -> dict:
    """The teacher's statistics with the episode list of this round's files."""
    teacher_stats = Path(teacher_stats)
    document = json.loads(teacher_stats.read_text())
    if "norm_stats" not in document or not isinstance(document.get("metadata"), dict):
        raise ValueError(f"{teacher_stats} has no norm_stats/metadata sections")
    metadata = dict(document["metadata"])
    metadata["episodes"] = records
    metadata["opsd_aggregate"] = {
        "statistics_from": str(teacher_stats.resolve()),
        "statistics_file_sha256": sha256_file(teacher_stats),
        "statistics_sha256": statistics_digest(document),
        "note": "statistics are the teacher's, unchanged; only the episode list describes this dataset",
    }
    return {"metadata": metadata, "norm_stats": document["norm_stats"]}


def steps_per_pass(frames: int, *, micro_batch: int, world_size: int = 1, global_batch: int = GLOBAL_BATCH) -> int:
    """Optimiser steps in one epoch of SimpleTouch's loader (drop_last per rank, gradient accumulation)."""
    if micro_batch < 1 or world_size < 1 or global_batch % (micro_batch * world_size):
        raise ValueError("micro_batch * world_size must divide the global batch")
    accumulation = global_batch // (micro_batch * world_size)
    return max(1, ((frames // world_size) // micro_batch) // accumulation)


def _write_split(
    root: Path, task: str, episodes: list[Episode], teacher_stats: Path,
    reference: dict[str, tuple[int, int]], resize: dict[str, dict[str, tuple[int, int]]],
) -> dict:
    links = place_split(root, task, episodes, reference, resize)
    stats_path = Path(root) / "norm_stats.json"
    stats_path.write_text(json.dumps(derive_norm_stats(teacher_stats, episode_records(links, episodes)), indent=2) + "\n")
    rollouts = [episode for episode in episodes if episode.kind == "rollout"]
    return {
        "root": str(Path(root).resolve()),
        "norm_stats": str(stats_path.resolve()),
        "episodes": [
            {
                "index": index, **asdict(episode),
                **({"resized_from": {stream: list(shape) for stream, shape in sorted(resize[episode.source].items())}}
                   if resize.get(episode.source) else {}),
            }
            for index, episode in enumerate(episodes)
        ],
        "rollout_resized": sum(bool(resize.get(episode.source)) for episode in episodes),
        "frames": sum(episode.frames for episode in episodes),
        "demo_frames": sum(episode.frames for episode in episodes if episode.kind == "demo"),
        "rollout_frames": sum(episode.frames for episode in rollouts),
        "rollout_success": sum(episode.result == "success" for episode in rollouts),
        "rollout_failed": sum(episode.result == "failed" for episode in rollouts),
    }


def build_round(
    *, task: str, demos_root: Path, demo_range: tuple[int, int], rollout_dirs: list[Path],
    teacher_norm_stats: Path, output: Path, heldout: int, heldout_rng_seed: int = 0,
    heldout_seeds: list[int] | None = None, trained_seeds: list[int] | None = None,
) -> dict:
    """Write the round directory and return its manifest.

    heldout_seeds and trained_seeds describe the previous round (earlier_round()). Its held-out
    seeds stay held out and must be among the rollouts given; the rollouts it trained on stay in
    training, because the student that starts this round has seen them; heldout more are drawn
    only from rollouts no earlier round trained on.
    """
    output = Path(output)
    if (output / ROUND_MANIFEST).exists():
        raise FileExistsError(f"Refusing to overwrite {output / ROUND_MANIFEST}")
    demos = []
    for index in range(demo_range[0], demo_range[1] + 1):
        path = Path(demos_root) / task / "clean" / f"{index}.hdf5"
        if not path.is_file():
            raise FileNotFoundError(path)
        demos.append(read_demo(path))
    rollouts = scan_rollouts(rollout_dirs, task)
    seeds = [episode.seed for episode in rollouts]
    fixed, trained = sorted(set(heldout_seeds or [])), set(trained_seeds or [])
    missing = sorted(set(fixed) - set(seeds))
    if missing:
        raise ValueError(
            f"{len(missing)} held-out seeds of the earlier round are not among the rollouts given "
            f"(first: {missing[0]}); pass the earlier rounds' rollout directories as well"
        )
    if trained & set(fixed):
        raise ValueError("The earlier round lists seeds both as held out and as trained on")
    fresh = [seed for seed in seeds if seed not in trained and seed not in set(fixed)]
    if heldout > len(fresh):
        raise ValueError(f"Cannot hold out {heldout} of the {len(fresh)} rollouts that no earlier round trained on")
    drawn = choose_heldout(fresh, heldout, heldout_rng_seed)
    held = set(fixed) | set(drawn)
    train = demos + [episode for episode in rollouts if episode.seed not in held]
    held_episodes = [episode for episode in rollouts if episode.seed in held]
    teacher_document = json.loads(Path(teacher_norm_stats).read_text())
    statistics_task = (teacher_document.get("metadata") or {}).get("task")
    if statistics_task != task:
        raise ValueError(f"{teacher_norm_stats} holds the statistics of task {statistics_task!r}, not {task!r}")
    # Decided for every rollout before anything is written: a rollout that cannot be brought
    # to the demonstrations' image sizes stops the build while the output is still untouched.
    reference = demo_image_shapes(demos)
    resize = {episode.source: resize_plan(Path(episode.source), reference) for episode in rollouts}
    manifest = {
        "version": 1,
        "task": task,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "teacher_norm_stats": {
            "path": str(Path(teacher_norm_stats).resolve()),
            "sha256": sha256_file(Path(teacher_norm_stats)),
            "statistics_sha256": statistics_digest(teacher_document),
        },
        "heldout_seeds": sorted(held),
        "heldout_carried_seeds": fixed,
        "heldout_new_seeds": drawn,
        "heldout_rng_seed": heldout_rng_seed,
        "rollout_tags": sorted({episode.tag for episode in rollouts if episode.tag}),
        "image_shapes": {stream: list(shape) for stream, shape in sorted(reference.items())},
        "splits": {"train": _write_split(output / "train", task, train, teacher_norm_stats, reference, resize)},
    }
    if held_episodes:
        manifest["splits"]["heldout"] = _write_split(
            output / "heldout", task, held_episodes, teacher_norm_stats, reference, resize,
        )
    (output / ROUND_MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def load_round(round_root: Path) -> dict:
    return json.loads((Path(round_root) / ROUND_MANIFEST).read_text())


def verify_split(manifest: dict, split: str) -> dict:
    """Check that the split still is what was built: links resolve, sizes and mtimes match, statistics are the teacher's."""
    entry = manifest["splits"][split]
    document = json.loads(Path(entry["norm_stats"]).read_text())
    if statistics_digest(document) != manifest["teacher_norm_stats"]["statistics_sha256"]:
        raise ValueError(f"{entry['norm_stats']} no longer carries the teacher's statistics")
    recorded = document["metadata"]["episodes"]
    if len(recorded) != len(entry["episodes"]):
        raise ValueError("The episode list and the manifest disagree")
    directory = Path(entry["root"]) / manifest["task"] / "clean"
    for record in recorded:
        stat = (directory / f"{record['episode']}.hdf5").stat()
        if (int(stat.st_size), int(stat.st_mtime_ns)) != (record["size_bytes"], record["mtime_ns"]):
            raise ValueError(
                f"{directory / (str(record['episode']) + '.hdf5')} changed since the round was built "
                "(size or mtime); build the round again on this machine"
            )
    return entry


def plan(round_root: Path, *, micro_batch: int, world_size: int, split: str = "train") -> dict:
    manifest = load_round(round_root)
    entry = verify_split(manifest, split)
    return {
        "task": manifest["task"],
        "data_root": entry["root"],
        "norm_stats": entry["norm_stats"],
        "episode_end": len(entry["episodes"]) - 1,
        "frames": entry["frames"],
        "steps_per_pass": steps_per_pass(entry["frames"], micro_batch=micro_batch, world_size=world_size),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="write a round directory")
    build.add_argument("--task", required=True)
    build.add_argument("--demos", type=Path, required=True, help="UniVTAC dataset root (<root>/<task>/clean/)")
    build.add_argument("--demo-episodes", default="0-49")
    build.add_argument("--rollouts", type=Path, nargs="+", required=True, help="directories written by the recorder")
    build.add_argument("--teacher-norm-stats", type=Path, required=True)
    build.add_argument(
        "--heldout", type=int, default=20,
        help="rollouts to hold out by seed; with --heldout-from, how many of the new rollouts to add to the earlier ones",
    )
    build.add_argument("--heldout-rng-seed", type=int, default=0)
    build.add_argument(
        "--heldout-from", type=Path,
        help="round.json of the previous round: its held-out seeds stay held out (give its rollout directories "
        "again) and the rollouts it trained on stay in training",
    )
    build.add_argument("--output", type=Path, required=True)
    planner = commands.add_parser("plan", help="check a round and print what the launcher needs, as shell assignments")
    planner.add_argument("--round", type=Path, required=True)
    planner.add_argument("--micro-batch", type=int, required=True)
    planner.add_argument("--gpus", type=int, default=1)
    planner.add_argument("--split", default="train")
    args = parser.parse_args()
    if args.command == "build":
        earlier = earlier_round(args.heldout_from) if args.heldout_from else {}
        manifest = build_round(
            task=args.task, demos_root=args.demos, demo_range=parse_range(args.demo_episodes),
            rollout_dirs=args.rollouts, teacher_norm_stats=args.teacher_norm_stats, output=args.output,
            heldout=args.heldout, heldout_rng_seed=args.heldout_rng_seed, **earlier,
        )
        for name, entry in manifest["splits"].items():
            print(
                f"{name}: {len(entry['episodes'])} episodes, {entry['frames']} frames "
                f"(demonstrations {entry['demo_frames']}, rollouts {entry['rollout_frames']}: "
                f"{entry['rollout_success']} success / {entry['rollout_failed']} failed)"
                + (f"; {entry['rollout_resized']} rollouts copied with images of the demonstrations' size" if entry["rollout_resized"] else "")
            )
        print(args.output / ROUND_MANIFEST)
    else:
        for key, value in plan(args.round, micro_batch=args.micro_batch, world_size=args.gpus, split=args.split).items():
            print(f"{key}={shlex.quote(str(value))}")


if __name__ == "__main__":
    main()
