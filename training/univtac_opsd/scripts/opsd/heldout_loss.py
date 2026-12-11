#!/usr/bin/env python3
"""Held-out distillation loss of an OPSD student.

The OPSD velocity loss (student against the frozen teacher, at the student's own
sampler points) on frames that were not trained on: the held-out rollouts of a round
(aggregate.py), which come from scenes whose seeds never entered training. It is
the offline number for choosing among the checkpoints of a round before spending
simulator time on an evaluation.

Checkpoints are compared on identical draws. Frame i always gets query step
q = i mod K and the same noise, whatever the checkpoint and the batch size; only the
student changes (and with it the point x_q of its own sampler, by definition of the
loss). Differences between checkpoints are therefore not sampling noise. The loss is
the training loss, so it includes the training augmentation of the images; that one is
drawn per batch, so compare checkpoints at the same --batch-size and --stride (both are
written to the report).

The paths of the teacher, the tactile encoder and the tokenizer are taken from the
checkpoint's config.yaml; --teacher, --tactile-encoder and --tokenizer replace them when
the files have moved. The teacher must still be the one the student was distilled from.

Both networks are loaded the way SimpleTouch's evaluator loads them (bfloat16), so the
student is the one that would act in the simulator. Needs a GPU.

    python scripts/opsd/heldout_loss.py --student .../checkpoints/global_step_950 \
        --round /path/to/rounds/insert_hole_r1 --output heldout_950.json
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
from argparse import Namespace
from pathlib import Path

import torch

from scripts.opsd.objective import opsd_velocity_loss


def summarize(losses: torch.Tensor, queries: torch.Tensor, num_steps: int) -> dict:
    losses = losses.double()
    by_query = {}
    for q in range(num_steps):
        chosen = losses[queries == q]
        by_query[str(q)] = float(chosen.mean()) if len(chosen) else None
    return {
        "frames": int(len(losses)),
        "loss": float(losses.mean()),
        "standard_error": float(losses.std(unbiased=True) / len(losses) ** 0.5) if len(losses) > 1 else None,
        "loss_by_query": by_query,
    }


def frame_noise(seed: int, positions, shape: tuple[int, int]) -> torch.Tensor:
    """The noise of the frames at the given positions; a frame's noise does not depend on its batch."""
    return torch.stack([
        torch.randn(shape, generator=torch.Generator().manual_seed(seed * 1_000_003 + int(position)))
        for position in positions
    ])


def heldout_losses(student, teacher, observations, *, num_steps: int, seed: int = 0):
    """(per-frame loss, per-frame q) over the observation batches, with draws that depend only on the frame."""
    losses, queries = [], []
    offset = 0
    for index, observation in enumerate(observations):
        if not observation.tactile_images:
            raise RuntimeError("A batch without tactile images: the teacher would be labelling without touch")
        batch_size = observation.state.shape[0]
        query_index = (torch.arange(batch_size) + offset) % num_steps
        noise = frame_noise(seed, range(offset, offset + batch_size), (student.action_horizon, student.action_dim))
        torch.manual_seed(seed * 1_000_003 + index)  # the augmentation drawn inside the loss, per batch
        with torch.no_grad():
            loss = opsd_velocity_loss(
                student, teacher, observation, num_steps=num_steps, query_mode="per_sample",
                noise=noise, query_index=query_index, reduction="none",
            )
        losses.append(loss.float().cpu())
        queries.append(query_index)
        offset += batch_size
    return torch.cat(losses), torch.cat(queries)


def main() -> None:
    from omegaconf import OmegaConf, open_dict
    from torch.utils.data import DataLoader, Subset

    from rlinf.data.datasets.openpi_pytorch.univtac import build_univtac_sft_dataloader, collate_univtac_sft_items
    from rlinf.models.embodiment.openpi_pytorch.sft_action_model import OpenPiPytorchSFTActionModel
    from scripts.opsd.aggregate import load_round, verify_split
    from scripts.opsd.init_from_student import parent_teacher_sha256
    from scripts.opsd.settings import OPSDSettings, check_statistics_are_the_teachers
    from scripts.simpletouch.checkpoint import SUCCESS_MARKER_NAME, sha256_file
    from scripts.opsd.training import current_touch_data_config, teacher_loading_config
    from scripts.tacittouch.training import load_frozen_teacher
    from scripts.univtac.serve_policy import SimpleTacPolicy

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--student", type=Path, required=True, help="OPSD training checkpoint, global_step_N")
    parser.add_argument("--round", type=Path, required=True, help="round directory written by aggregate.py")
    parser.add_argument("--split", default="heldout")
    parser.add_argument("--stride", type=int, default=1, help="use every stride-th frame")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--teacher", type=Path, help="the teacher checkpoint, if it moved since training")
    parser.add_argument("--tactile-encoder", type=Path, help="the T3 encoder directory, if it moved")
    parser.add_argument("--tokenizer", type=Path, help="the PaliGemma tokenizer, if it moved")
    args = parser.parse_args()

    student_dir = args.student.expanduser().resolve()
    config = OmegaConf.load(student_dir / "config.yaml")
    if "actor" not in config or "tacittouch" not in config.actor.model:
        raise SystemExit(f"{student_dir} is not an OPSD training checkpoint (its config.yaml has no actor.model.tacittouch)")
    with open_dict(config):
        if args.teacher:
            config.actor.model.tacittouch.teacher_checkpoint = str(args.teacher.expanduser().resolve())
        if args.tactile_encoder:
            config.actor.model.tacittouch.tactile_encoder_path = str(args.tactile_encoder.expanduser().resolve())
        if args.tokenizer:
            config.data.tokenizer_path = str(args.tokenizer.expanduser().resolve())
    settings = OPSDSettings.from_config(config)
    if parent_teacher_sha256(student_dir / SUCCESS_MARKER_NAME) != sha256_file(settings.teacher_marker):
        raise SystemExit(f"{settings.teacher_checkpoint} is not the teacher {student_dir} was distilled from")
    manifest = load_round(args.round)
    entry = verify_split(manifest, args.split)
    check_statistics_are_the_teachers(entry["norm_stats"], settings)
    with open_dict(config):
        config.data.train_data_paths = entry["root"]
        config.data.episode_start, config.data.episode_end = 0, len(entry["episodes"]) - 1
        config.data.norm_stats_path = entry["norm_stats"]
        config.data.num_workers = 0  # this loader object is only used for its dataset
    loader, _ = build_univtac_sft_dataloader(current_touch_data_config(config), 1, 0, config.data.train_data_paths, True)
    dataset = loader._torch_loader.dataset  # noqa: SLF001
    indices = list(range(0, len(dataset), args.stride))
    frames = DataLoader(
        Subset(dataset, indices), batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
        multiprocessing_context=multiprocessing.get_context("spawn") if args.num_workers else None,  # as SimpleTouch's loader
        collate_fn=collate_univtac_sft_items,
    )

    num_steps = int(config.actor.model.num_steps)
    teacher = load_frozen_teacher(teacher_loading_config(config, settings), settings, device=args.device)
    student = SimpleTacPolicy(
        Namespace(
            device=args.device, checkpoint=str(student_dir), checkpoint_verify_mode="fast",
            task=str(config.data.task), norm_stats=None, tokenizer=str(config.data.tokenizer_path),
            tactile_encoder=settings.tactile_encoder_path, tactile_mode="false", num_steps=num_steps,
        )
    )._model  # noqa: SLF001
    batches = OpenPiPytorchSFTActionModel(student, num_steps=num_steps, action_env_dim=int(config.actor.model.action_dim))

    def observations():
        for batch in frames:
            observation, _actions, _mask = batches._unpack_sft_batch(batch)  # noqa: SLF001
            yield batches._observation_to_device(observation)  # noqa: SLF001

    losses, queries = heldout_losses(student, teacher, observations(), num_steps=num_steps, seed=args.seed)
    report = {
        "student": str(student_dir),
        "round": str(Path(entry["root"]).parent),
        "split": args.split,
        "teacher": str(settings.teacher_checkpoint),
        "stride": args.stride,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "num_steps": num_steps,
        **summarize(losses, queries, num_steps),
    }
    text = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
