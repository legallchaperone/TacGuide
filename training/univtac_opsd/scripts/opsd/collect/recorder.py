"""Record the rollouts of a served policy in UniVTAC as demonstration-format HDF5 episodes.

This module runs inside the simulator's Python. It needs numpy, h5py and OpenCV (all
used by UniVTAC's own collector) and nothing from SimpleTouch's policy environment.

recording_policy(base) returns a subclass of SimpleTouch's UniVTAC client plugin
(examples/UniVTAC/plugin/policy/SimpleTac/deploy_policy.py: Policy) that acts exactly
like it and additionally stores, for every action step, the observation the step was
taken from: head and wrist camera, both tactile sensors, joint and end-effector state.
The acting policy may be vision-only; touch is recorded anyway, because the frozen
tactile teacher needs it to label these states at training time.

One file per episode, <directory>/<task>/<seed>.hdf5, with the datasets SimpleTouch's
UniVTACHDF5Dataset reads from a demonstration (same names, same JPEG byte strings):

    embodiment/joint  embodiment/ee  observation/{head,wrist}/rgb
    tactile/{left,right}_gsmini/{rgb,rgb_marker}  step

plus rollout/action (the executed 8-D joint target), rollout/replan (whether the step
queried the server) and rollout/chunk_index, and the episode's seed and result as
attributes. embodiment/joint is the measured state, so the "actions" the loader derives
from it are the acting policy's own motion, not a demonstration: train on these files
with the demonstration loss off (OPSD has none).

Only episodes the evaluator scored 'success' or 'failed' are kept. The result is read
from the evaluator's own worker metadata, never guessed; an episode that ended in an
exception ('error') or was interrupted is dropped.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

RECORDER_VERSION = 1
KEPT_RESULTS = ("success", "failed")
PARTIAL_SUFFIX = ".partial"
LOG_NAME = "collect_log.jsonl"
# (name in the demonstration files, name older live environments use)
SENSORS = (("left_gsmini", "left_tactile"), ("right_gsmini", "right_tactile"))
IMAGE_LEAVES = ("rgb", "rgb_marker")


class CollectionAborted(SystemExit):
    """Stop the whole collection.

    A SystemExit, so the evaluator's per-episode 'except Exception' does not swallow it
    and move on to the next seed with the same problem.
    """


class ServerLost(CollectionAborted):
    """The policy server is gone or was replaced."""


@dataclass(frozen=True)
class CollectSettings:
    directory: Path
    tag: str
    tactile_fields: tuple[str, ...] = ("rgb", "rgb_marker")
    reconnect_timeout_s: float = 1800.0
    response_timeout_s: float = 300.0

    def __post_init__(self) -> None:
        if self.reconnect_timeout_s <= 0 or self.response_timeout_s <= 0:
            raise ValueError("The reconnect and response time limits must be positive")
        if not self.tag.strip():
            raise ValueError("Name the acting policy (OPSD_COLLECT_TAG), e.g. opsd_insert_hole_gs3000")
        if not self.tactile_fields or any(field not in IMAGE_LEAVES for field in self.tactile_fields):
            raise ValueError(f"tactile fields must be chosen from {IMAGE_LEAVES}")
        if not Path(self.directory).is_absolute():
            raise ValueError("The rollout directory must be an absolute path")

    @classmethod
    def from_env(cls, environ=os.environ) -> "CollectSettings":
        directory = environ.get("OPSD_COLLECT_DIR", "").strip()
        if not directory:
            raise ValueError("Set OPSD_COLLECT_DIR to the directory the episodes are written to")
        return cls(
            directory=Path(directory).expanduser(),
            tag=environ.get("OPSD_COLLECT_TAG", ""),
            tactile_fields=tuple(
                field.strip()
                for field in environ.get("OPSD_COLLECT_TACTILE_FIELDS", "rgb,rgb_marker").split(",")
                if field.strip()
            ),
            reconnect_timeout_s=float(environ.get("OPSD_COLLECT_RECONNECT_TIMEOUT", "1800")),
            response_timeout_s=float(environ.get("OPSD_COLLECT_RESPONSE_TIMEOUT", "300")),
        )


def _say(message: str) -> None:
    print(f"[opsd-collect] {message}", flush=True)


def as_numpy(value: Any) -> np.ndarray:
    """A CPU copy that later simulator steps cannot change."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.array(value, copy=True)


def _vector(value: Any) -> np.ndarray:
    return as_numpy(value).astype(np.float32).reshape(-1)


def to_rgb_uint8(image: Any) -> np.ndarray:
    """HWC uint8 without changing geometry or channel order (the plugin's _to_rgb_uint8)."""
    image = as_numpy(image)
    if image.ndim != 3:
        raise ValueError(f"Expected an HWC/CHW image, got {image.shape}")
    if image.shape[0] == 3 and image.shape[-1] != 3:
        image = np.transpose(image, (1, 2, 0))
    if image.shape[-1] != 3:
        raise ValueError(f"Expected a three-channel image, got {image.shape}")
    if np.issubdtype(image.dtype, np.floating):
        scale = 255.0 if image.size == 0 or float(np.nanmax(image)) <= 1.0 else 1.0
        image = np.clip(image * scale, 0.0, 255.0).astype(np.uint8)
    elif image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(image)


def encode_jpeg(image: np.ndarray) -> bytes:
    """UniVTAC's collector encoding: cv2.imencode('.jpg') on the array as it is.

    No RGB/BGR swap, as in envs/utils/data.py (HDF5Handler.img_to_stream); SimpleTouch's
    loader decodes with cv2.imdecode and relies on exactly that.
    """
    import cv2

    ok, encoded = cv2.imencode(".jpg", image)
    if not ok:
        raise ValueError("JPEG encoding failed")
    data = encoded.tobytes()
    if data.endswith(b"\x00"):  # fixed-length HDF5 strings drop trailing NULs
        raise ValueError("JPEG stream ends in a NUL byte")
    return data


def snapshot(observation: dict, *, tactile_fields=("rgb", "rgb_marker"), to_uint8: Callable = to_rgb_uint8) -> dict:
    """The parts of one live observation that are stored, encoded and detached from the simulator."""
    frame: dict[str, Any] = {}
    embodiment = observation["embodiment"]
    frame["embodiment/joint"] = _vector(embodiment["joint"])
    if "ee" in embodiment:
        frame["embodiment/ee"] = _vector(embodiment["ee"])
    cameras = observation.get("observation", {})
    for camera in ("head", "wrist"):
        if camera in cameras and "rgb" in cameras[camera]:
            frame[f"observation/{camera}/rgb"] = encode_jpeg(to_uint8(cameras[camera]["rgb"]))
    if "observation/head/rgb" not in frame:
        raise KeyError("The live observation has no head camera image")
    tactile = observation.get("tactile", {})
    for name, live_name in SENSORS:
        sensor = tactile.get(name, tactile.get(live_name))
        if sensor is None:
            raise KeyError(f"The live observation has no tactile sensor {name!r}")
        for field in tactile_fields:
            if field not in sensor:
                raise KeyError(
                    f"Tactile sensor {name!r} has no {field!r} image; the task config must list it under "
                    "observations.tactile"
                )
            frame[f"tactile/{name}/{field}"] = encode_jpeg(to_uint8(sensor[field]))
    frame["step"] = np.int64(observation.get("step", -1))
    return frame


class EpisodeRecorder:
    """The frames of one episode, kept in memory as encoded streams."""

    def __init__(self, seed: int) -> None:
        self.seed = int(seed)
        self.frames = 0
        self._streams: dict[str, list] = {}

    def append(self, frame: dict, *, action: Any, replan: bool, chunk_index: int) -> None:
        row = dict(frame)
        row["rollout/action"] = _vector(action)
        row["rollout/replan"] = np.bool_(replan)
        row["rollout/chunk_index"] = np.int64(chunk_index)
        if self.frames and set(row) != set(self._streams):
            raise ValueError(
                f"Frame {self.frames} of seed {self.seed} has different streams: "
                f"{sorted(set(row) ^ set(self._streams))}"
            )
        for key, value in row.items():
            self._streams.setdefault(key, []).append(value)
        self.frames += 1

    def write(self, path: Path, attributes: dict) -> Path:
        """Write the episode to path atomically."""
        import h5py

        if not self.frames:
            raise ValueError("An episode without frames is not written")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f"{path.name}.tmp{os.getpid()}")
        try:
            with h5py.File(temporary, "w") as file:
                for key, values in self._streams.items():
                    if key.rsplit("/", 1)[-1] in IMAGE_LEAVES:
                        file.create_dataset(key, data=values, dtype=f"S{max(len(value) for value in values)}")
                    else:
                        file.create_dataset(key, data=np.stack(values))
                for name, value in attributes.items():
                    file.attrs[name] = value
                file.attrs["seed"] = self.seed
                file.attrs["frames"] = self.frames
                file.attrs["recorder_version"] = RECORDER_VERSION
            os.replace(temporary, path)
        finally:
            if temporary.exists():
                temporary.unlink()
        return path


def lookup_result(metadata_path: Any, seed: int) -> str | None:
    """The evaluator's own verdict for seed (task.clean_cache writes it), or None."""
    try:
        entry = json.loads(Path(metadata_path).read_text()).get(str(int(seed)))
    except (OSError, ValueError):
        return None
    result = entry.get("result") if isinstance(entry, dict) else None
    return result if isinstance(result, str) else None


class RolloutStore:
    """<directory>/<seed>.hdf5 for scored episodes; <seed>.hdf5.partial until the score is known."""

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.kept = 0
        self.dropped = 0

    def final_path(self, seed: int) -> Path:
        return self.directory / f"{int(seed)}.hdf5"

    def partial_path(self, seed: int) -> Path:
        return self.directory / f"{int(seed)}.hdf5{PARTIAL_SUFFIX}"

    def _log(self, **record) -> None:
        record["time_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with open(self.directory / LOG_NAME, "a") as file:
            file.write(json.dumps(record, sort_keys=True) + "\n")

    def write_partial(self, episode: EpisodeRecorder, attributes: dict) -> Path:
        return episode.write(self.partial_path(episode.seed), {**attributes, "result": "pending"})

    def resolve(self, seed: int, result: str | None, *, frames: int | None = None) -> Path | None:
        """Keep, drop or leave the partial file of seed according to the evaluator's result."""
        import h5py

        partial, final = self.partial_path(seed), self.final_path(seed)
        if result is not None and result not in KEPT_RESULTS:
            partial.unlink(missing_ok=True)
            self.dropped += 1
            self._log(seed=int(seed), result=result, kept=False, frames=frames)
            _say(f"seed {seed}: {result}; episode dropped")
            return None
        if not partial.is_file():
            return None
        if result in KEPT_RESULTS:
            if final.exists():
                _say(f"seed {seed}: {final.name} already exists; the new episode stays in {partial.name}")
                self._log(seed=int(seed), result=result, kept=False, reason="final file exists")
                return None
            with h5py.File(partial, "r+") as file:
                file.attrs["result"] = result
                frames = int(file.attrs["frames"])
            os.replace(partial, final)
            self.kept += 1
            self._log(seed=int(seed), result=result, kept=True, frames=frames)
            _say(f"seed {seed}: {result}, {frames} frames -> {final}")
            return final
        _say(f"seed {seed}: the evaluator recorded no result; kept as {partial.name}")
        self._log(seed=int(seed), result=None, kept=False, reason="no result yet")
        return None

    def recover(self) -> None:
        """Resolve partial files a killed run left behind, using the metadata path stored in them."""
        import h5py

        for partial in sorted(self.directory.glob(f"*.hdf5{PARTIAL_SUFFIX}")):
            try:
                with h5py.File(partial, "r") as file:
                    seed = int(file.attrs["seed"])
                    metadata_path = str(file.attrs["metadata_path"])
            except (OSError, KeyError, ValueError) as error:
                _say(f"unreadable partial file {partial.name}: {error}")
                continue
            self.resolve(seed, lookup_result(metadata_path, seed))


def _connection_errors() -> tuple:
    errors: tuple = (OSError, EOFError)
    try:
        from websockets.exceptions import WebSocketException

        errors += (WebSocketException,)
    except Exception:  # noqa: BLE001 - optional in tests
        pass
    return errors


IDENTITY_KEYS = (
    "checkpoint", "norm_stats_sha256", "tokenizer_sha256", "task", "camera_type", "use_tactile",
    "action_horizon", "action_dim", "num_steps",
)


def server_identity(metadata: dict) -> dict:
    return {key: metadata.get(key) for key in IDENTITY_KEYS}


class _Unfinished(Exception):
    """A bounded call has not returned in time; its thread is left behind."""


class _Attempt:
    """call() running in a daemon thread, so that waiting for it can be given up.

    SimpleTouch's client has no time limits of its own: its constructor retries the
    connection for ever (it swallows every OSError, and resets and timeouts are OSErrors),
    and a request waits for its answer for ever. A thread bounds both without reaching
    into the client. An abandoned thread ends with the process.
    """

    def __init__(self, call: Callable[[], Any], what: str) -> None:
        self._outcome: dict = {}
        self._thread = threading.Thread(target=self._run, args=(call,), name=f"opsd-collect: {what}", daemon=True)
        self._thread.start()

    def _run(self, call: Callable[[], Any]) -> None:
        try:
            self._outcome["value"] = call()
        except BaseException as error:  # noqa: BLE001 - handed to whoever asks for the result
            self._outcome["error"] = error

    def wait(self, seconds: float) -> bool:
        self._thread.join(max(0.0, seconds))
        return not self._thread.is_alive()

    def result(self) -> Any:
        if "error" in self._outcome:
            raise self._outcome["error"]
        return self._outcome["value"]


def _bounded(call: Callable[[], Any], timeout_s: float, what: str) -> Any:
    attempt = _Attempt(call, what)
    if not attempt.wait(timeout_s):
        raise _Unfinished(f"{what}: nothing for {timeout_s:.0f} s")
    return attempt.result()


class ReconnectingClient:
    """The plugin's websocket client, surviving a dropped tunnel or a restarted server.

    The simulator only advances inside task.take_action, so waiting here freezes the
    episode; once the same server answers again the same request is sent again and the
    episode continues. A different server, or none for timeout_s, ends the collection.

    Every wait is bounded here, because the client bounds none (see _Attempt): a request
    without an answer for response_timeout_s counts as a lost connection, and connect()
    is given up at the deadline even if it never returns.
    """

    def __init__(
        self,
        client: Any,
        connect: Callable[[], Any],
        *,
        timeout_s: float,
        response_timeout_s: float = 300.0,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._client = client
        self._connect = connect
        self._timeout_s = float(timeout_s)
        self._response_timeout_s = float(response_timeout_s)
        self._sleep = sleep
        self._clock = clock
        self._identity = server_identity(client.get_server_metadata())
        self.reconnects = 0

    def get_server_metadata(self) -> dict:
        return self._client.get_server_metadata()

    def close(self) -> None:
        self._client.close()

    def infer(self, request: dict) -> dict:
        while True:
            client = self._client
            try:
                return _bounded(lambda: client.infer(request), self._response_timeout_s, "policy request")
            except (_Unfinished, *_connection_errors()) as error:
                _say(f"lost the policy server ({type(error).__name__}: {error}); waiting for it")
            self._reconnect()

    def _reconnect(self) -> None:
        deadline = self._clock() + self._timeout_s

        def gone() -> ServerLost:
            return ServerLost(f"No policy server for {self._timeout_s:.0f} s; stopping the collection")

        try:
            _bounded(self._client.close, 15.0, "closing the lost connection")
        except Exception:  # noqa: BLE001 - the connection is already broken
            pass
        while True:
            attempt = _Attempt(self._connect, "connecting to the policy server")
            while not attempt.wait(min(60.0, deadline - self._clock())):
                left = deadline - self._clock()
                if left <= 0:
                    raise gone()
                _say(f"still no policy server; giving up in {left:.0f} s")
            try:
                client = attempt.result()
            except Exception as error:  # noqa: BLE001 - a half-open tunnel fails in many ways
                _say(f"not back yet ({type(error).__name__}: {error})")
                if self._clock() >= deadline:
                    raise gone() from None
                self._sleep(5.0)
                continue
            identity = server_identity(client.get_server_metadata())
            if identity != self._identity:
                raise ServerLost(
                    f"The policy server changed while collecting: was {self._identity}, is {identity}"
                )
            self._client = client
            self.reconnects += 1
            _say("policy server is back; repeating the request")
            return


def recording_policy(base: type, settings: CollectSettings, *, to_uint8: Callable | None = None) -> type:
    """A subclass of the client plugin's Policy that also records what it acts on."""
    plugin = sys.modules.get(base.__module__)
    convert = to_uint8 or getattr(plugin, "_to_rgb_uint8", to_rgb_uint8)

    class RecordingPolicy(base):
        opsd_recording = True

        def __init__(self, args: dict) -> None:
            super().__init__(args)
            self._store = RolloutStore(settings.directory / self.task_name)
            self._store.recover()
            self._episode: EpisodeRecorder | None = None
            self._episode_attributes: dict = {}
            self._written_frames = 0
            self._replanned = False
            self._action = None
            metadata = dict(self.client.get_server_metadata())
            self._server = json.dumps(server_identity(metadata), sort_keys=True, default=str)
            client_type = type(self.client)
            host, port = self.host, self.port
            self.client = ReconnectingClient(
                self.client,
                lambda: client_type(host, port),
                timeout_s=settings.reconnect_timeout_s,
                response_timeout_s=settings.response_timeout_s,
            )
            RecordingPolicy.instances += 1
            _say(
                f"recording {self.task_name} rollouts of {settings.tag!r} to {self._store.directory} "
                f"(execution horizon {self.execution_horizon}, acting with touch: {self.use_tactile})"
            )

        def _infer(self, task: Any, observation: dict) -> np.ndarray:
            self._replanned = True
            return super()._infer(task, observation)

        def _execute_action(self, task: Any, *, current_state: np.ndarray, action: np.ndarray) -> None:
            self._action = np.array(action, dtype=np.float32, copy=True)
            super()._execute_action(task, current_state=current_state, action=action)

        def eval(self, task: Any, observation: dict) -> None:
            if self._episode is None:
                # The seed and the metadata file are read here, while they still belong to
                # this episode: the evaluator resets the task before it resets the policy.
                self._episode = EpisodeRecorder(int(task.cfg.seed))
                self._written_frames = 0
                self._episode_attributes = {
                    "task": self.task_name,
                    "tag": settings.tag,
                    "metadata_path": str(Path(task.metadata_path).absolute()),
                    "execution_horizon": int(self.execution_horizon),
                    "action_horizon": int(self.action_horizon),
                    "acted_with_touch": bool(self.use_tactile),
                    "camera_type": str(self.camera_type),
                    "server": self._server,
                }
            try:
                frame = snapshot(observation, tactile_fields=settings.tactile_fields, to_uint8=convert)
            except (KeyError, ValueError) as error:
                # Every later episode would fail the same way; do not walk through the seeds.
                raise CollectionAborted(f"Cannot record this observation: {error}") from error
            self._replanned, self._action = False, None
            super().eval(task, observation)
            if self._action is None:
                raise RuntimeError("The policy executed no action in this step")
            self._episode.append(
                frame,
                action=self._action,
                replan=self._replanned,
                chunk_index=int(getattr(self, "_chunk_index", 0)) - 1,
            )
            if bool(task.eval_success) or int(task.take_action_cnt) >= int(task.cfg.step_lim):
                self._write_partial()  # the evaluator leaves its loop after this step

        def _write_partial(self) -> None:
            if self._episode is not None and self._episode.frames > self._written_frames:
                self._store.write_partial(self._episode, self._episode_attributes)
                self._written_frames = self._episode.frames

        def _finish_episode(self) -> None:
            episode, self._episode = self._episode, None
            if episode is None:
                return
            if not episode.frames:
                _say(f"seed {episode.seed}: no step was recorded")
                return
            result = lookup_result(self._episode_attributes["metadata_path"], episode.seed)
            if result in KEPT_RESULTS or result is None:
                self._episode = episode
                self._write_partial()  # episodes that ended by an early stop are written here
                self._episode = None
            self._store.resolve(episode.seed, result, frames=episode.frames)

        def reset(self) -> None:
            self._finish_episode()
            super().reset()

        def close(self) -> None:
            self._finish_episode()
            _say(f"done: kept {self._store.kept} episodes, dropped {self._store.dropped}")
            super().close()

    RecordingPolicy.instances = 0
    RecordingPolicy.__name__ = base.__name__
    RecordingPolicy.__qualname__ = base.__qualname__
    return RecordingPolicy
