"""On-policy rounds: CPU tests of the recorder, the round builder and the training-side changes.

The recorder and its driver are exercised against stand-ins for the simulator and the
client plugin that follow the real ones' call order (SimpleTouch's reference
scripts/eval_policy.py and plugin/policy/SimpleTac/deploy_policy.py); the files they
write are then read with SimpleTouch's real UniVTAC dataset and statistics check.
"""

from __future__ import annotations

import copy
import json
import os
import socket
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import h5py
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from conftest import OPSD_ROOT, SIMPLETOUCH_ROOT
from scripts.opsd import aggregate, objective
from scripts.opsd.collect import recorder
from test_univtac_opsd import HORIZON, PROFILE, observation, pair, teacher_config, tiny  # noqa: F401 - fixtures

SCRIPTS = OPSD_ROOT / "scripts" / "opsd"
TASK = "insert_hole"
HEAD_SHAPE, TOUCH_SHAPE = (54, 96, 3), (48, 64, 3)


# stand-ins for the simulator side -------------------------------------------------


def smooth_image(shape, step: int, blue: int) -> np.ndarray:
    """Low-frequency image with three different channels, so JPEG is near-lossless and a channel swap shows."""
    height, width, _ = shape
    image = np.zeros(shape, dtype=np.uint8)
    image[..., 0] = np.linspace(20, 200, width, dtype=np.float32)[None, :] + step
    image[..., 1] = np.linspace(30, 180, height, dtype=np.float32)[:, None]
    image[..., 2] = blue
    return image


def live_observation(
    step: int, *, live_names: bool = False, fields=("rgb", "rgb_marker"), head_shape=HEAD_SHAPE, touch_shape=TOUCH_SHAPE,
) -> dict:
    left, right = ("left_tactile", "right_tactile") if live_names else ("left_gsmini", "right_gsmini")
    joint = torch.arange(9, dtype=torch.float32) * 0.1 + step
    return {
        "observation": {
            "head": {"rgb": torch.from_numpy(smooth_image(head_shape, step, 40))},
            "wrist": {"rgb": torch.from_numpy(smooth_image(head_shape, step, 90))},
        },
        "embodiment": {"joint": joint, "ee": torch.ones(7) * step},
        "tactile": {
            left: {field: torch.from_numpy(smooth_image(touch_shape, step, 120 + 60 * index)) for index, field in enumerate(fields)},
            right: {field: torch.from_numpy(smooth_image(touch_shape, step, 150 + 60 * index)) for index, field in enumerate(fields)},
        },
        "actor": {},
        "step": 2 * step,
    }


class FakeClient:
    """openpi_client.WebsocketClientPolicy's surface."""

    def __init__(self, metadata=None, fail_first: int = 0) -> None:
        self.metadata = metadata or {"checkpoint": "/ckpt/a", "task": TASK, "action_horizon": 4, "use_tactile": False}
        self.fail_first = fail_first
        self.requests = 0
        self.closed = False

    def get_server_metadata(self):
        return self.metadata

    def infer(self, request):
        self.requests += 1
        if self.requests <= self.fail_first:
            raise ConnectionResetError("tunnel dropped")
        base = float(request["step"])
        return {"actions": np.stack([np.full(8, base + offset, dtype=np.float32) for offset in range(4)])}

    def close(self):
        self.closed = True


class FakePolicy:
    """Same structure as the SimpleTac plugin's Policy: cached chunks, _infer, _execute_action."""

    def __init__(self, args: dict) -> None:
        self.host, self.port = "127.0.0.1", 1
        self.task_name = TASK
        self.action_horizon, self.execution_horizon = 4, 2
        self.use_tactile, self.camera_type = False, "head"
        self.client = args["client"]
        self._chunk, self._chunk_index, self._chunk_end = None, 0, 2

    def reset(self) -> None:
        self._chunk, self._chunk_index = None, 0

    def _infer(self, task, observation):
        return np.asarray(self.client.infer({"step": observation["step"]})["actions"], dtype=np.float32)

    def _execute_action(self, task, *, current_state, action) -> None:
        task.take_action(action)

    def eval(self, task, observation) -> None:
        if self._chunk is None or self._chunk_index >= self._chunk_end:
            self._chunk = self._infer(task, observation)
            self._chunk_index = 0
        action = self._chunk[self._chunk_index]
        self._chunk_index += 1
        self._execute_action(task, current_state=None, action=action)

    def close(self) -> None:
        self.client.close()


class FakeTask:
    """The parts of UniVTAC's BaseTask the evaluator loop and the recorder touch."""

    def __init__(self, root: Path, script: dict) -> None:
        self.cfg = SimpleNamespace(seed=-1, step_lim=5)
        self.metadata_path = root / "metadata" / "worker_0.json"
        self.script = script  # seed -> ("success", at_step) | ("stop", at_step) | ("raise", at_step) | ("limit",)
        self.take_action_cnt, self.eval_success, self.actions = 0, False, []

    def reset(self, seed: int) -> None:
        self.cfg.seed = seed
        self.take_action_cnt, self.eval_success, self.actions = 0, False, []

    def _get_observations(self) -> dict:
        return live_observation(self.take_action_cnt)

    def take_action(self, action) -> None:
        kind, *at = self.script[self.cfg.seed]
        if kind == "raise" and self.take_action_cnt == at[0]:
            raise RuntimeError("simulator failed")
        self.take_action_cnt += 1
        self.actions.append(np.array(action, copy=True))
        if kind == "success" and self.take_action_cnt == at[0]:
            self.eval_success = True

    def check_early_stop(self) -> bool:
        kind, *at = self.script[self.cfg.seed]
        return kind == "stop" and self.take_action_cnt >= at[0]

    def clean_cache(self, result: str) -> None:
        self.metadata_path.parent.mkdir(parents=True, exist_ok=True)
        data = json.loads(self.metadata_path.read_text()) if self.metadata_path.exists() else {}
        data[str(self.cfg.seed)] = {"result": result}
        self.metadata_path.write_text(json.dumps(data))


def run_evaluator(task: FakeTask, policy, seeds) -> dict:
    """The loop of UniVTAC's scripts/eval_policy.py: task.reset, then policy.reset, then steps."""
    executed = {}
    for seed in seeds:
        success = False
        try:
            task.reset(seed)
            policy.reset()
            while task.take_action_cnt < task.cfg.step_lim:
                policy.eval(task, task._get_observations())
                if task.eval_success:
                    success = True
                    break
                if task.check_early_stop():
                    break
        except Exception:  # noqa: BLE001 - as the evaluator
            task.clean_cache("error")
        else:
            task.clean_cache("success" if success else "failed")
        executed[seed] = list(task.actions)
    return executed


def settings(tmp_path, **changes) -> recorder.CollectSettings:
    return recorder.CollectSettings(directory=tmp_path / "rollouts", tag="opsd_gs3000", **changes)


# (1) what the recorder writes is what SimpleTouch's loader reads ------------------------


@pytest.mark.parametrize("live_names", [False, True])
def test_recorded_episode_loads_through_simpletouch_dataset(tmp_path, live_names):
    from rlinf.data.datasets.openpi_pytorch.univtac import UniVTACHDF5Dataset

    episode = recorder.EpisodeRecorder(seed=2000000)
    frames = 7
    for step in range(frames):
        frame = recorder.snapshot(live_observation(step, live_names=live_names))
        episode.append(frame, action=np.full(8, step, dtype=np.float32), replan=step % 2 == 0, chunk_index=step % 2)
    path = episode.write(tmp_path / TASK / "clean" / "0.hdf5", {"task": TASK, "result": "failed"})
    assert not list(path.parent.glob("*.tmp*"))

    dataset = UniVTACHDF5Dataset(
        tmp_path, TASK, HORIZON, episode_start=0, episode_end=0, use_tactile=True,
        tactile_preprocess_profile=PROFILE, camera_type="head",
    )
    assert dataset.tactile_source_fields == ("tactile/left_gsmini/rgb", "tactile/right_gsmini/rgb")
    assert len(dataset) == frames and dataset.episode_lengths == {0: frames}
    item = dataset[3]

    def close(decoded, original):
        assert decoded.shape == original.shape and decoded.dtype == np.uint8
        return float(np.abs(decoded.astype(np.int16) - original.astype(np.int16)).mean())

    # Same pixels and the same channel order as the live frame (JPEG tolerance).
    assert close(item["observation/head_rgb"], smooth_image(HEAD_SHAPE, 3, 40)) < 2.0
    assert close(item["observation/left_tactile_rgb"], smooth_image(TOUCH_SHAPE, 3, 120)) < 2.0
    assert close(item["observation/right_tactile_rgb"], smooth_image(TOUCH_SHAPE, 3, 150)) < 2.0
    assert abs(float(item["observation/head_rgb"][..., 2].mean()) - 40) < 3  # blue stayed blue
    joints = np.stack([np.arange(9, dtype=np.float32) * 0.1 + step for step in range(frames)])
    np.testing.assert_array_equal(item["observation/state"], joints[3, :8])
    np.testing.assert_array_equal(item["actions"], joints[3:7, :8])
    dataset.close()

    with h5py.File(path, "r") as file:
        assert dict(file.attrs)["seed"] == 2000000 and file.attrs["frames"] == frames
        assert file["embodiment/joint"].shape == (frames, 9) and file["embodiment/ee"].shape == (frames, 7)
        assert file["rollout/action"].shape == (frames, 8)
        assert list(file["rollout/replan"][:]) == [step % 2 == 0 for step in range(frames)]
        assert list(file["step"][:]) == [2 * step for step in range(frames)]
        for name in ("observation/wrist/rgb", "tactile/left_gsmini/rgb_marker", "tactile/right_gsmini/rgb_marker"):
            assert name in file, name


def test_snapshot_is_detached_from_the_simulator_and_rejects_missing_touch():
    live = live_observation(1)
    frame = recorder.snapshot(live)
    before = frame["embodiment/joint"].copy()
    live["embodiment"]["joint"].add_(100.0)  # the simulator reuses its buffers
    np.testing.assert_array_equal(frame["embodiment/joint"], before)
    with pytest.raises(KeyError, match="rgb_marker"):
        recorder.snapshot(live_observation(1, fields=("rgb",)))
    without_touch = live_observation(1)
    without_touch["tactile"] = {}
    with pytest.raises(KeyError, match="tactile sensor"):
        recorder.snapshot(without_touch)


# (2) episode life cycle in the evaluator's call order -----------------------------------


def test_recording_policy_keeps_scored_episodes_under_their_own_seed(tmp_path):
    script = {
        2000000: ("success", 3),  # ends inside eval(): partial written at once
        2000001: ("limit",),      # runs to the step limit: failed
        2000002: ("raise", 2),    # simulator exception: 'error', must be dropped
        2000003: ("stop", 2),     # early stop, not visible inside eval(): failed, written at the next reset
    }
    task = FakeTask(tmp_path, script)
    client = FakeClient()
    policy_class = recorder.recording_policy(FakePolicy, settings(tmp_path))
    policy = policy_class({"client": client})
    assert policy_class.instances == 1 and policy_class.__name__ == "FakePolicy"
    executed = run_evaluator(task, policy, list(script))
    policy.close()

    directory = tmp_path / "rollouts" / TASK
    assert sorted(path.name for path in directory.glob("*.hdf5*")) == ["2000000.hdf5", "2000001.hdf5", "2000003.hdf5"]
    expected = {2000000: ("success", 3), 2000001: ("failed", 5), 2000003: ("failed", 2)}
    for seed, (result, frames) in expected.items():
        with h5py.File(directory / f"{seed}.hdf5", "r") as file:
            # The seed is the episode's own, although the evaluator had already reset the
            # task to the next seed when the recorder finished the file.
            assert int(file.attrs["seed"]) == seed and file.attrs["result"] == result
            assert int(file.attrs["frames"]) == frames == file["embodiment/joint"].shape[0]
            assert file.attrs["tag"] == "opsd_gs3000" and not file.attrs["acted_with_touch"]
            assert int(file.attrs["execution_horizon"]) == 2
            np.testing.assert_array_equal(file["rollout/action"][:], np.stack(executed[seed]))
            assert list(file["rollout/replan"][:]) == [step % 2 == 0 for step in range(frames)]
            assert list(file["rollout/chunk_index"][:]) == [step % 2 for step in range(frames)]
            # Frame t is the observation the t-th action was computed from.
            np.testing.assert_allclose(file["embodiment/joint"][:, 0], np.arange(frames, dtype=np.float32))
    log = [json.loads(line) for line in (directory / recorder.LOG_NAME).read_text().splitlines()]
    assert [(entry["seed"], entry["result"], entry["kept"]) for entry in log] == [
        (2000000, "success", True), (2000001, "failed", True), (2000002, "error", False), (2000003, "failed", True),
    ]
    assert client.closed


def test_partial_file_of_a_killed_run_is_recovered_from_the_evaluator_metadata(tmp_path):
    task = FakeTask(tmp_path, {2000000: ("success", 2), 2000001: ("limit",)})
    policy = recorder.recording_policy(FakePolicy, settings(tmp_path))({"client": FakeClient()})
    run_evaluator(task, policy, [2000000, 2000001])  # the process dies here: close() never runs
    directory = tmp_path / "rollouts" / TASK
    assert sorted(path.name for path in directory.glob("*.hdf5*")) == ["2000000.hdf5", "2000001.hdf5.partial"]
    recorder.recording_policy(FakePolicy, settings(tmp_path))({"client": FakeClient()})  # the next run
    assert sorted(path.name for path in directory.glob("*.hdf5*")) == ["2000000.hdf5", "2000001.hdf5"]
    with h5py.File(directory / "2000001.hdf5", "r") as file:
        assert file.attrs["result"] == "failed" and int(file.attrs["frames"]) == 5


def test_an_observation_that_cannot_be_recorded_stops_the_collection(tmp_path):
    task = FakeTask(tmp_path, {2000000: ("limit",)})
    task._get_observations = lambda: live_observation(0, fields=("rgb",))  # noqa: SLF001
    policy = recorder.recording_policy(FakePolicy, settings(tmp_path))({"client": FakeClient()})
    with pytest.raises(recorder.CollectionAborted, match="rgb_marker"):
        run_evaluator(task, policy, [2000000])  # not swallowed by the evaluator's except Exception


# (3) lost server -------------------------------------------------------------------------


def test_client_waits_for_the_same_server_and_repeats_the_request():
    first, second = FakeClient(fail_first=1), FakeClient()
    client = recorder.ReconnectingClient(first, lambda: second, timeout_s=60, sleep=lambda _: None)
    response = client.infer({"step": 4})
    assert response["actions"][0, 0] == 4 and client.reconnects == 1 and first.closed and second.requests == 1


def test_client_stops_the_collection_for_another_or_no_server():
    other = FakeClient(metadata={"checkpoint": "/ckpt/b", "task": TASK, "action_horizon": 4, "use_tactile": False})
    client = recorder.ReconnectingClient(FakeClient(fail_first=1), lambda: other, timeout_s=60, sleep=lambda _: None)
    with pytest.raises(recorder.ServerLost, match="changed"):
        client.infer({"step": 0})

    now = [0.0]

    def refuse():
        raise EOFError("handshake failed")

    client = recorder.ReconnectingClient(
        FakeClient(fail_first=1), refuse, timeout_s=20, sleep=lambda seconds: now.__setitem__(0, now[0] + seconds),
        clock=lambda: now[0],
    )
    with pytest.raises(recorder.ServerLost, match="No policy server"):
        client.infer({"step": 0})
    assert now[0] >= 20
    assert issubclass(recorder.ServerLost, SystemExit) and not issubclass(recorder.ServerLost, Exception)

    class Broken(FakeClient):
        def infer(self, request):
            raise RuntimeError("SimpleTac inference failed")

    with pytest.raises(RuntimeError):  # a server-side error is not a lost connection
        recorder.ReconnectingClient(Broken(), lambda: FakeClient(), timeout_s=1, sleep=lambda _: None).infer({})


def test_client_bounds_every_wait():
    # A request that is never answered (a tunnel that died without closing the socket) is a lost connection.
    release = threading.Event()

    class Silent(FakeClient):
        def infer(self, request):
            release.wait()
            raise ConnectionResetError("closed under the request")

        def close(self):
            super().close()
            release.set()

    silent, second = Silent(), FakeClient()
    client = recorder.ReconnectingClient(silent, lambda: second, timeout_s=60, response_timeout_s=0.2)
    assert client.infer({"step": 7})["actions"][0, 0] == 7 and silent.closed and client.reconnects == 1

    # A connect() that never returns, as SimpleTouch's client constructor while the server is away,
    # does not outlive the time limit either.
    def never():
        threading.Event().wait()

    client = recorder.ReconnectingClient(FakeClient(fail_first=1), never, timeout_s=0.3)
    started = time.monotonic()
    with pytest.raises(recorder.ServerLost, match="No policy server"):
        client.infer({"step": 0})
    assert time.monotonic() - started < 5

    environment = {"OPSD_COLLECT_DIR": "/rollouts", "OPSD_COLLECT_TAG": "opsd_gs3000"}
    assert recorder.CollectSettings.from_env(environment).response_timeout_s == 300
    assert recorder.CollectSettings.from_env({**environment, "OPSD_COLLECT_RESPONSE_TIMEOUT": "45"}).response_timeout_s == 45
    with pytest.raises(ValueError, match="positive"):
        recorder.CollectSettings.from_env({**environment, "OPSD_COLLECT_RECONNECT_TIMEOUT": "0"})


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def start_policy_server(port: int, metadata: dict):
    """A server speaking SimpleTouch's protocol: metadata on connect, then one answer per request."""
    import websockets.sync.server
    from openpi_client import msgpack_numpy

    packer, connections = msgpack_numpy.Packer(), []

    def handler(connection) -> None:
        connections.append(connection)
        try:
            connection.send(packer.pack(metadata))
            for message in connection:
                request = msgpack_numpy.unpackb(message)
                connection.send(packer.pack({"actions": np.asarray(request["state"]) + 1}))
        except Exception:  # noqa: BLE001 - the test closes connections under it
            pass

    server = websockets.sync.server.serve(handler, "127.0.0.1", port, compression=None, max_size=None)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def stop() -> None:
        server.shutdown()
        for connection in connections:
            connection.close()

    return stop


def start_dead_backend(port: int):
    """The simulation machine's view of a tunnel with nothing serving behind it: the port accepts, then drops."""
    listener = socket.create_server(("127.0.0.1", port))
    listener.settimeout(0.2)
    stopped = threading.Event()

    def run() -> None:
        while not stopped.is_set():
            try:
                connection, _ = listener.accept()
            except OSError:  # the accept timeout
                continue
            connection.close()
        listener.close()

    threading.Thread(target=run, daemon=True).start()
    return stopped.set


def test_reconnect_with_simpletouch_real_client_over_a_real_socket():
    pytest.importorskip("websockets.sync.server")
    module = pytest.importorskip("openpi_client.websocket_client_policy")
    port, metadata = free_port(), {"checkpoint": "/ckpt/a", "task": TASK}
    request = {"state": np.arange(3, dtype=np.float32)}

    def connect():
        return module.WebsocketClientPolicy("127.0.0.1", port)

    stops = [start_policy_server(port, metadata)]
    try:
        client = recorder.ReconnectingClient(connect(), connect, timeout_s=60, response_timeout_s=30)
        assert np.array_equal(client.infer(request)["actions"], request["state"] + 1)
        # The server goes away and is back a second later. SimpleTouch's constructor is refused,
        # sleeps its 5 s and connects: the same request is answered and the episode would go on.
        stops.pop()()
        revive = threading.Timer(1.0, lambda: stops.append(start_policy_server(port, metadata)))
        revive.start()
        assert np.array_equal(client.infer(request)["actions"], request["state"] + 1) and client.reconnects == 1
        revive.join()
        # The server goes away for good while the tunnel's port keeps accepting. Whatever the
        # constructor does with that (it swallows every OSError and retries without end), the
        # collection stops at its own time limit.
        impatient = recorder.ReconnectingClient(connect(), connect, timeout_s=2, response_timeout_s=30)
        stops.pop()()
        stops.append(start_dead_backend(port))
        started = time.monotonic()
        with pytest.raises(recorder.ServerLost, match="No policy server"):
            impatient.infer(request)
        assert time.monotonic() - started < 30
    finally:
        for stop in stops:
            stop()


# (4) the driver shim, as a real subprocess --------------------------------------------------

PLUGIN = '''
import sys
import numpy as np

class Client:
    def get_server_metadata(self):
        return {"checkpoint": "/ckpt/a", "task": "insert_hole", "action_horizon": 4, "use_tactile": False}
    def infer(self, request):
        return {"actions": np.zeros((4, 8), dtype=np.float32)}
    def close(self):
        pass

class Policy:
    def __init__(self, args):
        if "--plugin-fails" in sys.argv:
            raise ValueError("tactile_image_field does not match the server")
        self.host, self.port, self.task_name = "127.0.0.1", 1, "insert_hole"
        self.action_horizon, self.execution_horizon = 4, 2
        self.use_tactile, self.camera_type = False, "head"
        self.client = Client()
        self._chunk, self._chunk_index = None, 0
    def reset(self):
        self._chunk, self._chunk_index = None, 0
    def _infer(self, task, observation):
        return self.client.infer({})["actions"]
    def _execute_action(self, task, *, current_state, action):
        task.take_action(action)
    def eval(self, task, observation):
        if self._chunk is None or self._chunk_index >= 2:
            self._chunk, self._chunk_index = self._infer(task, observation), 0
        self._chunk_index += 1
        self._execute_action(task, current_state=None, action=self._chunk[self._chunk_index - 1])
    def close(self):
        self.client.close()
'''

STOCK_DRIVER = '''
import importlib, json, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import sibling  # found only if the driver's own directory is on sys.path, as when it is run directly
sys.path.append(".")

class Task:
    def __init__(self):
        self.cfg = SimpleNamespace(seed=-1, step_lim=3)
        self.metadata_path = Path("metadata.json").absolute()
        self.take_action_cnt, self.eval_success = 0, False
    def reset(self, seed):
        self.cfg.seed, self.take_action_cnt = seed, 0
    def take_action(self, action):
        self.take_action_cnt += 1
    def observe(self):
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        touch = {"rgb": image} if "--no-marker" in sys.argv else {"rgb": image, "rgb_marker": image}
        return {"observation": {"head": {"rgb": image}}, "embodiment": {"joint": np.zeros(9, dtype=np.float32)},
                "tactile": {"left_gsmini": touch, "right_gsmini": touch}, "step": self.take_action_cnt}

def main():
    Path("argv.json").write_text(json.dumps(sys.argv))
    if "--no-policy" in sys.argv:
        return
    if "--crash-early" in sys.argv:
        raise RuntimeError("the simulator failed to start")
    policy = importlib.import_module("policy.SimpleTac").Policy({})
    task = Task()
    task.reset(2000007)
    policy.reset()
    try:
        while task.take_action_cnt < task.cfg.step_lim:
            policy.eval(task, task.observe())
        result = "failed"
    except Exception:  # as the evaluator: an episode that raised is scored 'error', then the next seed
        result = "error"
    task.metadata_path.write_text(json.dumps({"2000007": {"result": result}}))
    policy.close()
    Path("closed").write_text("the evaluator shut the simulator down itself")

if __name__ == "__main__":
    main()
'''


def fake_runtime(tmp_path: Path) -> tuple[Path, Path]:
    runtime, drivers = tmp_path / "UniVTAC", tmp_path / "drivers"
    (runtime / "policy" / "SimpleTac").mkdir(parents=True)
    drivers.mkdir()
    (runtime / "policy" / "__init__.py").write_text("")
    (runtime / "policy" / "SimpleTac" / "__init__.py").write_text("from .deploy_policy import Policy\n")
    (runtime / "policy" / "SimpleTac" / "deploy_policy.py").write_text(PLUGIN)
    (drivers / "sibling.py").write_text("")
    (drivers / "eval_policy.py").write_text(STOCK_DRIVER)
    return runtime, drivers / "eval_policy.py"


def run_driver(runtime: Path, arguments: list[str], rollouts: Path, launcher=None):
    environment = {
        key: value for key, value in os.environ.items() if not key.startswith("OPSD_") and key != "PYTHONPATH"
    }
    environment.update(OPSD_COLLECT_DIR=str(rollouts), OPSD_COLLECT_TAG="opsd_gs3000", OPSD_SIM_PYTHON=sys.executable)
    command = launcher or [sys.executable, str(SCRIPTS / "collect" / "driver.py")]
    return subprocess.run([*command, *arguments], cwd=runtime, env=environment, capture_output=True, text=True, timeout=120)


def test_driver_runs_the_evaluator_unchanged_and_records(tmp_path):
    runtime, stock = fake_runtime(tmp_path)
    arguments = [str(stock), TASK, "demo", "deploy.yml", "--total_num", "1"]
    done = run_driver(runtime, arguments, tmp_path / "rollouts", launcher=["bash", str(SCRIPTS / "collect" / "sim_python.sh")])
    assert done.returncode == 0, done.stdout + done.stderr
    assert json.loads((runtime / "argv.json").read_text()) == arguments  # the evaluator sees its own command line
    with h5py.File(tmp_path / "rollouts" / TASK / "2000007.hdf5", "r") as file:
        assert file.attrs["result"] == "failed" and int(file.attrs["frames"]) == 3
    assert "recording insert_hole rollouts" in done.stdout


def test_driver_fails_closed(tmp_path):
    runtime, stock = fake_runtime(tmp_path)
    # The evaluator finishes without ever constructing the policy: nothing recorded, so not a success.
    done = run_driver(runtime, [str(stock), "--no-policy"], tmp_path / "rollouts")
    assert done.returncode == 3 and "never constructed the recording policy" in done.stdout
    # The recorder aborts the collection: not swallowed as one more 'error' episode, and the
    # process ends at once instead of waiting for the evaluator's own shutdown.
    done = run_driver(runtime, [str(stock), "--no-marker"], tmp_path / "rollouts")
    assert done.returncode == 4 and "ABORTED" in done.stdout and "rgb_marker" in done.stdout
    assert not (runtime / "closed").exists() and not list((tmp_path / "rollouts" / TASK).glob("*.hdf5*"))
    # The evaluator or the plugin fails before the policy exists: what is seen is its own traceback
    # and status (an unpatched plugin refusing a vision-only server looks like this), not the
    # shim's "never constructed".
    for flag, message in (("--crash-early", "the simulator failed to start"), ("--plugin-fails", "tactile_image_field")):
        done = run_driver(runtime, [str(stock), flag], tmp_path / "rollouts")
        assert done.returncode == 1 and "Traceback" in done.stderr and message in done.stderr, done.stdout + done.stderr
        assert "never constructed" not in done.stdout
    # The plugin is not where the evaluator would import it from: refuse before the simulator starts.
    (runtime / "policy" / "SimpleTac" / "deploy_policy.py").unlink()
    done = run_driver(runtime, [str(stock)], tmp_path / "rollouts")
    assert done.returncode != 0 and "No client plugin" in done.stderr
    # No tag, no collection.
    environment = {key: value for key, value in os.environ.items() if not key.startswith("OPSD_")}
    environment["OPSD_COLLECT_DIR"] = str(tmp_path / "rollouts")
    done = subprocess.run(
        [sys.executable, str(SCRIPTS / "collect" / "driver.py"), str(stock)], cwd=runtime, env=environment,
        capture_output=True, text=True, timeout=120,
    )
    assert done.returncode != 0 and "OPSD_COLLECT_TAG" in done.stderr


def test_collect_launcher_starts_the_stock_evaluator_with_the_recorder(tmp_path):
    simpletouch = tmp_path / "SimpleTouch"
    (simpletouch / "scripts" / "univtac").mkdir(parents=True)
    # A stand-in for SimpleTouch's eval_simpletac.sh that only reports its environment.
    (simpletouch / "scripts" / "univtac" / "eval_simpletac.sh").write_text(
        'env | grep -E "^(UNIVTAC_|OPSD_|SIMPLETAC_|TOTAL_NUM=|TASK=|USE_TACTILE=|SIMPLETOUCH_EVAL_ROOT=)" | sort > "$REPORT"\n'
    )
    rollouts, report = tmp_path / "rollouts", tmp_path / "report.txt"
    environment = {
        key: value for key, value in os.environ.items() if not key.startswith(("OPSD_", "UNIVTAC_", "SIMPLETAC_", "SIMPLETOUCH_"))
    }
    environment.update(
        SIMPLETOUCH_ROOT=str(simpletouch), OPSD_COLLECT_DIR=str(rollouts), OPSD_COLLECT_TAG="opsd_gs3000", OPSD_EPISODES="2",
        UNIVTAC_PYTHON="/sim/bin/python", SIMPLETAC_MANAGED_PLAN="/stale/plan.json", REPORT=str(report),
    )

    def launch(**changes):
        report.unlink(missing_ok=True)
        done = subprocess.run(
            ["bash", str(SCRIPTS / "collect_rollouts.sh")], env={**environment, **changes}, capture_output=True, text=True, timeout=60,
        )
        seen = dict(line.split("=", 1) for line in report.read_text().splitlines()) if report.exists() else None
        return done, seen

    done, seen = launch()  # first run: the rollout directory does not exist yet
    assert done.returncode == 0, done.stdout + done.stderr
    assert seen["UNIVTAC_PYTHON"] == str(SCRIPTS / "collect" / "sim_python.sh") and seen["OPSD_SIM_PYTHON"] == "/sim/bin/python"
    assert seen["UNIVTAC_EVAL_DRIVER"] == "simpletouch" and "SIMPLETAC_MANAGED_PLAN" not in seen
    assert (seen["UNIVTAC_START_SEED"], seen["UNIVTAC_MAX_SEED"], seen["TOTAL_NUM"]) == ("2000000", "2000003", "2")
    assert (seen["TASK"], seen["USE_TACTILE"], seen["UNIVTAC_ENVIRONMENT"]) == (TASK, "false", "tacittouch")
    assert seen["SIMPLETOUCH_EVAL_ROOT"] == str(rollouts / "evaluator") and seen["OPSD_COLLECT_TAG"] == "opsd_gs3000"

    (rollouts / TASK).mkdir(parents=True)
    (rollouts / TASK / "2000000.hdf5").write_bytes(b"")
    (rollouts / TASK / "2000001.hdf5.partial").write_bytes(b"")
    done, seen = launch()  # a recorded seed is never collected again
    assert done.returncode == 2 and "OPSD_START_SEED=2000002" in done.stderr and seen is None
    done, seen = launch(OPSD_START_SEED="2000002")
    assert done.returncode == 0 and seen["UNIVTAC_START_SEED"] == "2000002"
    done, seen = launch(OPSD_START_SEED="1000000")  # the benchmark's evaluation seeds
    assert done.returncode == 2 and "at least 2000000" in done.stderr and seen is None


def test_sync_once_reports_whether_the_transfer_worked(tmp_path):
    tools = tmp_path / "bin"
    tools.mkdir()
    stub = tools / "rsync"  # records its arguments, exits as told
    stub.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" > "$ARGUMENTS"\nexit "${RSYNC_STATUS:-0}"\n')
    stub.chmod(0o755)
    environment = {
        **os.environ, "PATH": f"{tools}{os.pathsep}{os.environ['PATH']}", "ARGUMENTS": str(tmp_path / "arguments.txt"),
        "OPSD_SIM_HOST": "sim", "OPSD_REMOTE_DIR": "/remote/rollouts", "OPSD_LOCAL_DIR": str(tmp_path / "local"),
        "OPSD_SYNC_ONCE": "1",
    }
    script = ["bash", str(SCRIPTS / "collect" / "sync_rollouts.sh")]
    done = subprocess.run(script, env=environment, capture_output=True, text=True, timeout=60)
    arguments = (tmp_path / "arguments.txt").read_text().splitlines()
    assert done.returncode == 0 and "sim:/remote/rollouts/" in arguments and f"{tmp_path / 'local'}/" in arguments
    assert "*.partial" in arguments and "evaluator/" in arguments and any("BatchMode=yes" in argument for argument in arguments)
    done = subprocess.run(script, env={**environment, "RSYNC_STATUS": "23"}, capture_output=True, text=True, timeout=60)
    assert done.returncode == 23  # a failed pass is not reported as a finished one


def test_every_shell_script_parses():
    # train_univtac.sh was committed with an apostrophe inside a double-quoted ":?" message, which
    # bash reads as an opening quote: the committed launcher could not start, and no test ran it.
    scripts = sorted(SCRIPTS.rglob("*.sh"))
    assert {"train_univtac.sh", "train_onpolicy.sh", "collect_rollouts.sh"} <= {script.name for script in scripts}
    for script in scripts:
        done = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, timeout=30)
        assert done.returncode == 0, f"{script.name}: {done.stderr}"


# (5) the round: links + derived statistics, checked by SimpleTouch's own loader code ---------------


def write_demo(path: Path, frames: int) -> None:
    episode = recorder.EpisodeRecorder(seed=0)
    for step in range(frames):
        episode.append(recorder.snapshot(live_observation(step)), action=np.zeros(8), replan=False, chunk_index=0)
    episode.write(path, {})
    with h5py.File(path, "r+") as file:  # a demonstration has neither rollout streams nor attributes
        del file["rollout"]
        for name in list(file.attrs):
            del file.attrs[name]


def write_rollout(directory: Path, seed: int, frames: int, result: str, task: str = TASK, **shapes) -> Path:
    episode = recorder.EpisodeRecorder(seed=seed)
    for step in range(frames):
        episode.append(recorder.snapshot(live_observation(step, **shapes)), action=np.zeros(8), replan=step == 0, chunk_index=step)
    return episode.write(directory / f"{seed}.hdf5", {"task": task, "result": result, "tag": "opsd_gs3000"})


def teacher_statistics(path: Path, demo_paths: list[Path], demo_frames: list[int]) -> Path:
    from rlinf.data.datasets.openpi_pytorch.univtac.univtac_sft_dataset import (
        UNIVTAC_ACTION_ALIGNMENT,
        UNIVTAC_TERMINAL_HANDLING,
    )

    values = {"mean": [0.0] * 8, "std": [1.0] * 8, "q01": [-1.0] * 8, "q99": [1.0] * 8}
    document = {
        "metadata": {
            "task": TASK, "action_horizon": HORIZON, "action_alignment": UNIVTAC_ACTION_ALIGNMENT,
            "terminal_handling": UNIVTAC_TERMINAL_HANDLING, "action_semantics": "arm_delta_from_q_t_gripper_absolute",
            "generated_at_utc": "2026-08-06T13:50:36+00:00",
            "episodes": [
                {"episode": index, "frames": frames, "size_bytes": demo.stat().st_size, "mtime_ns": demo.stat().st_mtime_ns,
                 "sha256": aggregate.sha256_file(demo)}
                for index, (demo, frames) in enumerate(zip(demo_paths, demo_frames))
            ],
        },
        "norm_stats": {"state": values, "actions": {**values, "mean": [0.5] * 8}},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document))
    return path


@pytest.fixture
def round_inputs(tmp_path):
    demos, demo_frames = tmp_path / "dataset", [6, 9]
    demo_paths = [demos / TASK / "clean" / f"{index}.hdf5" for index in range(2)]
    for path, frames in zip(demo_paths, demo_frames):
        write_demo(path, frames)
    rollouts = tmp_path / "rollouts" / TASK
    results = ["failed", "success", "failed", "failed", "success", "failed"]
    for index, result in enumerate(results):
        write_rollout(rollouts, 2000000 + index, 4 + index, result)
    teacher_stats = teacher_statistics(tmp_path / "teacher" / "norm_stats.json", demo_paths, demo_frames)
    return SimpleNamespace(demos=demos, rollouts=rollouts, teacher_stats=teacher_stats, tmp=tmp_path)


def build(inputs, name="r1", **changes) -> dict:
    arguments = dict(
        task=TASK, demos_root=inputs.demos, demo_range=(0, 1), rollout_dirs=[inputs.rollouts.parent],
        teacher_norm_stats=inputs.teacher_stats, output=inputs.tmp / "rounds" / name, heldout=2,
    )
    arguments.update(changes)
    return aggregate.build_round(**arguments)


def test_round_is_accepted_by_simpletouch_loader_checks(round_inputs):
    from rlinf.data.datasets.openpi_pytorch.univtac import UniVTACHDF5Dataset
    from rlinf.data.datasets.openpi_pytorch.univtac.univtac_sft_data_loader import _load_stats

    manifest = build(round_inputs)
    train, held = manifest["splits"]["train"], manifest["splits"]["heldout"]
    held_seeds = set(manifest["heldout_seeds"])
    assert len(held_seeds) == 2 and held_seeds == {episode["seed"] for episode in held["episodes"]}
    kinds = [episode["kind"] for episode in train["episodes"]]
    assert kinds == ["demo", "demo"] + ["rollout"] * 4  # demonstrations keep their indices 0..
    train_seeds = [episode["seed"] for episode in train["episodes"] if episode["kind"] == "rollout"]
    assert train_seeds == sorted(train_seeds) and not held_seeds & set(train_seeds)
    assert train["frames"] == train["demo_frames"] + train["rollout_frames"] and train["demo_frames"] == 15
    assert train["rollout_success"] + train["rollout_failed"] == 4
    assert manifest["rollout_tags"] == ["opsd_gs3000"]
    assert build(round_inputs, name="again")["heldout_seeds"] == manifest["heldout_seeds"]  # a fixed draw

    for split in (train, held):
        dataset = UniVTACHDF5Dataset(
            split["root"], TASK, HORIZON, episode_start=0, episode_end=len(split["episodes"]) - 1,
            use_tactile=True, tactile_preprocess_profile=PROFILE, camera_type="head",
        )
        assert len(dataset) == split["frames"]
        # SimpleTouch's start-up check: task, alignment, every episode's frames, size and mtime.
        stats = _load_stats(
            split["norm_stats"], expected_task=TASK, expected_action_horizon=HORIZON,
            expected_episodes=dataset.episode_lengths, expected_episode_paths=dataset.episode_paths,
        )
        assert np.allclose(stats["actions"]["mean"], 0.5)  # the teacher's numbers
        if split is train:  # and the check is real: the teacher's own file does not describe this dataset
            with pytest.raises(ValueError, match="metadata mismatch"):
                _load_stats(
                    str(round_inputs.teacher_stats), expected_task=TASK, expected_action_horizon=HORIZON,
                    expected_episodes=dataset.episode_lengths, expected_episode_paths=dataset.episode_paths,
                )
        dataset.close()

    derived = json.loads(Path(train["norm_stats"]).read_text())
    teacher = json.loads(round_inputs.teacher_stats.read_text())
    assert derived["norm_stats"] == teacher["norm_stats"]
    assert aggregate.statistics_digest(derived) == aggregate.statistics_digest(teacher) == manifest["teacher_norm_stats"]["statistics_sha256"]
    assert aggregate.sha256_file(Path(train["norm_stats"])) != aggregate.sha256_file(round_inputs.teacher_stats)


def test_round_plan_and_its_guards(round_inputs):
    manifest = build(round_inputs)
    root = round_inputs.tmp / "rounds" / "r1"
    planned = aggregate.plan(root, micro_batch=2, world_size=1)
    frames = manifest["splits"]["train"]["frames"]
    assert planned == {
        "task": TASK, "data_root": manifest["splits"]["train"]["root"], "norm_stats": manifest["splits"]["train"]["norm_stats"],
        "episode_end": 5, "frames": frames, "steps_per_pass": max(1, (frames // 2) // 32),
    }
    with pytest.raises(FileExistsError):
        build(round_inputs)  # never rebuilt in place
    # The next round: the earlier held-out seeds stay held out, the rollouts the earlier round
    # trained on stay in training (the student starting this round has seen them), and new
    # held-out seeds come only from the new rollouts.
    earlier = aggregate.earlier_round(root / "round.json")
    assert earlier["heldout_seeds"] == manifest["heldout_seeds"] and len(earlier["trained_seeds"]) == 4
    second = round_inputs.tmp / "rollouts_r2" / TASK
    for index in range(4):
        write_rollout(second, 2000100 + index, 5, "failed")
    both = [round_inputs.rollouts.parent, second.parent]
    later = build(round_inputs, name="r2", heldout=2, rollout_dirs=both, **earlier)
    new = set(later["heldout_seeds"]) - set(manifest["heldout_seeds"])
    assert set(manifest["heldout_seeds"]) < set(later["heldout_seeds"]) and len(new) == 2 and min(new) >= 2000100
    assert later["heldout_carried_seeds"] == manifest["heldout_seeds"] and later["heldout_new_seeds"] == sorted(new)
    trained = {episode["seed"] for episode in later["splits"]["train"]["episodes"] if episode["kind"] == "rollout"}
    assert set(earlier["trained_seeds"]) <= trained and len(trained) == 6
    third = aggregate.earlier_round(round_inputs.tmp / "rounds" / "r2" / "round.json")  # cumulative
    assert set(third["heldout_seeds"]) == set(later["heldout_seeds"]) and set(third["trained_seeds"]) == trained
    with pytest.raises(ValueError, match="no earlier round trained on"):  # only 4 rollouts are new
        build(round_inputs, name="r2_too_many", heldout=5, rollout_dirs=both, **earlier)
    with pytest.raises(ValueError, match="held-out seeds of the earlier round"):  # its rollouts were left out
        build(round_inputs, name="r2_forgot", heldout=1, rollout_dirs=[second.parent], **earlier)
    assert not (round_inputs.tmp / "rounds" / "r2_too_many").exists() and not (round_inputs.tmp / "rounds" / "r2_forgot").exists()
    # A source file that changed after the round was built is caught before training starts.
    source = Path(manifest["splits"]["train"]["episodes"][3]["source"])
    os.utime(source, ns=(source.stat().st_atime_ns, source.stat().st_mtime_ns + 1_000_000_000))
    with pytest.raises(ValueError, match="changed since the round was built"):
        aggregate.plan(root, micro_batch=2, world_size=1)


def test_round_needs_touch_in_every_rollout_and_the_tasks_own_statistics(round_inputs, tmp_path):
    blind = write_rollout(tmp_path / "blind" / TASK, 2000050, 4, "failed")
    with h5py.File(blind, "r+") as file:
        del file["tactile/left_gsmini"]
    with pytest.raises(ValueError, match="tactile/left_gsmini"):
        aggregate.read_rollout(blind, TASK)
    document = json.loads(round_inputs.teacher_stats.read_text())
    document["metadata"]["task"] = "lift_bottle"
    other = tmp_path / "other_task_stats.json"
    other.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="lift_bottle"):
        build(round_inputs, name="wrong_statistics", teacher_norm_stats=other)
    assert not (round_inputs.tmp / "rounds" / "wrong_statistics").exists()


def test_round_rejects_unusable_rollouts(round_inputs, tmp_path):
    other = tmp_path / "other" / TASK
    write_rollout(other, 2000003, 5, "failed")
    with pytest.raises(ValueError, match="recorded twice"):
        build(round_inputs, name="dup", rollout_dirs=[round_inputs.rollouts, other])
    wrong_task = tmp_path / "wrong"
    write_rollout(wrong_task, 2000050, 5, "failed", task="lift_can")
    with pytest.raises(ValueError, match="recorded for task"):
        aggregate.read_rollout(wrong_task / "2000050.hdf5", TASK)
    pending = tmp_path / "pending"
    write_rollout(pending, 2000051, 5, "pending")
    with pytest.raises(ValueError, match="only scored episodes"):
        aggregate.read_rollout(pending / "2000051.hdf5", TASK)
    with pytest.raises(ValueError, match="not a recorded rollout"):
        aggregate.read_rollout(round_inputs.demos / TASK / "clean" / "0.hdf5", TASK)
    with pytest.raises(ValueError, match="Cannot hold out"):
        build(round_inputs, name="many", heldout=7)


# The evaluator renders larger images than the demonstrations hold (640x360 and 400x300 against 480x270 and 320x240).
LARGE_HEAD, LARGE_TOUCH = (72, 128, 3), (60, 80, 3)


def test_round_shrinks_rollouts_rendered_larger_than_the_demonstrations(round_inputs, tmp_path):
    from rlinf.data.datasets.openpi_pytorch.univtac import UniVTACHDF5Dataset
    from rlinf.data.datasets.openpi_pytorch.univtac.univtac_sft_data_loader import _load_stats

    large = tmp_path / "large" / TASK
    write_rollout(large, 2000199, 5, "success")  # already the demonstrations' size
    sources = [
        write_rollout(large, 2000200 + index, 5, "failed", head_shape=LARGE_HEAD, touch_shape=LARGE_TOUCH)
        for index in range(3)
    ]
    before = {path: aggregate.sha256_file(path) for path in sources}
    manifest = build(round_inputs, name="large", rollout_dirs=[large.parent], heldout=1)
    assert {path: aggregate.sha256_file(path) for path in sources} == before  # the recordings are only read
    reference = {stream: tuple(shape) for stream, shape in manifest["image_shapes"].items()}
    assert reference["observation/head/rgb"] == HEAD_SHAPE[:2] and reference["tactile/left_gsmini/rgb"] == TOUCH_SHAPE[:2]
    resized = 0
    for split in manifest["splits"].values():
        directory = Path(split["root"]) / TASK / "clean"
        for episode in split["episodes"]:
            placed = directory / f"{episode['index']}.hdf5"
            assert aggregate.image_shapes(placed) == reference  # every file of both splits, whatever it was
            if episode["kind"] == "demo" or episode["seed"] == 2000199:
                assert placed.is_symlink() and "resized_from" not in episode
                continue
            resized += 1
            assert not placed.is_symlink()
            assert episode["resized_from"]["observation/head/rgb"] == list(LARGE_HEAD[:2])
            assert episode["resized_from"]["tactile/right_gsmini/rgb_marker"] == list(LARGE_TOUCH[:2])
            with h5py.File(episode["source"], "r") as old, h5py.File(placed, "r") as new:
                assert json.loads(new.attrs["resized_from"]) == episode["resized_from"]
                assert {name: new.attrs[name] for name in old.attrs} == dict(old.attrs)
                for stream in ("embodiment/joint", "embodiment/ee", "rollout/action", "rollout/replan", "step"):
                    assert np.array_equal(new[stream][:], old[stream][:]) and new[stream].dtype == old[stream].dtype
                # the same picture, smaller, with the channels where they were
                for stream, blue in (("observation/head/rgb", 40), ("tactile/left_gsmini/rgb", 120)):
                    native, small = aggregate._decode_image(old[stream][2]), aggregate._decode_image(new[stream][2])
                    expected = cv2.resize(native, small.shape[1::-1], interpolation=cv2.INTER_AREA)
                    assert np.abs(small.astype(np.int16) - expected.astype(np.int16)).mean() < 2.0
                    assert abs(float(small[..., 2].mean()) - blue) < 4.0
        assert split["rollout_resized"] == sum("resized_from" in episode for episode in split["episodes"])
    assert resized == 3

    # What failed on the first real rollouts: the loader stacks a demonstration frame and a rollout frame.
    train = manifest["splits"]["train"]
    assert "resized_from" in train["episodes"][-1]
    dataset = UniVTACHDF5Dataset(
        train["root"], TASK, HORIZON, episode_start=0, episode_end=len(train["episodes"]) - 1,
        use_tactile=True, tactile_preprocess_profile=PROFILE, camera_type="head",
    )
    first, last = dataset[0], dataset[len(dataset) - 1]
    for key in ("observation/head_rgb", "observation/left_tactile_rgb", "observation/right_tactile_rgb"):
        assert np.stack([first[key], last[key]]).shape[1:] == first[key].shape
    _load_stats(  # sizes and mtimes of the copies, not of the recordings
        train["norm_stats"], expected_task=TASK, expected_action_horizon=HORIZON,
        expected_episodes=dataset.episode_lengths, expected_episode_paths=dataset.episode_paths,
    )
    dataset.close()
    assert aggregate.plan(round_inputs.tmp / "rounds" / "large", micro_batch=2, world_size=1)["frames"] == train["frames"]


def test_round_refuses_rollouts_it_cannot_bring_to_the_demonstrations_size(round_inputs, tmp_path):
    wide = tmp_path / "wide" / TASK
    write_rollout(wide, 2000300, 4, "failed", head_shape=(72, 100, 3))
    with pytest.raises(ValueError, match="aspect ratio"):
        build(round_inputs, name="wide", rollout_dirs=[wide.parent], heldout=0)
    small = tmp_path / "small" / TASK
    write_rollout(small, 2000301, 4, "failed", touch_shape=(24, 32, 3))
    with pytest.raises(ValueError, match="only shrinking"):
        build(round_inputs, name="small", rollout_dirs=[small.parent], heldout=0)
    # decided before anything is written
    assert not (round_inputs.tmp / "rounds" / "wide").exists() and not (round_inputs.tmp / "rounds" / "small").exists()
    image = smooth_image(HEAD_SHAPE, 3, 40)
    assert aggregate._encode_image(image) == recorder.encode_jpeg(image)  # one encoding on both sides


@pytest.mark.parametrize("frames,micro_batch,world_size", [(60578, 8, 1), (60578, 16, 1), (60578, 8, 8), (1000, 8, 2), (8578, 64, 1)])
def test_steps_per_pass_is_the_loaders_arithmetic(frames, micro_batch, world_size):
    """As FSDPVlaSftWorker.get_max_steps_per_epoch: len(per-rank loader) // gradient accumulation."""
    from torch.utils.data import DataLoader
    from torch.utils.data.distributed import DistributedSampler

    dataset = range(frames)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=0, shuffle=False, drop_last=True)
    loader = DataLoader(dataset, batch_size=micro_batch, sampler=sampler, drop_last=True)
    accumulation = 64 // (micro_batch * world_size)
    assert aggregate.steps_per_pass(frames, micro_batch=micro_batch, world_size=world_size) == max(1, len(loader) // accumulation)
    with pytest.raises(ValueError):
        aggregate.steps_per_pass(frames, micro_batch=24)


# (6) starting a round from a student checkpoint ------------------------------------------------


def student_checkpoint(tmp_path: Path, student, teacher_marker: Path) -> Path:
    from scripts.opsd.init_from_teacher import FULL_WEIGHTS
    from scripts.simpletouch.checkpoint import sha256_file

    checkpoint = tmp_path / "run" / "checkpoints" / "global_step_3000"
    weights = checkpoint / FULL_WEIGHTS
    weights.parent.mkdir(parents=True)
    torch.save({f"model.{key}": value for key, value in student.state_dict().items()}, weights)  # the wrapper's prefix
    marker = {"step": 3000, "training_fingerprint": {"tacittouch": {"teacher_marker_sha256": sha256_file(teacher_marker)}}}
    (checkpoint / "_SUCCESS").write_text(json.dumps(marker))
    return checkpoint


def test_round_init_is_bitwise_the_student_checkpoint(pair, tmp_path, monkeypatch):
    import safetensors.torch

    from scripts.opsd import init_from_student
    from scripts.simpletouch.checkpoint import sha256_file

    _, student, _, _, student_config = pair
    with torch.no_grad():  # a trained student: no longer the teacher's weights, not bf16-representable
        for parameter in student.parameters():
            parameter.add_(torch.randn_like(parameter) * 1e-3)
    teacher_dir = tmp_path / "teacher" / "global_step_20000"
    teacher_dir.mkdir(parents=True)
    (teacher_dir / "_SUCCESS").write_text('{"teacher": 1}')
    checkpoint = student_checkpoint(tmp_path, student, teacher_dir / "_SUCCESS")
    monkeypatch.setattr(init_from_student, "teacher_model_config", lambda _: teacher_config())

    output = init_from_student.init_from_student(checkpoint, teacher_dir, tmp_path / "init_r1")
    written = safetensors.torch.load_file(str(output / "model.safetensors"))
    trained = student.state_dict()
    assert set(written) == set(trained)
    assert all(written[key].dtype == trained[key].dtype and torch.equal(written[key], trained[key]) for key in trained)
    assert any(not torch.equal(value, value.to(torch.bfloat16).to(value.dtype)) for value in written.values() if value.is_floating_point())
    student_config.create().load_state_dict(written, strict=True)  # as the SFT worker loads it

    manifest = json.loads((output / "opsd_init.json").read_text())
    # What settings.validate_training_config compares, and where the weights came from.
    assert manifest["teacher_marker_sha256"] == sha256_file(teacher_dir / "_SUCCESS")
    assert manifest["parent_checkpoint"] == str(checkpoint.resolve()) and manifest["parent_step"] == 3000
    assert manifest["parent_marker_sha256"] == sha256_file(checkpoint / "_SUCCESS")
    assert manifest["dtypes"] == sorted({str(value.dtype) for value in trained.values()})

    other_teacher = tmp_path / "other_teacher"
    other_teacher.mkdir()
    (other_teacher / "_SUCCESS").write_text('{"teacher": 2}')
    with pytest.raises(ValueError, match="different teacher"):
        init_from_student.init_from_student(checkpoint, other_teacher, tmp_path / "init_wrong")
    with pytest.raises(FileExistsError):
        init_from_student.init_from_student(checkpoint, teacher_dir, tmp_path / "init_r1")


def test_round_init_rejects_anything_but_a_vision_only_student(pair):
    from scripts.opsd.init_from_student import check_student_state
    from scripts.opsd.init_from_teacher import expected_shapes

    teacher, student, _, _, student_config = pair
    shapes = expected_shapes(student_config)
    state = dict(student.state_dict())
    check_student_state(state, shapes)
    with pytest.raises(ValueError, match="tactile"):
        check_student_state(dict(teacher.state_dict()), shapes)
    key = next(iter(state))
    with pytest.raises(ValueError, match="missing"):
        check_student_state({k: v for k, v in state.items() if k != key}, shapes)
    with pytest.raises(ValueError, match="shape"):
        check_student_state({**state, key: torch.zeros(1, 2, 3, 4, 5)}, shapes)


# (7) statistics: the loader gets the round's file, the teacher its own ---------------------------


def test_statistics_must_be_the_teachers_and_the_teacher_loads_its_own_file(round_inputs):
    from scripts.opsd.settings import OPSDSettings, check_statistics_are_the_teachers
    from scripts.opsd.training import teacher_loading_config

    manifest = build(round_inputs)
    derived = manifest["splits"]["train"]["norm_stats"]
    teacher_dir = round_inputs.teacher_stats.parent
    opsd_settings = OPSDSettings(teacher_checkpoint=str(teacher_dir), tactile_encoder_path="t3", student_init="init")
    assert opsd_settings.teacher_norm_stats == teacher_dir.resolve() / "norm_stats.json"
    check_statistics_are_the_teachers(derived, opsd_settings)
    check_statistics_are_the_teachers(str(round_inputs.teacher_stats), opsd_settings)  # the first phase's setting
    changed = json.loads(Path(derived).read_text())
    changed["norm_stats"]["state"]["mean"][0] = 0.25
    recomputed = round_inputs.tmp / "recomputed.json"
    recomputed.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="different statistics"):
        check_statistics_are_the_teachers(str(recomputed), opsd_settings)

    config = OmegaConf.create({"data": {"norm_stats_path": derived, "task": TASK}})
    for_teacher = teacher_loading_config(config, opsd_settings)
    assert for_teacher.data.norm_stats_path == str(opsd_settings.teacher_norm_stats)
    assert config.data.norm_stats_path == derived and for_teacher.data.task == TASK


# (8) per-frame loss and the held-out evaluation -----------------------------------------------


def test_unreduced_loss_averages_to_the_training_loss(pair):
    teacher, student, _, _, student_config = pair
    batch = observation(teacher_config(), batch_size=4)
    noise = torch.randn(4, HORIZON, student.action_dim, generator=torch.Generator().manual_seed(3))
    queries = torch.tensor([0, 9, 4, 4])
    with torch.no_grad():
        for parameter in student.parameters():
            parameter.add_(torch.randn_like(parameter) * 0.02)

    def loss(reduction):
        torch.manual_seed(11)  # the augmentation draw
        with torch.no_grad():
            return objective.opsd_velocity_loss(
                student, teacher, copy.deepcopy(batch), num_steps=10, noise=noise, query_index=queries, reduction=reduction
            )

    per_frame, mean = loss("none"), loss("mean")
    assert per_frame.shape == (4,) and len(set(per_frame.tolist())) == 4 and bool((per_frame > 0).all())
    assert per_frame.double().mean().item() == pytest.approx(mean.item(), rel=1e-6)
    with pytest.raises(ValueError, match="reduction"):
        objective.opsd_velocity_loss(student, teacher, batch, num_steps=10, reduction="sum")
    with pytest.raises(ValueError, match="per_batch"):
        objective.opsd_velocity_loss(student, teacher, batch, num_steps=10, query_mode="per_batch", reduction="none")


def test_heldout_loss_uses_the_same_draws_for_every_checkpoint(pair):
    from scripts.opsd.heldout_loss import frame_noise, heldout_losses, summarize

    teacher, student, _, _, _ = pair
    # The noise belongs to the frame, not to the batch it happens to be in.
    shape = (student.action_horizon, student.action_dim)
    whole = frame_noise(0, range(12), shape)
    assert torch.equal(whole, torch.cat([frame_noise(0, range(start, start + 4), shape) for start in (0, 4, 8)]))
    assert not torch.equal(whole[0], whole[1]) and not torch.equal(whole, frame_noise(1, range(12), shape))
    batches = [observation(teacher_config(), batch_size=6, seed=seed) for seed in (1, 2)]

    def evaluate(model):
        return heldout_losses(model, teacher, [copy.deepcopy(batch) for batch in batches], num_steps=10, seed=0)

    initial, queries = evaluate(student)
    assert queries.tolist() == [index % 10 for index in range(12)]  # frame i always gets q = i mod K
    torch.manual_seed(999)  # whatever happened before must not matter
    again, _ = evaluate(student)
    assert torch.equal(initial, again)
    trained = copy.deepcopy(student)
    with torch.no_grad():
        for parameter in trained.parameters():
            parameter.add_(torch.randn_like(parameter) * 0.05)
    moved, moved_queries = evaluate(trained)
    assert torch.equal(queries, moved_queries) and not torch.equal(initial, moved)
    report = summarize(moved, moved_queries, 10)
    assert report["frames"] == 12 and report["loss"] == pytest.approx(moved.double().mean().item())
    assert set(report["loss_by_query"]) == {str(q) for q in range(10)}
    assert report["loss_by_query"]["0"] == pytest.approx(moved[queries == 0].double().mean().item())


# (9) schedule and launcher ----------------------------------------------------------------------


def test_onpolicy_overlay_composes(monkeypatch):
    pytest.importorskip("hydra")
    from hydra import compose, initialize_config_dir

    from scripts.opsd.settings import OPSDSettings

    monkeypatch.setenv("EMBODIED_PATH", str(SIMPLETOUCH_ROOT / "examples/sft"))
    monkeypatch.setenv("OPSD_STUDENT_INIT", "/init_r1")
    monkeypatch.setenv("OPSD_ROUND_NAME", "r1")
    monkeypatch.setenv("TACITTOUCH_TEACHER_CHECKPOINT", "/teacher/global_step_20000")
    monkeypatch.setenv("SIMPLETOUCH_T3_PATH", "/t3_large")
    monkeypatch.setenv("SIMPLETOUCH_DATA_ROOT", "/rounds/r1/train")
    monkeypatch.setenv("SIMPLETOUCH_NORM_STATS_PATH", "/rounds/r1/train/norm_stats.json")
    with initialize_config_dir(config_dir=str(SIMPLETOUCH_ROOT / "examples/sft/config"), version_base="1.1"):
        cfg = compose(
            config_name="simpletac_univtac",
            overrides=[
                f"hydra.searchpath=[file://{OPSD_ROOT / 'scripts/opsd/config'}]",
                "+tacittouch=univtac", "+opsd=univtac", "+opsd_round=onpolicy",
                "data.episode_end=249", "runner.max_steps=2850", "runner.save_interval=950",
                "actor.optim.total_training_steps=2850",
            ],
        )
    assert cfg.runner.logger.experiment_name == "opsd_onpolicy_insert_hole_r1"  # not the first phase's opsd_insert_hole
    assert cfg.actor.optim.lr_scheduler == "openpi_constant" and cfg.actor.optim.lr == 2.5e-5
    assert cfg.actor.optim.lr_warmup_steps == 100
    assert cfg.runner.max_steps == 2850 and cfg.runner.save_interval == 950 and cfg.data.episode_end == 249
    assert cfg.data.train_data_paths == "/rounds/r1/train" and cfg.data.norm_stats_path == "/rounds/r1/train/norm_stats.json"
    settings_ = OPSDSettings.from_config(cfg)  # still OPSD: velocity only, per-sample q, full fine-tuning config
    assert settings_.query_mode == "per_sample" and settings_.demonstration_loss_weight == 0 and settings_.feature_loss_weight == 0
    assert cfg.actor.model.model_path == "/init_r1" and cfg.actor.global_batch_size == 64 and cfg.actor.model.num_steps == 10


def test_onpolicy_schedule_is_warmup_then_constant():
    from torch import nn

    from rlinf.hybrid_engines.fsdp.utils import get_lr_scheduler

    optimizer = torch.optim.AdamW([nn.Parameter(torch.zeros(1))], lr=2.5e-5)
    scheduler = get_lr_scheduler("openpi_constant", optimizer, num_warmup_steps=100, num_training_steps=2850, min_lr=2.5e-6)
    seen = {}
    for step in range(2851):
        seen[step] = optimizer.param_groups[0]["lr"]
        optimizer.step()
        scheduler.step()
    assert seen[0] == pytest.approx(2.5e-5 / 101) and seen[50] == pytest.approx(2.5e-5 * (1 / 101 + (100 / 101) * 0.5))
    assert all(seen[step] == pytest.approx(2.5e-5) for step in (100, 101, 950, 1900, 2850))


def test_onpolicy_launcher_sets_the_round_and_refuses_an_existing_output(round_inputs, tmp_path):
    manifest = build(round_inputs)
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for name in ("train_onpolicy.sh", "aggregate.py"):
        (scripts / name).write_text((SCRIPTS / name).read_text())
    # A stand-in for train_univtac.sh that only reports what it was started with.
    (scripts / "train_univtac.sh").write_text(textwrap.dedent('''\
        #!/usr/bin/env bash
        printf '%s\n' "$@" > "$REPORT"
        printf '%s\n' "$SIMPLETOUCH_DATA_ROOT" "$SIMPLETOUCH_NORM_STATS_PATH" "$OPSD_TASK" "$OPSD_MICRO_BATCH" >> "$REPORT"
    '''))
    report = tmp_path / "report.txt"
    environment = {key: value for key, value in os.environ.items() if not key.startswith(("OPSD_", "SIMPLETOUCH_"))}
    environment.update(
        OPSD_ROUND_ROOT=str(round_inputs.tmp / "rounds" / "r1"), OPSD_ROUND_NAME="r1", OPSD_STUDENT_INIT="/init_r1",
        SIMPLETOUCH_OUTPUT_ROOT=str(tmp_path / "outputs"), SIMPLETOUCH_NUM_GPUS="1", OPSD_MICRO_BATCH="1", OPSD_PASSES="3",
        SIMPLETOUCH_PYTHON=sys.executable, REPORT=str(report),
    )

    def launch(*arguments):
        return subprocess.run(["bash", str(scripts / "train_onpolicy.sh"), *arguments], env=environment, capture_output=True, text=True, timeout=120)

    done = launch("actor.fsdp_config.gradient_checkpointing=true")
    assert done.returncode == 0, done.stdout + done.stderr
    train = manifest["splits"]["train"]
    steps = max(1, train["frames"] // 64)
    assert report.read_text().splitlines() == [
        "+opsd_round=onpolicy", "data.episode_end=5", f"runner.max_steps={3 * steps}", f"runner.save_interval={steps}",
        f"actor.optim.total_training_steps={3 * steps}", "actor.fsdp_config.gradient_checkpointing=true",
        train["root"], train["norm_stats"], TASK, "1",
    ]
    (tmp_path / "outputs" / f"opsd_onpolicy_{TASK}_r1" / "checkpoints").mkdir(parents=True)
    report.unlink()
    done = launch()
    assert done.returncode == 2 and "exists" in done.stderr and not report.exists()
    done = launch("runner.resume_dir=/somewhere/global_step_100")  # continuing the same round is allowed
    assert done.returncode == 0 and "runner.resume_dir=/somewhere/global_step_100" in report.read_text()
