"""Run SimpleTouch's UniVTAC evaluator with the rollout recorder attached.

SimpleTouch's scripts/univtac/eval_simpletac.sh ends with

    exec "$UNIVTAC_PYTHON" <driver.py> <task> <task_config> <deploy.yml> --total_num ... --start_seed ...

collect_rollouts.sh points UNIVTAC_PYTHON at sim_python.sh, which runs this file with
those same arguments under the real simulator Python. The evaluator's driver then runs
unchanged (same environment, same seeds loop, same client plugin); the only difference
is that the plugin's Policy class is replaced, at the moment its module is imported, by
recorder.recording_policy(Policy). Nothing in SimpleTouch or UniVTAC is edited.

Fails closed: it refuses to start if the plugin module is not where the evaluator will
import it from, exits with status 3 if the evaluator finished without ever constructing
the recording policy, and with status 4 (at once, simulator included) if the recorder
aborted the collection. An exception of the evaluator or the plugin itself passes through
unchanged, traceback and status included.
"""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import os
import runpy
import sys
from pathlib import Path

if __package__:
    from .recorder import CollectionAborted, CollectSettings, _say, recording_policy
else:
    from recorder import CollectionAborted, CollectSettings, _say, recording_policy

DEFAULT_PLUGIN = "policy.SimpleTac.deploy_policy"


class _PatchingLoader(importlib.abc.Loader):
    def __init__(self, loader, patch) -> None:
        self._loader = loader
        self._patch = patch

    def create_module(self, spec):
        return self._loader.create_module(spec)

    def exec_module(self, module) -> None:
        self._loader.exec_module(module)
        self._patch(module)


class PluginPatcher(importlib.abc.MetaPathFinder):
    """Wraps Policy of one module right after that module is executed, however it is imported."""

    def __init__(self, module_name: str, settings: CollectSettings) -> None:
        self.module_name = module_name
        self.settings = settings
        self.recording_class: type | None = None

    def find_spec(self, fullname, path=None, target=None):
        if fullname != self.module_name:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            return None
        spec.loader = _PatchingLoader(spec.loader, self._patch)
        return spec

    def _patch(self, module) -> None:
        self.recording_class = recording_policy(module.Policy, self.settings)
        module.Policy = self.recording_class

    @property
    def constructed(self) -> int:
        return 0 if self.recording_class is None else int(self.recording_class.instances)


def plugin_source(module_name: str, root: Path) -> Path:
    return root.joinpath(*module_name.split(".")).with_suffix(".py")


def main(argv: list[str]) -> int:
    if not argv:
        raise SystemExit("usage: driver.py <evaluator driver.py> [its arguments...]")
    stock_driver = Path(argv[0]).resolve()
    if not stock_driver.is_file():
        raise SystemExit(f"Evaluator driver not found: {stock_driver}")
    settings = CollectSettings.from_env()
    module_name = os.environ.get("OPSD_COLLECT_PLUGIN", DEFAULT_PLUGIN)
    if module_name in sys.modules:
        raise SystemExit(f"{module_name} is already imported; the recorder cannot be attached")
    source = plugin_source(module_name, Path.cwd())
    if not source.is_file() or "class Policy" not in source.read_text():
        raise SystemExit(
            f"No client plugin with a Policy class at {source}. Run from the UniVTAC directory the "
            "evaluator uses (eval_simpletac.sh installs the plugin there and changes into it)."
        )
    patcher = PluginPatcher(module_name, settings)
    sys.meta_path.insert(0, patcher)
    _say(f"attached to {module_name}; evaluator driver: {stock_driver}")
    # As if the evaluator driver had been started directly: its directory first on sys.path
    # (it imports its sibling modules by bare name), itself as argv[0].
    if sys.path and Path(sys.path[0] or ".").resolve() == Path(__file__).resolve().parent:
        sys.path[0] = str(stock_driver.parent)
    else:
        sys.path.insert(0, str(stock_driver.parent))
    sys.argv = [str(stock_driver), *argv[1:]]
    try:
        runpy.run_path(str(stock_driver), run_name="__main__")
    except CollectionAborted as error:
        # The evaluator never reaches its own simulation_app.close(); a simulator left to
        # unwind by itself tends to linger. Finished episodes are already on disk.
        _say(f"ABORTED: {error}")
        sys.stdout.flush()
        os._exit(4)  # noqa: SLF001
    except SystemExit as error:
        # The evaluator's own exit. A clean one without a recording policy is still a failure.
        if error.code in (None, 0):
            _require_recording(patcher)
        raise
    # Any other exception leaves with the evaluator's own traceback and status. It must stay
    # visible, above all when the simulator or the plugin fails before the policy exists.
    _require_recording(patcher)
    return 0


def _require_recording(patcher: PluginPatcher) -> None:
    if not patcher.constructed:
        _say("ERROR: the evaluator never constructed the recording policy; nothing was recorded")
        sys.stdout.flush()
        os._exit(3)  # noqa: SLF001


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
