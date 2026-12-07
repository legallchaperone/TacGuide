"""Test setup: SimpleTouch checkout + this directory on sys.path, tiny CPU models.

SIMPLETOUCH_ROOT (default: ../../SimpleTouch_src next to the repository, or
/data2/... is NOT assumed) must be a SimpleTouch checkout at the commit named in
README.md. 'scripts' is a namespace package in SimpleTouch, so scripts.opsd is
found here and scripts.tacittouch there without copying anything.

If 'ray' or 'timm' is not installed (TacGuide's venv), placeholder modules are
registered before rlinf is imported (see STANDINS below). In SimpleTouch's own
environment both are installed and no placeholder is used.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import sys
import types
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
OPSD_ROOT = HERE.parent  # contains scripts/opsd
SIMPLETOUCH_ROOT = Path(os.environ.get("SIMPLETOUCH_ROOT", "")).expanduser()
if not (SIMPLETOUCH_ROOT / "rlinf").is_dir():
    raise pytest.UsageError("Set SIMPLETOUCH_ROOT to a SimpleTouch checkout (see README.md)")
for path in (str(SIMPLETOUCH_ROOT), str(OPSD_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

# Packages SimpleTouch imports at module level that TacGuide's venv lacks and that
# no code path exercised here calls: ray (Ray scheduler), timm (T3 encoder, which the
# tests replace with a stub), accelerate (FSDP helpers of the SFT worker module). Never used when the package is installed.
STANDINS = tuple(name for name in ("ray", "timm", "accelerate") if importlib.util.find_spec(name) is None)
RAY_STANDIN = "ray" in STANDINS


class _Anything(types.ModuleType):
    """Module whose every attribute is a harmless placeholder class."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        attributes = {"__init__": lambda self, *a, **k: None}
        if name == "Worker":  # rlinf.utils.logging.get_logger() returns Worker.logger
            attributes["logger"] = logging.getLogger("rlinf")
        value = type(name, (), attributes)
        setattr(self, name, value)
        return value


if STANDINS:
    for name in ("rlinf.scheduler",) if RAY_STANDIN else ():
        module = _Anything(name)
        module.__path__ = []  # a package, so submodule imports also resolve here
        sys.modules[name] = module

    class _Finder:
        def find_spec(self, fullname, path=None, target=None):
            root = fullname.split(".")[0]
            if (RAY_STANDIN and fullname.startswith("rlinf.scheduler.")) or root in STANDINS:
                return importlib.util.spec_from_loader(fullname, self)
            return None

        def create_module(self, spec):
            module = _Anything(spec.name)
            module.__path__ = []
            return module

        def exec_module(self, module):
            return None

    sys.meta_path.insert(0, _Finder())
