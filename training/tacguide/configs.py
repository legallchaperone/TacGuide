"""Experiment names -> training configs.

This is the only file that knows how an experiment name maps onto the bundled
training code, so a different registry for gc_A / gc_B only needs a change here.

  gc_A        vision + tactile teacher   outputs/training/openvtla/gc/gc_A
  gc_B        vision-only student        outputs/training/pi05/gc/gc_B
  gc_C        distilled student, w = 1   outputs/training/pi05/gc/gc_C
  gc_D_w<w>   extrapolated student       outputs/training/pi05/gc/gc_D_w2, gc_D_w1.5, ...
  gc_OPSD     on-policy self-distilled   outputs/training/openvtla/gc/gc_OPSD
              OpenVTLA (initialised from gc_A; served with touch masked)
  gc_TT       TacitTouch baseline        outputs/training/pi05/gc/gc_TT
              (vision-only pi0.5 from the base weights, distilled from gc_A)

Controls for OPSD (any task: <task>_A / <task>_B supply teacher and initial weights):

  <task>_AmaskFT    OpenVTLA from <task>_A, touch masked as in OPSD, plain demonstration
                    flow matching, no teacher        outputs/training/openvtla/<task>/...
  <task>_OPSDfromB  vision-only pi0.5 from <task>_B, OPSD loss against frozen <task>_A
                                                     outputs/training/pi05/<task>/...
  <task>_BB         vision-only pi0.5 from <task>_B, OPSD loss against frozen <task>_B
                                                     outputs/training/pi05/<task>/...

All three use OPSD_RECIPE (the gc_OPSD run's steps and learning-rate schedule).
"""

from __future__ import annotations

import argparse
import dataclasses
import pathlib
import re
import sys

_TRAINING_DIR = pathlib.Path(__file__).resolve().parents[1]
if str(_TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(_TRAINING_DIR))

# training/run.py points HF_LEROBOT_HOME at data/training/lerobot when it is imported.
# lerobot reads that variable once, at its own import, so `run` has to come first:
# every entry point imports this module before anything from openpi.
import run  # noqa: E402

WANDB_PROJECT = "TacGuide"
BASE_MODELS = {"A": "openvtla", "B": "pi05"}
_NAME = re.compile(
    r"^(?P<task>[a-z0-9_]+?)_(?P<kind>AmaskFT|OPSDfromB|BB|A|B|C|OPSD|TT|D_w(?P<w>\d+(?:\.\d+)?))$"
)

# Steps and learning-rate schedule of the gc_OPSD run (train_opsd.py defaults); the OPSD
# controls (AmaskFT, OPSDfromB, BB) use the same. Batch size is the base config's (64).
OPSD_RECIPE = {"steps": 5000, "peak_lr": 2.5e-5, "warmup_steps": 250, "end_lr": 2.5e-6}
# Kinds trained on the OPSD recipe by train_tacittouch.py: vision-only pi0.5 initialised
# from <task>_B, velocity loss only; value = the teacher's kind.
VISION_OPSD_TEACHERS = {"OPSDfromB": "A", "BB": "B"}


@dataclasses.dataclass(frozen=True)
class Experiment:
    name: str
    task: str
    kind: str  # "A", "B", "C", "D", "OPSD", "TT", "AmaskFT", "OPSDfromB" or "BB"
    w: float | None  # None for A, B, OPSD and TT

    @property
    def is_student(self) -> bool:
        """A vision-only pi0.5 distilled from external teachers (C, D)."""
        return self.kind in ("C", "D")

    @property
    def is_opsd(self) -> bool:
        """An OpenVTLA run that is its own teacher (see tacguide/opsd.py)."""
        return self.kind == "OPSD"

    @property
    def is_tacittouch(self) -> bool:
        """TacitTouch baseline: a vision-only pi0.5 distilled from A (see tacguide/tacittouch.py)."""
        return self.kind == "TT"

    @property
    def is_masked_finetune(self) -> bool:
        """<task>_AmaskFT: <task>_A fine-tuned on demonstrations with touch masked (no teacher)."""
        return self.kind == "AmaskFT"

    @property
    def is_masked_openvtla(self) -> bool:
        """An OpenVTLA run started from A and served with touch masked (OPSD, AmaskFT)."""
        return self.is_opsd or self.is_masked_finetune

    @property
    def is_vision_opsd(self) -> bool:
        """OPSD controls with a vision-only pi0.5 student from <task>_B (OPSDfromB, BB)."""
        return self.kind in VISION_OPSD_TEACHERS

    @property
    def is_vision_student(self) -> bool:
        """Any vision-only pi0.5 trained from teachers (C, D, TT, OPSDfromB, BB): gc_B's config and serving path."""
        return self.is_student or self.is_tacittouch or self.is_vision_opsd


def parse_name(name: str) -> Experiment:
    match = _NAME.match(name)
    if not match:
        raise ValueError(f"'{name}' is not an experiment name; expected gc_A, gc_B, gc_C, gc_OPSD, gc_TT, gc_AmaskFT, gc_OPSDfromB, gc_BB or gc_D_w<number>")
    kind = match["kind"]
    if kind == "C":
        return Experiment(name, match["task"], "C", 1.0)
    if kind.startswith("D"):
        return Experiment(name, match["task"], "D", float(match["w"]))
    return Experiment(name, match["task"], kind, None)


def base_config(name: str, *, exp_name: str | None = None, resume: bool = False, num_workers: int = 2):
    """Training config of a teacher (gc_A) or the plain student (gc_B), as `training/run.py` builds it.

    Runs live in outputs/training/<model>/<task>/<exp_name>; the run is named after
    the experiment unless `exp_name` says otherwise.
    """
    experiment = parse_name(name)
    if experiment.is_vision_student or experiment.is_masked_openvtla:
        raise ValueError(f"{name} is a distilled model; use student_config() or opsd_config()")
    args = argparse.Namespace(
        task=experiment.task,
        model=BASE_MODELS[experiment.kind],
        exp_name=exp_name or name,
        resume=resume,
        num_workers=num_workers,
    )
    return run.build_config(args)


def student_config(
    name: str,
    *,
    exp_name: str | None = None,
    resume: bool = False,
    overwrite: bool = False,
    num_workers: int = 2,
    wandb: bool = False,
):
    """Config for gc_C / gc_D_w* / gc_TT / gc_OPSDfromB / gc_BB.

    A student is a vision-only pi0.5 run: it is gc_B's config under another run name
    (outputs/training/pi05/<task>/<name>), so steps, batch size, learning rate, initial
    weights and model always track B, and `training/serve.py --model pi05 --exp-name
    <name>` serves it like any other vision-only run.
    Only the data pipeline is gc_A's, because the frozen teacher needs the tactile
    clips; the student and teacher B only ever see the camera images picked out of it.
    """
    experiment = parse_name(name)
    if not experiment.is_vision_student:
        raise ValueError(f"{name} is not a distilled student")
    weak = base_config(f"{experiment.task}_B", exp_name=exp_name or name, num_workers=num_workers)
    if experiment.is_vision_opsd and VISION_OPSD_TEACHERS[experiment.kind] == "B":
        # No tactile model anywhere (<task>_BB): B's own data pipeline, B's statistics.
        return dataclasses.replace(
            weak, project_name=WANDB_PROJECT, resume=resume, overwrite=overwrite, wandb_enabled=wandb
        )
    strong = base_config(f"{experiment.task}_A", num_workers=num_workers)
    assets = strong.data.assets
    if assets.assets_dir is None:
        # Read the statistics the teacher was trained with (checked equal to B's at start-up).
        assets = dataclasses.replace(assets, assets_dir=str(strong.assets_dirs))
    return dataclasses.replace(
        weak,
        project_name=WANDB_PROJECT,
        data=dataclasses.replace(strong.data, assets=assets),
        resume=resume,
        overwrite=overwrite,
        wandb_enabled=wandb,
    )


def opsd_config(
    name: str,
    *,
    exp_name: str | None = None,
    resume: bool = False,
    overwrite: bool = False,
    num_workers: int = 2,
    wandb: bool = False,
):
    """Config for gc_OPSD and gc_AmaskFT: gc_A's config (model, data, optimiser, statistics) under another run name.

    Checkpoints are ordinary OpenVTLA checkpoints in outputs/training/openvtla/<task>/<name>.
    """
    experiment = parse_name(name)
    if not experiment.is_masked_openvtla:
        raise ValueError(f"{name} is not an OPSD / AmaskFT experiment")
    config = base_config(f"{experiment.task}_A", exp_name=exp_name or name, num_workers=num_workers)
    return dataclasses.replace(
        config,
        project_name=WANDB_PROJECT,
        resume=resume,
        overwrite=overwrite,
        wandb_enabled=wandb,
    )


def run_location(name: str, exp_name: str | None = None) -> tuple[str, str, str]:
    """(task, model, run name) under which an experiment's checkpoints live."""
    experiment = parse_name(name)
    if experiment.is_masked_openvtla:
        model = BASE_MODELS["A"]
    else:
        model = BASE_MODELS["B" if experiment.is_vision_student else experiment.kind]
    return experiment.task, model, exp_name or name


def latest_checkpoint(checkpoint_dir) -> pathlib.Path | None:
    checkpoint_dir = pathlib.Path(checkpoint_dir)
    if not checkpoint_dir.is_dir():
        return None
    steps = [int(d.name) for d in checkpoint_dir.iterdir() if d.is_dir() and d.name.isdigit()]
    return checkpoint_dir / str(max(steps)) if steps else None


def create_policy(name: str, *, exp_name: str | None = None, checkpoint_dir=None, step: int | None = None):
    """Serving policy for a trained experiment, built by `training/serve.py`.

    Returns (policy, norm_stats, checkpoint_dir). gc_C and gc_D_w* are ordinary
    vision-only runs and load exactly like gc_B.
    """
    import serve  # training/serve.py

    from openpi.training import checkpoints as _checkpoints

    task, model, run_name = run_location(name, exp_name)
    policy, train_config, checkpoint = serve.load_policy(
        task, model, run_name, step=step, checkpoint_dir=checkpoint_dir
    )
    data_config = train_config.data.create(train_config.assets_dirs, train_config.model)
    norm_stats = _checkpoints.load_norm_stats(pathlib.Path(checkpoint) / "assets", data_config.asset_id)
    return policy, norm_stats, pathlib.Path(checkpoint)
