"""OPSD settings on top of SimpleTouch's TacitTouch configuration.

OPSD reuses the `actor.model.tacittouch` block (teacher checkpoint, T3 path) with
the feature and demonstration weights pinned to 0, and adds `actor.model.opsd`:

  query_mode     'per_sample' (default, our method: q_i ~ U{0..K-1} for every sample)
                 or 'per_batch' (SimpleTouch's: one q for the whole batch)
  student_init   directory written by init_from_teacher.py (or init_from_student.py for
                 a later round); the student's actor.model.model_path must point at it

data.norm_stats_path may be the teacher's own file or one derived from it for an
aggregated dataset (aggregate.py); either way its statistics must equal the teacher's.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from omegaconf import OmegaConf

from scripts.opsd.aggregate import statistics_digest
from scripts.simpletouch.checkpoint import sha256_file
from scripts.tacittouch import settings as tacittouch_settings
from scripts.tacittouch.settings import TacitTouchSettings

QUERY_MODES = ("per_sample", "per_batch")
INIT_MANIFEST = "opsd_init.json"


@dataclass(frozen=True)
class OPSDSettings(TacitTouchSettings):
    feature_loss_weight: float = 0.0
    demonstration_loss_weight: float = 0.0
    query_mode: str = "per_sample"
    student_init: str = ""

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.feature_loss_weight != 0 or self.demonstration_loss_weight != 0:
            raise ValueError(
                "OPSD is velocity-only: actor.model.tacittouch.feature_loss_weight and "
                "demonstration_loss_weight must both be 0"
            )
        if self.query_mode not in QUERY_MODES:
            raise ValueError(f"actor.model.opsd.query_mode must be one of {QUERY_MODES}")
        if not isinstance(self.student_init, str) or not self.student_init.strip():
            raise ValueError("Set actor.model.opsd.student_init (output of init_from_teacher.py)")

    @classmethod
    def from_config(cls, config) -> "OPSDSettings":
        values = OmegaConf.to_container(config.actor.model.tacittouch, resolve=True)
        values.update(OmegaConf.to_container(config.actor.model.opsd, resolve=True))
        return cls(**values)

    @property
    def init_manifest(self) -> Path:
        return Path(self.student_init).expanduser().resolve() / INIT_MANIFEST

    @property
    def teacher_norm_stats(self) -> Path:
        """The statistics bundled with the teacher checkpoint, which its loader insists on."""
        return self.teacher_marker.parent / "norm_stats.json"


def validate_training_config(config) -> OPSDSettings:
    """SimpleTouch's TacitTouch checks plus the OPSD-specific ones."""
    tacittouch_settings.validate_training_config(config)
    settings = OPSDSettings.from_config(config)
    model_path = Path(str(config.actor.model.model_path)).expanduser().resolve()
    if model_path != Path(settings.student_init).expanduser().resolve():
        raise ValueError(
            "actor.model.model_path must be the init_from_teacher.py output "
            f"(opsd.student_init); got {model_path}"
        )
    if not settings.init_manifest.is_file():
        raise FileNotFoundError(f"No {INIT_MANIFEST} in {settings.student_init}; run init_from_teacher.py")
    manifest = json.loads(settings.init_manifest.read_text())
    if manifest.get("teacher_marker_sha256") != sha256_file(settings.teacher_marker):
        raise ValueError(
            "The student initialisation was made from a different teacher checkpoint "
            f"than actor.model.tacittouch.teacher_checkpoint ({settings.teacher_checkpoint})"
        )
    check_statistics_are_the_teachers(config.data.norm_stats_path, settings)
    return settings


def check_statistics_are_the_teachers(norm_stats_path, settings: OPSDSettings) -> None:
    """The student is the teacher's own network: both must normalise states and actions alike."""
    training = json.loads(Path(str(norm_stats_path)).expanduser().read_text())
    teacher = json.loads(settings.teacher_norm_stats.read_text())
    if statistics_digest(training) != statistics_digest(teacher):
        raise ValueError(
            f"data.norm_stats_path ({norm_stats_path}) holds different statistics than the teacher's "
            f"({settings.teacher_norm_stats}); derive it with aggregate.py"
        )
