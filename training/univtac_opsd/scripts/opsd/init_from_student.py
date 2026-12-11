#!/usr/bin/env python3
"""Start a new OPSD round from a trained OPSD student checkpoint.

SimpleTouch's SFT worker initialises the student from <model_path>/model.safetensors.
init_from_teacher.py writes that file from the teacher; this writes it from a student
training checkpoint (.../checkpoints/global_step_N of an earlier OPSD run), so that a
round of on-policy training is a fresh run (new optimiser, new schedule, new dataset)
starting at those weights.

The tensors are read from actor/model_state_dict/full_weights.pt and written unchanged:
same dtype, same bits, only the wrapper prefixes removed from the names. (SimpleTouch's
evaluator loader would cast them to bfloat16; this does not go through it.) They must
match SimpleTouch's vision-only Pi0.5 key for key and shape for shape.

Lineage is checked, not assumed: the checkpoint's own completion marker names the
teacher it was distilled from (training_fingerprint.tacittouch.teacher_marker_sha256),
and that must be the teacher given here. opsd_init.json then carries the same
teacher_marker_sha256 that settings.validate_training_config compares, plus the parent
checkpoint's identity.

    python scripts/opsd/init_from_student.py --checkpoint .../opsd_insert_hole/checkpoints/global_step_3000 \
        --teacher /path/to/insert_hole/global_step_20000 --output /path/to/opsd_init/insert_hole_r1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from rlinf.models.embodiment.openpi_pytorch import _is_tactile_state_key
from rlinf.utils.ckpt_convertor.openpi._core import as_state_dict, strip_wrapper_prefix
from scripts.opsd.init_from_teacher import (
    FULL_WEIGHTS,
    expected_shapes,
    teacher_model_config,
    vision_config,
    write_student_init,
)
from scripts.simpletouch.checkpoint import SUCCESS_MARKER_NAME, sha256_file


def load_student_state(checkpoint_dir: Path) -> dict[str, torch.Tensor]:
    """The checkpoint's model tensors under bare Pi0 names, values and dtypes untouched."""
    payload = torch.load(str(Path(checkpoint_dir) / FULL_WEIGHTS), map_location="cpu", weights_only=False, mmap=True)
    return strip_wrapper_prefix(as_state_dict(payload), cast_dtype=None)


def check_student_state(state: dict[str, torch.Tensor], shapes: dict[str, tuple[int, ...]]) -> None:
    """Raise unless state is exactly a vision-only student: nothing missing, extra, reshaped or tactile."""
    tactile = sorted(key for key in state if _is_tactile_state_key(key))
    missing = sorted(set(shapes) - set(state))
    extra = sorted(set(state) - set(shapes))
    reshaped = sorted(key for key in set(shapes) & set(state) if tuple(state[key].shape) != shapes[key])
    if tactile or missing or extra or reshaped:
        raise ValueError(
            f"Not a vision-only OPSD student: tactile={tactile[:5]} ({len(tactile)}), missing={missing[:5]} "
            f"({len(missing)}), extra={extra[:5]} ({len(extra)}), shape={reshaped[:5]} ({len(reshaped)})"
        )


def parent_teacher_sha256(marker: Path) -> str:
    """The teacher the parent checkpoint was distilled from, as its completion marker records it."""
    fingerprint = json.loads(Path(marker).read_text()).get("training_fingerprint", {})
    digest = fingerprint.get("tacittouch", {}).get("teacher_marker_sha256")
    if not digest:
        raise ValueError(f"{marker} does not record a distillation teacher; not an OPSD training checkpoint")
    return str(digest)


def init_from_student(checkpoint_dir: Path, teacher_dir: Path, output: Path) -> Path:
    checkpoint_dir = Path(checkpoint_dir).expanduser().resolve()
    teacher_dir = Path(teacher_dir).expanduser().resolve()
    marker, teacher_marker = checkpoint_dir / SUCCESS_MARKER_NAME, teacher_dir / SUCCESS_MARKER_NAME
    for path in (marker, teacher_marker):
        if not path.is_file():
            raise FileNotFoundError(f"Not a completed SimpleTouch checkpoint: {path}")
    teacher_digest = sha256_file(teacher_marker)
    if parent_teacher_sha256(marker) != teacher_digest:
        raise ValueError(f"{checkpoint_dir} was distilled from a different teacher than {teacher_dir}")
    state = load_student_state(checkpoint_dir)
    check_student_state(state, expected_shapes(vision_config(teacher_model_config(teacher_dir))))
    marker_document = json.loads(marker.read_text())
    manifest = {
        "teacher_checkpoint": str(teacher_dir),
        "teacher_marker_sha256": teacher_digest,
        "parent_checkpoint": str(checkpoint_dir),
        "parent_marker_sha256": sha256_file(marker),
        "parent_step": marker_document.get("step"),
        "kept_tensors": len(state),
        "kept_parameters": int(sum(value.numel() for value in state.values())),
        "dtypes": sorted({str(value.dtype) for value in state.values()}),
    }
    return write_student_init(state, output, manifest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True, help="OPSD training checkpoint, global_step_N")
    parser.add_argument("--teacher", type=Path, required=True, help="the SimpleTouch teacher it was distilled from")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(init_from_student(args.checkpoint, args.teacher, args.output))


if __name__ == "__main__":
    main()
