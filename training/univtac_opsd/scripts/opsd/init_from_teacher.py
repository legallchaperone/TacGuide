#!/usr/bin/env python3
"""Initialise the OPSD vision-only student from a SimpleTouch teacher checkpoint.

The teacher is SimpleTouch's Pi0.5 with a third (tactile) Gemma expert and a T3
encoder. Its vision-only part (SigLIP, PaliGemma, action expert, action and time
projections) has exactly the parameter names of SimpleTouch's vision-only Pi0.5, so
the student is the teacher's state dict minus:

  tactile_encoder.*                       T3-large encoder
  tactile_expert_*, tactile_future_*, ... tactile expert projections and embeddings
  llm.layers.*.<...>.2.*, llm.final_norms.2.*   the tactile expert's Gemma slot

(SimpleTouch's own _is_tactile_state_key decides). The rest must match a freshly
built vision-only Pi0.5 key for key and shape for shape; tensors are written unchanged
(same dtype, same bits) to <output>/model.safetensors, which SimpleTouch's SFT model
provider loads strictly when actor.model.model_path=<output>. <output>/opsd_init.json
records the teacher and what was dropped.

    python scripts/opsd/init_from_teacher.py \
        --teacher /path/to/insert_hole/global_step_20000 --output /path/to/opsd_init/insert_hole
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import torch

from rlinf.models.embodiment.openpi_pytorch import _is_tactile_state_key
from rlinf.models.embodiment.openpi_pytorch.pi0_model.pi0_config import Pi0Config
from scripts.opsd.settings import INIT_MANIFEST
from scripts.simpletouch.checkpoint import SUCCESS_MARKER_NAME, sha256_file

FULL_WEIGHTS = "actor/model_state_dict/full_weights.pt"


def load_teacher_state(teacher_dir: Path) -> dict[str, torch.Tensor]:
    """The teacher's full state dict, as SimpleTouch's evaluator reads it."""
    from scripts.univtac.serve_policy import _load_state_dict

    state, _ = _load_state_dict(Path(teacher_dir))
    return state


def teacher_model_config(teacher_dir: Path) -> Pi0Config:
    from scripts.univtac.serve_policy import _current_model_config, _load_checkpoint_config

    config, _ = _load_checkpoint_config(Path(teacher_dir) / FULL_WEIGHTS)
    return _current_model_config(config)


def vision_config(teacher_config: Pi0Config) -> Pi0Config:
    """The teacher's Pi0.5 config with the tactile expert and T3 encoder switched off."""
    if not teacher_config.tactile_expert_enabled:
        raise ValueError("The teacher has no tactile expert")
    return dataclasses.replace(
        teacher_config,
        tactile_expert_enabled=False,
        tactile_encoder_path="",
        tactile_preprocess_profile=None,
        tactile_preprocess_task=None,
        tactile_expert_future_loss_weight=0.0,
        tactile_expert_tail_supervision_mode=None,
        tactile_expert_wam_mode="fast",
    )


def expected_shapes(config: Pi0Config) -> dict[str, tuple[int, ...]]:
    """Parameter and buffer shapes of SimpleTouch's Pi0 for ``config``, without allocating."""
    with torch.device("meta"):
        student = dataclasses.replace(config, defer_pretrained_weight_init=True).create()
    return {key: tuple(value.shape) for key, value in student.state_dict().items()}


def strip_tactile(teacher_state, shapes) -> tuple[dict[str, torch.Tensor], list[str]]:
    """(student state, dropped keys). Raises unless the kept keys are exactly the student's
    keys, each with the student's shape: nothing missing, nothing extra, nothing reshaped."""
    dropped = sorted(key for key in teacher_state if _is_tactile_state_key(key))
    kept = {key: value for key, value in teacher_state.items() if not _is_tactile_state_key(key)}
    missing = sorted(set(shapes) - set(kept))
    extra = sorted(set(kept) - set(shapes))
    reshaped = sorted(
        key for key in set(shapes) & set(kept) if tuple(kept[key].shape) != shapes[key]
    )
    if missing or extra or reshaped:
        raise ValueError(
            f"teacher -> student mapping is not exact: missing={missing[:10]} "
            f"({len(missing)}), extra={extra[:10]} ({len(extra)}), shape={reshaped[:10]} ({len(reshaped)})"
        )
    if any(key.startswith("tactile") for key in kept):
        raise AssertionError("a tactile parameter survived the strip")
    return kept, dropped


def write_student_init(state: dict[str, torch.Tensor], output: Path, manifest: dict) -> Path:
    import safetensors.torch

    output = Path(output)
    if (output / "model.safetensors").exists():
        raise FileExistsError(f"Refusing to overwrite {output / 'model.safetensors'}")
    output.mkdir(parents=True, exist_ok=True)
    # Clone: safetensors refuses tensors that share storage (e.g. an mmap'd torch.load).
    safetensors.torch.save_file(
        {key: value.detach().contiguous().clone() for key, value in state.items()},
        str(output / "model.safetensors"),
    )
    (output / INIT_MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return output


def init_from_teacher(teacher_dir: Path, output: Path) -> Path:
    teacher_dir = Path(teacher_dir).expanduser().resolve()
    marker = teacher_dir / SUCCESS_MARKER_NAME
    if not marker.is_file():
        raise FileNotFoundError(f"Not a completed SimpleTouch checkpoint: {marker}")
    config = vision_config(teacher_model_config(teacher_dir))
    state, dropped = strip_tactile(load_teacher_state(teacher_dir), expected_shapes(config))
    manifest = {
        "teacher_checkpoint": str(teacher_dir),
        "teacher_marker_sha256": sha256_file(marker),
        "kept_tensors": len(state),
        "kept_parameters": int(sum(value.numel() for value in state.values())),
        "dropped_tensors": len(dropped),
        "dropped_prefixes": sorted({key.split(".")[0] for key in dropped}),
        "dtypes": sorted({str(value.dtype) for value in state.values()}),
    }
    return write_student_init(state, output, manifest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--teacher", type=Path, required=True, help="SimpleTouch global_step_N directory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(init_from_teacher(args.teacher, args.output))


if __name__ == "__main__":
    main()
