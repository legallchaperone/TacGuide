#!/usr/bin/env python3
"""Package a vision-only state dict as a SimpleTouch evaluation checkpoint (no training).

Main use: the zero-shot baseline "teacher with its tactile expert removed" (step 0 of
OPSD). Writes the inference-bundle layout of SimpleTouch's
scripts/simpletouch/export_checkpoint.py, which its managed evaluator accepts:

  <output>/                      must be named global_step_<N>
    actor/model_state_dict/full_weights.pt
    config.yaml                  flat model + data contract, tactile expert disabled
    norm_stats.json              the teacher's bundled statistics
    _SUCCESS                     bundle_type "inference", sizes and SHA-256s

SimpleTouch's exporter cannot be called directly: it rejects models without an
enabled tactile expert. This mirrors it for a vision-only model, and validates the
result with SimpleTouch's own checks before returning.

    python scripts/opsd/export_zero_shot.py --teacher .../insert_hole/global_step_20000 \
        --tokenizer $SIMPLETOUCH_TOKENIZER_PATH --output .../opsd_zero_shot/insert_hole/global_step_0
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shutil
import tempfile
from pathlib import Path

import torch
from omegaconf import OmegaConf

from rlinf.data.datasets.openpi_pytorch.univtac import UNIVTAC_CAMERA_TYPES
from rlinf.models.embodiment.openpi_pytorch.pi0_model.t3_preprocess_profile import (
    resolve_t3_preprocess_profile,
)
from scripts.opsd.init_from_teacher import (
    FULL_WEIGHTS,
    expected_shapes,
    load_teacher_state,
    strip_tactile,
    teacher_model_config,
    vision_config,
)
from scripts.simpletouch.checkpoint import (
    INFERENCE_FINGERPRINT_SCHEMA_VERSION,
    INFERENCE_REQUIRED_PATHS,
    SUCCESS_MARKER_NAME,
    SUCCESS_MARKER_SCHEMA_VERSION,
    canonical_json_digest,
    checkpoint_step,
    sha256_file,
    validate_checkpoint_completion,
)


def _teacher_task(teacher_dir: Path) -> str:
    from scripts.univtac.serve_policy import _config_value, _load_checkpoint_config

    config, _ = _load_checkpoint_config(teacher_dir / FULL_WEIGHTS)
    return str(_config_value(config, ("data.task", "task")))


def export_vision_bundle(
    *, state: dict[str, torch.Tensor], config, norm_stats: Path, tokenizer: Path,
    task: str, output: Path, source: str = "",
) -> Path:
    """Write an inference bundle for a vision-only Pi0 state dict and validate it."""
    output = Path(output).expanduser().absolute()
    step = checkpoint_step(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    if config.tactile_expert_enabled:
        raise ValueError("export_vision_bundle is for vision-only models")
    from scripts.univtac.serve_policy import _validate_simpletac_contract

    profile = resolve_t3_preprocess_profile(None, task=None).as_fingerprint()
    norm_digest, tokenizer_digest = sha256_file(norm_stats), sha256_file(tokenizer)
    values = dataclasses.asdict(config)
    values.update(
        tactile_encoder_path="",
        defer_pretrained_weight_init=False,
        task=task,
        camera_type=UNIVTAC_CAMERA_TYPES[task],
        normalization="quantile",
        norm_stats_path="norm_stats.json",
        norm_stats_sha256=norm_digest,
        tokenizer_sha256=tokenizer_digest,
        env_action_dim=8,
        tactile_preprocess=profile,
    )
    _validate_simpletac_contract(OmegaConf.create(values))
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.export-", dir=output.parent))
    try:
        target = staging / FULL_WEIGHTS
        target.parent.mkdir(parents=True)
        torch.save({key: value.detach().contiguous() for key, value in state.items()}, target)
        shutil.copyfile(norm_stats, staging / "norm_stats.json")
        OmegaConf.save(OmegaConf.create(values), staging / "config.yaml")
        fingerprint = {
            "schema_version": INFERENCE_FINGERPRINT_SCHEMA_VERSION,
            "data": {"task": task, "norm_stats_sha256": norm_digest, "tokenizer_sha256": tokenizer_digest},
            "model": {"openpi": {"tactile_preprocess": profile}},
            "provenance": {"source": source, "exported_with": "tacguide_univtac_opsd_zero_shot"},
        }
        manifest = {}
        for relative in sorted(INFERENCE_REQUIRED_PATHS):
            path = staging / relative
            manifest[relative] = {"size_bytes": path.stat().st_size}
            if relative != FULL_WEIGHTS:
                manifest[relative]["sha256"] = sha256_file(path)
        marker = {
            "schema_version": SUCCESS_MARKER_SCHEMA_VERSION,
            "bundle_type": "inference",
            "step": step,
            "inference_fingerprint": fingerprint,
            "inference_fingerprint_sha256": canonical_json_digest(fingerprint),
            "required_files": manifest,
        }
        (staging / SUCCESS_MARKER_NAME).write_text(json.dumps(marker, indent=2) + "\n")
        staging.chmod(0o755)
        os.rename(staging, output)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    validate_checkpoint_completion(output, required_paths=set(INFERENCE_REQUIRED_PATHS))
    return output


def export_zero_shot(teacher_dir: Path, tokenizer: Path, output: Path) -> Path:
    teacher_dir = Path(teacher_dir).expanduser().resolve()
    config = vision_config(teacher_model_config(teacher_dir))
    state, _ = strip_tactile(load_teacher_state(teacher_dir), expected_shapes(config))
    return export_vision_bundle(
        state=state, config=config, norm_stats=teacher_dir / "norm_stats.json",
        tokenizer=Path(tokenizer), task=_teacher_task(teacher_dir), output=output,
        source=f"{teacher_dir} with tactile expert and T3 removed",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help=".../global_step_0")
    args = parser.parse_args()
    print(export_zero_shot(args.teacher, args.tokenizer, args.output))


if __name__ == "__main__":
    main()
