"""Train the TacitTouch baseline (gc_TT): a vision-only pi0.5 distilled from gc_A.

From the repository root, on one GPU:

    $TG/venv/bin/python training/tacguide/train_tacittouch.py gc_TT --save-interval 2000
    ... --resume                  # continue from the run's latest checkpoint

Recipe (SimpleTouch examples/sft/config/simpletac_univtac.yaml + tacittouch/univtac.yaml):
20000 steps, batch 64, AdamW peak 5e-5 with 1000 warm-up steps and cosine decay to 5e-6,
loss weights velocity 1, features 0.01, demonstrations 1, 10 Euler steps. The student is
gc_B's model and config (initialised from the pi0.5 base weights, like gc_B), saved under
outputs/training/pi05/<task>/gc_TT, and served like gc_B. The teacher defaults to gc_A's
latest checkpoint (--teacher-step / --teacher-dir choose another). See tacguide/tacittouch.py.

Several cards: --gpus 4 (as in train_distill.py; each worker keeps its own frozen teacher).

The OPSD controls <task>_OPSDfromB and <task>_BB (e.g. gc_OPSDfromB, gc_BB) run through
this script too, with different defaults: the student is initialised from <task>_B's
latest checkpoint (--init-exp / --init-step / --init-dir choose another), the teacher is
<task>_A (OPSDfromB) or <task>_B (BB), the loss is the velocity term only (feature and
demonstration weights 0, enforced), and steps / learning-rate schedule are the OPSD run's
(configs.OPSD_RECIPE: 5000 steps, 250 warm-up steps to 2.5e-5, cosine to 2.5e-6).

Plumbing / memory test without A, on base weights:

    ... gc_TT --exp-name tt_memtest --steps 20 --no-save --base-standin --log-interval 5
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import pathlib
import sys

_TRAINING_DIR = pathlib.Path(__file__).resolve().parents[1]
if str(_TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(_TRAINING_DIR))

logger = logging.getLogger("tacguide")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", help="<task>_TT, <task>_OPSDfromB or <task>_BB")
    parser.add_argument("--exp-name", help="run name; defaults to the experiment name")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--teacher-exp", help="run name of the teacher (default <task>_A; <task>_B for _BB)")
    parser.add_argument("--teacher-step", type=int, help="checkpoint step of the teacher (default: its latest)")
    parser.add_argument("--teacher-dir", help="checkpoint directory of the teacher (contains model.safetensors)")
    parser.add_argument("--base-standin", action="store_true", help="use the pi0.5 base weights as teacher (tests only)")
    parser.add_argument("--init-exp", help="OPSDfromB / BB: run name of the student's start checkpoint (default <task>_B)")
    parser.add_argument("--init-step", type=int, help="OPSDfromB / BB: its step (default: its latest)")
    parser.add_argument("--init-dir", help="OPSDfromB / BB: start checkpoint directory (contains model.safetensors)")
    # Defaults below marked None depend on the experiment kind; see kind_defaults().
    parser.add_argument("--feature-weight", type=float)
    parser.add_argument("--demonstration-weight", type=float)
    parser.add_argument("--query-sampling", choices=("per_batch", "per_sample"),
                        help="one query index per batch (TT default) or per sample (OPSDfromB / BB default)")
    parser.add_argument("--rollout-steps", type=int, default=10, help="Euler steps of the student's sampler (serving uses 10)")
    parser.add_argument("--gpus", dest="nproc", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--peak-lr", type=float)
    parser.add_argument("--warmup-steps", type=int)
    parser.add_argument("--end-lr", type=float, help="learning rate reached at the last step")
    parser.add_argument("--batch-size", type=int, help="override the batch size of 64 (tests only)")
    parser.add_argument("--save-interval", type=int, help="override the checkpoint interval")
    parser.add_argument("--log-interval", type=int, default=100, help="log the three loss terms every n steps")
    parser.add_argument("--keep-last", type=int, default=0, help="checkpoints to keep besides the final one; 0 keeps all")
    parser.add_argument("--no-save", action="store_true", help="do not write checkpoints (tests only)")
    parser.add_argument("--wandb", action="store_true", help="log to the TacGuide wandb project")
    parser.add_argument("--summary", help="write a JSON summary (teacher, hashes, peak memory) to this path")
    args = parser.parse_args(argv)
    from tacguide import configs

    experiment = configs.parse_name(args.name)
    defaults = kind_defaults(experiment)
    for key, value in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    if experiment.is_vision_opsd:
        if args.feature_weight != 0 or args.demonstration_weight != 0:
            parser.error(f"{args.name} uses the velocity loss only; feature and demonstration weights must be 0")
    elif any(getattr(args, key) is not None for key in ("init_exp", "init_step", "init_dir")):
        parser.error("--init-exp/--init-step/--init-dir only apply to <task>_OPSDfromB and <task>_BB")
    return args


TACITTOUCH_RECIPE = {
    "steps": 20000, "peak_lr": 5e-5, "warmup_steps": 1000, "end_lr": 5e-6,
    "feature_weight": 0.01, "demonstration_weight": 1.0,
}


def kind_defaults(experiment) -> dict:
    """TT: the SimpleTouch recipe. OPSDfromB / BB: the OPSD run's recipe, velocity only."""
    from tacguide import configs

    if experiment.is_vision_opsd:
        return {**configs.OPSD_RECIPE, "feature_weight": 0.0, "demonstration_weight": 0.0, "query_sampling": "per_sample"}
    return {**TACITTOUCH_RECIPE, "query_sampling": "per_batch"}


def resolve_init(args, experiment):
    """Start checkpoint of an OPSDfromB / BB student: <task>_B's latest (gc_B was trained on
    to 20000, beyond its config's final step), or the one --init-* names."""
    from tacguide import configs
    from tacguide import train_distill as td

    init_config = configs.base_config(f"{experiment.task}_B", exp_name=args.init_exp)
    if args.init_dir or args.init_step is not None:
        return td.resolve_teacher_dir(args.init_dir, init_config, allow_partial=True, base_standin=False, step=args.init_step)
    latest = configs.latest_checkpoint(init_config.checkpoint_dir)
    if latest is None:
        raise FileNotFoundError(f"no checkpoint under {init_config.checkpoint_dir}; pass --init-dir")
    return latest


def load_student_weights(student, weight_dir) -> None:
    """Load model.safetensors from 'weight_dir' into the student, every key, strictly."""
    import safetensors.torch

    safetensors.torch.load_model(student, os.path.join(str(weight_dir), "model.safetensors"), strict=True)


def resolve_teacher(args, teacher_config):
    """Teacher checkpoint directory. Default: the latest checkpoint (gc_A's config says
    10000 steps, but A was trained on to 20000, which is the teacher we want)."""
    from tacguide import configs
    from tacguide import train_distill as td

    if args.teacher_dir or args.teacher_step is not None or args.base_standin:
        return td.resolve_teacher_dir(
            args.teacher_dir, teacher_config, allow_partial=True, base_standin=args.base_standin, step=args.teacher_step
        )
    latest = configs.latest_checkpoint(teacher_config.checkpoint_dir)
    if latest is None:
        raise FileNotFoundError(f"no checkpoint under {teacher_config.checkpoint_dir}; pass --teacher-dir")
    return latest


def main(argv=None):
    args = parse_args(argv)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, os.environ.get("TG_CPU_THREADS", "8"))

    from tacguide import configs
    from tacguide import train_distill as td

    experiment = configs.parse_name(args.name)
    if not (experiment.is_tacittouch or experiment.is_vision_opsd):
        raise SystemExit(f"{args.name} is not a TacitTouch experiment (expected e.g. gc_TT, gc_OPSDfromB or gc_BB)")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))
    if args.nproc > 1 and world_size == 1:
        command = td.torchrun_command(args.nproc, list(sys.argv[1:] if argv is None else argv))
        command[command.index(str(pathlib.Path(td.__file__).resolve()))] = str(pathlib.Path(__file__).resolve())
        os.execv(command[0], command)

    import torch

    import openpi.models_pytorch.pi0_pytorch as pi0_pytorch
    from openpi.training import optimizer as _optimizer
    import train_pytorch

    from tacguide import velocity as _v
    from tacguide.tacittouch import TacitTouchStudent

    train_pytorch.init_logging()

    config = configs.student_config(
        args.name,
        exp_name=args.exp_name,
        resume=args.resume,
        overwrite=args.overwrite,
        num_workers=args.num_workers,
        wandb=args.wandb,
    )
    overrides = {
        "num_train_steps": args.steps,
        "lr_schedule": _optimizer.CosineDecaySchedule(
            warmup_steps=args.warmup_steps, peak_lr=args.peak_lr, decay_steps=args.steps, decay_lr=args.end_lr
        ),
    }
    if args.batch_size is not None:
        overrides["batch_size"] = args.batch_size
    if args.save_interval is not None:
        overrides.update(save_interval=args.save_interval, keep_period=args.save_interval)
    config = dataclasses.replace(config, **overrides)

    teacher_kind = configs.VISION_OPSD_TEACHERS.get(experiment.kind, "A")
    teacher_config = configs.base_config(f"{experiment.task}_{teacher_kind}", exp_name=args.teacher_exp)
    teacher_dir = resolve_teacher(args, teacher_config)
    # The student's initial weights are loaded below, one worker at a time: gc_B's start
    # (the pi0.5 base) for TT, <task>_B's checkpoint for OPSDfromB / BB.
    base_weight_path = config.pytorch_weight_path
    if experiment.is_vision_opsd and not args.base_standin:
        base_weight_path = str(resolve_init(args, experiment))
    if args.base_standin:
        logger.warning("BASE STAND-IN: the teacher is the pi0.5 base weights; this run is only a plumbing test")
    else:
        checks = [(teacher_kind, teacher_config, teacher_dir)]
        if experiment.is_vision_opsd:
            checks.append(("B (student init)", configs.base_config(f"{experiment.task}_B"), base_weight_path))
        td.check_norm_stats(config, checks)
    config = dataclasses.replace(config, pytorch_weight_path=None)

    device = torch.device(f"cuda:{rank if world_size > 1 else 0}" if torch.cuda.is_available() else "cpu")
    with td.load_lock():
        logger.info("worker %d: loading frozen teacher %s from %s", rank, teacher_config.name, teacher_dir)
        teacher = td.load_teacher(teacher_config, teacher_dir, device, base_standin=args.base_standin)
    teacher_hash = _v.parameter_hash(teacher)
    logger.info("teacher %s, parameter hash %s", teacher_dir, teacher_hash)

    students = []
    log = []

    def make_student(model_config):
        with td.load_lock():
            student = TacitTouchStudent(model_config)
            if not args.resume and base_weight_path is not None:
                logger.info("worker %d: initialising the student from %s", rank, base_weight_path)
                load_student_weights(student, base_weight_path)
        student.attach_teacher(
            teacher,
            feature_weight=args.feature_weight,
            demonstration_weight=args.demonstration_weight,
            rollout_steps=args.rollout_steps,
            query_sampling=args.query_sampling,
        )
        students.append(student)
        return student

    def verify_teacher(when: str):
        if _v.parameter_hash(teacher) != teacher_hash:
            raise RuntimeError(f"frozen teacher parameters changed ({when})")
        logger.info("teacher parameter hash unchanged (%s)", when)

    original_save = train_pytorch.save_checkpoint

    def save_and_log(model, optimizer, global_step, cfg, is_main, data_config):
        if is_main and students and (global_step % args.log_interval == 0 or global_step == 1):
            terms = students[-1].last_terms
            log.append({"step": global_step, **terms})
            logger.info("tacittouch step=%d %s", global_step, json.dumps(terms))
        saving = (global_step % cfg.save_interval == 0 and global_step > 0) or global_step == cfg.num_train_steps
        if saving and is_main:
            verify_teacher(f"step {global_step}")
        if not args.no_save:
            original_save(model, optimizer, global_step, cfg, is_main, data_config)
            if saving and is_main and args.keep_last > 0:
                td.prune_checkpoints(cfg.checkpoint_dir, keep_last=args.keep_last, final_step=cfg.num_train_steps)

    if world_size > 1:
        td.patient_process_group()
        run_id = os.environ.get("TORCHELASTIC_RUN_ID") or os.environ.get("MASTER_PORT") or "run"
        td.wait_for_all_workers(world_size, rank, f"tt_{run_id}_{os.getppid()}")

    original_class = pi0_pytorch.PI0Pytorch
    original_load = train_pytorch.load_checkpoint
    pi0_pytorch.PI0Pytorch = make_student
    train_pytorch.save_checkpoint = save_and_log
    train_pytorch.load_checkpoint = td.make_locked_load(rank)
    try:
        train_pytorch.train_loop(config)
    finally:
        pi0_pytorch.PI0Pytorch = original_class
        train_pytorch.save_checkpoint = original_save
        train_pytorch.load_checkpoint = original_load

    verify_teacher("end of training")
    summary = {
        "name": args.name,
        "teacher": str(teacher_dir),
        "teacher_hash": teacher_hash,
        "student_init": base_weight_path,
        "steps": config.num_train_steps,
        "batch_size": config.batch_size,
        "weights": {"velocity": 1.0, "feature": args.feature_weight, "demonstration": args.demonstration_weight},
        "rollout_steps": args.rollout_steps,
        "query_sampling": args.query_sampling,
        "lr": {"peak": args.peak_lr, "warmup": args.warmup_steps, "end": args.end_lr},
        "base_standin": args.base_standin,
        "workers": world_size,
        "log": log,
    }
    if torch.cuda.is_available():
        index = rank if world_size > 1 else 0
        summary["peak_memory_gb"] = {
            "allocated": round(torch.cuda.max_memory_allocated(index) / 2**30, 2),
            "reserved": round(torch.cuda.max_memory_reserved(index) / 2**30, 2),
        }
    logger.info("summary: %s", json.dumps(summary))
    if args.summary and rank == 0:
        pathlib.Path(args.summary).write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
