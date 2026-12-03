"""Train gc_OPSD: on-policy self-distillation of gc_A into its own touch-masked mode.

From the repository root, on one GPU:

    $TG/venv/bin/python training/tacguide/train_opsd.py gc_OPSD --steps 5000 --save-interval 1000
    ... --resume                  # continue from the run's latest checkpoint

The model starts from gc_A's final checkpoint (``--init-exp``, ``--init-step`` or
``--init-dir`` choose another) and uses gc_A's config for everything else (data,
optimiser, learning-rate schedule, statistics). See tacguide/opsd.py for the loss.
Every ``--report-interval`` steps, and after the first (warm-up) update, the log gets a
line ``opsd report step=<n> {...}`` with teacher-mode drift and the student-teacher gap.

Several cards: ``--gpus 4`` (as in train_distill.py).

Plumbing test without A, on base weights:

    ... gc_OPSD --exp-name opsd_memtest --steps 20 --no-save --base-standin --report-interval 10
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
    parser.add_argument("name", help="gc_OPSD")
    parser.add_argument("--exp-name", help="run name; defaults to the experiment name")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--init-exp", help="run name of the gc_A checkpoint to start from (default gc_A)")
    parser.add_argument("--init-step", type=int, help="checkpoint step of that run (default: its final step)")
    parser.add_argument("--init-dir", help="checkpoint directory to start from (contains model.safetensors)")
    parser.add_argument("--allow-partial-teacher", action="store_true", help="accept an A that is not at its final step")
    parser.add_argument("--base-standin", action="store_true", help="start from the pi0.5 base weights (tests only)")
    parser.add_argument("--rollout-steps", type=int, default=10, help="Euler steps of the student's sampler (serving uses 10)")
    parser.add_argument("--report-interval", type=int, default=250)
    parser.add_argument("--gpus", dest="nproc", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--steps", type=int, help="number of training steps (default: gc_A's)")
    parser.add_argument("--batch-size", type=int, help="override the batch size (tests only)")
    parser.add_argument("--save-interval", type=int, help="override the checkpoint interval")
    parser.add_argument("--keep-last", type=int, default=0, help="checkpoints to keep besides the final one; 0 keeps all")
    parser.add_argument("--no-save", action="store_true", help="do not write checkpoints (tests only)")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--summary", help="write a JSON summary (reports, peak memory) to this path")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, os.environ.get("TG_CPU_THREADS", "8"))

    from tacguide import configs

    experiment = configs.parse_name(args.name)
    if not experiment.is_opsd:
        raise SystemExit(f"{args.name} is not an OPSD experiment (expected e.g. gc_OPSD)")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))
    from tacguide import train_distill as td

    if args.nproc > 1 and world_size == 1:
        command = td.torchrun_command(args.nproc, list(sys.argv[1:] if argv is None else argv))
        command[command.index(str(pathlib.Path(td.__file__).resolve()))] = str(pathlib.Path(__file__).resolve())
        os.execv(command[0], command)

    import safetensors.torch
    import torch

    import openpi.models_pytorch.pi0_pytorch as pi0_pytorch
    import train_pytorch

    from tacguide.opsd import OPSDModel, freeze_touch_encoder

    train_pytorch.init_logging()

    config = configs.opsd_config(
        args.name,
        exp_name=args.exp_name,
        resume=args.resume,
        overwrite=args.overwrite,
        num_workers=args.num_workers,
        wandb=args.wandb,
    )
    overrides = {}
    if args.steps is not None:
        overrides["num_train_steps"] = args.steps
    if args.batch_size is not None:
        overrides["batch_size"] = args.batch_size
    if args.save_interval is not None:
        overrides.update(save_interval=args.save_interval, keep_period=args.save_interval)
    if overrides:
        config = dataclasses.replace(config, **overrides)

    teacher_config = configs.base_config(f"{experiment.task}_A", exp_name=args.init_exp)
    init_dir = td.resolve_teacher_dir(
        args.init_dir,
        teacher_config,
        allow_partial=args.allow_partial_teacher,
        base_standin=args.base_standin,
        step=args.init_step,
    )
    if args.base_standin:
        logger.warning("BASE STAND-IN: starting from the pi0.5 base weights; this run is only a plumbing test")
    else:
        td.check_norm_stats(config, [("A", teacher_config, init_dir)])
    # The trainer must not load weights itself: they are loaded below, one worker at a time.
    config = dataclasses.replace(config, pytorch_weight_path=None)

    models = []
    reports = []

    def make_model(model_config):
        with td.load_lock():
            model = OPSDModel(model_config)
            if not args.resume:
                logger.info("worker %d: initialising from %s", rank, init_dir)
                missing, unexpected = safetensors.torch.load_model(
                    model, str(pathlib.Path(init_dir) / "model.safetensors"), strict=False
                )
                if args.base_standin:
                    missing = [name for name in missing if "anytouch2_encoder" not in name]
                if missing or unexpected:
                    raise RuntimeError(f"{init_dir} does not match: missing={missing[:10]}, unexpected={unexpected[:10]}")
        model.configure_opsd(rollout_steps=args.rollout_steps)
        logger.info("frozen touch-only modules: %s", freeze_touch_encoder(model))
        models.append(model)
        return model

    def log_report(step: int):
        if rank != 0 or not models:
            return
        report = models[-1].report()
        if report:
            reports.append({"step": step, **report})
            logger.info("opsd report step=%d %s", step, json.dumps(report))

    original_save = train_pytorch.save_checkpoint

    def save_and_report(model, optimizer, global_step, cfg, is_main, data_config):
        # Step 1 stands in for the starting point: the first update is made at the warm-up's
        # near-zero learning rate. The report reuses the first training batch.
        if global_step == 1 or global_step % args.report_interval == 0 or global_step == cfg.num_train_steps:
            log_report(global_step)
        saving = (global_step % cfg.save_interval == 0 and global_step > 0) or global_step == cfg.num_train_steps
        if not args.no_save:
            original_save(model, optimizer, global_step, cfg, is_main, data_config)
            if saving and is_main and args.keep_last > 0:
                td.prune_checkpoints(cfg.checkpoint_dir, keep_last=args.keep_last, final_step=cfg.num_train_steps)

    if world_size > 1:
        td.patient_process_group()
        run_id = os.environ.get("TORCHELASTIC_RUN_ID") or os.environ.get("MASTER_PORT") or "run"
        td.wait_for_all_workers(world_size, rank, f"opsd_{run_id}_{os.getppid()}")

    original_class = pi0_pytorch.PI0Pytorch
    original_load = train_pytorch.load_checkpoint
    pi0_pytorch.PI0Pytorch = make_model
    train_pytorch.save_checkpoint = save_and_report
    train_pytorch.load_checkpoint = td.make_locked_load(rank)
    try:
        train_pytorch.train_loop(config)
    finally:
        pi0_pytorch.PI0Pytorch = original_class
        train_pytorch.save_checkpoint = original_save
        train_pytorch.load_checkpoint = original_load

    summary = {
        "name": args.name,
        "init": str(init_dir),
        "steps": config.num_train_steps,
        "batch_size": config.batch_size,
        "rollout_steps": args.rollout_steps,
        "base_standin": args.base_standin,
        "workers": world_size,
        "reports": reports,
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
