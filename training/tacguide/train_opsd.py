"""Train gc_OPSD: on-policy self-distillation of gc_A into its own touch-masked mode.

From the repository root, on one GPU:

    $TG/venv/bin/python training/tacguide/train_opsd.py gc_OPSD --save-interval 1000
    ... --resume                  # continue from the run's latest checkpoint

The model starts from gc_A's latest checkpoint (20000 on the training machine;
``--init-exp``, ``--init-step`` or ``--init-dir`` choose another) and uses gc_A's
config for data, optimiser and statistics. The learning-rate schedule is replaced:
gc_A's (5000 warm-up steps, then constant 5e-5) is a from-scratch schedule; this is a
fine-tune, so it warms up for ``--warmup-steps`` and decays by cosine to ``--end-lr``
over the run. See tacguide/opsd.py for the loss.
Every ``--report-interval`` steps, and after the first (warm-up) update, the log gets a
line ``opsd report step=<n> {...}`` with teacher-mode drift and the student-teacher gap.

Several cards: ``--gpus 4`` (as in train_distill.py).

The control <task>_AmaskFT (e.g. gc_AmaskFT) runs through this script too: same start
checkpoint, touch masked as in the OPSD student, same steps and schedule, but the loss is
the ordinary demonstration flow matching and there is no teacher (opsd.MaskedTouchFineTune).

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
    from tacguide import configs

    recipe = configs.OPSD_RECIPE
    parser.add_argument("name", help="<task>_OPSD or <task>_AmaskFT")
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
    parser.add_argument("--steps", type=int, default=recipe["steps"], help="number of training steps")
    parser.add_argument("--peak-lr", type=float, default=recipe["peak_lr"])
    parser.add_argument("--warmup-steps", type=int, default=recipe["warmup_steps"])
    parser.add_argument("--end-lr", type=float, default=recipe["end_lr"], help="learning rate reached at the last step")
    parser.add_argument("--batch-size", type=int, help="override the batch size (tests only)")
    parser.add_argument("--save-interval", type=int, help="override the checkpoint interval")
    parser.add_argument("--keep-last", type=int, default=0, help="checkpoints to keep besides the final one; 0 keeps all")
    parser.add_argument("--no-save", action="store_true", help="do not write checkpoints (tests only)")
    parser.add_argument("--self-teacher", action="store_true",
                        help="use the shared trained weights as teacher (collapses; default is a frozen copy of the start checkpoint)")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--summary", help="write a JSON summary (reports, peak memory) to this path")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, os.environ.get("TG_CPU_THREADS", "8"))

    from tacguide import configs

    experiment = configs.parse_name(args.name)
    if not experiment.is_masked_openvtla:
        raise SystemExit(f"{args.name} is not an OPSD experiment (expected e.g. gc_OPSD or gc_AmaskFT)")
    masked_finetune = experiment.is_masked_finetune
    if masked_finetune and args.self_teacher:
        raise SystemExit("--self-teacher does not apply to AmaskFT (it has no teacher)")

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

    from tacguide.opsd import MaskedTouchFineTune, OPSDModel, freeze_touch_encoder
    import tacguide.distill  # noqa: F401  (imported before PI0Pytorch is patched)

    train_pytorch.init_logging()

    config = configs.opsd_config(
        args.name,
        exp_name=args.exp_name,
        resume=args.resume,
        overwrite=args.overwrite,
        num_workers=args.num_workers,
        wandb=args.wandb,
    )
    from openpi.training import optimizer as _optimizer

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

    teacher_config = configs.base_config(f"{experiment.task}_A", exp_name=args.init_exp)
    if args.init_dir or args.init_step is not None or args.base_standin:
        init_dir = td.resolve_teacher_dir(
            args.init_dir,
            teacher_config,
            allow_partial=args.allow_partial_teacher,
            base_standin=args.base_standin,
            step=args.init_step,
        )
    else:
        # gc_A's config says 10000 steps, but A was trained on to 20000: take the latest.
        init_dir = configs.latest_checkpoint(teacher_config.checkpoint_dir)
        if init_dir is None:
            raise FileNotFoundError(f"no checkpoint under {teacher_config.checkpoint_dir}; pass --init-dir")
    if args.base_standin:
        logger.warning("BASE STAND-IN: starting from the pi0.5 base weights; this run is only a plumbing test")
    else:
        td.check_norm_stats(config, [("A", teacher_config, init_dir)])
    # The trainer must not load weights itself: they are loaded below, one worker at a time.
    config = dataclasses.replace(config, pytorch_weight_path=None)

    from tacguide import velocity as _v

    models = []
    reports = []
    teacher_hash = {}

    def make_model(model_config):
        with td.load_lock():
            model = (MaskedTouchFineTune if masked_finetune else OPSDModel)(model_config)
            if not args.resume:
                logger.info("worker %d: initialising from %s", rank, init_dir)
                missing, unexpected = safetensors.torch.load_model(
                    model, str(pathlib.Path(init_dir) / "model.safetensors"), strict=False
                )
                missing, unexpected = list(missing), list(unexpected)
                if args.base_standin:
                    missing = [name for name in missing if "anytouch2_encoder" not in name]
                if missing or unexpected:
                    raise RuntimeError(f"{init_dir} does not match: missing={missing[:10]}, unexpected={unexpected[:10]}")
        model.configure_opsd(rollout_steps=args.rollout_steps)
        if not args.self_teacher and not masked_finetune:
            device = torch.device(f"cuda:{rank}") if torch.cuda.is_available() else torch.device("cpu")
            with td.load_lock():
                logger.info("worker %d: loading frozen teacher from %s", rank, init_dir)
                # train_loop runs with pi0_pytorch.PI0Pytorch patched to make_model: restore the
                # real class while the teacher is built.
                patched, pi0_pytorch.PI0Pytorch = pi0_pytorch.PI0Pytorch, original_class
                try:
                    teacher = td.load_teacher(teacher_config, init_dir, device, base_standin=args.base_standin)
                finally:
                    pi0_pytorch.PI0Pytorch = patched
            model.attach_frozen_teacher(teacher)
            teacher_hash.setdefault("start", _v.parameter_hash(teacher))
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
            teacher = models[-1].frozen_teacher if models else None
            if teacher is not None and _v.parameter_hash(teacher) != teacher_hash["start"]:
                raise RuntimeError("frozen OPSD teacher changed during training")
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
        "lr": {"peak": args.peak_lr, "warmup": args.warmup_steps, "end": args.end_lr},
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
