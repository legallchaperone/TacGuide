"""OPSD student and SFT worker: SimpleTouch's TacitTouch classes with the OPSD loss.

The student is SimpleTouch's native vision-only Pi0, loaded by the normal SFT
model provider from actor.model.model_path, which points at the teacher's own
weights with the tactile parts removed (init_from_teacher.py). The teacher is
loaded, frozen and kept out of the module tree by TacitTouch's code, so the
student's parameters, optimiser state and checkpoints are those of a native
vision-only SimpleTouch/TacitTouch student.
"""

from __future__ import annotations

import copy
import os
from typing import Any

import torch
from omegaconf import open_dict, read_write

from rlinf.workers.sft.fsdp_vla_sft_worker import FSDPVlaSftWorker
from scripts.opsd.objective import opsd_velocity_loss
from scripts.opsd.settings import OPSDSettings
from scripts.tacittouch.training import TacitTouchActionModel, TacitTouchSftWorker, load_frozen_teacher


def teacher_loading_config(config, settings: OPSDSettings):
    """config with data.norm_stats_path replaced by the teacher's own bundled file.

    SimpleTouch's checkpoint loader rejects any statistics file whose SHA-256 differs
    from the one bundled with the checkpoint. A round's derived file (aggregate.py) has
    the same statistics but another episode list, hence another hash; the data loader
    needs that one, the teacher its own. validate_training_config has already checked
    that the statistics themselves are equal.
    """
    teacher_config = copy.deepcopy(config)
    with read_write(teacher_config):
        teacher_config.data.norm_stats_path = str(settings.teacher_norm_stats)
    return teacher_config


def current_touch_data_config(config):
    """The config the data loader is built from, as in TacitTouchSftWorker.build_dataloader.

    A copy with the tactile expert switched on, used for dataset I/O only (the teacher
    needs the current touch images); the student's own config stays vision-only.
    """
    data_config = copy.deepcopy(config)
    with open_dict(data_config):
        data_config.actor.model.openpi.tactile_expert_enabled = True
        data_config.actor.model.openpi.tactile_encoder_path = OPSDSettings.from_config(config).tactile_encoder_path
    return data_config


def preflight(config) -> dict:
    """What a launch would train on, checked on the CPU: no Ray, no GPU, no model.

    Builds SimpleTouch's real loader for rank 0 of 1 (dataset checks, statistics check,
    transform, tokenizer, collate) and passes a shuffled batch plus the first and the last
    frame of the dataset through it. In a round the last frame belongs to a rollout.
    """
    from rlinf.data.datasets.openpi_pytorch.univtac import build_univtac_sft_dataloader, collate_univtac_sft_items
    from rlinf.models.embodiment.openpi_pytorch.sft_action_model import OpenPiPytorchSFTActionModel

    data_config = current_touch_data_config(config)
    with open_dict(data_config):
        data_config.data.num_workers = 0
    loader, _ = build_univtac_sft_dataloader(data_config, 1, 0, config.data.train_data_paths, False)
    dataset = loader._torch_loader.dataset  # noqa: SLF001
    ends = collate_univtac_sft_items([dataset[0], dataset[len(dataset) - 1]])
    report = {}
    for name, batch in (("shuffled_batch", next(iter(loader))), ("first_and_last_frame", ends)):
        observation, actions, _mask = OpenPiPytorchSFTActionModel._unpack_sft_batch(batch)  # noqa: SLF001
        if not observation.tactile_images:
            raise RuntimeError("The loader returned no tactile images; the teacher would be labelling without touch")
        report[name] = {
            "images": {key: "x".join(map(str, value.shape)) for key, value in observation.images.items()},
            "tactile_images": {key: "x".join(map(str, value.shape)) for key, value in observation.tactile_images.items()},
            "state": "x".join(map(str, observation.state.shape)),
            "actions": "x".join(map(str, actions.shape)),
        }
    experiment = os.path.join(str(config.runner.logger.log_path), str(config.runner.logger.experiment_name))
    report.update(
        frames=len(dataset),
        micro_batches_per_epoch_on_one_gpu=len(loader),
        data_root=str(config.data.train_data_paths),
        norm_stats=str(config.data.norm_stats_path),
        episodes=[int(config.data.episode_start), int(config.data.episode_end)],
        student_init=str(config.actor.model.model_path),
        teacher=str(config.actor.model.tacittouch.teacher_checkpoint),
        query_mode=str(config.actor.model.opsd.query_mode),
        lr=float(config.actor.optim.lr),
        lr_scheduler=str(config.actor.optim.lr_scheduler),
        lr_warmup_steps=int(config.actor.optim.lr_warmup_steps),
        max_steps=int(config.runner.max_steps),
        save_interval=int(config.runner.save_interval),
        micro_batch_size=int(config.actor.micro_batch_size),
        gradient_checkpointing=bool(config.actor.fsdp_config.gradient_checkpointing),
        checkpoints=os.path.join(experiment, "checkpoints"),
    )
    return report


class OPSDActionModel(TacitTouchActionModel):
    """Velocity-only distillation; state dict identical to native vision-only SFT."""

    def sft_forward(self, data: Any) -> dict[str, torch.Tensor]:
        observation, _actions, _mask = self._unpack_sft_batch(data)
        observation = self._observation_to_device(observation)
        loss = opsd_velocity_loss(
            self.model,
            self._teacher,
            observation,
            num_steps=self.num_steps,
            query_mode=self.settings.query_mode,
        )
        return {"loss": loss, "action_distillation_loss": loss.detach()}


class OPSDSftWorker(TacitTouchSftWorker):
    """TacitTouch's worker (current-touch loader, frozen teacher) with the OPSD model."""

    def model_provider_func(self):
        # TacitTouch's provider, except that the teacher is loaded with its own statistics file.
        settings = OPSDSettings.from_config(self.cfg)
        base = FSDPVlaSftWorker.model_provider_func(self)
        teacher = load_frozen_teacher(
            teacher_loading_config(self.cfg, settings), settings, device=f"cuda:{self.device}"
        )
        return OPSDActionModel(
            base.model,
            teacher,
            settings,
            num_steps=base.num_steps,
            action_env_dim=base.action_env_dim,
        )
