"""OPSD student and SFT worker: SimpleTouch's TacitTouch classes with the OPSD loss.

The student is SimpleTouch's native vision-only Pi0, loaded by the normal SFT
model provider from actor.model.model_path, which points at the teacher's own
weights with the tactile parts removed (init_from_teacher.py). The teacher is
loaded, frozen and kept out of the module tree by TacitTouch's code, so the
student's parameters, optimiser state and checkpoints are those of a native
vision-only SimpleTouch/TacitTouch student.
"""

from __future__ import annotations

from typing import Any

import torch

from scripts.opsd.objective import opsd_velocity_loss
from scripts.opsd.settings import OPSDSettings
from scripts.tacittouch.training import TacitTouchActionModel, TacitTouchSftWorker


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
        settings = OPSDSettings.from_config(self.cfg)
        tacittouch = super().model_provider_func()
        return OPSDActionModel(
            tacittouch.model,
            tacittouch._teacher,  # noqa: SLF001
            settings,
            num_steps=tacittouch.num_steps,
            action_env_dim=tacittouch.action_env_dim,
        )
