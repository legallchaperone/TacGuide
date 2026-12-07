"""On-policy self-distillation (OPSD): one OpenVTLA model is both teacher and student.

  teacher mode  the model as trained, with its tactile tokens (real touch)
  student mode  the same weights with every tactile image zeroed and masked out of
                attention, so the output cannot depend on touch; this is the policy
                that is deployed and evaluated

Each training step, on a batch of demonstration observations:

  1. Run the student mode's own Euler sampler from noise, without gradient and with
     the same loop as ``PI0Pytorch.sample_actions``, and keep the point x_j it reaches
     after j steps, j ~ U{0, ..., K-1} per sample (K = 10 as in serving). The images
     are the training-augmented ones (crop, rotation, colour), not serving's.
  2. Regress the student-mode velocity at (x_j, t_j) on the teacher-mode velocity at
     the same point, same pixels and same prompt. No gradient flows through the
     teacher side.

The loss has no demonstration term and no feature term. By default the teacher is a
frozen copy of the starting checkpoint (gc_A), attached with ``attach_frozen_teacher``.
With a self-teacher (the shared, trained weights) nothing anchors teacher mode, and on
gc_OPSD (2026-12-04) both modes collapsed together: teacher_fm went from 7e-4 to >10
within 1500 steps while the student-teacher gap stayed small. ``report`` measures the
drift of both modes (their flow-matching loss on the demonstrations).

The tactile encoder only ever feeds teacher mode, so it would receive all-zero
gradients; ``freeze_touch_encoder`` freezes it so weight decay cannot move it either.
"""

from __future__ import annotations

import contextlib
import dataclasses
import logging

import torch
import torch.nn.functional as F  # noqa: N812

from openpi.models_pytorch.pi0_pytorch import PI0Pytorch, make_att_2d_masks

from . import velocity as _v

logger = logging.getLogger("tacguide")

DEFAULT_ROLLOUT_STEPS = 10


def tactile_keys(model) -> tuple[str, ...]:
    """The model's image inputs that carry touch."""
    touch = set(model.config.tactile_image_keys)
    return tuple(key for key in model.config.image_keys if key in touch)


def mask_touch_inputs(inputs: _v.ModelInputs, keys) -> _v.ModelInputs:
    """Student-mode view: tactile pixels zeroed and their tokens masked out of attention."""
    keys = set(keys)
    return _v.ModelInputs(
        images=[(key, torch.zeros_like(image) if key in keys else image) for key, image in inputs.images],
        image_masks={key: torch.zeros_like(mask) if key in keys else mask for key, mask in inputs.image_masks.items()},
        lang_tokens=inputs.lang_tokens,
        lang_masks=inputs.lang_masks,
        state=inputs.state,
    )


def mask_touch_observation(observation, keys):
    """Same as ``mask_touch_inputs`` for an unprocessed ``Observation`` (serving path)."""
    keys = set(keys)
    images = {key: torch.zeros_like(image) if key in keys else image for key, image in observation.images.items()}
    masks = dict(observation.image_masks)
    for key in keys & set(images):
        mask = masks.get(key)
        masks[key] = (
            torch.zeros_like(mask)
            if mask is not None
            else torch.zeros(images[key].shape[0], dtype=torch.bool, device=images[key].device)
        )
    return dataclasses.replace(observation, images=images, image_masks=masks)


def freeze_touch_encoder(model) -> list[str]:
    """Freeze every module that only processes touch. Returns the frozen module names."""
    frozen = []
    for name in ("anytouch2_encoder", "sparsh_encoder"):
        module = getattr(model, name, None)
        if module is not None:
            module.requires_grad_(False)
            frozen.append(name)
    experts = model.paligemma_with_expert
    if getattr(experts, "separate_tactile_encoder", False):
        for name in ("tactile_vision_tower", "tactile_multi_modal_projector"):
            getattr(experts, name).requires_grad_(False)
            frozen.append(f"paligemma_with_expert.{name}")
    return frozen


@contextlib.contextmanager
def _eval_mode(model):
    was_training = model.training
    model.train(False)
    try:
        yield
    finally:
        model.train(was_training)


@contextlib.contextmanager
def _eager_attention(model):
    """``sample_actions`` switches both transformers to eager attention; undo it afterwards."""
    experts = model.paligemma_with_expert
    configs = (experts.paligemma.language_model.config, experts.gemma_expert.model.config)
    before = [getattr(config, "_attn_implementation", None) for config in configs]
    for config in configs:
        config._attn_implementation = "eager"  # noqa: SLF001
    try:
        yield
    finally:
        for config, value in zip(configs, before, strict=True):
            config._attn_implementation = value  # noqa: SLF001


@torch.no_grad()
def euler_trajectory(
    model,
    inputs: _v.ModelInputs,
    noise: torch.Tensor,
    num_steps: int = DEFAULT_ROLLOUT_STEPS,
    stop_after: int | None = None,
):
    """``PI0Pytorch.sample_actions`` on already preprocessed inputs, keeping every point.

    Returns ``(points, times)`` with ``num_steps + 1`` entries each: ``points[k]`` is x
    after k Euler steps (``points[0]`` is the noise, ``points[-1]`` the action chunk)
    and ``times[k]`` the scalar time at which ``points[k]`` sits. The loop, time grid and
    float32 time accumulation are the runtime's, so ``points[-1]`` equals what
    ``sample_actions`` returns for the same inputs and noise.

    ``stop_after=q`` stops once ``points[q]`` exists; the points returned are identical
    to the first q + 1 of the full trajectory (same loop, same time accumulation).
    """
    bsize = noise.shape[0]
    device = noise.device
    with _eval_mode(model), _eager_attention(model):
        prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(
            inputs.images, inputs.image_masks, inputs.lang_tokens, inputs.lang_masks
        )
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        prefix_att_2d_masks_4d = model._prepare_attention_masks_4d(prefix_att_2d_masks)  # noqa: SLF001
        _, past_key_values = model.paligemma_with_expert.forward(
            attention_mask=prefix_att_2d_masks_4d,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
        )
        dt = torch.tensor(-1.0 / num_steps, dtype=torch.float32, device=device)
        x_t = noise
        time = torch.tensor(1.0, dtype=torch.float32, device=device)
        points, times = [x_t], [time.clone()]
        while time >= -dt / 2:
            v_t = model.denoise_step(inputs.state, prefix_pad_masks, past_key_values, x_t, time.expand(bsize))
            x_t = x_t + dt * v_t
            time += dt
            points.append(x_t)
            times.append(time.clone())
            if stop_after is not None and len(points) > stop_after:
                break
    return points, times


class OPSDModel(PI0Pytorch):
    """OpenVTLA whose ``forward`` returns the OPSD loss (see the module docstring).

    The checkpoint is an ordinary OpenVTLA checkpoint. Served as is it is teacher mode;
    served with touch masked (``serve_touch_masked``) it is the student.
    """

    def configure_opsd(self, *, rollout_steps: int = DEFAULT_ROLLOUT_STEPS) -> "OPSDModel":
        if not tactile_keys(self):
            raise ValueError("OPSD needs a model with tactile inputs (an OpenVTLA config)")
        self.__dict__["_opsd"] = {"rollout_steps": int(rollout_steps), "report_batch": None}
        return self

    @property
    def rollout_steps(self) -> int:
        return self.__dict__.get("_opsd", {}).get("rollout_steps", DEFAULT_ROLLOUT_STEPS)

    def views(self, observation, *, train: bool):
        """(teacher-mode inputs, student-mode inputs) from one preprocessing call."""
        keys = tuple(self.config.image_keys)
        processed = _v.preprocess_once(observation, keys, train=train)
        teacher = _v.full_view(processed, keys)
        return teacher, mask_touch_inputs(teacher, tactile_keys(self))

    def attach_frozen_teacher(self, teacher: PI0Pytorch) -> "OPSDModel":
        """Use a frozen model (with touch) as the teacher instead of the shared weights.

        Kept in __dict__ so it is neither a submodule, an optimiser parameter nor saved.
        """
        from .distill import freeze

        self.__dict__["_opsd_teacher"] = freeze(teacher)
        return self

    @property
    def frozen_teacher(self):
        return self.__dict__.get("_opsd_teacher")

    def teacher_velocity(self, inputs, x_t, time):
        """Teacher velocity with touch, no gradient: the frozen teacher if attached,
        otherwise the current shared weights (self-teacher)."""
        teacher = self.frozen_teacher
        if teacher is not None:
            device = next(teacher.parameters()).device
            with torch.no_grad():
                v = _v.predict_velocity(teacher, inputs.to(device), x_t.to(device), time.to(device))
            return v.to(x_t.device).detach()
        with torch.no_grad(), _eval_mode(self):
            return _v.predict_velocity(self, inputs, x_t, time).detach()

    def forward(self, observation, actions, noise=None, time=None, rollout_index=None):
        """Per-element OPSD loss ``[batch, horizon, action_dim]``.

        ``actions`` only fixes the shape (pure OPSD never reads the demonstrated actions).
        ``time`` is ignored: the query times are the sampler's own grid.
        """
        state = self.__dict__.get("_opsd")
        if state is None:
            raise RuntimeError("call configure_opsd() before training")
        if state["report_batch"] is None:
            state["report_batch"] = (observation, actions)
        teacher_inputs, student_inputs = self.views(observation, train=self.training)
        if noise is None:
            noise = self.sample_noise(actions.shape, actions.device)
        steps = self.rollout_steps
        points, times = euler_trajectory(self, student_inputs, noise, steps)
        bsize = noise.shape[0]
        if rollout_index is None:
            rollout_index = torch.randint(0, steps, (bsize,), device=noise.device)
        rollout_index = rollout_index.to(noise.device)
        x_j = torch.stack(points[:steps])[rollout_index, torch.arange(bsize, device=noise.device)]
        t_j = torch.stack(times[:steps])[rollout_index]
        target = self.teacher_velocity(teacher_inputs, x_j, t_j)
        v_student = _v.predict_velocity(self, student_inputs, x_j, t_j)
        return F.mse_loss(v_student, target, reduction="none")

    @torch.no_grad()
    def report(self, seed: int = 0) -> dict[str, float]:
        """Drift and gap on the first training batch, with fixed noise.

        teacher_fm  teacher mode's flow-matching loss on the demonstrations (A ended near 7e-4)
        student_fm  the same for student mode
        gap_demo    student vs teacher velocity on the demonstration path x_t
        gap_rollout student vs teacher velocity on the student's own sampler points
        """
        state = self.__dict__.get("_opsd") or {}
        if state.get("report_batch") is None:
            return {}
        observation, actions = state["report_batch"]
        with _eval_mode(self):
            teacher_inputs, student_inputs = self.views(observation, train=False)
            generator = torch.Generator(device="cpu").manual_seed(seed)
            noise = torch.randn(actions.shape, generator=generator).to(actions.device, torch.float32)
            time = (torch.rand(actions.shape[0], generator=generator) * 0.999 + 0.001).to(actions.device)
            x_t = time[:, None, None] * noise + (1 - time[:, None, None]) * actions
            u_t = noise - actions
            v_teacher = _v.predict_velocity(self, teacher_inputs, x_t, time)
            v_student = _v.predict_velocity(self, student_inputs, x_t, time)
            points, times = euler_trajectory(self, student_inputs, noise, self.rollout_steps)
            gaps = [
                F.mse_loss(
                    _v.predict_velocity(self, student_inputs, x, t.expand(x.shape[0])),
                    _v.predict_velocity(self, teacher_inputs, x, t.expand(x.shape[0])),
                )
                for x, t in zip(points[:-1], times[:-1], strict=True)
            ]
        extra = {}
        if self.frozen_teacher is not None:
            extra["gap_frozen_rollout"] = float(
                torch.stack(
                    [
                        F.mse_loss(
                            _v.predict_velocity(self, student_inputs, x, t.expand(x.shape[0])),
                            self.teacher_velocity(teacher_inputs, x, t.expand(x.shape[0])),
                        )
                        for x, t in zip(points[:-1], times[:-1], strict=True)
                    ]
                ).mean()
            )
        return {
            **extra,
            "teacher_fm": float(F.mse_loss(v_teacher, u_t)),
            "student_fm": float(F.mse_loss(v_student, u_t)),
            "gap_demo": float(F.mse_loss(v_student, v_teacher)),
            "gap_rollout": float(torch.stack(gaps).mean()),
        }


class MaskedTouchFineTune(OPSDModel):
    """<task>_AmaskFT: the OPSD student's inputs (touch zeroed and masked, as in
    ``OPSDModel.views``) trained with the ordinary demonstration flow-matching loss.

    No teacher, no rollout. A control: does plain fine-tuning without touch explain OPSD?
    ``forward`` is ``PI0Pytorch.forward`` (train-mode preprocessing, Beta time, same
    noise convention) except that the tactile inputs are masked after preprocessing.
    """

    def attach_frozen_teacher(self, teacher):
        raise RuntimeError("AmaskFT has no teacher")

    def forward(self, observation, actions, noise=None, time=None, rollout_index=None):
        """Per-element loss ``[batch, horizon, action_dim]``, as ``PI0Pytorch.forward``."""
        state = self.__dict__.get("_opsd")
        if state is not None and state["report_batch"] is None:
            state["report_batch"] = (observation, actions)
        _, student_inputs = self.views(observation, train=True)
        if noise is None:
            noise = self.sample_noise(actions.shape, actions.device)
        if time is None:
            time = self.sample_time(actions.shape[0], actions.device)
        time_expanded = time[:, None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions
        v_t = _v.predict_velocity(self, student_inputs, x_t, time)
        return F.mse_loss(u_t, v_t, reduction="none")


class _MaskedTouchSampler:
    """Replaces ``Policy._sample_actions``: the same sampler with touch masked."""

    def __init__(self, inner, keys):
        self.inner = inner
        self.keys = tuple(keys)

    def __call__(self, device, observation, **kwargs):
        return self.inner(device, mask_touch_observation(observation, self.keys), **kwargs)


def serve_touch_masked(policy):
    """Serve an OpenVTLA policy in student mode: whatever touch the client sends is discarded.

    The client keeps the vision+tactile deploy config (the input transforms expect the
    clips), but the clips are zeroed and masked before they reach the model.
    """
    from .guided import unwrap_policy

    core = unwrap_policy(policy)
    keys = tactile_keys(core._model)  # noqa: SLF001
    if not keys:
        raise ValueError("this policy has no tactile inputs to mask")
    if not isinstance(core._sample_actions, _MaskedTouchSampler):  # noqa: SLF001
        core._sample_actions = _MaskedTouchSampler(core._sample_actions, keys)  # noqa: SLF001
    return policy
