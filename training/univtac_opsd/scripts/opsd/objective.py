"""OPSD velocity loss on SimpleTouch's Pi0 (vision-only student, frozen tactile teacher).

Same as SimpleTouch's ``scripts.tacittouch.objective.distillation_losses`` with
``collect_features=False``, except for how the query step is drawn:

  per_batch   one q ~ U{0..K-1} for the batch (SimpleTouch; delegated to their code)
  per_sample  q_i ~ U{0..K-1} for every sample, as in TacGuide's opsd.py: the
              student's detached Euler sampler runs to max_i q_i, each sample takes
              its own x_{q_i}, t_{q_i} = 1 - q_i/K, and the teacher and student
              velocities are compared there.

Each rank draws its own q_i. Under FSDP every rank must run the same number of
forward passes (parameter all-gathers are collectives), so the rollout length,
max_i q_i, is all-reduced to its maximum over ranks; the extra Euler steps a rank
may run are discarded and do not change any x_{q_i}.
"""

from __future__ import annotations

import dataclasses

import torch
import torch.nn.functional as F  # noqa: N812

from rlinf.models.embodiment.openpi_pytorch.pi0_model import model
from scripts.tacittouch.objective import (
    _action_context,
    _predict_at_query,
    distillation_losses,
    vision_observation,
)


def _check_pair(student, teacher, num_steps: int) -> None:
    if student is teacher or student.tactile_expert_enabled or not teacher.tactile_expert_enabled:
        raise ValueError("OPSD requires a visual student and a separate tactile teacher")
    if (student.action_horizon, student.action_dim) != (teacher.action_horizon, teacher.action_dim):
        raise ValueError("Teacher and student action shapes differ")
    if type(num_steps) is not int or num_steps < 1:
        raise ValueError("num_steps must be a positive integer")


def shared_views(student, observation):
    """(teacher observation, student observation) after one training augmentation.

    Same steps as SimpleTouch's distillation_losses, so both modes see equal pixels.
    """
    visual = vision_observation(observation)
    teacher_observation = dataclasses.replace(
        visual, tactile_images=observation.tactile_images, tactile_masks=observation.tactile_masks
    )
    teacher_observation = model.preprocess_observation(teacher_observation, train=True)
    teacher_observation = model._observation_to_dtype(teacher_observation, student.embed_dtype)  # noqa: SLF001
    return teacher_observation, vision_observation(teacher_observation)


@torch.no_grad()
def student_trajectory(student, visual, noise: torch.Tensor, num_steps: int, stop_after: int):
    """Points x_0 (= noise) .. x_stop_after of the student's Euler sampler, no gradient.

    The loop is SimpleTouch's (time 1 + k*dt as a Python float, state kept in float32).
    """
    dt = -1.0 / num_steps
    batch_size = noise.shape[0]
    state = noise.detach()
    points = [state]
    if stop_after:
        cache, mask = _action_context(student, visual)
        for step in range(stop_after):
            time = noise.new_full((batch_size,), 1.0 + step * dt)
            suffix = student.run_suffix(visual, state, time, cache, mask)
            state = state + dt * student.velocity_from_suffix(suffix).float()
            points.append(state)
    return points


def query_times(query_index: torch.Tensor, num_steps: int, like: torch.Tensor) -> torch.Tensor:
    """t_q = 1 + q * (-1/K), computed in Python floats exactly as the sampler does."""
    dt = -1.0 / num_steps
    return torch.tensor([1.0 + int(q) * dt for q in query_index.tolist()], dtype=like.dtype, device=like.device)


def query_points(student, visual, noise: torch.Tensor, num_steps: int, query_index: torch.Tensor):
    """(x_{q_i}, t_{q_i}) for every sample i of the student's own detached Euler sampler."""
    stop_after = int(query_index.max())
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        longest = torch.tensor(stop_after, dtype=torch.long, device=noise.device)
        torch.distributed.all_reduce(longest, op=torch.distributed.ReduceOp.MAX)
        stop_after = int(longest.item())
    points = student_trajectory(student, visual, noise, num_steps, stop_after)
    rows = torch.arange(noise.shape[0])
    query_state = torch.stack(points)[query_index.cpu(), rows].detach()
    return query_state, query_times(query_index, num_steps, noise)


def opsd_velocity_loss(
    student,
    teacher,
    observation,
    *,
    num_steps: int,
    query_mode: str = "per_sample",
    noise: torch.Tensor | None = None,
    query_index=None,
    generator: torch.Generator | None = None,
    reduction: str = "mean",
) -> torch.Tensor:
    """MSE between student and frozen-teacher velocity at the student's own sampler points.

    per_batch: ``query_index`` is an int (or None); delegates to SimpleTouch.
    per_sample: ``query_index`` is a [B] integer tensor (or None).
    reduction: 'mean' (the training loss) or 'none' ([B], each sample's mean over horizon
    and action dimensions; per_sample only). The mean of 'none' is 'mean'.
    """
    if reduction not in ("mean", "none"):
        raise ValueError(f"unknown reduction {reduction!r}")
    if query_mode == "per_batch":
        if reduction != "mean":
            raise ValueError("per_batch supports only reduction='mean'")
        loss, _ = distillation_losses(
            student, teacher, observation, num_steps=num_steps, collect_features=False,
            noise=noise, query_index=query_index,
        )
        return loss
    if query_mode != "per_sample":
        raise ValueError(f"unknown query_mode {query_mode!r}")
    _check_pair(student, teacher, num_steps)
    teacher_observation, visual = shared_views(student, observation)
    batch_size = visual.state.shape[0]
    device = visual.state.device
    action_shape = (batch_size, student.action_horizon, student.action_dim)
    if noise is None:
        noise = torch.randn(action_shape, device=device, dtype=torch.float32)
    elif tuple(noise.shape) != action_shape:
        raise ValueError(f"Expected noise shape {action_shape}, got {tuple(noise.shape)}")
    else:
        noise = noise.to(device=device, dtype=torch.float32)
    if query_index is None:
        query_index = torch.randint(num_steps, (batch_size,), generator=generator)
    query_index = torch.as_tensor(query_index, dtype=torch.long).cpu()
    if query_index.shape != (batch_size,) or query_index.min() < 0 or query_index.max() >= num_steps:
        raise ValueError(f"query_index must be [{batch_size}] integers in [0, {num_steps})")

    query_state, query_time = query_points(student, visual, noise, num_steps, query_index)
    with torch.no_grad():
        teacher_velocity, _ = _predict_at_query(
            teacher, teacher_observation, query_state, query_time, collect_features=False
        )
    student_velocity, _ = _predict_at_query(student, visual, query_state, query_time, collect_features=False)
    if student_velocity.shape != teacher_velocity.shape or tuple(student_velocity.shape) != action_shape:
        raise ValueError("Velocity matching requires full, aligned action tensors")
    if reduction == "none":
        squared = F.mse_loss(student_velocity.float(), teacher_velocity.detach().float(), reduction="none")
        return squared.mean(dim=(1, 2))
    return F.mse_loss(student_velocity.float(), teacher_velocity.detach().float())
