"""TacitTouch (arXiv 2611.28697) as a baseline: distil a frozen tactile teacher into a
vision-only pi0.5 on the student's own sampler trajectory.

Port of the objective in PIER-Lab/SimpleTouch scripts/tacittouch/objective.py and
training.py (commit 212506b) onto the openpi_runtime PI0Pytorch. Each step, on a batch
of demonstrations:

  1. One preprocessing call (one set of augmentations) feeds teacher and student.
  2. (query_sampling="per_batch", the default and SimpleTouch's) One query index q ~ U{0, ..., K-1} is drawn per batch (per worker under DDP;
     SimpleTouch broadcasts one index to all FSDP ranks; K = 10, the serving sampler). The student runs its own Euler sampler from fresh noise, without
     gradient, and (x_q, t_q = 1 - q/K) is the point it reaches after q steps.
     query_sampling="per_sample" (the OPSD controls OPSDfromB / BB) instead draws q_i per
     sample, runs the full detached rollout and gathers each sample's x_{q_i}, as opsd.py.
  3. velocity loss: MSE(v_student(x_q, t_q), v_teacher(x_q, t_q)); the teacher sees
     touch, the student does not; no gradient through the teacher or the trajectory.
  4. feature loss: per action-expert layer, MSE between the raw block outputs (before the
     final norm) at the action tokens, averaged over the layers (18 for Gemma-300M).
  5. demonstration loss: the student's ordinary flow-matching loss on the demonstrated
     actions, a separate pass with its own noise, time and augmentation.

  loss = velocity + feature_weight * feature + demonstration_weight * demonstration
  (defaults 1, 0.01, 1 as in SimpleTouch settings.py)

The teacher is kept out of parameters() and state_dict(), so a checkpoint is an ordinary
vision-only pi0.5 checkpoint and is served exactly like gc_B.
"""

from __future__ import annotations

import contextlib
import logging

import torch
import torch.nn.functional as F  # noqa: N812

from openpi.models_pytorch.pi0_pytorch import PI0Pytorch

from . import velocity as _v
from .distill import freeze
from .opsd import DEFAULT_ROLLOUT_STEPS, euler_trajectory, tactile_keys

logger = logging.getLogger("tacguide")

FEATURE_LOSS_WEIGHT = 0.01
DEMONSTRATION_LOSS_WEIGHT = 1.0
QUERY_SAMPLING = ("per_batch", "per_sample")


def action_expert(model):
    return model.paligemma_with_expert.gemma_expert.model


@contextlib.contextmanager
def capture_action_features(model, horizon: int):
    """Collect every action-expert block's output at the last 'horizon' (action) tokens.

    The joint prefix+suffix forward (gemma_pytorch.py, compute_layer_complete) calls a
    layer's submodules one by one and never the layer itself, so a hook on the layer
    would not fire. Block k's output is the input of block k+1's input_layernorm and the
    last block's output is the input of the expert's final norm: pre-hooks on those see
    exactly the raw post-block hidden states that SimpleTouch hooks on its blocks. The
    expert stream carries only suffix tokens, so the teacher's extra tactile prefix
    tokens shift nothing. Hooks are removed on exit, before any backward pass, so
    gradient-checkpoint recomputation cannot append to the list.
    """
    expert = action_expert(model)
    features: list[torch.Tensor] = []

    def grab(_module, args):
        features.append(args[0][:, -horizon:])

    modules = [layer.input_layernorm for layer in list(expert.layers)[1:]] + [expert.norm]
    handles = [module.register_forward_pre_hook(grab) for module in modules]
    try:
        yield features
    finally:
        for handle in handles:
            handle.remove()


def velocity_and_features(model, inputs: _v.ModelInputs, x_t, time, *, collect: bool):
    """predict_velocity plus, if 'collect', the per-layer action-token features."""
    if not collect:
        return _v.predict_velocity(model, inputs, x_t, time), ()
    with capture_action_features(model, model.config.action_horizon) as features:
        velocity = _v.predict_velocity(model, inputs, x_t, time)
    depth = len(action_expert(model).layers)
    if len(features) != depth:
        raise RuntimeError(f"captured {len(features)} action-expert layers, expected {depth}")
    return velocity, tuple(features)


def feature_loss(student_features, teacher_features) -> torch.Tensor:
    """Mean over layers of the per-layer MSE (as objective.py: stack(layer_losses).mean())."""
    if not student_features or len(student_features) != len(teacher_features):
        raise ValueError("teacher and student must expose the same number of action-expert layers")
    losses = []
    for student, teacher in zip(student_features, teacher_features, strict=True):
        if student.shape != teacher.shape:
            raise ValueError(f"action features differ in shape: {tuple(student.shape)} vs {tuple(teacher.shape)}")
        losses.append(F.mse_loss(student.float(), teacher.detach().float().to(student.device)))
    return torch.stack(losses).mean()


class TacitTouchStudent(PI0Pytorch):
    """Vision-only pi0.5 whose forward returns the TacitTouch loss (see the module docstring)."""

    def attach_teacher(
        self,
        teacher: PI0Pytorch,
        *,
        feature_weight: float = FEATURE_LOSS_WEIGHT,
        demonstration_weight: float = DEMONSTRATION_LOSS_WEIGHT,
        rollout_steps: int = DEFAULT_ROLLOUT_STEPS,
        query_sampling: str = "per_batch",
    ) -> "TacitTouchStudent":
        """'query_sampling': "per_batch" (SimpleTouch: one q for the whole batch, rollout
        stopped at q) or "per_sample" (as opsd.py: full detached rollout, q_i per sample)."""
        if teacher is self:
            raise ValueError("TacitTouch needs a separate teacher")
        if tactile_keys(self):
            raise ValueError("the TacitTouch student must be vision-only")
        if (teacher.config.action_horizon, teacher.config.action_dim) != (
            self.config.action_horizon,
            self.config.action_dim,
        ):
            raise ValueError("teacher and student action shapes differ")
        if feature_weight > 0:
            t_expert, s_expert = action_expert(teacher), action_expert(self)
            if len(t_expert.layers) != len(s_expert.layers) or t_expert.config.hidden_size != s_expert.config.hidden_size:
                raise ValueError("teacher and student action experts differ in depth or width")
        for name, value in (("feature_weight", feature_weight), ("demonstration_weight", demonstration_weight)):
            if not float(value) >= 0:
                raise ValueError(f"{name} must be nonnegative")
        if query_sampling not in QUERY_SAMPLING:
            raise ValueError(f"query_sampling must be one of {QUERY_SAMPLING}")
        if int(rollout_steps) < 1:
            raise ValueError("rollout_steps must be positive")
        # Plain dict in __dict__: nn.Module.__setattr__ would register the teacher.
        self.__dict__["_tacittouch"] = {
            "teacher": freeze(teacher),
            "feature_weight": float(feature_weight),
            "demonstration_weight": float(demonstration_weight),
            "rollout_steps": int(rollout_steps),
            "query_sampling": query_sampling,
            "last": {},
        }
        return self

    @property
    def _state(self):
        state = self.__dict__.get("_tacittouch")
        if state is None:
            raise RuntimeError("call attach_teacher() before training the student")
        return state

    @property
    def teacher(self) -> PI0Pytorch:
        return self._state["teacher"]

    def teacher_hash(self) -> str:
        return _v.parameter_hash(self.teacher)

    @property
    def last_terms(self) -> dict[str, float]:
        """The loss terms of the last forward (floats), for logging."""
        return dict(self._state["last"])

    def views(self, observation, *, train: bool):
        """(teacher inputs, student inputs) from one preprocessing call."""
        keys = tuple(self.teacher.config.image_keys)
        processed = _v.preprocess_once(observation, keys, train=train)
        teacher_inputs = _v.full_view(processed, keys)
        if set(self.config.image_keys) <= set(keys) and not set(keys) & set(_v.TACTILE_IMAGE_KEYS):
            student_inputs = _v.full_view(processed, self.config.image_keys)  # vision-only teacher (tests)
        else:
            student_inputs = _v.vision_view(processed, self.config.image_keys)
        _v.assert_no_tactile(student_inputs)
        return teacher_inputs, student_inputs

    def distillation_losses(self, observation, actions, *, noise=None, query_index=None):
        """(velocity loss, feature loss) at one point of the student's detached trajectory."""
        state = self._state
        teacher = state["teacher"]
        collect = state["feature_weight"] > 0
        teacher_inputs, student_inputs = self.views(observation, train=self.training)
        if noise is None:
            noise = self.sample_noise(actions.shape, actions.device)
        if state["query_sampling"] == "per_sample":
            x_q, t_q = self.per_sample_query_points(student_inputs, noise, query_index)
        else:
            x_q, t_q = self.per_batch_query_point(student_inputs, noise, query_index)
        return self._losses_at(teacher, teacher_inputs, student_inputs, x_q, t_q, collect)

    def per_sample_query_points(self, student_inputs, noise, query_index=None):
        """As OPSDModel.forward: the full detached rollout, then each sample's own (x_{q_i}, t_{q_i})."""
        steps = self._state["rollout_steps"]
        bsize = noise.shape[0]
        if query_index is None:
            query_index = torch.randint(0, steps, (bsize,), device=noise.device)
        query_index = torch.as_tensor(query_index, device=noise.device).long().expand(bsize)
        if bool(((query_index < 0) | (query_index >= steps)).any()):
            raise ValueError(f"query_index must be in [0, {steps})")
        points, times = euler_trajectory(self, student_inputs, noise, steps)
        x_q = torch.stack(points[:steps])[query_index, torch.arange(bsize, device=noise.device)].detach()
        t_q = torch.stack(times[:steps])[query_index]
        return x_q, t_q

    def per_batch_query_point(self, student_inputs, noise, query_index=None):
        """SimpleTouch: one q for the batch, the rollout stopped once x_q is reached."""
        steps = self._state["rollout_steps"]
        if query_index is None:
            query_index = int(torch.randint(steps, ()).item())
        query_index = int(query_index)
        if not 0 <= query_index < steps:
            raise ValueError(f"query_index must be in [0, {steps})")
        bsize = noise.shape[0]
        if query_index:
            # The runtime's own sampler loop, stopped once x_q is reached.
            points, times = euler_trajectory(self, student_inputs, noise, steps, stop_after=query_index)
            x_q, t_q = points[query_index].detach(), times[query_index].expand(bsize)
        else:
            x_q, t_q = noise.detach(), torch.ones(bsize, dtype=torch.float32, device=noise.device)
        return x_q, t_q

    def _losses_at(self, teacher, teacher_inputs, student_inputs, x_q, t_q, collect):
        device = next(teacher.parameters()).device
        with torch.no_grad():
            v_teacher, f_teacher = velocity_and_features(
                teacher, teacher_inputs.to(device), x_q.to(device), t_q.to(device), collect=collect
            )
        v_student, f_student = velocity_and_features(self, student_inputs, x_q, t_q, collect=collect)
        velocity = F.mse_loss(v_student.float(), v_teacher.detach().float().to(v_student.device))
        features = feature_loss(f_student, f_teacher) if collect else velocity.new_zeros(())
        return velocity, features

    def forward(self, observation, actions, noise=None, time=None, query_index=None):
        """Scalar loss. 'noise' starts the trajectory; 'time' only enters the demonstration term."""
        state = self._state
        velocity, features = self.distillation_losses(observation, actions, noise=noise, query_index=query_index)
        loss = velocity + state["feature_weight"] * features
        demonstration = velocity.new_zeros(())
        if state["demonstration_weight"] > 0:
            # Separate pass, as SimpleTouch's compute_loss: fresh augmentation, noise and time.
            demonstration = PI0Pytorch.forward(self, _v.vision_observation(observation), actions, time=time).mean()
            loss = loss + state["demonstration_weight"] * demonstration
        state["last"] = {
            "velocity": float(velocity.detach()),
            "feature": float(features.detach()),
            "demonstration": float(demonstration.detach()),
            "loss": float(loss.detach()),
        }
        return loss
