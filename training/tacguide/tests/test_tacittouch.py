"""TacitTouch baseline (tacguide/tacittouch.py) on tiny CPU models."""

import pytest
import torch
import torch.nn.functional as F  # noqa: N812

from conftest import TACTILE_FIRST_KEYS, VISION_KEYS, build_tiny, make_batch, vision_observation
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch

from tacguide import configs, velocity
from tacguide.opsd import euler_trajectory
from tacguide.tacittouch import TacitTouchStudent, action_expert, velocity_and_features


def make_student(teacher, seed=3, **kwargs):
    return build_tiny(VISION_KEYS, cls=TacitTouchStudent, seed=seed).attach_teacher(teacher, **kwargs)


def final_velocity_from_features(model, inputs, x_t, time, features):
    """Velocity rebuilt from the last captured feature: final norm, then action_out_proj."""
    _, _, _, adarms_cond = model.embed_suffix(inputs.state, x_t, time)
    normed, _ = action_expert(model).norm(features[-1], cond=adarms_cond)
    return model.action_out_proj(normed.float())


def test_features_are_the_raw_block_outputs(strong):
    observation, _, noise, time = make_batch()
    processed = velocity.preprocess_once(observation, TACTILE_FIRST_KEYS, train=False)
    inputs = velocity.full_view(processed, TACTILE_FIRST_KEYS)
    with torch.no_grad():
        v, features = velocity_and_features(strong, inputs, noise, time, collect=True)
        plain = velocity.predict_velocity(strong, inputs, noise, time)
        rebuilt = final_velocity_from_features(strong, inputs, noise, time, features)
    depth = len(action_expert(strong).layers)
    assert len(features) == depth
    assert all(f.shape == (noise.shape[0], noise.shape[1], action_expert(strong).config.hidden_size) for f in features)
    assert not torch.equal(features[0], features[-1])
    assert torch.equal(v, plain)  # the hooks do not change the forward
    torch.testing.assert_close(rebuilt, v)
    assert not any(m._forward_pre_hooks for m in action_expert(strong).modules())


def test_loss_terms_match_hand_computation(strong):
    student = make_student(strong).eval()
    observation, actions, noise, _ = make_batch()
    q = 3
    with torch.no_grad():
        velocity_loss, feature = student.distillation_losses(observation, actions, noise=noise, query_index=q)
        # By hand: shared view, student trajectory point q, both models at (x_q, t_q).
        processed = velocity.preprocess_once(observation, TACTILE_FIRST_KEYS, train=False)
        teacher_in = velocity.full_view(processed, TACTILE_FIRST_KEYS)
        student_in = velocity.vision_view(processed, VISION_KEYS)
        points, times = euler_trajectory(student, student_in, noise, 10)
        x_q, t_q = points[q], times[q].expand(noise.shape[0])
        torch.testing.assert_close(t_q, torch.full_like(t_q, 0.7))
        v_t, f_t = velocity_and_features(strong, teacher_in, x_q, t_q, collect=True)
        v_s, f_s = velocity_and_features(student, student_in, x_q, t_q, collect=True)
        expected_v = ((v_s - v_t) ** 2).mean()
        expected_f = torch.stack([((a - b) ** 2).mean() for a, b in zip(f_s, f_t, strict=True)]).mean()
    torch.testing.assert_close(velocity_loss, expected_v)
    torch.testing.assert_close(feature, expected_f)
    assert float(velocity_loss) > 0 and float(feature) > 0

    # q = 0 queries at the noise itself, t = 1.
    with torch.no_grad():
        v0, _ = student.distillation_losses(observation, actions, noise=noise, query_index=0)
        v_t0 = velocity.predict_velocity(strong, teacher_in, noise, torch.ones(2))
        v_s0 = velocity.predict_velocity(student, student_in, noise, torch.ones(2))
    torch.testing.assert_close(v0, F.mse_loss(v_s0, v_t0))

    # Total = velocity + 0.01 * feature + 1 * demonstration. In eval mode with noise and q
    # given, the distillation part draws no random numbers, so reseeding reproduces the
    # demonstration pass (its own augmentation, noise and time) by hand.
    torch.manual_seed(21)
    with torch.no_grad():
        loss = student(observation, actions, noise=noise, query_index=q)
        torch.manual_seed(21)
        demo = PI0Pytorch.forward(student, vision_observation(observation), actions).mean()
    assert float(demo) > 0
    torch.testing.assert_close(loss, expected_v + 0.01 * expected_f + demo)
    assert student.last_terms["demonstration"] == pytest.approx(float(demo))


def test_zero_loss_when_student_equals_a_vision_teacher(weak):
    """Shared augmentation, shared (x_q, t_q), aligned action tokens: train mode, all random."""
    student = make_student(weak, seed=4, demonstration_weight=0.0)
    student.load_state_dict(weak.state_dict())
    student.train()
    observation, actions, _, _ = make_batch()
    observation = vision_observation(observation)
    for q in (0, 5):
        with torch.no_grad():
            v, f = student.distillation_losses(observation, actions, query_index=q)
        assert float(v) == 0.0 and float(f) == 0.0


def test_teacher_frozen_and_out_of_the_student(strong):
    learner = make_student(strong, seed=6)
    plain = build_tiny(VISION_KEYS, seed=5)
    assert set(learner.state_dict()) == set(plain.state_dict())
    assert not {id(p) for p in strong.parameters()} & {id(p) for p in learner.parameters()}
    learner.train()
    learner.gradient_checkpointing_enable()
    optimizer = torch.optim.AdamW(learner.parameters(), lr=1e-3)
    teacher_hash, student_hash = learner.teacher_hash(), velocity.parameter_hash(learner)
    for step in range(3):
        observation, actions, _, _ = make_batch(seed=100 + step)
        loss = learner(observation, actions)
        assert loss.ndim == 0 and torch.isfinite(loss)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    assert learner.teacher_hash() == teacher_hash
    assert velocity.parameter_hash(learner) != student_hash
    assert all(p.grad is None and not p.requires_grad for p in strong.parameters())
    assert not strong.training


def test_feature_gradient_under_checkpointing(strong):
    """The feature loss alone reaches the student's expert, with and without recomputation."""
    observation, actions, noise, _ = make_batch()
    grads = []
    for checkpointing in (False, True):
        student = make_student(strong, seed=7)
        student.train()
        if checkpointing:
            student.gradient_checkpointing_enable()
        torch.manual_seed(0)
        _, feature = student.distillation_losses(observation, actions, noise=noise, query_index=2)
        feature.backward()
        grad = action_expert(student).layers[0].mlp.up_proj.weight.grad
        assert grad is not None and float(grad.abs().sum()) > 0
        grads.append(grad)
    torch.testing.assert_close(grads[0], grads[1])


def test_student_never_sees_touch(strong):
    student = make_student(strong).eval()
    observation, actions, noise, _ = make_batch()
    altered, *_ = make_batch()
    for key in velocity.TACTILE_IMAGE_KEYS:
        altered.images[key] = torch.zeros_like(altered.images[key])
    _, student_in = student.views(observation, train=False)
    assert not any("tactile" in key for key in student_in.image_keys)
    with torch.no_grad():
        points, times = euler_trajectory(student, student_in, noise, 10)
        _, altered_in = student.views(altered, train=False)
        altered_points, _ = euler_trajectory(student, altered_in, noise, 10)
        assert torch.equal(points[-1], altered_points[-1])
        # Only the target (the teacher) depends on touch.
        assert not torch.equal(
            student.distillation_losses(observation, actions, noise=noise, query_index=4)[0],
            student.distillation_losses(altered, actions, noise=noise, query_index=4)[0],
        )


def test_names_are_task_generic():
    for name in ("gc_TT", "rc_TT"):
        experiment = configs.parse_name(name)
        assert experiment.is_tacittouch and experiment.is_vision_student and not experiment.is_student
        assert configs.run_location(name) == (experiment.task, "pi05", name)
    with pytest.raises(ValueError):
        configs.base_config("gc_TT")


def test_early_stop_trajectory_is_a_prefix(strong):
    student = make_student(strong).eval()
    observation, _, noise, _ = make_batch()
    _, student_in = student.views(observation, train=False)
    with torch.no_grad():
        full, full_times = euler_trajectory(student, student_in, noise, 10)
        for q in (1, 4, 9):
            short, short_times = euler_trajectory(student, student_in, noise, 10, stop_after=q)
            assert len(short) == q + 1
            for a, b in zip(short, full[: q + 1], strict=True):
                assert torch.equal(a, b)
            for a, b in zip(short_times, full_times[: q + 1], strict=True):
                assert torch.equal(a, b)
