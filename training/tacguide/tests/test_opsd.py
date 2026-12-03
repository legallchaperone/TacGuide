"""OPSD checks on tiny CPU models (tactile images go through the shared image encoder here)."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F  # noqa: N812

from conftest import ACTION_DIM, HORIZON, TACTILE_FIRST_KEYS, build_tiny, make_batch
from tacguide import velocity
from tacguide.opsd import (
    OPSDModel,
    euler_trajectory,
    freeze_touch_encoder,
    mask_touch_observation,
    serve_touch_masked,
    tactile_keys,
)

TOUCH = ("left_tactile_0_rgb", "right_tactile_0_rgb")
STEPS = 4


@pytest.fixture
def model():
    return build_tiny(TACTILE_FIRST_KEYS, cls=OPSDModel, seed=7).configure_opsd(rollout_steps=STEPS).eval()


def with_touch(observation, fill):
    images = dict(observation.images)
    for key in TOUCH:
        images[key] = fill(images[key])
    return type(observation)(
        images=images,
        image_masks=dict(observation.image_masks),
        state=observation.state,
        tokenized_prompt=observation.tokenized_prompt,
        tokenized_prompt_mask=observation.tokenized_prompt_mask,
    )


def test_tactile_keys(model):
    assert tactile_keys(model) == TOUCH


def test_student_mode_cannot_see_touch(model):
    """Real, zero and random touch give the same student-mode velocity; teacher mode differs."""
    observation, _, noise, time = make_batch()
    variants = [
        observation,
        with_touch(observation, torch.zeros_like),
        with_touch(observation, lambda x: torch.rand_like(x) * 2 - 1),
    ]
    student, teacher = [], []
    with torch.no_grad():
        for variant in variants:
            t_view, s_view = model.views(variant, train=False)
            student.append(velocity.predict_velocity(model, s_view, noise, time))
            teacher.append(velocity.predict_velocity(model, t_view, noise, time))
    assert torch.equal(student[0], student[1]) and torch.equal(student[0], student[2])
    assert not torch.allclose(teacher[0], teacher[1])
    assert not torch.allclose(student[0], teacher[0])


def test_trajectory_ends_where_sample_actions_does(model):
    """The student's training rollout is the deployed sampler, step for step."""
    observation, _, noise, _ = make_batch()
    masked = mask_touch_observation(observation, TOUCH)
    deployed = model.sample_actions("cpu", masked, noise=noise, num_steps=STEPS)
    _, s_view = model.views(observation, train=False)
    points, times = euler_trajectory(model, s_view, noise, STEPS)
    assert len(points) == STEPS + 1 and torch.equal(points[0], noise)
    assert torch.equal(points[-1], deployed)
    assert np.allclose([float(t) for t in times], np.linspace(1.0, 0.0, STEPS + 1), atol=1e-6)
    # Unmasked sampling is a different policy.
    assert not torch.allclose(model.sample_actions("cpu", observation, noise=noise, num_steps=STEPS), deployed)


def test_loss_is_student_velocity_against_teacher_velocity_on_student_points(model):
    observation, actions, noise, _ = make_batch()
    index = torch.tensor([0, STEPS - 1])
    with torch.no_grad():
        loss = model(observation, actions, noise=noise, rollout_index=index)
        t_view, s_view = model.views(observation, train=False)
        points, times = euler_trajectory(model, s_view, noise, STEPS)
        x_j = torch.stack([points[0][0], points[STEPS - 1][1]])
        t_j = torch.stack([times[0], times[STEPS - 1]])
        expected = F.mse_loss(
            velocity.predict_velocity(model, s_view, x_j, t_j),
            velocity.predict_velocity(model, t_view, x_j, t_j),
            reduction="none",
        )
    assert loss.shape == (2, HORIZON, ACTION_DIM)
    assert torch.allclose(loss, expected, atol=1e-6)
    # Demonstrated actions never enter the pure OPSD loss.
    with torch.no_grad():
        other = model(observation, torch.randn_like(actions), noise=noise, rollout_index=index)
    assert torch.equal(loss, other)


def test_gradient_flows_only_through_student_mode(model):
    """d loss / d theta equals the gradient of || v_student - stopgrad(v_teacher) ||^2."""
    observation, actions, noise, _ = make_batch()
    index = torch.tensor([1, 2])
    model.zero_grad(set_to_none=True)
    model(observation, actions, noise=noise, rollout_index=index).mean().backward()
    got = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}

    model.zero_grad(set_to_none=True)
    t_view, s_view = model.views(observation, train=False)
    points, times = euler_trajectory(model, s_view, noise, STEPS)
    x_j = torch.stack([points[1][0], points[2][1]])
    t_j = torch.stack([times[1], times[2]])
    with torch.no_grad():
        target = velocity.predict_velocity(model, t_view, x_j, t_j)
    F.mse_loss(velocity.predict_velocity(model, s_view, x_j, t_j), target).backward()
    want = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)

    assert got.keys() == want.keys() and got
    for name in got:
        assert torch.allclose(got[name], want[name], atol=1e-6, rtol=1e-4), name


def test_ten_training_steps_update_the_model():
    learner = build_tiny(TACTILE_FIRST_KEYS, cls=OPSDModel, seed=8).configure_opsd(rollout_steps=STEPS)
    learner.train()
    learner.gradient_checkpointing_enable()
    optimizer = torch.optim.AdamW(learner.parameters(), lr=1e-3)
    before = velocity.parameter_hash(learner)
    losses = []
    for step in range(10):
        observation, actions, _, _ = make_batch(seed=200 + step)
        loss = learner(observation, actions).mean()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        losses.append(float(loss))
    assert all(np.isfinite(losses))
    assert velocity.parameter_hash(learner) != before
    assert learner.training  # the rollout and teacher passes restore train mode
    report = learner.report()
    assert set(report) == {"teacher_fm", "student_fm", "gap_demo", "gap_rollout"}
    assert all(np.isfinite(list(report.values())))


def test_freeze_touch_encoder_freezes_only_touch_modules(model):
    model.anytouch2_encoder = torch.nn.Linear(2, 2)
    try:
        assert freeze_touch_encoder(model) == ["anytouch2_encoder"]
        assert not any(p.requires_grad for p in model.anytouch2_encoder.parameters())
        vision = model.paligemma_with_expert.paligemma.model.vision_tower
        assert all(p.requires_grad for p in vision.parameters())
    finally:
        del model.anytouch2_encoder


def test_served_student_discards_client_touch(model):
    """The served path: a real openpi Policy, raw client observation in, actions out."""
    from test_guided import _policy, _raw_observation, _strong_inputs

    obs = _raw_observation()
    noise = np.random.default_rng(3).standard_normal((HORIZON, ACTION_DIM)).astype(np.float32)
    teacher = _policy(model, _strong_inputs).infer(obs, noise=noise)["actions"]
    served = serve_touch_masked(_policy(model, _strong_inputs))
    student = served.infer(obs, noise=noise)["actions"]
    blank = {**obs, "observation/left_tactile_image": np.zeros_like(obs["observation/left_tactile_image"]),
             "observation/right_tactile_image": np.full_like(obs["observation/right_tactile_image"], 255)}
    assert np.array_equal(served.infer(blank, noise=noise)["actions"], student)
    assert not np.allclose(student, teacher)
    serve_touch_masked(served)  # wrapping twice is harmless
    assert np.array_equal(served.infer(obs, noise=noise)["actions"], student)


def test_opsd_experiment_name():
    from tacguide import configs

    experiment = configs.parse_name("gc_OPSD")
    assert experiment.is_opsd and not experiment.is_student and experiment.task == "gc"
    assert configs.run_location("gc_OPSD") == ("gc", "openvtla", "gc_OPSD")
