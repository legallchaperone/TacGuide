"""OPSD controls (<task>_AmaskFT, <task>_OPSDfromB, <task>_BB) on tiny CPU models."""

import pytest
import safetensors.torch
import torch
import torch.nn.functional as F  # noqa: N812

from conftest import TACTILE_FIRST_KEYS, VISION_KEYS, build_tiny, make_batch, vision_observation
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch

from tacguide import configs, train_opsd, train_tacittouch, velocity
from tacguide.opsd import MaskedTouchFineTune, euler_trajectory, mask_touch_observation, tactile_keys
from tacguide.tacittouch import TacitTouchStudent

CONTROLS = ("AmaskFT", "OPSDfromB", "BB")


def masked_finetune(seed=11):
    model = build_tiny(TACTILE_FIRST_KEYS, cls=MaskedTouchFineTune, seed=seed)
    return model.configure_opsd()


def touch_altered(observation):
    altered, *_ = make_batch()
    altered.images.update({k: v for k, v in observation.images.items() if k not in velocity.TACTILE_IMAGE_KEYS})
    for key in velocity.TACTILE_IMAGE_KEYS:
        altered.images[key] = torch.rand_like(observation.images[key]) * 2 - 1
    altered.image_masks.update(observation.image_masks)
    return altered


# --- AmaskFT -------------------------------------------------------------------------


def test_amaskft_never_sees_touch():
    model = masked_finetune().eval()
    observation, actions, noise, time = make_batch()
    altered = touch_altered(observation)
    assert not torch.equal(altered.images["left_tactile_0_rgb"], observation.images["left_tactile_0_rgb"])
    with torch.no_grad():
        torch.manual_seed(0)
        loss = model(observation, actions, noise=noise, time=time)
        torch.manual_seed(0)
        loss_altered = model(altered, actions, noise=noise, time=time)
        _, inputs = model.views(observation, train=False)
        _, inputs_altered = model.views(altered, train=False)
        out = euler_trajectory(model, inputs, noise, 10)[0][-1]
        out_altered = euler_trajectory(model, inputs_altered, noise, 10)[0][-1]
    assert torch.equal(loss, loss_altered)
    assert torch.equal(out, out_altered)
    # Same model, touch visible: the output does depend on it, so the check above is not vacuous.
    with torch.no_grad():
        full, _ = model.views(observation, train=False)
        full_altered, _ = model.views(altered, train=False)
        assert not torch.equal(
            velocity.predict_velocity(model, full, noise, time),
            velocity.predict_velocity(model, full_altered, noise, time),
        )


def test_amaskft_loss_is_plain_flow_matching():
    model = masked_finetune().eval()
    observation, actions, noise, time = make_batch()
    with torch.no_grad():
        torch.manual_seed(5)
        loss = model(observation, actions, noise=noise, time=time)
        # The runtime's own flow-matching loss on the touch-masked observation, same seed.
        torch.manual_seed(5)
        reference = PI0Pytorch.forward(model, mask_touch_observation(observation, tactile_keys(model)), actions, noise, time)
    assert loss.shape == actions.shape
    torch.testing.assert_close(loss, reference)
    # By hand: masked inputs, x_t = t * noise + (1 - t) * actions, target noise - actions.
    with torch.no_grad():
        torch.manual_seed(5)
        _, inputs = model.views(observation, train=True)
        t = time[:, None, None]
        v = velocity.predict_velocity(model, inputs, t * noise + (1 - t) * actions, time)
    torch.testing.assert_close(loss, F.mse_loss(noise - actions, v, reduction="none"))
    assert model.frozen_teacher is None
    with pytest.raises(RuntimeError):
        model.attach_frozen_teacher(build_tiny(TACTILE_FIRST_KEYS, seed=1))


def test_amaskft_trains_without_a_teacher():
    model = masked_finetune()
    model.train()
    before = velocity.parameter_hash(model)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    observation, actions, _, _ = make_batch()
    loss = model(observation, actions).mean()
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss) and velocity.parameter_hash(model) != before


# --- OPSDfromB -----------------------------------------------------------------------


def test_opsd_from_b_starts_bit_for_bit_from_b(tmp_path, strong):
    b = build_tiny(VISION_KEYS, seed=21)
    safetensors.torch.save_model(b, str(tmp_path / "model.safetensors"))
    student = build_tiny(VISION_KEYS, cls=TacitTouchStudent, seed=22)
    assert any(not torch.equal(a, s) for a, s in zip(b.state_dict().values(), student.state_dict().values()))
    train_tacittouch.load_student_weights(student, tmp_path)
    b_state, s_state = b.state_dict(), student.state_dict()
    assert set(b_state) == set(s_state)
    for key, value in b_state.items():
        assert s_state[key].dtype == value.dtype and torch.equal(s_state[key], value), key
    student.attach_teacher(strong, feature_weight=0.0, demonstration_weight=0.0)
    assert not {id(p) for p in strong.parameters()} & {id(p) for p in student.parameters()}


def test_opsd_from_b_loss_is_velocity_only(strong, monkeypatch):
    student = build_tiny(VISION_KEYS, cls=TacitTouchStudent, seed=23).eval()
    args = train_tacittouch.parse_args(["gc_OPSDfromB"])
    assert args.query_sampling == "per_sample"
    student.attach_teacher(
        strong,
        feature_weight=args.feature_weight,
        demonstration_weight=args.demonstration_weight,
        query_sampling=args.query_sampling,
    )
    observation, actions, noise, _ = make_batch()

    def no_demonstration(*_args, **_kwargs):
        raise AssertionError("a demonstration pass ran")

    monkeypatch.setattr(PI0Pytorch, "forward", no_demonstration)
    with torch.no_grad():
        loss = student(observation, actions, noise=noise, query_index=3)
        processed = velocity.preprocess_once(observation, TACTILE_FIRST_KEYS, train=False)
        teacher_in = velocity.full_view(processed, TACTILE_FIRST_KEYS)
        student_in = velocity.vision_view(processed, VISION_KEYS)
        points, times = euler_trajectory(student, student_in, noise, 10)
        t_q = times[3].expand(noise.shape[0])
        expected = F.mse_loss(
            velocity.predict_velocity(student, student_in, points[3], t_q),
            velocity.predict_velocity(strong, teacher_in, points[3], t_q),
        )
    torch.testing.assert_close(loss, expected)
    terms = student.last_terms
    assert terms["feature"] == 0.0 and terms["demonstration"] == 0.0 and float(loss) > 0


# --- BB ------------------------------------------------------------------------------


def test_bb_zero_loss_at_init_and_teacher_stays_frozen(weak):
    teacher = build_tiny(VISION_KEYS, seed=31)
    student = build_tiny(VISION_KEYS, cls=TacitTouchStudent, seed=32)
    student.load_state_dict(teacher.state_dict())  # BB: both from <task>_B
    args = train_tacittouch.parse_args(["gc_BB"])
    assert args.query_sampling == "per_sample"
    student.attach_teacher(
        teacher,
        feature_weight=args.feature_weight,
        demonstration_weight=args.demonstration_weight,
        query_sampling=args.query_sampling,
    )
    assert not {id(p) for p in teacher.parameters()} & {id(p) for p in student.parameters()}
    observation, actions, _, _ = make_batch()
    observation = vision_observation(observation)  # BB trains on B's own (vision-only) data
    student.train()
    for q in (0, 4, 9, None, torch.tensor([3, 7])):
        with torch.no_grad():
            assert float(student(observation, actions, query_index=q)) == 0.0
    teacher_hash, student_hash = student.teacher_hash(), velocity.parameter_hash(student)
    # Zero loss means zero gradient: weight decay moves the student anyway.
    optimizer = torch.optim.AdamW(student.parameters(), lr=1e-2, weight_decay=0.1)
    for _ in range(2):
        loss = student(observation, actions)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    assert velocity.parameter_hash(student) != student_hash
    assert student.teacher_hash() == teacher_hash
    assert all(not p.requires_grad and p.grad is None for p in teacher.parameters())
    # Once the student differs, the loss is no longer zero, and still leaves the teacher alone.
    with torch.no_grad():
        assert float(student(observation, actions, query_index=4)) > 0
    assert student.teacher_hash() == teacher_hash


# --- names and recipe ----------------------------------------------------------------


@pytest.mark.parametrize("task", ["gc", "rc"])
def test_control_names_are_task_generic(task):
    amask = configs.parse_name(f"{task}_AmaskFT")
    assert amask.task == task and amask.is_masked_finetune and amask.is_masked_openvtla
    assert not amask.is_opsd and not amask.is_vision_student
    assert configs.run_location(f"{task}_AmaskFT") == (task, "openvtla", f"{task}_AmaskFT")
    for kind, teacher in (("OPSDfromB", "A"), ("BB", "B")):
        experiment = configs.parse_name(f"{task}_{kind}")
        assert experiment.task == task and experiment.kind == kind
        assert experiment.is_vision_opsd and experiment.is_vision_student
        assert not (experiment.is_tacittouch or experiment.is_student or experiment.is_opsd)
        assert configs.VISION_OPSD_TEACHERS[kind] == teacher
        assert configs.run_location(f"{task}_{kind}") == (task, "pi05", f"{task}_{kind}")
    for kind in CONTROLS:
        with pytest.raises(ValueError):
            configs.base_config(f"{task}_{kind}")


def test_existing_names_unchanged():
    expected = {"gc_A": "A", "gc_B": "B", "gc_C": "C", "gc_D_w2": "D", "gc_OPSD": "OPSD", "gc_TT": "TT"}
    for name, kind in expected.items():
        experiment = configs.parse_name(name)
        assert experiment.kind == kind and experiment.task == "gc"
        assert not (experiment.is_masked_finetune or experiment.is_vision_opsd)
    assert configs.parse_name("gc_OPSD").is_masked_openvtla
    assert configs.run_location("gc_TT") == ("gc", "pi05", "gc_TT")
    assert configs.run_location("gc_OPSD") == ("gc", "openvtla", "gc_OPSD")


def recipe(args):
    return {"steps": args.steps, "peak_lr": args.peak_lr, "warmup_steps": args.warmup_steps, "end_lr": args.end_lr}


def test_controls_use_the_opsd_recipe():
    opsd = train_opsd.parse_args(["gc_OPSD"])
    assert recipe(opsd) == configs.OPSD_RECIPE == {"steps": 5000, "peak_lr": 2.5e-5, "warmup_steps": 250, "end_lr": 2.5e-6}
    assert recipe(train_opsd.parse_args(["gc_AmaskFT"])) == recipe(opsd)
    for name in ("gc_OPSDfromB", "gc_BB", "rc_BB"):
        args = train_tacittouch.parse_args([name])
        assert recipe(args) == recipe(opsd)
        assert args.feature_weight == 0.0 and args.demonstration_weight == 0.0
        assert args.query_sampling == "per_sample"
        with pytest.raises(SystemExit):
            train_tacittouch.parse_args([name, "--demonstration-weight", "1"])
    # TacitTouch keeps its own recipe.
    tt = train_tacittouch.parse_args(["gc_TT"])
    assert recipe(tt) == {"steps": 20000, "peak_lr": 5e-5, "warmup_steps": 1000, "end_lr": 5e-6}
    assert (tt.feature_weight, tt.demonstration_weight) == (0.01, 1.0)
    assert tt.query_sampling == "per_batch"
    with pytest.raises(SystemExit):
        train_tacittouch.parse_args(["gc_TT", "--init-dir", "x"])


def test_controls_use_the_opsd_batch_size():
    """Batch size and data come from the base configs, as for gc_OPSD (64)."""
    try:
        opsd = configs.opsd_config("gc_OPSD")
    except Exception as error:  # noqa: BLE001
        pytest.skip(f"training configs cannot be built here: {error}")
    assert opsd.batch_size == 64
    amask = configs.opsd_config("gc_AmaskFT")
    from_b = configs.student_config("gc_OPSDfromB")
    bb = configs.student_config("gc_BB")
    assert amask.batch_size == from_b.batch_size == bb.batch_size == opsd.batch_size
    assert amask.exp_name.endswith("gc_AmaskFT") and from_b.exp_name.endswith("gc_OPSDfromB")
    assert bb.exp_name.endswith("gc_BB")
    # BB never touches the tactile pipeline; OPSDfromB needs it for teacher A.
    assert bb.data == configs.base_config("gc_B").data
    assert from_b.data == configs.student_config("gc_TT").data


# --- query sampling ------------------------------------------------------------------


def test_per_sample_query_points_are_each_samples_own(strong):
    student = build_tiny(VISION_KEYS, cls=TacitTouchStudent, seed=41).eval()
    student.attach_teacher(strong, feature_weight=0.0, demonstration_weight=0.0, query_sampling="per_sample")
    observation, actions, noise, _ = make_batch(batch=4)
    _, student_in = student.views(observation, train=False)
    with torch.no_grad():
        full, times = euler_trajectory(student, student_in, noise, 10)
        q = torch.tensor([0, 3, 7, 9])
        x_q, t_q = student.per_sample_query_points(student_in, noise, q)
        for i, qi in enumerate(q.tolist()):
            assert torch.equal(x_q[i], full[qi][i])
            assert torch.equal(t_q[i], times[qi])
        # Drawn: indices differ within a batch, and each point is still the sample's own x_{q_i}.
        torch.manual_seed(3)
        drawn = torch.randint(0, 10, (4,))
        torch.manual_seed(3)
        x_d, t_d = student.per_sample_query_points(student_in, noise)
        assert len(set(drawn.tolist())) > 1
        for i, qi in enumerate(drawn.tolist()):
            assert torch.equal(x_d[i], full[qi][i]) and torch.equal(t_d[i], times[qi])
        # The loss uses exactly those points.
        expected = F.mse_loss(
            velocity.predict_velocity(student, student_in, x_q, t_q),
            velocity.predict_velocity(strong, velocity.full_view(
                velocity.preprocess_once(observation, TACTILE_FIRST_KEYS, train=False), TACTILE_FIRST_KEYS
            ), x_q, t_q),
        )
        got, _ = student.distillation_losses(observation, actions, noise=noise, query_index=q)
    torch.testing.assert_close(got, expected)
    with pytest.raises(ValueError):
        student.attach_teacher(strong, query_sampling="per_step")


def old_tacittouch_loss(student, observation, actions, noise):
    """The TT objective as it was before query_sampling existed (commit 813175a), by hand."""
    state = student._state
    teacher, steps = state["teacher"], state["rollout_steps"]
    collect = state["feature_weight"] > 0
    teacher_inputs, student_inputs = student.views(observation, train=student.training)
    q = int(torch.randint(steps, ()).item())
    bsize = noise.shape[0]
    if q:
        points, times = euler_trajectory(student, student_inputs, noise, steps, stop_after=q)
        x_q, t_q = points[q].detach(), times[q].expand(bsize)
    else:
        x_q, t_q = noise.detach(), torch.ones(bsize, dtype=torch.float32)
    from tacguide.tacittouch import feature_loss, velocity_and_features

    v_t, f_t = velocity_and_features(teacher, teacher_inputs, x_q, t_q, collect=collect)
    v_s, f_s = velocity_and_features(student, student_inputs, x_q, t_q, collect=collect)
    v = F.mse_loss(v_s.float(), v_t.float())
    loss = v + state["feature_weight"] * feature_loss(f_s, f_t)
    demo = PI0Pytorch.forward(student, vision_observation(observation), actions).mean()
    return loss + state["demonstration_weight"] * demo, q


def test_tt_stays_per_batch_and_bit_identical(strong):
    args = train_tacittouch.parse_args(["gc_TT"])
    student = build_tiny(VISION_KEYS, cls=TacitTouchStudent, seed=42).attach_teacher(
        strong,
        feature_weight=args.feature_weight,
        demonstration_weight=args.demonstration_weight,
        query_sampling=args.query_sampling,
    )
    default = build_tiny(VISION_KEYS, cls=TacitTouchStudent, seed=42).attach_teacher(strong)
    assert student._state["query_sampling"] == default._state["query_sampling"] == "per_batch"
    observation, actions, noise, _ = make_batch()
    seen = set()
    for mode in ("eval", "train"):
        student.train(mode == "train")
        for seed in range(6):
            with torch.no_grad():
                torch.manual_seed(seed)
                loss = student(observation, actions, noise=noise)
                torch.manual_seed(seed)
                expected, q = old_tacittouch_loss(student, observation, actions, noise)
            seen.add(q)
            assert torch.equal(loss, expected), (mode, seed, q)
    assert len(seen) > 1
