"""OPSD on SimpleTouch: CPU tests on real SimpleTouch Pi0 code shrunk to tiny sizes.

Shrinking: gemma.get_config returns 2-layer configs (same head geometry for all
three experts, as SimpleTouch requires), SigLIP is the 'mu/14' variant, and the T3
encoder (a 300M-parameter download) is a small linear stub with the same output
shape. Everything else - Pi0, the tactile expert, prefix/suffix passes, the
TacitTouch objective, checkpoint and evaluator helpers - is SimpleTouch's code.
"""

from __future__ import annotations

import copy
import dataclasses
import importlib.util

import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

from rlinf.models.embodiment.openpi_pytorch.pi0_model import gemma, siglip
from rlinf.models.embodiment.openpi_pytorch.pi0_model import pi0 as pi0_module
from rlinf.models.embodiment.openpi_pytorch.pi0_model.pi0_config import Pi0Config
from rlinf.models.embodiment.openpi_pytorch.pi0_model.t3_tactile_encoder import (
    T3_LARGE_WIDTH,
    T3_TOKENS_PER_SENSOR,
)
from scripts.opsd import objective
from scripts.opsd.init_from_teacher import expected_shapes, strip_tactile, vision_config, write_student_init
from scripts.opsd.settings import OPSDSettings
from scripts.tacittouch.objective import _predict_at_query, distillation_losses

HORIZON = 4
PROFILE = "univtac_task_rgb_train_ep0_49_r256_cc224_v1"
TINY = {
    "gemma_2b": gemma.Config(width=16, depth=2, mlp_dim=32, num_heads=2, num_kv_heads=1, head_dim=8),
    "gemma_300m": gemma.Config(width=8, depth=2, mlp_dim=16, num_heads=2, num_kv_heads=1, head_dim=8),
}


class StubT3(nn.Module):
    """Same interface and output shape as T3LargeTactileEncoder: [B, 2, tokens, 1024]."""

    def __init__(self, checkpoint_dir, *, preprocess_profile=None, task=None):
        super().__init__()
        self.proj = nn.Linear(3, T3_LARGE_WIDTH)
        self.position = nn.Parameter(torch.randn(T3_TOKENS_PER_SENSOR, T3_LARGE_WIDTH) * 0.1)

    def forward(self, images, return_all_tokens=True):
        pooled = images.float().mean(dim=(-1, -2))  # [B, 2, 3]
        return self.proj(pooled)[:, :, None, :] + self.position

    def output_reference_rms(self):
        return 1.0


@pytest.fixture
def tiny(monkeypatch):
    original_vit = siglip.SigLIPViT
    monkeypatch.setattr(gemma, "get_config", lambda variant: TINY[variant])
    monkeypatch.setattr(siglip, "SigLIPViT", lambda **kw: original_vit(**{**kw, "variant": "mu/14"}))
    monkeypatch.setattr(pi0_module, "T3LargeTactileEncoder", StubT3)


def teacher_config():
    return Pi0Config(
        pi05=True,
        dtype="float32",
        action_horizon=HORIZON,
        tactile_encoder_path="stub",
        tactile_preprocess_profile=PROFILE,
        tactile_preprocess_task="insert_hole",
        tactile_expert_enabled=True,
        tactile_expert_init_mode="random",
    )


@pytest.fixture
def pair(tiny):
    """(teacher with tactile expert, student initialised from it, student state written to disk)."""
    torch.manual_seed(0)
    config = teacher_config()
    teacher = config.create()
    with torch.no_grad():
        # Fresh Pi0.5 initialises the adaRMS modulations to zero, which gates every
        # attention/MLP residual of the action expert off: the velocity would then not
        # depend on the context at all and the equality tests below would be vacuous.
        # Perturb all weights, the tactile ones strongly, as a trained teacher would be.
        for name, parameter in teacher.named_parameters():
            scale = 0.5 if ("tactile" in name or ".2." in name) else 0.05
            parameter.add_(torch.randn_like(parameter) * scale)
    teacher.eval().requires_grad_(False)
    student_config = vision_config(config)
    state, dropped = strip_tactile(teacher.state_dict(), expected_shapes(student_config))
    student = student_config.create()
    student.load_state_dict(state, strict=True)
    return teacher, student, state, dropped, student_config


def observation(config, batch_size=3, seed=1):
    generator = torch.Generator().manual_seed(seed)
    obs = config.fake_obs(batch_size)
    obs.images = {key: torch.rand(value.shape, generator=generator) * 2 - 1 for key, value in obs.images.items()}
    obs.tactile_images = {key: torch.rand(value.shape, generator=generator) for key, value in obs.tactile_images.items()}
    obs.state = torch.randn(obs.state.shape, generator=generator)
    return obs


# (1) initialisation ---------------------------------------------------------------


def test_student_init_is_bitwise_teacher_and_has_no_tactile_modules(pair, tmp_path):
    """Load the written init the way the SFT worker does (get_model, strict) and compare."""
    from rlinf.models.embodiment.openpi_pytorch import get_model

    teacher, _, state, dropped, _ = pair
    write_student_init(state, tmp_path / "init", {"teacher_marker_sha256": "x"})
    actor_model = OmegaConf.create({
        "model_path": str(tmp_path / "init"),
        "precision": "fp32",
        "num_action_chunks": HORIZON,
        "action_dim": 8,
        "num_steps": 10,
        "openpi": {
            "pi05": True, "task": "sft", "model_action_dim": 32, "paligemma_variant": "gemma_2b",
            "action_expert_variant": "gemma_300m", "max_token_len": 200, "discrete_state_input": True,
            "tactile_expert_enabled": False, "tactile_encoder_path": "",
        },
    })
    student = get_model(actor_model).model
    teacher_state = teacher.state_dict()
    student_state = student.state_dict()
    assert set(student_state) == set(state)
    for key, value in student_state.items():
        assert value.dtype == teacher_state[key].dtype, key
        assert torch.equal(value, teacher_state[key]), key
    assert not student.tactile_expert_enabled
    assert not hasattr(student, "tactile_encoder")
    assert not any(key.startswith("tactile") for key in student_state)
    assert all(len(layer.mlps) == 2 for layer in student.llm.layers)
    # Every teacher tensor is either the student's or a tactile one, never both.
    assert set(dropped) | set(state) == set(teacher_state) and not set(dropped) & set(state)
    assert any(key.startswith("tactile_encoder.") for key in dropped)
    assert any(".mlps.2." in key for key in dropped)


def test_mapping_is_exhaustive(pair):
    teacher, _, _, _, student_config = pair
    shapes = expected_shapes(student_config)
    full = teacher.state_dict()
    missing = dict(full)
    missing.pop("action_out_proj.bias")
    with pytest.raises(ValueError, match="missing"):
        strip_tactile(missing, shapes)
    extra = dict(full, **{"surprise.weight": torch.zeros(1)})
    with pytest.raises(ValueError, match="extra"):
        strip_tactile(extra, shapes)
    reshaped = dict(full, **{"action_out_proj.bias": torch.zeros(3)})
    with pytest.raises(ValueError, match="shape"):
        strip_tactile(reshaped, shapes)


# (2) zero-shot equality --------------------------------------------------------------


def test_initial_student_velocity_equals_teacher_without_tactile_cache(pair):
    teacher, student, _, _, _ = pair
    torch.manual_seed(5)
    teacher_obs, visual = objective.shared_views(student, observation(teacher_config()))
    x_t = torch.randn(3, HORIZON, 32)
    time = torch.tensor([0.9, 0.5, 0.1])
    with torch.no_grad():
        v_student, _ = _predict_at_query(student, visual, x_t, time, collect_features=False)
        _, mask, cache = teacher.build_prefix_cache(visual)  # no build_tactile_expert_cache
        v_teacher_vision = teacher.velocity_from_suffix(teacher.run_suffix(visual, x_t, time, cache, mask))
        v_teacher_touch, _ = _predict_at_query(teacher, teacher_obs, x_t, time, collect_features=False)
    torch.testing.assert_close(v_student, v_teacher_vision, rtol=0, atol=0)
    # Sanity: the comparison is not vacuous, touch does change the teacher.
    assert (v_teacher_touch - v_teacher_vision).abs().max() > 1e-3
    # ... and the context matters at all (see the perturbation note in pair()).
    with torch.no_grad():
        other = objective.shared_views(student, observation(teacher_config(), seed=2))[1]
        v_other, _ = _predict_at_query(student, other, x_t, time, collect_features=False)
    assert (v_other - v_student).abs().max() > 1e-3


# (3) velocity-only loss ---------------------------------------------------------------


def test_settings_enforce_velocity_only():
    base = dict(teacher_checkpoint="t", tactile_encoder_path="p", student_init="s")
    assert OPSDSettings(**base).query_mode == "per_sample"
    with pytest.raises(ValueError, match="velocity-only"):
        OPSDSettings(**base, feature_loss_weight=0.01)
    with pytest.raises(ValueError, match="velocity-only"):
        OPSDSettings(**base, demonstration_loss_weight=1.0)
    with pytest.raises(ValueError, match="query_mode"):
        OPSDSettings(**base, query_mode="per_step")
    with pytest.raises(ValueError, match="student_init"):
        OPSDSettings(teacher_checkpoint="t", tactile_encoder_path="p")


def test_overlay_config_composes_to_the_gc_opsd_recipe(monkeypatch):
    pytest.importorskip("hydra")
    from pathlib import Path

    from hydra import compose, initialize_config_dir

    from conftest import OPSD_ROOT, SIMPLETOUCH_ROOT

    monkeypatch.setenv("EMBODIED_PATH", str(SIMPLETOUCH_ROOT / "examples/sft"))
    monkeypatch.setenv("OPSD_STUDENT_INIT", "/init")
    # The TacitTouch overlay reads these two from the environment, as the launcher sets them.
    monkeypatch.setenv("TACITTOUCH_TEACHER_CHECKPOINT", "/teacher/global_step_20000")
    monkeypatch.setenv("SIMPLETOUCH_T3_PATH", "/t3_large")
    with initialize_config_dir(config_dir=str(SIMPLETOUCH_ROOT / "examples/sft/config"), version_base="1.1"):
        cfg = compose(
            config_name="simpletac_univtac",
            overrides=[
                f"hydra.searchpath=[file://{OPSD_ROOT / 'scripts/opsd/config'}]",
                "+tacittouch=univtac", "+opsd=univtac",
            ],
        )
    assert Path(OPSD_ROOT / "scripts/opsd/config/opsd/univtac.yaml").is_file()
    settings = OPSDSettings.from_config(cfg)
    assert settings.feature_loss_weight == 0 and settings.demonstration_loss_weight == 0
    assert settings.query_mode == "per_sample" and settings.student_init == "/init"
    assert cfg.actor.model.model_path == "/init"
    assert cfg.runner.max_steps == 5000 and cfg.actor.optim.total_training_steps == 5000
    assert cfg.actor.optim.lr == 2.5e-5 and cfg.actor.optim.lr_warmup_steps == 250
    assert cfg.actor.optim.min_lr == 2.5e-6 and cfg.actor.optim.lr_scheduler == "openpi_cosine"
    assert cfg.actor.global_batch_size == 64
    assert cfg.actor.model.num_steps == 10 and not cfg.actor.model.openpi.tactile_expert_enabled


def test_scheduler_matches_gc_opsd_schedule():
    """SimpleTouch's openpi_cosine with the overlay's numbers equals openpi's CosineDecaySchedule."""
    import math

    from rlinf.hybrid_engines.fsdp.utils import get_lr_scheduler

    optimizer = torch.optim.AdamW([nn.Parameter(torch.zeros(1))], lr=2.5e-5)
    scheduler = get_lr_scheduler(
        "openpi_cosine", optimizer, num_warmup_steps=250, num_training_steps=5000, min_lr=2.5e-6
    )

    def openpi(step, warmup=250, peak=2.5e-5, decay_steps=5000, end=2.5e-6):
        if step < warmup:
            init = peak / (warmup + 1)
            return init + (peak - init) * step / warmup
        progress = min(1.0, (step - warmup) / (decay_steps - warmup))
        return end + (peak - end) * 0.5 * (1 + math.cos(math.pi * progress))

    for step in range(5001):
        if step in (0, 1, 125, 249, 250, 251, 2500, 4999, 5000):
            assert optimizer.param_groups[0]["lr"] == pytest.approx(openpi(step), rel=1e-9), step
        optimizer.step()
        scheduler.step()


def test_sft_forward_is_the_velocity_loss_only(pair):
    from scripts.opsd.training import OPSDActionModel

    teacher, student, _, _, _ = pair
    settings = OPSDSettings(teacher_checkpoint="t", tactile_encoder_path="p", student_init="s")
    policy = OPSDActionModel(student, teacher, settings, num_steps=10, action_env_dim=8)

    def forbidden(*args, **kwargs):
        raise AssertionError("OPSD must not run a demonstration flow-matching pass")

    student.compute_loss = forbidden
    obs = observation(teacher_config())
    actions = torch.randn(3, HORIZON, 32)
    torch.manual_seed(7)
    out = policy.sft_forward((obs, actions))
    torch.manual_seed(7)
    expected = objective.opsd_velocity_loss(student, teacher, obs, num_steps=10)
    assert set(out) == {"loss", "action_distillation_loss"}
    torch.testing.assert_close(out["loss"], expected, rtol=0, atol=0)


# (4) one optimiser step --------------------------------------------------------------


def test_one_step_moves_student_not_teacher(pair):
    from scripts.opsd.training import OPSDActionModel

    teacher, student, _, _, _ = pair
    settings = OPSDSettings(teacher_checkpoint="t", tactile_encoder_path="p", student_init="s")
    policy = OPSDActionModel(student, teacher, settings, num_steps=10, action_env_dim=8)
    policy.train()
    teacher_before = {k: v.clone() for k, v in teacher.state_dict().items()}
    student_before = {k: v.clone() for k, v in student.state_dict().items()}
    optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-3)
    assert {id(p) for g in optimizer.param_groups for p in g["params"]} == {id(p) for p in student.parameters()}
    torch.manual_seed(3)
    loss = policy.sft_forward((observation(teacher_config()), torch.zeros(3, HORIZON, 32)))["loss"]
    assert loss.item() > 0
    loss.backward()
    assert all(p.grad is None for p in teacher.parameters())
    optimizer.step()
    assert all(torch.equal(v, teacher_before[k]) for k, v in teacher.state_dict().items())
    changed = [k for k, v in student.state_dict().items() if not torch.equal(v, student_before[k])]
    assert "action_out_proj.weight" in changed and any(k.startswith("llm.") for k in changed)
    assert not teacher.training


# (5) checkpoint layout ---------------------------------------------------------------


def test_student_checkpoint_layout_is_native_vision_only(pair):
    from rlinf.models.embodiment.openpi_pytorch.sft_action_model import OpenPiPytorchSFTActionModel
    from scripts.opsd.training import OPSDActionModel

    teacher, student, _, _, _ = pair
    settings = OPSDSettings(teacher_checkpoint="t", tactile_encoder_path="p", student_init="s")
    policy = OPSDActionModel(student, teacher, settings, num_steps=10, action_env_dim=8)
    native = OpenPiPytorchSFTActionModel(copy.deepcopy(student), num_steps=10, action_env_dim=8)
    assert set(policy.state_dict()) == set(native.state_dict())
    assert {k: v.shape for k, v in policy.state_dict().items()} == {k: v.shape for k, v in native.state_dict().items()}
    assert set(policy.parameters()) == set(student.parameters())


def test_zero_shot_export_loads_in_simpletouch_evaluator_path(pair, tmp_path):
    """Write the inference bundle and read it back with SimpleTouch's evaluator helpers."""
    from scripts.opsd.export_zero_shot import export_vision_bundle
    from scripts.simpletouch.checkpoint import INFERENCE_REQUIRED_PATHS, validate_checkpoint_completion
    from scripts.univtac import serve_policy

    _, _, state, _, student_config = pair
    norm = tmp_path / "norm_stats.json"
    norm.write_text('{"norm_stats": {}}')
    tokenizer = tmp_path / "tokenizer.model"
    tokenizer.write_bytes(b"tok")
    out = export_vision_bundle(
        state=state, config=student_config, norm_stats=norm, tokenizer=tokenizer,
        task="insert_hole", output=tmp_path / "zs" / "global_step_0",
    )
    validate_checkpoint_completion(out, required_paths=set(INFERENCE_REQUIRED_PATHS))
    loaded, weights_path = serve_policy._load_state_dict(out)
    config, config_path = serve_policy._load_checkpoint_config(weights_path)
    contract = serve_policy._validate_simpletac_contract(config)
    assert contract["action_horizon"] == HORIZON
    assert serve_policy._resolve_checkpoint_task(config, "insert_hole") == "insert_hole"
    assert config.camera_type == "head"
    assert serve_policy._resolve_tactile_expert(loaded, config)["enabled"] is False
    assert serve_policy._resolve_tactile_mode(loaded, "false", configured_requires_tactile=False) == (False, False)
    assert serve_policy._resolve_norm_stats_path(
        weights_path=weights_path, checkpoint_config=config, config_path=config_path, override=None
    ).read_text() == norm.read_text()
    # The bundle stores the tensors unchanged; SimpleTouch's loader (strip_wrapper_prefix)
    # casts every floating tensor to bfloat16, as it does for their released checkpoints.
    raw = torch.load(out / "actor/model_state_dict/full_weights.pt", map_location="cpu")
    assert set(raw) == set(state) and all(torch.equal(raw[k], state[k]) for k in state)

    def as_loaded(t):
        return t.to(torch.bfloat16) if t.is_floating_point() else t

    assert set(loaded) == set(state)
    assert all(torch.equal(loaded[k], as_loaded(state[k])) for k in state)
    rebuilt = dataclasses.replace(serve_policy._current_model_config(config), dtype="float32").create()
    rebuilt.load_state_dict(loaded, strict=True)
    rebuilt_state = rebuilt.state_dict()
    assert set(rebuilt_state) == set(state)
    differ = [k for k, v in rebuilt_state.items() if not torch.equal(v, as_loaded(state[k]).to(v.dtype))]
    assert not differ, differ[:5]


# per-sample vs per-batch query -------------------------------------------------------


def test_per_sample_draws_distinct_queries_and_gathers_trajectory_points(pair):
    teacher, student, _, _, _ = pair
    torch.manual_seed(11)
    _, visual = objective.shared_views(student, observation(teacher_config(), batch_size=6))
    noise = torch.randn(6, HORIZON, 32)
    query = torch.randint(10, (6,), generator=torch.Generator().manual_seed(4))
    assert len(set(query.tolist())) > 1
    state, time = objective.query_points(student, visual, noise, 10, query)
    full = objective.student_trajectory(student, visual, noise, 10, 9)
    assert len(full) == 10
    for i, q in enumerate(query.tolist()):
        assert torch.equal(state[i], full[q][i])
        assert time[i].item() == torch.tensor(1.0 + q * (-1.0 / 10), dtype=torch.float32).item()
    assert not state.requires_grad


def test_per_sample_loss_uses_each_samples_own_point(pair):
    teacher, student, _, _, _ = pair
    obs = observation(teacher_config(), batch_size=4)
    noise = torch.randn(4, HORIZON, 32)
    query = torch.tensor([0, 2, 5, 9])
    torch.manual_seed(13)
    loss = objective.opsd_velocity_loss(student, teacher, obs, num_steps=10, noise=noise, query_index=query)
    torch.manual_seed(13)
    teacher_obs, visual = objective.shared_views(student, obs)
    state, time = objective.query_points(student, visual, noise, 10, query)
    with torch.no_grad():
        v_teacher, _ = _predict_at_query(teacher, teacher_obs, state, time, collect_features=False)
    v_student, _ = _predict_at_query(student, visual, state, time, collect_features=False)
    torch.testing.assert_close(loss, torch.nn.functional.mse_loss(v_student, v_teacher), rtol=0, atol=0)


@pytest.mark.parametrize("k", [0, 4, 9])
def test_constant_per_sample_query_and_per_batch_reproduce_simpletouch(pair, k):
    teacher, student, _, _, _ = pair
    obs = observation(teacher_config(), batch_size=3)
    noise = torch.randn(3, HORIZON, 32)
    torch.manual_seed(17)
    reference, _ = distillation_losses(
        student, teacher, obs, num_steps=10, collect_features=False, noise=noise, query_index=k
    )
    torch.manual_seed(17)
    per_batch = objective.opsd_velocity_loss(
        student, teacher, obs, num_steps=10, query_mode="per_batch", noise=noise, query_index=k
    )
    torch.manual_seed(17)
    per_sample = objective.opsd_velocity_loss(
        student, teacher, obs, num_steps=10, query_mode="per_sample", noise=noise,
        query_index=torch.full((3,), k),
    )
    torch.testing.assert_close(per_batch, reference, rtol=0, atol=0)
    torch.testing.assert_close(per_sample, reference, rtol=0, atol=0)
