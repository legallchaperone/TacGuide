"""Check that gc_OPSD (served in student mode) is strictly vision-only at inference.

    source training/tacguide_env.sh
    CUDA_VISIBLE_DEVICES="" timeout 1800 $TG/venv/bin/python training/tacguide/checks/check_opsd_no_touch_leak.py

CPU only. Builds a real OpenVTLA PI0Pytorch (AnyTouch2 tactile encoder, pi0.5) shrunk to CPU
size with random weights (the AnyTouch2 checkpoint load is skipped), then serves it through
the real serving code: serve_guided.parse_args + build_policy for
"--strong gc_OPSD --strong-exp gc_OPSD_frozen --step 5000" (the eval server's command line):
create_trained_policy's real input/output transforms and the norm stats of gc_OPSD_frozen/5000,
TactileClipPolicy, serve_touch_masked, SeededNoisePolicy. Only the weights are fake; the
check is about information flow, which does not depend on the weight values.

  1  serving path: actions bit-identical under very different tactile clips (masking on),
     and NOT identical with masking off (--teacher-mode), so the check can see a leak
  2  model level: velocities / sampled actions identical for different tactile pixels when
     tactile masks are False; every attention mask passed to the transformers (prefix
     pass and every denoise step) blocks the tactile key columns for every query row;
     position ids do not depend on tactile content
  3  other channels: input transforms give identical non-tactile fields (state, prompt
     tokens, camera images, masks) for different clips; norm stats only cover
     state/actions; no BatchNorm; parameters and buffers unchanged by requests; no
     carry-over between requests (KV cache is per call)
  4  training student mode (OPSDModel.views) = serving masking: same inputs, and its
     Euler sampler returns the served actions bit for bit
Exit 0 iff every check passes.
"""

from __future__ import annotations

import copy
import json
import os
import pathlib
import shutil
import sys
import tempfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_name] = os.environ.get("TG_CPU_THREADS", "4")

TRAINING = pathlib.Path(__file__).resolve().parents[2]
RUNTIME = TRAINING / "openpi_runtime"
for _p in (TRAINING / "tacguide", TRAINING, RUNTIME / "src", RUNTIME / "packages" / "openpi-client" / "src", RUNTIME / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
assert not torch.cuda.is_available(), "this check must run on CPU"

REAL_CKPT = TRAINING.parent / "outputs/training/openvtla/gc/gc_OPSD_frozen/5000"
SERVE_ARGS = ["--strong", "gc_OPSD", "--strong-exp", "gc_OPSD_frozen", "--step", "5000"]
NEG = -2.3819763e38
RESULTS: dict = {}


def record(item, name, passed, **numbers):
    RESULTS.setdefault(item, {})[name] = {"pass": bool(passed), **numbers}
    print(f"[{'PASS' if passed else 'FAIL'}] {item} {name} {json.dumps(numbers, default=str)}", flush=True)


# ---------------------------------------------------------------- tiny real model

def patch_anytouch_small():
    """AnyTouch2 at CPU size: same TactileVideoMAE code, 1 layer, width 64, no checkpoint load."""
    from openpi.models_pytorch.anytouch2 import encoder as at_encoder
    from openpi.models_pytorch.anytouch2 import tactile_mae

    at_encoder.load_anytouch2_checkpoint = lambda *a, **k: None

    def small(cls, config_path, num_frames=4, stride=2):
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(config_path)
        vc = config.vision_config
        vc.num_hidden_layers, vc.hidden_size, vc.intermediate_size, vc.num_attention_heads = 1, 64, 128, 2
        model = cls(config=config, num_frames=num_frames, stride=stride)
        torch.nn.init.normal_(model.sensor_token, std=0.02)  # zeros in __init__; make it carry signal
        return model

    tactile_mae.TactileVideoMAE.from_config_path = classmethod(small)


def build_template(model_config):
    import dataclasses

    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch

    config = dataclasses.replace(
        model_config,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        dtype="float32",
        pytorch_compile_mode=None,
        anytouch_checkpoint_path=__file__,  # must exist; its load is patched out
    )
    torch.manual_seed(0)
    model = PI0Pytorch(config)
    pg = model.paligemma_with_expert.paligemma.model
    enc = pg.vision_tower.vision_model.encoder
    enc.layers = torch.nn.ModuleList(list(enc.layers)[:1])
    width = model.paligemma_with_expert.paligemma.config.text_config.hidden_size
    old = pg.multi_modal_projector.linear
    pg.multi_modal_projector.linear = torch.nn.Linear(old.in_features, width)
    torch.nn.init.normal_(model.anytouch2_encoder.projector.weight, std=0.5)  # tactile tokens far from zero
    return model.eval()


def make_server(template, extra_args, ckpt_dir):
    """serve_guided.build_policy with create_trained_policy loading the tiny model."""
    import serve_guided

    from openpi.models import pi0_config

    original = pi0_config.Pi0Config.load_pytorch
    pi0_config.Pi0Config.load_pytorch = lambda self, *a, **k: copy.deepcopy(template)
    try:
        args = serve_guided.parse_args([*SERVE_ARGS, "--strong-dir", str(ckpt_dir), *extra_args])
        policy, description = serve_guided.build_policy(args)
    finally:
        pi0_config.Pi0Config.load_pytorch = original
    return args, policy, description


# ---------------------------------------------------------------- observations

def client_obs(seed, state_dim=8):
    rng = np.random.default_rng(seed)
    return {
        "observation/image": rng.integers(0, 256, (224, 224, 3), dtype=np.uint8),
        "observation/wrist_image": rng.integers(0, 256, (224, 224, 3), dtype=np.uint8),
        "observation/state": rng.uniform(-0.5, 0.5, state_dim).astype(np.float32),
        "prompt": "grasp the chip",
    }


def clips(seed):
    rng = np.random.default_rng(seed)
    return {
        f"observation/{s}_tactile_clip": np.ascontiguousarray(rng.integers(0, 256, (4, 224, 224, 3), dtype=np.uint8))
        for s in ("left", "right")
    }


def tactile_variants(base):
    left, right = base["observation/left_tactile_clip"], base["observation/right_tactile_clip"]
    other = clips(99)
    c = np.ascontiguousarray
    board = ((np.indices((224, 224)).sum(0) % 2) * 255).astype(np.uint8)[None, :, :, None].repeat(4, 0).repeat(3, 3)
    return {
        "random_other": other,
        "all_255": {k: np.full_like(v, 255) for k, v in base.items()},
        "all_0": {k: np.zeros_like(v) for k, v in base.items()},
        "swap_left_right": {"observation/left_tactile_clip": c(right), "observation/right_tactile_clip": c(left)},
        # same current frame (offset 0), different history frames (offsets -6,-4,-2)
        "history_frames_changed": {k: c(np.concatenate([other[k][:3], v[3:]])) for k, v in base.items()},
        "frames_reversed": {k: c(v[::-1]) for k, v in base.items()},
        "checkerboard": {k: c(board) for k in base},
    }


def infer(policy, obs, steps=1):
    """Fresh session, reset, steps calls (noise of call k = default_rng([0, k]))."""
    session = policy.create_session()
    return [np.asarray(session.infer(copy.deepcopy({**obs, "reset": k == 0}))["actions"]) for k in range(steps)]


def maxdiff(a, b):
    return float(np.max(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64))))


# ---------------------------------------------------------------- main

def main():  # noqa: C901, PLR0915
    from tacguide import configs
    from tacguide import velocity as _v
    from tacguide.guided import unwrap_policy
    from tacguide.opsd import OPSDModel, _MaskedTouchSampler, euler_trajectory, mask_touch_observation, tactile_keys

    patch_anytouch_small()
    train_config = configs.opsd_config("gc_OPSD", exp_name="gc_OPSD_frozen")
    mc = train_config.model
    print("model config:", {k: getattr(mc, k) for k in ("image_keys", "tactile_image_keys", "tactile_encoder_type",
          "anytouch_num_frames", "action_horizon", "action_dim", "max_token_len", "separate_tactile_encoder")}, flush=True)
    template = build_template(mc)

    tmp = pathlib.Path(tempfile.mkdtemp(prefix="opsd_leak_"))
    try:
        (tmp / "model.safetensors").write_bytes(b"")
        shutil.copytree(REAL_CKPT / "assets", tmp / "assets")

        args_m, served, desc = make_server(template, [], tmp)
        args_t, teacher, _ = make_server(template, ["--teacher-mode"], tmp)
        core = unwrap_policy(served)
        model = core._model
        keys = tactile_keys(model)
        record("0_setup", "serve_guided_auto_masks_gc_OPSD",
               args_m.mask_touch and desc.get("touch_masked") is True
               and isinstance(core._sample_actions, _MaskedTouchSampler)
               and keys == ("left_tactile_0_rgb", "right_tactile_0_rgb"),
               mask_touch=args_m.mask_touch, tactile_keys=keys, image_keys=tuple(model.config.image_keys),
               encoder=model.tactile_encoder_type, wrappers=type(served).__name__ + "->" + type(served._policy).__name__,
               teacher_mode_masked=isinstance(unwrap_policy(teacher)._sample_actions, _MaskedTouchSampler))

        state_dim = 8
        base = client_obs(1, state_dim)
        base_clips = clips(2)
        obs0 = {**base, **base_clips}

        # spy on what reaches the sampler (before / after masking) and what it returns
        spy = {}
        outer = core._sample_actions
        inner = outer.inner

        def spy_inner(device, observation, **kw):
            spy["masked_obs"], spy["noise"] = observation, kw.get("noise")
            spy["raw_actions"] = inner(device, observation, **kw)
            return spy["raw_actions"]

        def spy_outer(device, observation, **kw):
            spy["unmasked_obs"] = observation
            return _MaskedTouchSampler(spy_inner, outer.keys)(device, observation, **kw)

        params_before = {k: v.detach().clone() for k, v in model.state_dict().items()}

        # ---- item 1
        core._sample_actions = spy_outer
        ref = infer(served, obs0, steps=3)
        rec0 = dict(spy)
        variants = tactile_variants(base_clips)
        teacher_ref = infer(teacher, obs0, steps=3)
        diffs_teacher = {}
        for name, v in variants.items():
            got = infer(served, {**base, **v}, steps=3)
            record("1_serving", f"masked_invariant[{name}]", all(np.array_equal(a, b) for a, b in zip(ref, got)),
                   max_abs_diff=max(maxdiff(a, b) for a, b in zip(ref, got)))
            tg = infer(teacher, {**base, **v}, steps=3)
            diffs_teacher[name] = max(maxdiff(a, b) for a, b in zip(teacher_ref, tg))
        record("1_serving", "sanity_unmasked_teacher_mode_detects_every_change", all(d > 0 for d in diffs_teacher.values()),
               max_abs_diff_per_variant=diffs_teacher)
        record("1_serving", "sanity_masked_differs_from_unmasked", maxdiff(ref[0], teacher_ref[0]) > 0,
               max_abs_diff=maxdiff(ref[0], teacher_ref[0]))
        other_vis = infer(served, {**client_obs(5, state_dim), **base_clips})[0]
        record("1_serving", "sanity_actions_depend_on_cameras_and_state", maxdiff(ref[0], other_vis) > 0,
               max_abs_diff=maxdiff(ref[0], other_vis), actions_shape=list(ref[0].shape))

        s1 = served.create_session()
        s1.infer({**base, **variants["all_255"], "reset": True})
        s1.infer({**base, **variants["random_other"], "reset": False})
        after_touch = np.asarray(s1.infer({**base, **base_clips, "reset": True})["actions"])
        record("3_other_channels", "no_carry_over_between_requests", np.array_equal(after_touch, ref[0]),
               max_abs_diff=maxdiff(after_touch, ref[0]))

        # ---- item 3: input transforms (everything the model gets besides the tactile images)
        def transformed(cl):
            return core._input_transform(copy.deepcopy({**base, **cl}))

        t0 = transformed(base_clips)
        ok = True
        for v in variants.values():
            t1 = transformed(v)
            for k in t0:
                if k in ("image", "image_mask"):
                    continue
                ok &= np.array_equal(np.asarray(t0[k]), np.asarray(t1[k]))
            for k in t0["image"]:
                if k not in keys:
                    ok &= np.array_equal(t0["image"][k], t1["image"][k])
            for k in t0["image_mask"]:
                ok &= np.array_equal(t0["image_mask"][k], t1["image_mask"][k])
        transforms = getattr(core._input_transform, "transforms", None)
        record("3_other_channels", "input_transforms_nontactile_fields_independent_of_touch", ok,
               transformed_keys=sorted(t0), image_keys=sorted(t0["image"]),
               transforms=[type(t).__name__ for t in transforms] if transforms else str(core._input_transform)[:300])
        norm = json.loads((tmp / "assets" / "gc" / "norm_stats.json").read_text())
        norm = norm.get("norm_stats", norm)
        record("3_other_channels", "norm_stats_only_state_actions", set(norm) <= {"state", "actions"}, keys=sorted(norm))
        st = np.asarray(t0["state"])
        st_b = np.asarray(core._input_transform(copy.deepcopy({**client_obs(1, state_dim), **variants["all_255"]}))["state"])
        record("3_other_channels", "state_is_client_state_only_padded", bool(np.all(st[state_dim:] == 0)) and np.array_equal(st, st_b),
               state_shape=list(st.shape), nonzero_dims=int(np.count_nonzero(st)))

        bn = [n for n, m in model.named_modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
        record("3_other_channels", "no_batchnorm_or_running_stats_and_eval_mode", not bn and model.training is False,
               batchnorm_modules=bn, model_training=model.training, buffers=[n for n, _ in model.named_buffers()])
        after = model.state_dict()
        record("3_other_channels", "params_and_buffers_unchanged_after_all_requests",
               all(torch.equal(params_before[k], after[k]) for k in params_before), n_tensors=len(params_before))
        cache_attrs = [f"{n}.{a}" for n, m in model.named_modules() for a in ("past_key_values", "_cache", "kv_cache")
                       if hasattr(m, a)]
        record("3_other_channels", "no_persistent_cache_attributes", not cache_attrs, found=cache_attrs,
               note="past_key_values is a local variable of sample_actions, rebuilt each call")

        # ---- item 2: model level, on the observation the sampler really receives
        obs_unmasked = rec0["unmasked_obs"]
        obs_masked = mask_touch_observation(obs_unmasked, keys)
        record("2_model", "serving_mask_zeroes_tactile_pixels_and_masks_only",
               all(float(obs_masked.images[k].abs().max()) == 0 and not bool(obs_masked.image_masks[k].any()) for k in keys)
               and all(torch.equal(obs_masked.images[k], obs_unmasked.images[k]) for k in obs_unmasked.images if k not in keys)
               and torch.equal(obs_masked.state, obs_unmasked.state),
               tactile_shape=list(obs_unmasked.images[keys[0]].shape),
               tactile_input_range=[float(obs_unmasked.images[keys[0]].min()), float(obs_unmasked.images[keys[0]].max())])

        processed = _v.preprocess_once(obs_masked, model.config.image_keys, train=False)
        inp = _v.full_view(processed, model.config.image_keys)
        gen = torch.Generator().manual_seed(7)

        def with_tactile(inputs, fill):
            return _v.ModelInputs(images=[(k, fill(im) if k in keys else im) for k, im in inputs.images],
                                  image_masks=inputs.image_masks, lang_tokens=inputs.lang_tokens,
                                  lang_masks=inputs.lang_masks, state=inputs.state)

        fills = {
            "rand_pm1": lambda im: torch.rand(im.shape, generator=gen) * 2 - 1,
            "plus1": lambda im: torch.ones_like(im),
            "minus1": lambda im: -torch.ones_like(im),
            "uint8_scale_255": lambda im: torch.full_like(im, 255.0),
            "huge_1e4": lambda im: torch.full_like(im, 1e4),
        }
        x = torch.from_numpy(np.random.default_rng(3).standard_normal((1, mc.action_horizon, mc.action_dim)).astype(np.float32))
        tt = torch.tensor([0.37])
        calls = []
        pwe = model.paligemma_with_expert
        fwd = pwe.forward

        def rec_forward(*a, **k):
            calls.append({"mask": k["attention_mask"].detach().clone(), "pos": k["position_ids"].detach().clone(),
                          "kv": k.get("past_key_values") is not None})
            return fwd(*a, **k)

        pwe.forward = rec_forward
        try:
            with torch.no_grad():
                v0 = _v.predict_velocity(model, inp, x, tt)
                calls.clear()
                pts0, _ = euler_trajectory(model, inp, x, 10)
                calls0 = list(calls)
                vel_d, act_d, pos_same, mask_same = {}, {}, True, True
                for name, f in fills.items():
                    alt = with_tactile(inp, f)
                    vel_d[name] = float((_v.predict_velocity(model, alt, x, tt) - v0).abs().max())
                    calls.clear()
                    pts1, _ = euler_trajectory(model, alt, x, 10)
                    act_d[name] = float((pts1[-1] - pts0[-1]).abs().max())
                    pos_same &= len(calls) == len(calls0) and all(torch.equal(a["pos"], b["pos"]) for a, b in zip(calls0, calls))
                    mask_same &= all(torch.equal(a["mask"], b["mask"]) for a, b in zip(calls0, calls))
                unmasked = _v.ModelInputs(images=with_tactile(inp, fills["rand_pm1"]).images,
                                          image_masks={k: torch.ones_like(m) for k, m in inp.image_masks.items()},
                                          lang_tokens=inp.lang_tokens, lang_masks=inp.lang_masks, state=inp.state)
                v_un = _v.predict_velocity(model, unmasked, x, tt)
        finally:
            pwe.forward = fwd
        record("2_model", "velocity_invariant_to_tactile_pixels", all(d == 0 for d in vel_d.values()), max_abs_diff=vel_d)
        record("2_model", "euler_actions_invariant_to_tactile_pixels", all(d == 0 for d in act_d.values()), max_abs_diff=act_d)
        record("2_model", "sanity_tactile_with_mask_true_changes_velocity", float((v_un - v0).abs().max()) > 0,
               max_abs_diff=float((v_un - v0).abs().max()))

        counts = []
        with torch.no_grad():
            for k, im in inp.images:
                n = (model.anytouch2_encoder(im) if k in keys else model.paligemma_with_expert.embed_image(im)).shape[1]
                counts.append((k, n))
        idx, tact_cols = 0, []
        for k, n in counts:
            if k in keys:
                tact_cols += list(range(idx, idx + n))
            idx += n
        prefix_call = [c for c in calls0 if not c["kv"]]
        suffix_calls = [c for c in calls0 if c["kv"]]
        prefix_len = prefix_call[0]["mask"].shape[-1]
        tcols = torch.tensor(tact_cols)
        tset = set(tact_cols)
        nontact = torch.tensor([i for i in range(prefix_len) if i not in tset])
        ok_prefix = all(bool((c["mask"][..., tcols] == NEG).all()) for c in prefix_call)
        ok_suffix = all(bool((c["mask"][..., tcols] == NEG).all()) for c in suffix_calls)
        vis = prefix_call[0]["mask"][0, 0][nontact][:, nontact]
        svis = suffix_calls[0]["mask"][0, 0][:, nontact]
        record("2_model", "tactile_keys_masked_for_every_prefix_query", ok_prefix and len(prefix_call) == 1,
               token_counts=counts, prefix_len=prefix_len,
               tactile_cols=f"{tact_cols[0]}..{tact_cols[-1]} (n={len(tact_cols)})",
               prefix_mask_shape=list(prefix_call[0]["mask"].shape),
               nontactile_pairs_visible=f"{int((vis == 0).sum())}/{vis.numel()}")
        record("2_model", "tactile_keys_masked_for_every_suffix_query_all_10_denoise_steps",
               ok_suffix and len(suffix_calls) == 10, denoise_calls=len(suffix_calls),
               suffix_mask_shape=list(suffix_calls[0]["mask"].shape),
               suffix_to_nontactile_prefix_visible=f"{int((svis == 0).sum())}/{svis.numel()}",
               masks_identical_across_tactile_inputs=mask_same)
        pos = prefix_call[0]["pos"][0]
        record("2_model", "position_ids_independent_of_tactile_content", pos_same,
               nontactile_prefix_positions=f"{int(pos[nontact].min())}..{int(pos[nontact].max())} contiguous="
               f"{bool(torch.equal(pos[nontact], torch.arange(len(nontact))))}",
               suffix_positions=f"{int(suffix_calls[0]['pos'].min())}..{int(suffix_calls[0]['pos'].max())}")
        drop = _v.ModelInputs(images=[(k, im) for k, im in inp.images if k not in keys],
                              image_masks={k: m for k, m in inp.image_masks.items() if k not in keys},
                              lang_tokens=inp.lang_tokens, lang_masks=inp.lang_masks, state=inp.state)
        with torch.no_grad():
            vd = _v.predict_velocity(model, drop, x, tt)
        record("2_model", "matches_model_with_tactile_tokens_deleted", torch.allclose(vd, v0, atol=1e-4, rtol=1e-4),
               max_abs_diff=float((vd - v0).abs().max()), note="different sequence length: float rounding only")

        # ---- item 4: training student mode vs serving
        opsd = copy.deepcopy(model)
        opsd.__class__ = OPSDModel
        opsd.configure_opsd(rollout_steps=10)
        _, student = opsd.views(obs_unmasked, train=False)
        same = all(ka == kb and torch.equal(a, b) for (ka, a), (kb, b) in zip(student.images, inp.images)) and \
            all(torch.equal(student.image_masks[k], inp.image_masks[k]) for k in inp.image_masks) and \
            torch.equal(student.state, inp.state) and torch.equal(student.lang_tokens, inp.lang_tokens) and \
            torch.equal(student.lang_masks, inp.lang_masks)
        record("4_training_student", "views_student_inputs_equal_serving_masked_inputs", same)
        with torch.no_grad():
            pts, _ = euler_trajectory(opsd, student, rec0["noise"].to(torch.float32), 10)
        record("4_training_student", "student_euler_equals_served_sampler_output", torch.equal(pts[-1], rec0["raw_actions"]),
               max_abs_diff=float((pts[-1] - rec0["raw_actions"]).abs().max()))
        opsd.train(True)
        teach_tr, stud_tr = opsd.views(obs_unmasked, train=True)
        opsd.eval()
        tr_ok = all(float(im.abs().max()) == 0 and not bool(stud_tr.image_masks[k].any()) for k, im in stud_tr.images if k in keys) \
            and all(torch.equal(a, b) for (k, a), (_, b) in zip(stud_tr.images, teach_tr.images) if k not in keys) \
            and all(bool(teach_tr.image_masks[k].all()) for k in keys)
        record("4_training_student", "train_mode_student_tactile_zero_masked_same_cameras_as_teacher", tr_ok)
        with torch.no_grad():
            vs = _v.predict_velocity(opsd, stud_tr, x, tt)
            vs2 = _v.predict_velocity(opsd, with_tactile(stud_tr, fills["rand_pm1"]), x, tt)
        record("4_training_student", "train_view_student_velocity_invariant_to_tactile_pixels", torch.equal(vs, vs2),
               max_abs_diff=float((vs - vs2).abs().max()))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    passed = all(r["pass"] for item in RESULTS.values() for r in item.values())
    print("SUMMARY", json.dumps({"passed": passed, "n_checks": sum(len(v) for v in RESULTS.values()),
                                  "failed": [f"{i}:{n}" for i, v in RESULTS.items() for n, r in v.items() if not r["pass"]]}))
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
