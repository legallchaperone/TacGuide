"""Training FLOPs of the TacGuide runs, counted one fixed way so every estimate agrees.

    python3 training/tacguide/flops.py                       # gc_A, gc_B, gc_OPSD_frozen at their final steps
    python3 training/tacguide/flops.py gc_C=20000 gc_D_w2=20000
    python3 training/tacguide/flops.py --json
    python3 training/tacguide/flops.py --verify              # training machine: check the constants below

Standard library only, so it runs anywhere. ``--verify`` reads the safetensors headers of
gc_A/gc_B and the training configs, and fails if any constant here no longer matches.

What is counted
  Matrix multiplications only, 2 FLOPs per multiply-add: every linear layer on every token
  (padding tokens, the masked third camera slot of the vision-only model and the zeroed,
  masked tactile tokens of OPSD's student included, since they are computed), and attention
  QK^T and AV over the query/key blocks the mask allows. Not counted: norms, activations,
  softmax, embedding lookups, per-sample (not per-token) layers (time MLP, adaRMS
  modulation), the optimiser, the data pipeline.

  "model" FLOPs: a training pass = forward + backward = 3 forwards.
  "hardware" FLOPs: plus the forward recomputed by gradient checkpointing, which the
  runtime turns on for every training run (train_pytorch.py), so 4 forwards.

  Steps restarted after a crash are not counted: the total is for the steps the run
  finished, as if it had run once without interruption.

Per training step (B = batch size, f = one forward of one sample, prefix + 50 action tokens):
  A, B           3 f_self                               (+1 f_self recompute)
  C              3 f_B + f_A                            student + frozen teacher A
  D_w*           3 f_B + f_A + f_B                      student + frozen teachers A and B
  OPSD           3 f_A + f_A + rollout                  student pass + frozen teacher + the
                                                        student's no-grad Euler sampler
                                                        (1 prefix forward + K action-expert
                                                        forwards on the KV cache), plus the
                                                        rank-0 report every 250 steps.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import re
import struct
import sys

# --------------------------------------------------------------------------- constants
# Every number here is checked by --verify against the checkpoints and configs.

BATCH_SIZE = 64          # training/config.py BATCH_SIZE (all gc runs)
ACTION_HORIZON = 50      # action tokens in the suffix (pi0.5: no state token)
LANG_TOKENS = 200        # Pi0Config.max_token_len for pi05; prompts are padded to it
IMAGE_TOKENS = 256       # SigLIP So400m/14 at 224 px: 16 x 16 patches

# Gemma-2B (PaliGemma language model) and Gemma-300M (action expert): 18 layers each,
# 8 query heads, 1 KV head, head_dim 256, gated MLP.
LM_LAYERS, LM_WIDTH, LM_MLP = 18, 2048, 16384
EXPERT_LAYERS, EXPERT_WIDTH, EXPERT_MLP = 18, 1024, 4096
HEADS, KV_HEADS, HEAD_DIM = 8, 1, 256

SIGLIP_LAYERS, SIGLIP_WIDTH, SIGLIP_MLP, SIGLIP_PATCH = 27, 1152, 4304, 14

# AnyTouch2 tactile encoder (CLIP ViT-B/16 video MAE): 4 frames, temporal stride 2
# -> 2 x 196 patch tokens, plus 1 CLS and 5 sensor tokens; 6 + 30 tokens go to the LM.
ANYTOUCH_LAYERS, ANYTOUCH_WIDTH, ANYTOUCH_MLP = 12, 768, 3072
ANYTOUCH_PATCHES = 392
ANYTOUCH_EXTRA = 6               # CLS + 5 sensor tokens
ANYTOUCH_PROJ = 512              # touch_projection output
ANYTOUCH_TO_LM = 6 + 30          # keep_cls_sensor_tokens + patch_tokens_per_side
ANYTOUCH_PATCH_IN = 3 * 2 * 16 * 16   # Conv3d kernel: channels x stride x 16 x 16
ACTION_DIM = 32

# Inputs per sample.
CAMERAS = {"A": 2, "B": 3}   # A: base + wrist. B: base + wrist + a zeroed, masked third slot
TACTILE = {"A": 2, "B": 0}   # left and right sensors

# OPSD (train_opsd.py defaults)
ROLLOUT_STEPS = 10
REPORT_INTERVAL = 250
REPORT_SAMPLES = 32          # rank 0's share of the batch (64 over 2 cards)

# Final step of each finished run (checkpoint directories on the training machine).
KNOWN_STEPS = {"gc_A": 20000, "gc_B": 20000, "gc_OPSD_frozen": 5000}


# --------------------------------------------------------------------------- per-token linear sizes

def gemma_linear(width: int, mlp: int) -> int:
    attention = width * HEADS * HEAD_DIM * 2 + width * KV_HEADS * HEAD_DIM * 2  # q, o + k, v
    return attention + 3 * width * mlp                                        # gate, up, down


def vit_linear(width: int, mlp: int) -> int:
    return 4 * width * width + 2 * width * mlp


LM_PARAMS = LM_LAYERS * gemma_linear(LM_WIDTH, LM_MLP)
EXPERT_PARAMS = EXPERT_LAYERS * gemma_linear(EXPERT_WIDTH, EXPERT_MLP)
SIGLIP_PARAMS = SIGLIP_LAYERS * vit_linear(SIGLIP_WIDTH, SIGLIP_MLP)
ANYTOUCH_PARAMS = ANYTOUCH_LAYERS * vit_linear(ANYTOUCH_WIDTH, ANYTOUCH_MLP)
ATTN_DIM = HEADS * HEAD_DIM


def attention(queries: int, keys: int, dim: int, layers: int) -> int:
    return 2 * 2 * queries * keys * dim * layers  # QK^T and AV


# --------------------------------------------------------------------------- forwards (one sample)

def prefix_tokens(model: str) -> int:
    return CAMERAS[model] * IMAGE_TOKENS + TACTILE[model] * ANYTOUCH_TO_LM + LANG_TOKENS


def encoders(model: str) -> int:
    per_image = 2 * IMAGE_TOKENS * (SIGLIP_PARAMS + SIGLIP_PATCH**2 * 3 * SIGLIP_WIDTH + SIGLIP_WIDTH * LM_WIDTH)
    per_image += attention(IMAGE_TOKENS, IMAGE_TOKENS, SIGLIP_WIDTH, SIGLIP_LAYERS)
    seq = ANYTOUCH_PATCHES + ANYTOUCH_EXTRA
    per_sensor = 2 * (
        ANYTOUCH_PATCHES * ANYTOUCH_PATCH_IN * ANYTOUCH_WIDTH
        + seq * (ANYTOUCH_PARAMS + ANYTOUCH_WIDTH * ANYTOUCH_PROJ)
        + ANYTOUCH_TO_LM * ANYTOUCH_PROJ * LM_WIDTH
    )
    per_sensor += attention(seq, seq, ANYTOUCH_WIDTH, ANYTOUCH_LAYERS)
    return CAMERAS[model] * per_image + TACTILE[model] * per_sensor


def prefix_forward(model: str) -> int:
    p = prefix_tokens(model)
    return encoders(model) + 2 * LM_PARAMS * p + attention(p, p, ATTN_DIM, LM_LAYERS)


def suffix_forward(model: str) -> int:
    """Action expert on the 50 action tokens, attending to the prefix and to themselves."""
    p, s = prefix_tokens(model), ACTION_HORIZON
    return 2 * s * (EXPERT_PARAMS + 2 * ACTION_DIM * EXPERT_WIDTH) + attention(s, p + s, ATTN_DIM, EXPERT_LAYERS)


def forward(model: str) -> int:
    return prefix_forward(model) + suffix_forward(model)


def rollout(model: str, steps: int = ROLLOUT_STEPS) -> int:
    """sample_actions: the prefix once into the KV cache, then one expert forward per Euler step."""
    return prefix_forward(model) + steps * suffix_forward(model)


# --------------------------------------------------------------------------- runs

_NAME = re.compile(r"^(?P<task>[a-z0-9_]+?)_(?P<kind>A|B|C|OPSD|D_w\d+(?:\.\d+)?)(?:_[A-Za-z0-9_.]+)?$")


@dataclasses.dataclass
class Run:
    name: str
    kind: str
    steps: int

    def per_step(self) -> tuple[float, float]:
        """(model FLOPs, hardware FLOPs) of one step, whole batch."""
        f_a, f_b = forward("A"), forward("B")
        if self.kind in ("A", "B"):
            f = forward(self.kind)
            grad, extra = 3 * f, 0
        elif self.kind == "C":
            f, grad, extra = f_b, 3 * f_b, f_a
        elif self.kind == "D":
            f, grad, extra = f_b, 3 * f_b, f_a + f_b
        elif self.kind == "OPSD":
            f, grad, extra = f_a, 3 * f_a, f_a + rollout("A")
        else:
            raise ValueError(self.kind)
        model = BATCH_SIZE * (grad + extra)
        if self.kind == "OPSD":
            model += self.report_flops() / self.steps
        return model, model + BATCH_SIZE * f

    def report_flops(self) -> float:
        """OPSDModel.report on rank 0: teacher and student on the demo path, one student
        rollout, then student, self-teacher and frozen teacher at each of the K points."""
        reports = self.steps // REPORT_INTERVAL + 1  # every 250 steps plus step 1
        per = (2 + 4 * ROLLOUT_STEPS) * forward("A") + rollout("A")
        return reports * REPORT_SAMPLES * per

    def summary(self) -> dict:
        model, hardware = self.per_step()
        return {
            "run": self.name,
            "kind": self.kind,
            "steps": self.steps,
            "batch_size": BATCH_SIZE,
            "per_step_model": model,
            "per_step_hardware": hardware,
            "total_model": model * self.steps,
            "total_hardware": hardware * self.steps,
        }


def parse_run(spec: str) -> Run:
    name, _, steps = spec.partition("=")
    match = _NAME.match(name)
    if not match:
        raise SystemExit(f"'{name}' is not a run name (gc_A, gc_B, gc_C, gc_D_w2, gc_OPSD, gc_OPSD_frozen, ...)")
    kind = "D" if match["kind"].startswith("D") else match["kind"]
    if steps:
        n = int(steps)
    elif name in KNOWN_STEPS:
        n = KNOWN_STEPS[name]
    else:
        raise SystemExit(f"steps of {name} unknown: write {name}=<steps>")
    return Run(name, kind, n)


# --------------------------------------------------------------------------- --verify

def _header(path: pathlib.Path) -> dict:
    with path.open("rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(size))
    header.pop("__metadata__", None)
    return {key: value["shape"] for key, value in header.items()}


def _numel(shape) -> int:
    n = 1
    for s in shape:
        n *= s
    return n


def _sum_linear(shapes: dict, prefix: str, names: tuple[str, ...]) -> tuple[int, int]:
    """(per-token linear parameters, number of layers) of the 2-D weights under prefix.layers.N."""
    pattern = re.compile(re.escape(prefix) + r"\.layers\.(\d+)\.(?:" + "|".join(map(re.escape, names)) + r")\.weight$")
    total, layers = 0, set()
    for key, shape in shapes.items():
        m = pattern.match(key)
        if m and len(shape) == 2:
            total += _numel(shape)
            layers.add(m[1])
    return total, len(layers)


GEMMA = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
         "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
VIT = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.out_proj", "mlp.fc1", "mlp.fc2")


def verify(repo: pathlib.Path) -> int:
    failures = []

    def check(what, got, want):
        ok = got == want
        print(f"  {'ok  ' if ok else 'FAIL'} {what}: {got}" + ("" if ok else f" (constant {want})"))
        if not ok:
            failures.append(what)

    out = repo / "outputs" / "training"
    for model, path in (("A", out / "openvtla/gc/gc_A/20000/model.safetensors"),
                        ("B", out / "pi05/gc/gc_B/20000/model.safetensors")):
        print(f"{path}")
        shapes = _header(path)
        pg = "paligemma_with_expert.paligemma.model"
        check("LM linear params", _sum_linear(shapes, f"{pg}.language_model", GEMMA), (LM_PARAMS, LM_LAYERS))
        check("expert linear params",
              _sum_linear(shapes, "paligemma_with_expert.gemma_expert.model", GEMMA), (EXPERT_PARAMS, EXPERT_LAYERS))
        check("SigLIP linear params",
              _sum_linear(shapes, f"{pg}.vision_tower.vision_model.encoder", VIT), (SIGLIP_PARAMS, SIGLIP_LAYERS))
        check("SigLIP tokens per image", shapes[f"{pg}.vision_tower.vision_model.embeddings.position_embedding.weight"][0],
              IMAGE_TOKENS)
        check("LM q heads x head_dim", shapes[f"{pg}.language_model.layers.0.self_attn.q_proj.weight"][0], ATTN_DIM)
        check("LM kv heads x head_dim", shapes[f"{pg}.language_model.layers.0.self_attn.k_proj.weight"][0],
              KV_HEADS * HEAD_DIM)
        check("expert q heads x head_dim",
              shapes["paligemma_with_expert.gemma_expert.model.layers.0.self_attn.q_proj.weight"][0], ATTN_DIM)
        check("action in proj", shapes["action_in_proj.weight"], [EXPERT_WIDTH, ACTION_DIM])
        at = "anytouch2_encoder.encoder"
        has_touch = any(key.startswith(at) for key in shapes)
        check("has tactile encoder", has_touch, TACTILE[model] > 0)
        if has_touch:
            check("AnyTouch linear params",
                  _sum_linear(shapes, f"{at}.touch_model.encoder", VIT), (ANYTOUCH_PARAMS, ANYTOUCH_LAYERS))
            check("AnyTouch patches", shapes[f"{at}.touch_model.embeddings.position_embedding.weight"][0] - 1,
                  ANYTOUCH_PATCHES)
            check("AnyTouch sensor tokens + CLS", shapes[f"{at}.sensor_token"][1] + 1, ANYTOUCH_EXTRA)
            check("AnyTouch patch kernel",
                  _numel(shapes[f"{at}.touch_model.embeddings.patch_embedding.weight"][1:]), ANYTOUCH_PATCH_IN)
            check("AnyTouch projection", shapes[f"{at}.touch_projection.weight"], [ANYTOUCH_PROJ, ANYTOUCH_WIDTH])

    print("training configs (training/run.py)")
    try:
        sys.path.insert(0, str(repo / "training"))
        from tacguide import configs  # noqa: PLC0415

        built = {model: configs.base_config(f"gc_{model}") for model in ("A", "B")}
    except Exception as error:  # noqa: BLE001
        print(f"  skipped: cannot build the training configs here ({error!r});"
              " run with $TG/venv/bin/python after `source training/tacguide_env.sh`")
        failures.append("configs not checked")
    else:
        for model, cfg in built.items():
            m = cfg.model
            print(f" gc_{model}")
            check("batch size", cfg.batch_size, BATCH_SIZE)
            check("action horizon", m.action_horizon, ACTION_HORIZON)
            check("max_token_len", m.max_token_len, LANG_TOKENS)
            check("variants", (m.paligemma_variant, m.action_expert_variant), ("gemma_2b", "gemma_300m"))
            tactile = set(getattr(m, "tactile_image_keys", ()))
            keys = tuple(m.image_keys)
            n_tac = sum(key in tactile for key in keys) if m.tactile_encoder_type == "anytouch2" else 0
            check("camera slots", len(keys) - n_tac, CAMERAS[model])
            check("tactile slots", n_tac, TACTILE[model])
            if n_tac:
                check("AnyTouch frames/stride", (m.anytouch_num_frames, m.anytouch_stride), (4, 2))
                check("AnyTouch tokens to LM", 6 * m.anytouch_keep_cls_sensor_tokens + m.anytouch_patch_tokens_per_side,
                      ANYTOUCH_TO_LM)
    print("verify:", "FAILED " + ", ".join(failures) if failures else "all constants match")
    return 1 if failures else 0


# --------------------------------------------------------------------------- main

def _fmt(x: float) -> str:
    return f"{x:.3e}"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="*", help="run names, optionally name=steps (default: gc_A gc_B gc_OPSD_frozen)")
    parser.add_argument("--json", action="store_true", help="print JSON instead of a table")
    parser.add_argument("--verify", action="store_true", help="check the constants against checkpoints and configs")
    parser.add_argument("--repo", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parents[2],
                        help="repository root holding outputs/training (for --verify)")
    args = parser.parse_args(argv)
    if args.verify:
        return verify(args.repo)

    runs = [parse_run(spec) for spec in (args.runs or list(KNOWN_STEPS))]
    rows = [run.summary() for run in runs]
    if args.json:
        print(json.dumps(rows, indent=2))
        return 0
    print(f"one forward per sample: A {forward('A') / 1e12:.2f} TFLOPs ({prefix_tokens('A')} prefix tokens), "
          f"B {forward('B') / 1e12:.2f} TFLOPs ({prefix_tokens('B')} prefix tokens), batch {BATCH_SIZE}")
    print(f"{'run':<16}{'steps':>7}{'per step':>12}{'total (model)':>16}{'total (+recompute)':>20}")
    for row in rows:
        print(f"{row['run']:<16}{row['steps']:>7}{_fmt(row['per_step_model']):>12}"
              f"{_fmt(row['total_model']):>16}{_fmt(row['total_hardware']):>20}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
