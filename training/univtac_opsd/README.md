# OPSD on UniVTAC (SimpleTouch)

This directory ports OPSD, our on-policy self-distillation (`training/tacguide/opsd.py`, `train_opsd.py`), to the UniVTAC
benchmark. It is a thin layer over the public SimpleTouch code
([PIER-Lab/SimpleTouch](https://github.com/PIER-Lab/SimpleTouch)), written against
commit `212506b298fad7828651d34dd678fa3b97cf6fd5` (2026-11-24). Everything except the
OPSD-specific parts is imported from SimpleTouch, not copied: the Pi0.5 model, the
UniVTAC loader, the FSDP SFT worker, the frozen-teacher loading and the shared-query
objective of TacitTouch (`scripts/tacittouch/`).

## What it is

| | OPSD on gc (`training/tacguide`) | OPSD on UniVTAC (this directory) | TacitTouch on UniVTAC (SimpleTouch `scripts/tacittouch`) |
| --- | --- | --- | --- |
| teacher | gc_A (OpenVTLA + AnyTouch2), frozen | released SimpleTouch checkpoint (Pi0.5 + tactile expert + T3), frozen | same |
| student | the teacher with touch masked | SimpleTouch's vision-only Pi0.5 **initialised from the teacher**, tactile expert and T3 removed | vision-only Pi0.5 from `pi05_base` |
| loss | velocity MSE at the student's own sampler point | same | velocity + 0.01 × 18-layer feature MSE + demonstration flow matching |
| query step | q_i ~ U{0..9} per sample | per sample (default), or per batch (`actor.model.opsd.query_mode=per_batch`, ablation) | one q per batch |
| schedule | 5000 steps, batch 64, 250 warm-up steps to 2.5e-5, cosine to 2.5e-6 | same | 20000 steps, 1000 warm-up to 5e-5, cosine to 5e-6 |

What OPSD on UniVTAC does differently from the gc version:

- **Separate student model.** On gc the student is the teacher with touch masked, sharing its weights. Here SimpleTouch's tactile path is a separate third Gemma expert plus a T3 encoder. Removing them leaves exactly SimpleTouch's vision-only Pi0.5, so the student is a separate model holding a copy of the teacher's vision weights. This also means its checkpoints are ordinary SimpleTouch vision-only checkpoints.
- **Step 0 equals the teacher without touch.** The teacher's vision prefix pass never uses the tactile expert. So the untrained student's velocity equals the teacher's velocity when the tactile cache is not built (test 2). Step 0 is therefore "the teacher with its tactile expert removed", and it can be evaluated zero-shot (see below).

Target task: `insert_hole`, head camera only, H=50 chunks, 10 Euler steps. SimpleTouch's evaluator executes 25 actions per chunk for this task by default. The launcher reuses TacitTouch's per-task camera table, so other tasks work too: set `OPSD_TASK`.

## Files

Copy or symlink `scripts/opsd` into a SimpleTouch checkout as `scripts/opsd`, or put this directory on `PYTHONPATH`. SimpleTouch's `scripts` is a namespace package, so either way works and nothing in SimpleTouch is edited.

| file | what |
| --- | --- |
| `scripts/opsd/init_from_teacher.py` | builds the student's initial weights from the teacher checkpoint. It drops every key matched by SimpleTouch's `_is_tactile_state_key` (`tactile_encoder.*`, `tactile_expert_*`, slot `.2.` of every Gemma layer, `llm.final_norms.2`). The kept keys must equal a freshly built vision-only Pi0.5 key for key and shape for shape; otherwise it fails and lists the differences. Tensors are written unchanged to `model.safetensors`, together with `opsd_init.json` (teacher identity, counts) |
| `scripts/opsd/settings.py` | `OPSDSettings`: TacitTouch's settings with feature and demonstration weights forced to 0, plus `query_mode` and `student_init`. `validate_training_config` runs TacitTouch's checks and verifies that `model_path` is the init made from this exact teacher (by the SHA-256 of its `_SUCCESS`) |
| `scripts/opsd/objective.py` | the velocity loss. `per_batch` calls SimpleTouch's `distillation_losses` (with `collect_features=False`). `per_sample` uses the same augmentation and helpers but draws q_i per sample, rolls the detached student sampler to max q_i and gathers each sample's own x_{q_i}, t_{q_i}. Under FSDP, max q_i is all-reduced so every rank runs the same number of forwards |
| `scripts/opsd/training.py` | `OPSDActionModel` and `OPSDSftWorker`: subclasses of TacitTouch's, swapping in the loss. The teacher stays outside the module tree, so it is not sharded, optimised or saved |
| `scripts/opsd/train.py` | hydra entry point: SimpleTouch's `train_vla_sft.py` with the OPSD worker. Theirs picks its worker from a fixed list |
| `scripts/opsd/config/opsd/univtac.yaml` | hydra overlay applied after `+tacittouch=univtac`: steps, schedule, weights 0, `model_path` = student init |
| `scripts/opsd/train_univtac.sh` | launcher (mirrors `scripts/tacittouch/train_univtac.sh`) |
| `scripts/opsd/export_zero_shot.py` | writes the zero-shot "teacher without tactile expert" as a SimpleTouch evaluation checkpoint, with no training step |
| `tests/` | CPU unit tests (see below) |

## Setup on a fresh GPU machine

```bash
git clone https://github.com/PIER-Lab/SimpleTouch && cd SimpleTouch
git checkout 212506b298fad7828651d34dd678fa3b97cf6fd5
# Follow SimpleTouch's README: policy environment, UniVTAC demonstrations and assets
# (pi05 base, PaliGemma tokenizer, T3-large, task norm stats).
python scripts/simpletouch/download_checkpoint.py --task insert_hole   # the released teacher
ln -s /path/to/TacGuide/training/univtac_opsd/scripts/opsd scripts/opsd
```

## Train

```bash
export OPSD_TASK=insert_hole
export TEACHER=/path/to/insert_hole/global_step_XXXXX        # completed SimpleTouch teacher (has _SUCCESS)
python scripts/opsd/init_from_teacher.py --teacher $TEACHER --output /path/to/opsd_init/insert_hole

export SIMPLETOUCH_DATA_ROOT=/path/to/univtac/dataset         # <root>/insert_hole/clean/
export SIMPLETOUCH_NORM_STATS_PATH=$TEACHER/norm_stats.json   # the teacher's own statistics
export SIMPLETOUCH_TOKENIZER_PATH=/path/to/paligemma_tokenizer.model
export SIMPLETOUCH_T3_PATH=/path/to/t3_large
export TACITTOUCH_TEACHER_CHECKPOINT=$TEACHER
export OPSD_STUDENT_INIT=/path/to/opsd_init/insert_hole
export SIMPLETOUCH_NUM_GPUS=1                                 # must divide 64; 1 card: micro batch 64, memory untested
bash scripts/opsd/train_univtac.sh                            # extra Hydra overrides go at the end
# ablation: bash scripts/opsd/train_univtac.sh actor.model.opsd.query_mode=per_batch
```

Checkpoints are written every 1000 steps under `$SIMPLETOUCH_OUTPUT_ROOT` (default `./outputs`), in SimpleTouch's layout, as `.../global_step_<N>/`. TacitTouch's memory figures (teacher plus student on each rank) apply.

## Evaluate

The trained student, with SimpleTouch's vision-only evaluator, unchanged:

```bash
export TACITTOUCH_TASK=insert_hole
export TACITTOUCH_CHECKPOINT=/path/to/outputs/.../global_step_5000
bash scripts/tacittouch/evaluate_univtac.sh
```

The zero-shot baseline (step 0, the teacher with its tactile expert and T3 removed), with no training:

```bash
python scripts/opsd/export_zero_shot.py --teacher $TEACHER \
    --tokenizer $SIMPLETOUCH_TOKENIZER_PATH --output /path/to/opsd_zero_shot/insert_hole/global_step_0
TACITTOUCH_TASK=insert_hole TACITTOUCH_CHECKPOINT=/path/to/opsd_zero_shot/insert_hole/global_step_0 \
    bash scripts/tacittouch/evaluate_univtac.sh
```

`export_zero_shot.py` writes the same inference-bundle layout as SimpleTouch's `scripts/simpletouch/export_checkpoint.py`: `actor/model_state_dict/full_weights.pt`, a flat `config.yaml`, `norm_stats.json`, and a `_SUCCESS` with `bundle_type: inference`. That script cannot be used directly because it rejects models without a tactile expert. The evaluator's completion check accepts this layout, and the output is checked with SimpleTouch's validator before it is returned.

Before comparing numbers, calibrate the evaluator on this machine: evaluate the released teacher itself with SimpleTouch's teacher evaluator (`scripts/simpletouch/evaluate_univtac.sh`) and check that it reproduces the published score.

## Tests

```bash
SIMPLETOUCH_ROOT=/path/to/SimpleTouch python -m pytest -q training/univtac_opsd/tests
```

The tests use SimpleTouch's real code on tiny models. Gemma is shrunk to 2 layers, SigLIP is the `mu/14` variant, and the T3 encoder is a small stub with T3's output shape.

1. **Bitwise init, no tactile modules.** The init is loaded through SimpleTouch's own `get_model` (strict, as the SFT worker loads it). Every student tensor equals the teacher's bit for bit, with the same dtype. The student has no T3, no `tactile*` keys and no third Gemma slot. The mapping is exhaustive: a missing, extra or reshaped key raises an error.
2. **Zero-shot equality.** At the same noisy point (x_t, t) and on the same augmented images, the initial student's velocity equals, to 0 tolerance, the teacher's velocity computed without the tactile expert cache. Two sanity checks keep this from being vacuous: touch does change the teacher's velocity, and the context does change the student's.
3. **Velocity-only loss.** Settings reject a nonzero feature weight, a nonzero demonstration weight, or an unknown `query_mode`. `sft_forward` returns only the velocity loss and never runs a demonstration pass. The composed Hydra config equals the gc OPSD recipe. SimpleTouch's `openpi_cosine` scheduler, with the overlay's numbers, matches openpi's `CosineDecaySchedule` (the gc OPSD schedule) at the warm-up and decay boundaries.
4. **One optimiser step.** It changes the student (the VLM and the action head) and not the teacher. The teacher gets no gradients and is not in the optimiser.
5. **Checkpoint layout.** The OPSD model's state dict has the same keys and shapes as SimpleTouch's native `OpenPiPytorchSFTActionModel` on the same student, so the native worker saves the native layout. The zero-shot export passes SimpleTouch's completion validation, and the evaluator helpers then read it: contract, task, head camera, no tactile expert, `--tactile-mode false`, bundled norm stats. Its weights load strictly into a fresh vision-only Pi0 and equal the stripped teacher.
6. **Query sampling.**
   - per_sample draws distinct q across a batch, and each sample's point is exactly x_{q_i} of the full trajectory, at t_{q_i} = 1 − q_i/10.
   - The loss equals the MSE at those points.
   - With every q_i = k, per_sample and per_batch both reproduce SimpleTouch's `distillation_losses(query_index=k)` exactly, for k = 0, 4, 9.

**Test status:** see the run record at the bottom of this file.

Running in TacGuide's venv: it lacks `ray`, `timm`, `accelerate` and `hydra`. `tests/conftest.py` registers placeholder modules for the first three, which SimpleTouch imports at module level but these tests never call; in SimpleTouch's environment they are installed and no placeholder is used. The Hydra composition test is skipped when hydra is missing.

Not tested on CPU (needs the real environment, data and checkpoints):

- the Ray/FSDP launch through `train.py` / `train_univtac.sh`;
- `init_from_teacher.py` on the real teacher (the same functions are tested on the tiny one);
- the evaluator actually running the exported checkpoint in simulation.

The first GPU run should check:

- the init log (`opsd_init.json`: dropped prefixes `llm`, `tactile_encoder`, `tactile_expert_*`);
- that the first logged `action_distillation_loss` is small but nonzero;
- that a short evaluation of the zero-shot export runs end to end.

## Known caveats

- `query_mode` is not part of SimpleTouch's resume fingerprint, which only knows TacitTouch fields. Do not resume a run with a different `query_mode`.
- With per_sample on several ranks, each rank draws its own q_i; ranks run up to the global max q of the step. The extra Euler steps are discarded.
- Each rank holds a full frozen teacher, as in TacitTouch.

## Test run record

2026-12-07, TacGuide venv on the training machine (CPU only, SimpleTouch 212506b on PYTHONPATH):
`14 passed, 1 skipped`. Skipped: the Hydra composition test (hydra not installed there); it must
run on the GPU machine. Test 5 initially failed because it expected the evaluator's loader to keep
float32; SimpleTouch's `strip_wrapper_prefix` casts every floating tensor to bfloat16 on load (as for
its released checkpoints). The bundle itself stores the tensors unchanged; the test now checks both.
