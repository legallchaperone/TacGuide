# TacGuide: distillation, extrapolation and guided inference

Additions on top of the bundled OpenVTLA training code (`training/run.py`,
`training/openpi_runtime`). Nothing here edits those files.

| Experiment | What it is | How it is trained |
| --- | --- | --- |
| `gc_A` | teacher, vision + tactile | `training/tacguide.sh train gc_A <gpu>` |
| `gc_B` | plain student, vision only | `training/tacguide.sh train gc_B <gpu>` |
| `gc_C` | distilled student, w = 1 | `tacguide/train_distill.py gc_C` |
| `gc_D_w<w>` | extrapolated student | `tacguide/train_distill.py gc_D_w2` |
| `gc_OPSD` | on-policy self-distilled OpenVTLA, served with touch masked | `tacguide/train_opsd.py gc_OPSD` |
| `gc_TT` | TacitTouch baseline: vision-only pi0.5 distilled from gc_A | `tacguide/train_tacittouch.py gc_TT` |
| `gc_AmaskFT`, `gc_OPSDfromB`, `gc_BB` | OPSD controls (below) | `train_opsd.py` / `train_tacittouch.py` |

On the training machine run `source training/tacguide_env.sh` first and use
`$TG/venv/bin/python` from the repository root.

## Training C and D

```bash
$TG/venv/bin/python training/tacguide/train_distill.py gc_C            # needs gc_A only
$TG/venv/bin/python training/tacguide/train_distill.py gc_D_w2         # needs gc_A and gc_B
$TG/venv/bin/python training/tacguide/train_distill.py gc_D_w2 --resume
```

Each step draws noise and a time step once, builds `x_t = t·noise + (1 − t)·actions`
as the runtime does, evaluates the frozen teachers and regresses

    target = v_B + w · (v_A − v_B)

The student is initialised and optimised exactly like `gc_B` (its config is derived
from `gc_B` in `configs.py`), and its checkpoints are ordinary vision-only
checkpoints under `outputs/training/pi05/gc/<name>`, served like `gc_B`
(`training/serve.py --task gc --model pi05 --exp-name gc_C`). Details that matter:

- The three models share one preprocessing call, so they see the same random crop,
  rotation and colour jitter.
- The batch comes from the vision + tactile pipeline. The student and B get the two
  cameras picked out of it under the vision model's names; tactile never reaches them.
- A, B and the student must share state/action normalisation statistics. This is
  verified at start-up and the run aborts if they differ.
- Teachers are loaded as in serving (bfloat16 backbone, eval mode), are not part of
  the student module, and their SHA-256 parameter hashes are checked at every
  checkpoint save and at the end.
- The target is computed as `(1 − w)·v_B + w·v_A`, the same value written so that
  w = 1 and w = 0 are exact in floating point.
- wandb is off unless `--wandb` is passed; the loss is logged to stdout every 100 steps.
- The runtime's PyTorch trainer has no EMA, so there is no EMA to switch off. If
  memory is short, `--teacher-device cuda:1` moves the teachers to a second card.

Plan checks:

```bash
# teacher hashes unchanged over 10 steps
... train_distill.py gc_D_w2 --exp-name hashcheck --steps 10 --no-save --no-wandb
# memory: batch 64, 100 steps, base weights standing in for A and B
... train_distill.py gc_D_w2 --exp-name memtest --steps 100 --no-save --no-wandb --base-standin --summary memtest.json
```

## OPSD (on-policy self-distillation)

One OpenVTLA model, initialised from gc_A, is both teacher and student
(`tacguide/opsd.py`):

- teacher mode: the model with its tactile tokens;
- student mode: the same weights with the tactile images zeroed and their tokens
  masked out of attention. This is the deployed policy; its output does not
  depend on touch.

Each step the student mode runs its own 10-step Euler sampler from noise (no
gradient, identical to serving), a point x_j, j ~ U{0..9}, is taken from that
trajectory, and the student-mode velocity there is regressed on the teacher-mode
velocity (stop-gradient). Pure OPSD: no demonstration or feature term. The tactile
encoder is frozen. Learning rate: 250 warm-up steps to 2.5e-5, cosine to 2.5e-6. Nothing anchors teacher mode, so the log reports its drift:

```bash
$TG/venv/bin/python training/tacguide/train_opsd.py gc_OPSD --save-interval 1000   # 5000 steps from gc_A/20000
grep "opsd report" <log>   # teacher_fm, student_fm, gap_demo, gap_rollout
```

Serving (client keeps the vision+tactile deploy config; the clips are discarded):

```bash
$TG/venv/bin/python training/tacguide/serve_guided.py --strong gc_OPSD --step 1000 --port 8000
$TG/venv/bin/python training/tacguide/serve_guided.py --strong gc_A --mask-touch --port 8000   # step 0
$TG/venv/bin/python training/tacguide/serve_guided.py --strong gc_OPSD --teacher-mode --port 8000
```

## TacitTouch baseline (gc_TT)

Port of TacitTouch (arXiv 2611.28697; reference code PIER-Lab/SimpleTouch
`scripts/tacittouch/`, commit 212506b) onto our runtime (`tacguide/tacittouch.py`).
Teacher: gc_A (latest checkpoint, i.e. 20000), frozen, with touch. Student: a separate
vision-only pi0.5 with gc_B's config, initialised from the pi0.5 base weights (as gc_B),
saved as an ordinary pi0.5 checkpoint under `outputs/training/pi05/<task>/<task>_TT`.

Each step: one augmentation for both models; one query index q ~ U{0..9} per batch (per worker);
the student's own 10-step Euler sampler (no gradient) gives x_q, t_q = 1 - q/10; then

    loss = MSE(v_S(x_q), v_A(x_q))                                   velocity
         + 0.01 * mean_l MSE(h_S^l, h_A^l)                           18 action-expert block
                                                                     outputs, action tokens
         + 1 * flow-matching loss on the demonstrations               separate pass

Recipe: 20000 steps, batch 64, AdamW, 1000 warm-up steps to 5e-5, cosine to 5e-6.

```bash
$TG/venv/bin/python training/tacguide/train_tacittouch.py gc_TT --gpus 4 --save-interval 2000
grep "tacittouch step=" <log>    # velocity, feature, demonstration, loss
# plumbing / memory, base weights as teacher:
... train_tacittouch.py gc_TT --exp-name tt_memtest --steps 20 --no-save --base-standin --log-interval 5
# serve like gc_B (vision deploy config deploy_grasp_chip_vision)
$TG/venv/bin/python training/tacguide/serve_guided.py --strong gc_TT --port 8000
```

For another task use `<task>_TT` (e.g. `rc_TT`); the teacher is `<task>_A`.

## OPSD controls (<task>_AmaskFT, <task>_OPSDfromB, <task>_BB)

Generic kinds, like `_OPSD` and `_TT`: any task with `<task>_A` and `<task>_B`. All three
use the gc_OPSD recipe (`configs.OPSD_RECIPE`: 5000 steps, batch 64, 250 warm-up steps
to 2.5e-5, cosine to 2.5e-6) and the same save interval as the gc_OPSD run.

| Kind | Student (init) | Teacher | Loss |
| --- | --- | --- | --- |
| `_AmaskFT` | OpenVTLA from `<task>_A` latest, touch masked as in OPSD | none | demonstration flow matching only |
| `_OPSDfromB` | vision-only pi0.5 from `<task>_B` latest | frozen `<task>_A`, with touch | velocity on the student's own trajectory only |
| `_BB` | vision-only pi0.5 from `<task>_B` latest | frozen `<task>_B` | velocity on the student's own trajectory only |

`_OPSDfromB` / `_BB` reuse the TacitTouch code with feature and demonstration weights 0
and one query index per sample, as OPSD (`--query-sampling per_sample`; TT keeps one per batch). `_AmaskFT` is served with
touch masked, like gc_OPSD; the other two are served like gc_B.

```bash
$TG/venv/bin/python training/tacguide/train_opsd.py gc_AmaskFT --save-interval 1000
$TG/venv/bin/python training/tacguide/train_tacittouch.py gc_OPSDfromB --save-interval 1000
$TG/venv/bin/python training/tacguide/train_tacittouch.py gc_BB --save-interval 1000
```

## Guided inference

```bash
# CFG(A, B): client sends tactile clips (vision + tactile deploy config)
$TG/venv/bin/python training/tacguide/serve_guided.py --strong gc_A --weak gc_B --w 2 --port 8000
# zero-training extrapolation: no tactile (vision deploy config)
$TG/venv/bin/python training/tacguide/serve_guided.py --strong gc_C --weak gc_B --w 2 --port 8000
```

Every denoising step uses `v = v_weak + w·(v_strong − v_weak)` with one shared
initial noise and one shared `x_t`. With `--seed` (default 0) request k of an episode
always receives the same noise; start a single model through the same script
(`--strong gc_A` alone) to compare it with a guided run episode by episode.

## Scheduler

`gpu_queue.py` (standard library only) starts the best ready job from
`queue.gc.json` whenever cards are available: one card with room for the student and
the teachers, or the student on one card and the teachers on a second
(`--teacher-device cuda:1`). It never shares a card with another TacGuide process.
See the docstring for commands.

Measured at batch 64 (100 steps, w = 2, both teachers): student card 43.4 GB peak
allocated / 53.0 GB reserved, teacher card 22.9 GB / 31.4 GB.

## Training FLOPs

`flops.py` (standard library only) is the one way training compute is counted. Use it
rather than estimating by hand, so numbers agree across write-ups.

```bash
python3 training/tacguide/flops.py                           # gc_A, gc_B, gc_OPSD_frozen
python3 training/tacguide/flops.py gc_C=20000 gc_D_w2=20000  # other runs: name=steps
python3 training/tacguide/flops.py --json
$TG/venv/bin/python training/tacguide/flops.py --verify      # training machine
```

It counts matrix multiplications only, at 2 FLOPs per multiply-add, from the
architecture constants at the top of the file. It reports two totals:

- model FLOPs: a training pass counts as 3 forwards (forward plus backward);
- with recompute: 4 forwards, adding the forward that gradient checkpointing redoes.

The docstring gives the per-step formula of each run kind. Steps re-run after a crash
are not counted.

`--verify` checks every constant against the gc_A/gc_B checkpoint headers and the
training configs. Re-run it after changing the model, inputs or batch size.

| run | steps | total (model) | total (with recompute) |
| --- | --- | --- | --- |
| gc_A | 20000 | 1.47e19 | 1.96e19 |
| gc_B | 20000 | 1.79e19 | 2.39e19 |
| gc_OPSD_frozen | 5000 | 6.34e18 | 7.56e18 |

## Tests

```bash
$TG/venv/bin/python -m pytest training/tacguide/tests -q
```

They build real `PI0Pytorch` models shrunk to CPU size and check, among others:
target equals `v_A` at w = 1 and `v_B` at w = 0; teachers unchanged after 10
optimiser steps; no tactile in the student's input; guided sampling equal to the
strong model at w = 1 and to the weak model at w = 0, element for element.
