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
| `scripts/opsd/collect/recorder.py` | on-policy rounds, simulator side: a subclass of SimpleTouch's UniVTAC client plugin that acts exactly like it and records every step (cameras, both tactile sensors, joints) as demonstration-format HDF5 |
| `scripts/opsd/collect/driver.py`, `sim_python.sh` | start SimpleTouch's evaluator driver unchanged with the recorder attached to the plugin at import time |
| `scripts/opsd/collect_rollouts.sh` | simulator-side launcher: SimpleTouch's `eval_simpletac.sh` on fresh seeds, recording |
| `scripts/opsd/collect/tunnel.sh`, `sync_rollouts.sh` | reverse SSH tunnel that reconnects; pull finished episodes while collecting |
| `scripts/opsd/aggregate.py` | builds a round: links to demonstrations and rollouts (a rollout recorded at another image size is copied with its images shrunk to the demonstrations'), a held-out split by seed, statistics files derived from the teacher's |
| `scripts/opsd/init_from_student.py` | the student's initial weights for a round, from an earlier OPSD training checkpoint (bitwise, lineage checked) |
| `scripts/opsd/config/opsd_round/onpolicy.yaml`, `train_onpolicy.sh` | overlay and launcher of one round: constant learning rate after a short warm-up, a checkpoint per pass |
| `scripts/opsd/heldout_loss.py` | the velocity loss on the held-out rollouts, on identical draws for every checkpoint |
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

## On-policy rounds (environment rollouts)

The first phase above is on-policy only inside the flow: the student's own sampler points, but the demonstrations' states. A round adds the outer level, as in multi-teacher on-policy distillation for flow policies (arXiv 2610.21522): the current student acts in the simulator, the states it reaches are recorded together with touch, and the frozen tactile teacher labels them at training time. The loss, the per-sample query step and full fine-tuning are unchanged. Different from that paper, a round is coarse and aggregates data (DAgger style): a few hundred episodes, added to the demonstrations and to earlier rounds' rollouts, trained for a few passes.

What is stored and what is not: only observations are stored (head and wrist image, both tactile sensors' `rgb` and `rgb_marker`, joints), for every action step, not only the steps at which the policy replans. The flow states and the teacher's velocities are computed during training from fresh noise, with the student as it is at that step. A recorded episode's joint trajectory is the student's own motion, so these files must never be trained on with a demonstration loss; OPSD has none (`OPSDSettings` rejects a nonzero weight).

One round, for `insert_hole` (paths are examples; no host name is needed in any file here):

```bash
# 1. Training machine: serve the current student, vision-only, and open the tunnel (each in its own tmux).
#    <N> is one training step throughout: the student that acts is the student the round starts from.
CKPT_PATH=/path/to/eval_bundle_or_checkpoint/global_step_<N> TASK=insert_hole USE_TACTILE=false PORT=8000 GPU_ID=0 \
    bash $SIMPLETOUCH_ROOT/scripts/univtac/serve_simpletac.sh
OPSD_SIM_HOST=<ssh alias of the simulation machine> PORT=8000 bash scripts/opsd/collect/tunnel.sh

# 2. Simulation machine, in the environment SimpleTouch's eval_simpletac.sh needs. Two episodes first.
export SIMPLETOUCH_ROOT=/path/to/SimpleTouch OPSD_COLLECT_DIR=/local/disk/rollouts_r1 OPSD_COLLECT_TAG=opsd_insert_hole_gs<N>
OPSD_TASK=insert_hole OPSD_EPISODES=2 bash /path/to/scripts/opsd/collect_rollouts.sh
#    ... check the two files on the training machine (step 3, 'aggregate.py build --heldout 0' on them, then the preflight of step 4), then the rest:
OPSD_TASK=insert_hole OPSD_EPISODES=218 OPSD_START_SEED=<printed by the launcher if the default overlaps> \
    bash /path/to/scripts/opsd/collect_rollouts.sh

# 3. Training machine: pull episodes as they finish, then build the round there.
OPSD_SIM_HOST=<alias> OPSD_REMOTE_DIR=/local/disk/rollouts_r1 OPSD_LOCAL_DIR=/path/to/rollouts_r1 bash scripts/opsd/collect/sync_rollouts.sh
python scripts/opsd/aggregate.py build --task insert_hole --demos $SIMPLETOUCH_DATA_ROOT --demo-episodes 0-49 \
    --rollouts /path/to/rollouts_r1 --teacher-norm-stats $TEACHER/norm_stats.json --heldout 20 --output /path/to/rounds/insert_hole_r1

# 4. Start the round from the student that collected the data.
python scripts/opsd/init_from_student.py --checkpoint /path/to/opsd_insert_hole/checkpoints/global_step_<N> \
    --teacher $TEACHER --output /path/to/opsd_init/insert_hole_r1
export OPSD_ROUND_ROOT=/path/to/rounds/insert_hole_r1 OPSD_ROUND_NAME=r1 OPSD_STUDENT_INIT=/path/to/opsd_init/insert_hole_r1
export SIMPLETOUCH_OUTPUT_ROOT=/abs/path/outputs OPSD_PASSES=3        # plus TEACHER, T3, tokenizer variables as above
OPSD_PREFLIGHT=1 bash scripts/opsd/train_onpolicy.sh                  # CPU only: config checks and real batches; no Ray, no model
bash scripts/opsd/train_onpolicy.sh                                   # extra Hydra overrides at the end

# 5. Choose a checkpoint: held-out loss per pass (GPU), then the simulator evaluation of the chosen one.
python scripts/opsd/heldout_loss.py --student $SIMPLETOUCH_OUTPUT_ROOT/opsd_onpolicy_insert_hole_r1/checkpoints/global_step_<N> \
    --round $OPSD_ROUND_ROOT --output heldout_<N>.json
```

How the pieces behave:

- **Collection is SimpleTouch's evaluator, unchanged.** `collect_rollouts.sh` sets `UNIVTAC_PYTHON` to `collect/sim_python.sh`, so `eval_simpletac.sh` starts its driver through `collect/driver.py`. That installs an import hook for `policy.SimpleTac.deploy_policy` and replaces `Policy` by the recording subclass; no file of SimpleTouch or UniVTAC is edited. It refuses to start if the plugin is not where the evaluator imports it from and exits with status 3 if the evaluator finished without constructing the recording policy. If the recorder aborts the collection, the process exits at once with status 4: the evaluator's own simulator shutdown is not reached, and finished episodes are already on disk. An exception of the evaluator or of the plugin itself (a simulator that does not start, a plugin that refuses the server) passes through with its own traceback and status.
- **Seeds.** Collection starts at seed 2000000 (the benchmark evaluates on 1000000-1000099; the launcher refuses anything below 2000000) and never records a seed twice. The held-out split is drawn by seed with a fixed generator and written to `round.json`; From the second round on, `--heldout-from <previous round.json>` keeps the earlier held-out seeds held out (give the earlier rollout directories again; a missing one is an error), keeps the rollouts the earlier round trained on in training, because the student that starts the round has seen them, and draws `--heldout` more only from the new rollouts. `round.json` lists carried and new held-out seeds separately.
- **Which episodes are kept.** Those the evaluator scored `success` or `failed`, read from its own worker metadata under the episode's seed. An episode that raised (`error`) is dropped. An episode whose score is not known yet stays as `<seed>.hdf5.partial` and is resolved by the next run. An observation that cannot be recorded (for example a task config without `rgb_marker`) stops the whole collection instead of failing every seed in turn.
- **Lost tunnel or server.** The simulator advances only inside `task.take_action`, so the recorder waits inside the request, reconnects and sends the same request again; the episode continues. If another checkpoint answers, or none for `OPSD_COLLECT_RECONNECT_TIMEOUT` (default 1800 s), the collection stops. The recorder puts its own limit on every wait, because SimpleTouch's client has none: its constructor retries a refused connection without end (it swallows every `OSError`), and a request waits for its answer without end. A request unanswered for `OPSD_COLLECT_RESPONSE_TIMEOUT` (default 300 s) counts as a lost connection. Only the first connection, made by the plugin before the recorder exists, still waits without limit, as in a plain evaluation: start the server and the tunnel first.
- **The round's statistics file.** SimpleTouch's loader checks every episode (frames, size, mtime) against the episode list inside `norm_stats.json`. `aggregate.py` therefore writes a derived file: the teacher's statistics unchanged, the episode list replaced. Build the round on the training machine after the files have arrived, because of the mtime check; `aggregate.py plan` (run by the launcher) repeats that check before any GPU is used. The teacher's checkpoint loader accepts only its own bundled file, so `OPSDSftWorker` loads the teacher with that one, and `validate_training_config` requires the two files' statistics to be equal.
- **Image sizes.** SimpleTouch's loader stacks the decoded frames of a batch as they are; resizing happens later, in the model. The evaluator's frozen runtime renders 640x360 camera images and 400x300 tactile images, the published demonstrations hold 480x270 and 320x240 (the same aspect ratios), so a batch with both cannot be stacked. The recorder keeps what the simulator delivered, which is what the acting policy's server received. `aggregate.py build` reads the sizes from the demonstrations and, for a rollout that differs, puts a copy into the round instead of a link: every image shrunk by area averaging and encoded again as the recorder does, everything else unchanged, the sizes it had in `round.json` and in the copy's `resized_from` attribute. A different aspect ratio or a rollout smaller than the demonstrations stops the build before anything is written. The copies take about 60% of the recordings' space again, per round. The `rgb_marker` images of that runtime show another marker grid than the demonstrations' and should not be used as if they were the same; the teacher reads `rgb`.
- **Schedule.** A round is a new run in its own output directory (`opsd_onpolicy_<task>_<round name>`; the launcher refuses an existing one). 100 warm-up steps, then constant 2.5e-5. `runner.max_steps` is `OPSD_PASSES` times the loader's steps per epoch, with a checkpoint after each pass.
- **Round init.** `init_from_student.py` writes the checkpoint's float32 tensors unchanged. The first phase's init was the teacher as SimpleTouch's evaluator loads it, in bfloat16; the acting policy on the server is also the bfloat16 cast of the checkpoint. The training model holds float32 parameters (the step-3000 checkpoint is float32 throughout, and so is the model as its config creates it), so a round continues from exactly the weights the first phase ended with.
- **Held-out loss.** It is the training loss, augmentation included, on frames no round trained on. A frame's query step and noise depend only on the frame; the augmentation is drawn per batch, so compare checkpoints at the same `--batch-size` and `--stride` (both are in the report). Paths come from the checkpoint's `config.yaml`; `--teacher`, `--tactile-encoder` and `--tokenizer` replace them if the files moved, and a teacher other than the one the student was distilled from is refused.
- **Preflight.** `OPSD_PREFLIGHT=1` in front of the launch command composes the same configuration, runs the OPSD and future-cache checks, builds SimpleTouch's real loader on the round and passes a shuffled batch plus the dataset's first and last frame through it (the last frame is a rollout's), then prints what would be trained and exits. It stops before `validate_cfg`, which creates the Ray cluster, so placement and the model are not covered. Its loader is one GPU's view; the steps per pass of the real launch are in the launcher's first line.

Before the first collection and the first round:

- The simulation machine's SimpleTouch needs its client plugin to accept a vision-only server (`eval_simpletac.sh` copies the plugin into the runtime directory at every start; the released one raises on the tactile image field). The failure now shows as the plugin's own traceback.
- Key authentication for ssh from the training machine to the simulation machine: `tunnel.sh` and `sync_rollouts.sh` never prompt (`ssh -o BatchMode=yes <alias> true` must succeed). The evaluator connects to 127.0.0.1 and `PORT` (default 8000), which is where the tunnel ends.
- During the two-episode run, stop the tunnel's ssh once. The recorder must print that the server is back and repeat the request, and the episode must finish: each request runs in a worker thread inside the simulator process, which no CPU test covers.
- After the two-episode run, look at the size of one `.hdf5` and of what the evaluator wrote under `$OPSD_COLLECT_DIR/evaluator` (it records a video per episode), and check that the remaining episodes fit on the disk.
- On one GPU set `OPSD_MICRO_BATCH` (8 or 16) and `actor.fsdp_config.gradient_checkpointing=true` yourself: the default micro-batch is 64 divided by the number of GPUs. The launcher prints the value it uses.
- `init_from_student.py` holds the 13 GB of weights in memory about twice while writing.

Launch helpers written for the first phase that assume its 5000 steps, its 1000-step checkpoint grid or its `opsd_<task>` output directory do not fit a round and must not be pointed at one.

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

On-policy rounds (`tests/test_onpolicy.py`); the simulator and the client plugin are stand-ins that follow the call order of SimpleTouch's reference `eval_policy.py` and plugin, the loader and statistics check are SimpleTouch's real ones:

7. **Recorder.**
   - An episode written by the recorder loads through `UniVTACHDF5Dataset` with the insert_hole tactile profile, with the live pixels (JPEG tolerance), channel order, state and joint targets, for both sensor naming schemes.
   - In the evaluator's call order (task reset before policy reset), a success, a step-limit failure and an early stop are kept under their own seed with the executed actions and replan flags; an episode that raised is dropped; a partial file left by a killed run is resolved from the evaluator's metadata.
   - A dropped connection is waited out and the same request repeated; another server, or none within the time limit, stops the collection with an exception the evaluator's `except Exception` cannot swallow. The time limit holds when the request is never answered and when connecting never returns. With SimpleTouch's real `WebsocketClientPolicy` over a real local socket: a server that is away for a second is waited for and answers the repeated request; a port that still accepts with nothing behind it ends the collection at the limit.
   - The driver, run as a real subprocess through `sim_python.sh`: the evaluator sees its own command line and sibling modules, an episode is recorded; status 3 if the policy is never constructed; status 4 at once when the recorder aborts; the evaluator's or the plugin's own exception before the policy exists leaves with its traceback and status 1; refusal if the plugin file or the tag is missing.
   - `collect_rollouts.sh` against a stand-in `eval_simpletac.sh`: the evaluator is started through `sim_python.sh` with the plain driver, fresh seeds and no tactile input to the policy; a first run with no rollout directory works; a recorded seed and the benchmark's seeds are refused.
8. **Round.** Links plus derived statistics pass SimpleTouch's `_load_stats` with the dataset's own episode lengths and paths, for both splits, and the teacher's original file does not (the check is real). Rollouts with larger images than the demonstrations' are copied with the demonstrations' sizes in both splits (same picture, same channel order, other streams and attributes equal, recordings untouched), a demonstration frame and such a rollout frame stack, the copies pass the loader's check, and a rollout of the same size stays a link; another aspect ratio or a smaller rollout is refused before anything is written. Held-out seeds are disjoint from training and reproducible. In the next round the earlier held-out seeds are carried over, the rollouts trained on before stay in training, new held-out seeds come only from new rollouts, and a missing earlier rollout directory is an error. A changed source file, a seed recorded twice, a wrong task, an unscored episode, a rollout without touch and another task's statistics are rejected. `steps_per_pass` equals `len(loader) // accumulation` of a real `DistributedSampler`/`DataLoader` pair.
9. **Round init and training-side changes.** `init_from_student` output is bitwise the checkpoint (float32 kept), loads strictly, records the parent, and rejects a checkpoint distilled from another teacher or a state that is not a vision-only student. Statistics that differ from the teacher's are rejected; the teacher's loading config points at its own file. The unreduced loss averages to the training loss; the held-out loss is identical across repeated calls and uses q = i mod 10 for frame i, with noise that does not depend on the batch a frame is in. The overlay composes (constant schedule, own experiment name, still velocity-only per-sample OPSD); `openpi_constant` warms up then stays at 2.5e-5; the launcher passes the round's sizes and refuses an existing output directory. Every shell script under `scripts/opsd` parses (`bash -n`); `sync_rollouts.sh` in single-pass mode exits with the transfer's status.

Not covered by any test or CPU check: the Ray/FSDP launch and a training step of a round, `heldout_loss.py`'s model and data loading (only its loss function is tested), and whether the simulator process exits by itself when the evaluator fails during start-up. The recorder inside the real simulator, serving and the tunnel were checked by the two-episode run in the record below.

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

2026-12-10, SimpleTouch's policy venv on the training machine (CPU only, SimpleTouch 212506b): `47 passed`
(the 15 tests above plus 32 for on-policy rounds; hydra is installed there, so the composition tests ran).
Two things this run found in the first-phase files:

- The first-phase Hydra composition test had never run (hydra was missing where it ran before). It needed the
  two environment variables the launcher sets (teacher checkpoint, T3 path) and passes with them.
- `train_univtac.sh` as committed could not start: an apostrophe inside a double-quoted `:?` message is read by
  bash as an opening quote. The copy that launched the first-phase runs on the training machine carried an
  uncommitted one-line fix; the same wording is now in the repository, with a parse test for every script.

CPU checks on real files the same day (nothing started on a GPU, nothing written outside a scratch directory):

- The insert_hole step-3000 checkpoint passes `init_from_student`'s lineage and key/shape checks (667 tensors,
  float32); the output file was not written.
- The 50 real demonstrations, linked and with a derived statistics file, pass SimpleTouch's loader check, and the
  derived episode records equal those in the teacher's file.
- `OPSD_PREFLIGHT=1 train_onpolicy.sh` on a stand-in round (50 demonstrations plus two demonstrations replayed
  through the recorder as if they were rollouts, one held out): composition, checks, real loader with the real
  tokenizer, a batch of 16 with both tactile images, first and last frame; 8734 frames, 136 steps per pass.
  The stand-in says nothing about what the simulator delivers.

A review against SimpleTouch's sources the same day led to these changes, each with a test: every wait of the
recorder is bounded (checked against the real client: with a closed port its constructor was still retrying
after 12 s and would not have returned); the shim no longer hides an exception raised before the policy
exists; the next round cannot hold out rollouts an earlier round trained on; the held-out noise no longer
depends on the batch size.

2026-12-10, first real collection: two episodes of the insert_hole step-1000 student, served vision-only on the
training machine and reached through the tunnel.

- Both episodes were scored and kept (160 and 161 frames; 29 MB each; the evaluator's own output, videos included,
  1 MB for both). About 80 s per episode once the simulator is up. The simulator exited by itself with status 0.
- The tunnel's ssh was stopped once during the first episode: the recorder reported the lost server, the tunnel script
  reconnected after its 5 s pause, the recorder repeated the request and the episode finished as a success.
- The recorded files hold the demonstrations' stream names and types, the same channel order, and joint values of
  the demonstrations' kind and magnitude; replans every 25 steps; each executed arm action equals the next recorded
  joint state to three decimals.
- Found: the runtime renders larger images than the demonstrations hold (see "Image sizes" above), so the preflight
  failed in the loader's `np.stack` on its first-and-last-frame batch. With the conversion in `aggregate.py` the
  preflight passes on 50 demonstrations plus the two rollouts (8738 frames, 136 steps per pass). Measured on those
  rollouts at the model's input size, in grey levels of 255: the conversion changes a tactile image by 0.7 on average
  (99th percentile 4), where contact changes it by 5 to 13 (99th percentile 33 to 76); a head image by 1.3 (99th
  percentile 11), nearly all of it from resampling, 0.2 from the second JPEG encoding.
- Tests after the change: `49 passed`.
