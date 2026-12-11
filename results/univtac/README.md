# UniVTAC 评测结果

所有 UniVTAC 仿真评测结果汇总在这里。评测流程见 skill `tacguide-eval-univtac`。

## 公共设置

- 评测器：SimpleTouch 仓库（commit `212506b`）官方 UniVTAC 评测脚本，autodl RTX 4090。
- 种子：官方 100 个（1000000–1000099）。成功率 = success / (success + failed)；下表所有 run 的 error 都是 0。
- 本地补丁（报告结果时必须注明，详见 skill）：
  1. `deploy_policy.py`：rgb_marker 检查只在 use_tactile 时做；
  2. TacEx marker 凸包补丁；
  3. 安装偏差（CUDA/pip 源等）。
- 原始结果在 autodl 的 `/root/autodl-tmp/results_{simpletouch,tacittouch,ours}/` 下，每个 run 的目录里有 `metadata.json`（汇总）和 `metadata/worker_0.json`（逐种子）。

## 官方 checkpoint 复现

| 模型 | 任务 | 输入 | 成功 / 100 | 论文 | 日期 |
|---|---|---|---|---|---|
| SimpleTouch 教师 | insert_hole | 视觉 + 触觉 | 83 | 85 | 2026-12-08 |
| SimpleTouch 教师 | pull_out_key | 视觉 + 触觉 | 62 | 62 | 2026-12-08 |
| TacitTouch 学生 | lift_bottle | 纯视觉（head） | 94 | — | 2026-12-08 |
| SimpleTouch 教师 | lift_bottle | 视觉+触觉（head） | 100 | — | 2026-12-09 |
| SimpleTouch 教师 | lift_can | 视觉+触觉（head+wrist） | 65 | — | 2026-12-09 |
| TacitTouch 学生 | put_bottle_in_shelf | 纯视觉（head） | 37 | — | 2026-12-08 |
| SimpleTouch 教师 | put_bottle_in_shelf | 视觉+触觉（head） | 46 | — | 2026-12-09 |

论文参考（UniVTAC 四任务平均）：vision-only π0.5 61.5，SimpleTouch 教师 79.5，TacitTouch 学生 77.5。

## OPSD 学生：insert_hole

设置：纯视觉（head 相机），`use_tactile=false`，execution horizon 25。教师是 SimpleTouch insert_hole（83/100）。
Checkpoint 来自 cwx 训练，通过 HF `cwx-umich/tacguide-ckpts` 传输。

| 变体 | step | 成功 / 100 | HF 子目录 | 日期 |
|---|---|---|---|---|
| per-sample q | 1000 | 26 | `univtac_insert_hole_OPSD/global_step_1000` | 2026-12-08 |
| per-sample q | 2000 | 25 | `univtac_insert_hole_OPSD/global_step_2000` | 2026-12-08 |
| per-sample q | 3000 | 30 | `univtac_insert_hole_OPSD/global_step_3000` | 2026-12-08 |
| 全 q（query_mode=all） | 1000 | 27 | `univtac_insert_hole_OPSD_allq/global_step_1000` | 2026-12-08 |
| 全 q（query_mode=all） | 2000 | 24 | `univtac_insert_hole_OPSD_allq/global_step_2000` | 2026-12-08 |
| per-sample q（从 3000 续训，后半段开了 gradient checkpointing） | 4000 | 23 | `univtac_insert_hole_OPSD/global_step_4000` | 2026-12-08 |
| per-sample q（最终） | 5000 | 23 | `univtac_insert_hole_OPSD/global_step_5000` | 2026-12-09 |
| 全 q（query_mode=all） | 4000 | 23 | `opsd_allq_insert_hole/global_step_4000` | 2026-12-09 |
| per-sample q · **put_bottle_in_shelf** | 1000 | 28 | `opsd_put_bottle_in_shelf/global_step_1000` | 2026-12-10 |
| per-sample q · **lift_bottle** | 1000 | 93 | `opsd_lift_bottle/global_step_1000` | 2026-12-10 |
| per-sample q · **pull_out_key** | 1000 | 32 | `opsd_pull_out_key/global_step_1000` | 2026-12-10 |
| per-sample q · **pull_out_key** | 3000 | 35 | `opsd_pull_out_key/global_step_3000`（cwx 直传评测；HF 待补推） | 2026-12-10 |
| per-sample q · **lift_can**（head+wrist） | 1000 | 63 | `opsd_lift_can/global_step_1000` | 2026-12-10 |
| per-sample q · **insert_tube**（head+wrist，H25） | 1000 | 59（3 个种子 0/46/88 环境运动规划报错，计为失败；去掉后 59/97） | `opsd_insert_tube/global_step_1000` | 2026-12-10 |
| per-sample q · **lift_bottle** | 3000 | 99（唯一失败是种子 7；同种子教师 100、TacitTouch 94、step1000 93） | `opsd_lift_bottle/global_step_3000` | 2026-12-10 |
| per-sample q · **lift_can**（head+wrist） | 3000 | 71（同种子教师 65、step1000 63；对教师配对 14 vs 8） | `opsd_lift_can/global_step_3000`（cwx 直传评测；HF 待补推） | 2026-12-10 |
| per-sample q · **insert_tube**（head+wrist，H25） | 3000 | 60（5 个种子 0/3/46/64/98 环境运动规划报错，计为失败；去掉后 60/95；对 step1000 配对 16 vs 15） | `opsd_insert_tube/global_step_3000` | 2026-12-10 |
| 全 q（query_mode=all） | 3000 | 20 | `univtac_insert_hole_OPSD_allq/global_step_3000` | 2026-12-08 |

在 30% 左右的成功率下，100 个种子的标准差约 4.5 个点。所以这些 checkpoint 之间没有可测出的差别，都远低于教师的 83。

逐种子结果见 [`insert_hole_per_seed.csv`](insert_hole_per_seed.csv)：1 = 成功，`rotate` 是环境随机出的底座朝向。

### 逐种子分析（2026-12-08）

**各个学生成功的种子高度重合。** 下表统计 5 个学生 run 里每个种子成功了几次，并和"各 run 相互独立"时的期望比较：

| 成功的 run 数 | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| 实际种子数 | 52 | 10 | 14 | 10 | 6 | 8 |
| 独立时的期望 | 21.6 | 38.8 | 27.8 | 10.0 | 1.8 | 0.1 |

- 5 个 run 全部成功的种子有 8 个：3、12、24、27、29、42、62、68。
- 教师成功、而 5 个学生全部失败的种子有 37 个；学生成功、教师失败的只有 2 个。
- 含义：各 checkpoint 实际上是同一个策略，只在少数边缘种子上不同。比较 checkpoint 时应在同一批种子上做配对检验（如 McNemar），不要直接比成功率。

**失败的方式**（per-sample gs3000，结束时插针相对孔的位姿）：

- 教师和学生的成功案例：结束时倾斜约 ±3°，插入深度 4 cm。
- 学生失败的 69 个种子里，47 个结束时仍倾斜 30–60°，卡在孔口约 1 cm 深。
  - 倾斜方向全部和 `rotate` 一致：rotate=π 时为负，rotate=0 时为正，没有一例方向相反。
  - 环境脚本本来就是先倾斜 30° 找到孔边，再扶正插入。学生的问题是没有在接触后扶正，而不是选错了方向。
- 另外 22 个失败结束时基本竖直，但同样只插进约 1 cm，可能是几毫米的位置偏差（还没有分析）。

### per-sample gs4000 和此前 5 个学生 run 的对比

- step 4000 失败了 11 个"常成功"的种子（此前 5 个学生中至少 3 个成功）：4、6、12、21、26、36、38、56、58、68、77。其中 12 和 68 是此前 5/5 都成功的。
- 新成功的种子只有 2 个（此前 0/5）：34、90。
- 与 gs3000 逐种子配对：gs3000 成功而 gs4000 失败的有 13 个，反过来的有 6 个（McNemar 精确检验 p≈0.17）。在 100 个种子上看不出显著退化。

### 全 q gs3000

- 第一次运行在 seed 13 之后坏了：每个种子开局 12 s 就失败，原因是仿真里机械臂移到初始位姿时运动规划失败（`Arm motion planning failed on action 0`），这时策略还没有出过动作。那次结果作废，备份在 autodl 的 `results_ours/_broken_aq3000_run1`，上表是重跑的数。以后日志里出现这条报错就要立刻停掉重跑。
- 和此前的 run 比：失去 5 个"常成功"的种子（此前 6 个学生 run 中至少 4 个成功）：2、7、12、28、79；新成功 1 个（此前 0/6）：52。与全 q gs2000 配对 12 vs 8，p≈0.50。

### per-sample gs5000（最终）

- 和此前 7 个学生 run 比：失去"常成功"的种子（此前至少 5/7 成功）2、28、29、68、77；新成功（此前 0/7）无。
- 与 gs3000 配对 12 vs 5（p≈0.14），与 gs4000 配对 7 vs 7（p≈1）。

### 评测本身不是确定性的

同一个 checkpoint（全 q gs3000）、同样的种子和设置跑两次，前 13 个种子里有 3 个结果不同（8、11、12）。也就是说，即使模型不变，评测本身也会让大约 20% 的种子翻转结果。

所以：
- checkpoint 之间单个种子的得失（包括上面列的"失去 / 新成功"）有相当一部分是这种噪声。
- 要估出评测噪声有多大，最直接的办法是把同一个 checkpoint 再跑一到两次。

### 对比视频

教师成功、5 个学生全部失败的那些种子，我做了上下拼接的对比视频：上面是教师，下面是 per-sample gs3000。

- autodl：`/root/autodl-tmp/cmp_videos/`
- Mac 临时目录（会被清理）：`/private/tmp/claude-501/s/286685296186/scratchpad/cmp/`
