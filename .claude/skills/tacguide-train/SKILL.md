---
name: "tacguide-train"
description: "在 cwx 训练机上训练或续训 TacGuide 的 teacher A（π0.5+AnyTouch2 触觉）、基线 B（纯视觉 π0.5）以及由 A 蒸馏出的学生（OPSD、TacitTouch `_TT`），包括新任务的数据准备、用 gpu_queue 排队启动、看护、续训、收尾，以及 cwx 太挤时估算租卡成本。"
---

# 训练 A / B（TacGuide）

开工前先读 `opsd` 分支的 `CLAUDE.md`、`training/TACGUIDE.md` 和 `training/tacguide/README.md`，那里有路径和命令细节。本文件只写固定配方、步骤和踩过的坑。用中文回复，时间用美东。


## OPSD 和 TacitTouch（TT）别搞混

| | OPSD（我们的方法） | TacitTouch `_TT`（baseline，arXiv 2611.28697） |
| --- | --- | --- |
| 学生架构 | OpenVTLA（和 A 同构），触觉 token 被 mask | π0.5（和 B 同构），根本没有触觉输入 |
| 学生初始化 | A 的 checkpoint | `pi05_base_pytorch` |
| loss | 只有速度匹配（学生自己的去噪轨迹上，对冻结的 A） | 速度匹配 + 0.01×action expert 18 层特征 MSE + 示范 FM |
| 步数 | 5000（gc 上 1k 已够） | 20000 |
| 代码 | `opsd.py`、`train_opsd.py` | `tacittouch.py`、`train_tacittouch.py` |
| checkpoint | `outputs/training/openvtla/<task>/<task>_OPSD_frozen` | `outputs/training/pi05/<task>/<task>_TT` |
| 服务 | `--strong <task>_OPSD --strong-exp <task>_OPSD_frozen` | `--strong <task>_TT` |
| 客户端部署配置 | `deploy_<task>_vision_tactile`（服务端丢触觉） | `deploy_<task>_vision` |
| 评测 tag | `<t>OPSDf<k>k` | `<t>TT<k>k` |

## 代码在哪

- 统一用 `opsd` 分支（2026-12 起，已合并 `tacguide` 的基础设施 commit）。cwx 上的工作目录是 `/data2/cwx/TacGuide/wt-opsd`（sparse checkout，只有 `training/`）。`~/TacGuide`、`~/TacGuide-distill` 是旧目录，可能还有任务在用，别动。
- 有训练正在用某个工作目录时，不要在里面 merge、pull 或改文件：另开 `git worktree`（如 `/data2/cwx/TacGuide/wt-merge`）合并、跑测试、push，等训练重启时再快进。只 commit 不改文件内容，可以在原目录做。
- commit、push 要 Simon 同意；队列 JSON 里有卡号，不提交。

## 固定配方（照官方，不要改）

| 项 | A `<task>_A` | B `<task>_B` |
| --- | --- | --- |
| 模型 | OpenVTLA（`--model openvtla`） | π0.5（`--model pi05`） |
| 输入 | 头部+腕部图像，左右触觉 `rgb_marker` 各 4 帧（偏移 −6,−4,−2,0），每侧 36 个 token | 头部+腕部图像 |
| 触觉编码器 | AnyTouch2 `checkpoint-4frames.pth`，**一起训练**（不冻结） | 无 |
| 共同 | 从 `pi05_base_pytorch` 用 flow matching 微调；batch 64；action horizon 50；手臂相对、夹爪绝对；无机器人状态输入；lr 和 warmup 用官方默认 | 同左 |
| 步数 | **20k**（论文值；代码默认 10k，别信默认） | 20k |
| 存盘 | `TG_SAVE_INTERVAL=2500`（每个 20 GB） | 同左 |

蒸馏学生（都用 `training/tacguide/` 下的脚本，teacher 冻结、不进 state_dict）：

| 名字 | 脚本 | 初始化 | 步数 | 显存（DDP，每卡） |
| --- | --- | --- | --- | --- |
| `<task>_OPSD_frozen` | `train_opsd.py` | 从 `<task>_A` 最新 checkpoint，触觉 mask 掉 | 5000（gc 上 1k 已够：23/50 对 26/50，p=0.66） | 2 卡约 47 GB |
| `<task>_TT`（TacitTouch baseline） | `train_tacittouch.py` | `pi05_base_pytorch` | 20000（照官方） | 2 卡峰值 47 GB、reserved 58–66 GB，要求每卡 ≥66 GB 空闲 |

OPSD 必须用冻结的 A 当 teacher（`--self-teacher` 会崩：teacher_fm 从 7e-4 涨到 >10）。DDP 每卡都存整份模型和 Adam 状态，所以 24/32/48 GB 的卡装不下，除非改 FSDP。

代码基线是仓库自带的 `training/openpi_runtime`（PyTorch 版 openpi），不是上游 JAX openpi。任务代号：`gc` = grasp_chip，`ga` = gear_assembly。

## 步骤

1. **数据**（新任务才需要）：官方 LeRobot 数据集在 ModelScope `FVLRepo/OpenViTac` 的 `Simulation/GelSight_mini/<task>`（训练机连不上 huggingface.co）。`snapshot_download` 可能卡在列仓库文件上、几分钟没输出：改用列目录接口 `https://www.modelscope.cn/api/v1/datasets/FVLRepo/OpenViTac/repo/tree?Revision=master&Root=<path>` 递归列文件，逐个下载并核对 sha256（现成脚本 `$TG/scripts_tmp/rc_dl2.py`，rc 一分钟下完）。任务代号先查 `training/config.py`，可能已经登记了（如 `rc`）。然后
   `training/convert_official_lerobot.py --source <dataset> --task <task>` → 两条 `run.py stats`（pi05、openvtla）→ `checks/check_official_conversion.py`。
   **A 和 B 的 `norm_stats.json` 必须完全相同**（C/D 和引导推理在归一化空间混合 v_A、v_B），用 `diff` 确认。
2. **冒烟**：`training/tacguide.sh smoke <task>_A|_B <gpu>` 跑 10 步；A 再跑 `checks/check_tactile.py`，触觉置零后动作必须变。
3. **选卡**：启动前看 `nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv`。单卡 batch 64 约需 A 46 GB、B 54 GB。多卡或要等卡时用 `training/tacguide/gpu_queue.py`（见下）。
4. **要 Simon 本人确认**：在 GPU 上启动/重启、删 checkpoint 都要他在当前线程亲笔写的确认，协调方转述不算。给出完整命令，让他也能自己跑。
5. **启动**（一次只起一个，等它开始迭代再起下一个）：
   ```bash
   training/isolated.sh train_<task>_A \
     "cd ~/TacGuide; TG_TASK=<task> TG_STEPS=20000 TG_SAVE_INTERVAL=2500 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      training/tacguide.sh train <task>_A <gpu 或 2,3,4,5> [--resume] 2>&1 | tee -a $TG/logs/train_<task>_A.log"
   ```
   启动后立即预热数据缓存：`find $TG/cache/hf/datasets/parquet -name '*.arrow' -print0 | xargs -0 -P 4 cat > /dev/null`。
   多卡任务也可以交给队列：一个任务一个 queue JSON（`placements` 按优先顺序列卡数和每卡 `min_free_mib`，`resume_if`/`done_if` 指向 checkpoint），调度器放在自己的 `tmux -L <名字>` 里跑 `gpu_queue.py run --queue <json>`，先 `--once --dry-run` 看它会选哪些卡。
6. **看护**：单卡用 `training/watch_ab.sh <task>_A:<gpu> <task>_B:<gpu>`（自动从最近 checkpoint 续训，多卡它不管）。`checks/plot_loss.py` 画曲线。wandb 要用 `TG_WANDB=1 TG_WANDB_PROXY=socks5h://127.0.0.1:<port>`，经 Mac 的 `ssh -R` 反向转发。
7. **收尾**：确认 `<step>/model.safetensors` 在、A/B 归一化统计相同；用 `checks/probe_chunks.py` 或 `diagnostics/bias.py` 量静止帧上每块动作的固定偏移；中间 checkpoint 先传 ModelScope 再删（删要 Simon 确认）。评估服务器一律带显式 `--step`。

## 网速：慢了立刻处理，别让 GPU 等（2026-12-10 教训）

**规则**：下载或上传只要低于 **20 MB/s**、持续 2 分钟以上，而且有 GPU 在等这份数据（或者 GPU 空着），就马上停下手头别的事去查、去修。不要只汇报"还要几个小时"，然后让卡空等。用 `/proc/net/dev` 测网卡速率，用 `du` 测目标文件的增长速度，两个都要看。

cwx 的网络情况（2026-12-10 实测）：

| 路径 | 实测速度 | 说明 |
| --- | --- | --- |
| `huggingface.co` 直连 | 0 | 不通 |
| 任何地址经 `.bashrc` 里的本机代理（`HTTP(S)_PROXY`，登录 shell 默认就带） | 单连接 6–8 MB/s，16 路约 15 MB/s | ssh 进去跑的所有东西默认都走它，包括 `hf-mirror.com`、`snapshot_download` |
| `hf-mirror.com` **直连**（先 `unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY`） | 单连接 8 MB/s，**16 路并行分段 57 MB/s** | 镜像会 302 到 HF 的 CDN，带 `-L`；并行要按字节范围分段（`curl -r a-b`） |
| 上传到 HF（经代理） | 约 110 MB/s | 瓶颈在 `/data2` 读盘算哈希，不在网络 |

做法：
- 下载大文件（teacher 权重、数据集）用 `/data2/cwx/TacGuide/fast_dl.sh <task>`：hf-mirror 直连，权重 16 路分段，数据集 8 个文件并行。下完一律核对 sha256（LFS oid 或数据集 `norm_stats.json` 里的值）。
- **分段下载不要直接写到 `/data2`**。那是一块很忙的机械盘，16 路随机写会把 socket 接收队列堵满，网速掉到 0。先写到 NVMe（`/home/cwx/univtac_fast`），下完再顺序拷过去（`dd bs=64M oflag=direct`）。**不要用 `/dev/shm` 中转或长期存放**，原因见下一节。
- `snapshot_download` 默认走 xet：出现过收尾时卡住 25 分钟、文件 sha256 不对的情况。要用就设 `HF_HUB_DISABLE_XET=1`，并且照样核对 sha256。
- 多个任务要准备时，下载按顺序一个一个来（总带宽是瓶颈）。核对和生成 student init 在后台并行，不要一个任务全部做完才开始下一个。
- 上传、搬文件、核对哈希都会和训练抢 `/data2` 的 IO。存 checkpoint 时，这些要暂停（`io_yield.sh` 会自动做）；否则一次存盘从 20 分钟拖到 50 分钟以上。

## 内存：整机共享 400 GiB 上限，`/dev/shm` 也算（2026-12-10 教训）

**现象**：5 个 OPSD 同时跑，我还在 `/dev/shm` 放了约 97 GB 的 teacher、student init 和推理包。半小时内我的所有进程被整组杀了两次，负载冲到 6000 以上，ssh 也断了。

**原因**：
- `/sys/fs/cgroup/user.slice/memory.high` = 400 GiB，`memory.max` = 450 GiB，**所有普通用户合计**共用。别人平时用 100–270 GB。
- `/dev/shm` 的内容属于 shmem，不能回收，一直算在我的 cgroup 里。
- 每个单卡 OPSD 训练还要占几十 GB 主机内存。
- 合计撞到 memory.high 后，所有人被强制回收、大面积卡住；systemd-oomd 挑回收量最大的（我的）会话组整组杀掉。

**做法**：
- **不要往 `/dev/shm` 放大文件**（权重、数据、推理包）。放 NVMe；NVMe 满了就放 `/data2`，或者删掉能很快重下的数据集（hf-mirror 直连几分钟就能下回来）。
- **启动前算内存账**：`cat /sys/fs/cgroup/user.slice/memory.current`，以及各个 `user-*.slice/memory.current`。我自己的总量（训练个数 × 单个训练的 RSS + shmem）要明显低于 400 GiB 减去别人的用量，留出别人突增的余量。单个训练的实际 RSS 要在第一个训练跑起来后用 `memory.current` 量，不要靠猜。
- **每个训练单独一个 ssh 会话启动**（一个会话就是一个 scope，oomd 按 scope 杀）。Mac 的 ssh 配置开了连接复用（`ControlMaster auto`），所有 `ssh cwx` 其实共用同一个会话、同一个 scope。所以启动训练必须用 `ssh -o ControlMaster=no -o ControlPath=none cwx ...`，再用 `cat /proc/self/cgroup` 确认 scope 不一样。不要让一个调度脚本在自己的会话里启动所有训练：之前抢卡脚本 `gpu_scout.sh` 这样做，一杀就全没了。
- **加载权重要排队**：`run_task.sh` 里有一把 flock 加载锁，同一时间只让一个训练加载。
- 被杀之后，先看 `memory.current` 和 `/proc/pressure/memory`，降下来再一个一个重启，不要一次全拉起来。

## 存储：checkpoint 写 `/data/cwx`（NVMe），不写 `/data2`（2026-12-10）

- `/data2`（`sda`，22 TB 机械盘）几乎满，而且被全机的随机读写占满：实测总共约 150 次读写/秒，读 18 MB/s、写 8.5 MB/s。一个 50 GB 的 OPSD checkpoint 在上面每秒只能写约 1 MB，训练会卡在存盘上好几个小时。
- `/data`（`nvme1n1`，14 TB 固态盘，2026-12-10 时还有 1.6 TB 空闲）上有我们账号自己的目录 `/data/cwx`，顺序写实测 2.7 GB/s。**从现在起 checkpoint、推理包、teacher、student init 都放 `/data/cwx/TacGuide/...`。** 旧脚本里写死的 `/data2` 路径，用目录级软链指过去（`outputs/.../checkpoints`、`eval_bundles/opsd_<task>`；工具是 `redirect_ck.sh <task>`）。
- 这块盘是共享的，已经用了 88%。每个任务本地只留最新的 checkpoint，旧的传到 HF、核对通过再删（`ckpt_cycle_task.sh`）。用量要汇报给 Simon。
- **正在存盘的训练不要为了换盘去停**（Simon 2026-12-10：“就等他存好，不然完全浪费训练时间了，而且 /data2 说不定会变好”）。只对新开的训练，或者本来就要重启的训练换存储位置。我那次停了 3 个正在存第 1000/2000 步的训练，白白丢掉约 9 小时 GPU 时间。

## checkpoint 的一生：存盘 → 传 HF → 逐文件核对 → 删本地（Simon 2026-12-10）

- 流程由 `ckpt_cycle_task.sh <task>` 自动完成：等 `global_step_N/_SUCCESS` →（只有评测用的步数才导推理包）→ `hf_upload_step.py` 把这一步传到公开 HF 仓库 `cwx-umich/tacguide-univtac-opsd-<task>` → 核对 → 记到 `logs/univtac_opsd_<task>/hf_verified.txt` → 删本地。
- **“传对了”的标准**：本地每个文件在 HF 上都存在，大小一样，内容哈希一样（LFS 大文件比 sha256 和 LFS oid，小文件比 git blob sha1）。只比大小不算数。打印 `VERIFIED` 才删，`VERIFY_FAILED` 一律不删、要去查。
- 核对时要重读整个 checkpoint（50 GB），所以 checkpoint 必须在固态盘（`/data/cwx`）上；在 `/data2` 机械盘上读一遍要好几个小时。
- 例外：训练还在跑时，最新的那个 checkpoint 留着用来断点续训，下一个核对通过、或者训练结束时再删。
- 评测只用 step 1000 和 step 3000 两个包，按出包先后排队评（Simon 2026-12-10）；其余步数只上传、不导包。
- cwx 出网很窄（2026-12-10 别人大量下载时总共只剩约 3 MB/s）。checkpoint 备份是后台活，给 e3 推评测包让路：`net_yield.sh` 让整机同时只传一个 checkpoint；文件 `logs/PAUSE_CKPT_UPLOADS` 存在时全部暂停（e3 推包前 touch，推完 rm）。几个任务的 checkpoint 同时上传曾把 e3 推包压到 50 kB/s。
- 别用 `pkill -f <模式>`：模式会匹配到自己那条 ssh 命令把它杀掉（exit 255）。按 PID 或 tmux 会话停。

## 踩过的坑

| 现象 | 原因 | 做法 |
| --- | --- | --- |
| 账号下所有进程几分钟内一起消失 | `systemd-run --user` 的 scope 归 systemd-oomd 管，内存压力 >50% 持续 20 s 就整组杀；加载 checkpoint 时最容易触发 | 只用 `isolated.sh`（每个任务一个 `tmux -L` 服务器），**绝不用 `systemd-run --user`** |
| 并行加载几个模型后全体被杀 | 内存/swap 打满；384 核机器上不限线程时负载冲到 190+ | 一次只加载一个；`tacguide_env.sh` 已把 OMP/MKL 线程限到 8，别覆盖 |
| 慢、被清场反复出现 | 全机所有用户合计 400 GB 内存上限（`user.slice` memory.high），别人一多就回收我们的文件缓存 | 长训练期间可以用 mlock 小进程锁住 arrow 缓存；根治要管理员调配额 |
| 重启后头 100–150 步 4–6 s/step | `/data2` 是机械盘，worker 读的是 HF arrow 缓存（约 10 GB/任务），不是 parquet；预热 parquet 没用 | 预热 arrow 缓存（见步骤 5） |
| 存一次 checkpoint 一个多小时 | `/data2` 被别人的数据迁移占满 IO | 是卡住不是崩溃，等；别误杀 |
| 续训丢了上千步 | 只能从已存的 checkpoint 续；单卡跑到 11410 再切四卡，只能从 10000 重来 | 切卡、重启只在刚存完 checkpoint 时做；存盘间隔 ≤2500 |
| 四卡第一次其实是单卡 | 改错了启动脚本的分支 | 启动后用 `nvidia-smi` 核对每个 rank 各占一张卡 |
| 四卡续训载入 13 GB 优化器状态时 CUDA illegal memory access | 直接加载到 GPU | 先载到 CPU 再搬（代码已修）；每个 rank 只看到自己的卡 |
| 多卡提速 | 全局 batch 仍 64，卡数要整除 64；四卡 2.2–2.4 s/step（单卡约 6.1），上限约 3 倍 | 有 2 或 4 张空卡且刚存完 checkpoint 时再切 |
| 和别人共卡 | 速度掉到 9–12 s/step；B 和 40 GB 进程共卡时只剩 2–3 GB 余量 | Simon 已允许共卡；开 `expandable_segments`，汇报实测速度 |
| 日志里没有 INFO 行 | `run.py` 绕过了 `init_logging()` | 进度看 `step=` 和 loss 曲线 |
| 用户确认“没收到”又问一遍 | 消息送达有延迟、乱序 | 问之前先读一遍线程最近的用户消息 |

| 加载模型要 20–60 分钟；训练进程不动 | 机械盘 IO 打满。数据进程卡在 `blk_mq_get_tag`（D 状态），主进程卡在 `pipe_write` 等数据 | 看 `/proc/<pid>/wchan` 判断；预热 arrow 缓存，但别人抢内存时缓存会被挤掉；最坏到过 9 分钟/步 |
| 别人进程涨显存把我们挤爆（OOM 在第 1–2 步） | 共享卡 | 队列的 `min_free_mib` 留足余量（TT 要 66 GB）；`max_attempts` 调大让它一直重试 |
| tmux 服务器连同调度器、训练一起没了，日志里没有原因 | 不明（2026-12-07 11:00 出现过一次） | 争抢严重时第一次存盘别等到 2000/2500 步；监控里检查调度器还在不在 |
| 两个队列抢到同一张卡 | 队列之间看不到对方，模型加载的约 20 分钟里显存还没占上 | 同一时间只让一个队列放新任务，或用 `yield` 暂停 |
| `gpu_queue.py yield` 后卡被 hold 住，别的任务也起不来 | 默认 hold 60 分钟 | 用 `--hold-minutes 0`；要永久停一个任务，先在 JSON 里设 `"enabled": false` 再 yield |
| 自动"有卡就切多卡"的脚本在任务排队时误触发 | 只看了有没有 pid | 只在状态是 `running gpu a,b, pid`（当前少于目标卡数）时才切 |
| 4 卡并没有比 2 卡快 | 4 张卡都和别人共用，GPU 100% | 汇报实测速度；共享卡上别指望多卡提速 |
| wandb 卡住或超时 | 服务启动慢、训练机连不上 API | `WANDB_MODE=offline WANDB__SERVICE_WAIT=300`；之后 `wandb sync` 要带 训练机本地代理的 `HTTPS_PROXY`（地址见私有笔记）（`tacguide_env.sh` 会清掉代理） |
| pytest 在 cwx 上跑 20–50 分钟没输出 | 写 `__pycache__` 和 import 都卡在 IO | 放进 tmux，带 `timeout`，日志写文件；`$TG` 要在 source env 之后再展开（写成脚本文件最稳） |

## cwx 太挤时：估算租卡

- 依据：gc_A 在 cwx 上 4 卡（不共享时）2.2 s/步。每步相对计算量：A/B = 1，OPSD ≈ 1.5，TT ≈ 2.4。
- 粗估一次训练的 H800 卡时：A/B 20k ≈ 35，TT 20k ≈ 85，OPSD 5k ≈ 13。显存要求决定只能租 ≥80 GB 的卡（H800/A800/H20），4 卡 DDP 是平衡点。
- 单价必须让 Simon 给实际截图，不要凭印象报价；算账时标明哪些是估的。

## 10k 和 20k

- 10k（代码默认）时，静止帧上每块动作有约 1 mrad 的固定偏移（关节 1、4、7），每 20 步重规划一次就累积，抓芯片时偏 5–8 mm。与精度、去噪步数无关，是权重本身的误差。
- 续到 15k 后偏移范数约从 2.25 降到 0.99 mrad，但个别关节变号，像在漂移而非收敛（恒定 lr、无 EMA）。所以新训练直接 20k，续训时保留 10k checkpoint（C/D 可能依赖它）。
- 示范里没有重抓，夹空后模型不会重试，这是数据决定的，不是训坏。

## 不要做

- 在 `~/TacGuide` 正在被训练使用时改代码、切分支或 pull；改代码用 `~/TacGuide-edit` 或 Mac，然后 push。
- 往 Simon 的 Mac 写文件（他明确要求时除外）。
- 往公开仓库提交主机名、端口、密钥、代理配置。
- 用 pattern 杀进程；只按 PID 杀自己的进程。
- Simon 说"停下、让别人跑"时：把队列任务设 disabled、停调度器和所有辅助脚本（切卡、预热），确认 GPU 上没有我们的进程，什么都不删（尤其是 checkpoint 和 optimizer.pt）。
- 动 `/data2` 上不属于 TacGuide 的东西。