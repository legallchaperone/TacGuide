---
name: "tacguide-eval-sim"
description: "在仿真机上闭环评测 TacGuide 策略（A、B、OPSD、TacitTouch、引导/蒸馏学生）：在 cwx 起策略服务、反向隧道到仿真机、按固定种子逐个跑 run_seeds.sh、逐种子汇报、配对 McNemar 比较，以及新仿真机的环境要求和常见坑。"
---

# 仿真闭环评测（TacGuide）

用中文汇报，时间用美东。先读 `opsd` 分支的 `eval_tools/sim/README.md` 和 `training/tacguide/README.md`。机器用 ssh 别名（`cwx` 训练机、`autodl` 仿真机），地址、端口、密钥只放私有笔记，不进仓库（仓库是公开的）。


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

## 架构

- **策略服务**在 cwx 上：`training/tacguide/serve_guided.py`，一个模型一个端口、一个 `tmux -L <名字>` 服务器。
- **仿真**在租的 4090 上（Isaac Sim 4.5 + IsaacLab + TacEx/UIPC + OpenViTac，Franka Panda + GelSight Mini）。
- 两者用 cwx 发起的反向隧道连：`ssh -N -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes -R <port>:localhost:<port> autodl`，套在 `while true; do ...; sleep 5; done` 里，放进单独的 `tmux -L`。仿真机上用 `127.0.0.1:<port>` 连。

## 固定协议

| 项 | 值 |
| --- | --- |
| 种子 | gc：10000–10049（50 个，所有方法同一批，做配对比较）；扩展用 10050–10099。训练/收集数据只用 <10000 |
| 每个种子 | `eval_tools/sim/run_seeds.sh <tag> <deploy_stem> <port> <first> <last>`，一次一个种子；第 0 步检查腕部亮度和触觉 marker 数，坏的启动用**同一种子**重试，最多 4 次 |
| 结果 | 仿真机 `/root/autodl-tmp/results/<tag>/<seed>.json`（`result` = success/fail，`tries`，`start_check`），被拒的在 `rejected/`；轨迹在 `trace/<tag>/<seed>/try<k>/`；日志 `logs/eval/<tag>.log` |
| tag 命名 | `gcA20k`、`gcB20k`、`gcOPSDf5k`、`gcA20k_mask` 这类：任务 + 方法 + 步数 |
| 服务一律带 `--step` | 不要用"最新"，避免训练中途存盘后换了模型 |

部署配置（客户端，`policy/openpi/abs_joint/`）：

| 模型 | 服务命令要点 | 客户端配置 |
| --- | --- | --- |
| A（OpenVTLA） | `--strong <task>_A --step 20000` | `deploy_<task>_vision_tactile` |
| A 去触觉（消融） | 加 `--mask-touch` | `deploy_<task>_vision_tactile` |
| B、TacitTouch `_TT` | `--strong <task>_B`（或 `_TT`） | `deploy_<task>_vision` |
| OPSD | `--strong <task>_OPSD --strong-exp <task>_OPSD_frozen --step <s>`（服务端屏蔽触觉） | `deploy_<task>_vision_tactile`（客户端照常发触觉，服务端丢掉；纯视觉已由 `checks/check_opsd_no_touch_leak.py` 验证） |
| 引导 C/D | `--strong ... --weak <task>_B --w <w>` | 看 strong 是否用触觉 |

## 步骤

1. **Simon 确认**：在 cwx 起服务占 GPU、在仿真机上启动评测，都要他在当前线程亲口同意。仿真机按小时计费：只读为主，不留后台进程，关机只能 Simon 来。往仿真机加 ssh key、跑下载来的安装脚本也要他同意。
2. **起服务**：选一张空卡（一个服务约 10–20 GB），`OMP_NUM_THREADS=8`；等端口 `ss -ltn | grep :<port>` 出现、日志没有 Traceback。在仿真机上先 `python3 -c "import socket;socket.create_connection(('127.0.0.1',<port>),5)"` 测通。
3. **跑评测**：仿真机上 `tmux new-session -d -s eval_<tag> "cd /root/autodl-tmp/OpenViTac && bash /root/autodl-tmp/run_seeds.sh <tag> <deploy> <port> <s> <e>"`。一台 4090 上同时跑过 2 路；更多路之前先看显存。
4. **逐种子汇报**：Simon 要每出一个种子就报一次。看 `results/<tag>/` 下 `1*.json` 的数量和 success 数，同时报被拒次数。
5. **比较**：在同一批已完成的种子上排成 S/F 串，用精确 McNemar（只看不一致的对，二项检验）。报 "x/n、对比 p 值"，不要只报百分比。
6. **收尾**：停仿真机上的 tmux、停 cwx 上的服务和隧道（按 tmux 服务器名停，不按 pattern 杀进程），提醒 Simon 关机。

## 已有结果（gc，种子 10000–10049）

| tag | 成功 |
| --- | --- |
| gcA20k | 35/50 |
| gcOPSDf5k | 26/50（对 B p=0.029，对 A p=0.049） |
| gcOPSDf1k | 23/50（对 5k p=0.66） |
| gcB20k | 14/50 |
| gcA20k_mask | 0/29（停了） |

## 新任务

- `run_seeds.sh` 里环境名写死了 `grasp_chip grasp_chip`，评别的任务前先参数化。
- roughness_classify：环境 `roughness_classification`、task config `gelsight`，要分 `--roughness_label smooth` 和 `rough` 各跑一半；成功 = 方块落在对应盘内（xy < 4 cm、z < 1 cm、倾角余弦 > 0.965）。部署配置 `deploy_roughness_classify_vision{,_tactile}.yml` 已在仓库。

## 仿真机环境

| 要求 | 说明 |
| --- | --- |
| 宿主机驱动 ~560（580 系列可能也行） | Isaac Sim 4.5 的 RTX 渲染器在 595 及以上（含 610.57）一启动就在 `librtx.scenedb` 段错误，调 Kit 参数修不好；驱动由宿主机决定，容器里换不了。**租之前先看驱动版本** |
| DLSS/NGX 能用 | 日志里出现 "NGX isn't enabled" 就不对；`ngx_lib` 要和驱动版本匹配 |
| 安装 | `eval_tools/sim/stage0_all.sh`、`stage1_install.sh`；pip 版本对照 `freeze_ref.txt`；pyuipc 可以直接拷编译产物 |
| 验收 | 先用 `replay_server.py` + 示范回放跑通渲染和 START_CHECK，再接真策略 |
| 搬家 | autodl 出口带宽约 1 MB/s，拷大文件很慢，宁可在新机器上重装 |

## 坑

| 现象 | 做法 |
| --- | --- |
| 某个种子起始状态坏了（START_CHECK 不过） | run_seeds 会重试；四次都坏就单独起一路补跑这个种子，别跳过（配对比较要同一批种子） |
| 隧道断了，评测全部 error | 隧道放在 `while true` 循环里；被拒的会重试，但先确认端口通 |
| 服务和训练抢同一张卡 | 起服务前看队列状态；训练队列看不到服务占的卡，可能撞上 |
| 结果和以前对不上 | 核对 `--step`、部署配置、驱动/渲染版本；换了仿真机要先重跑几个已测种子对齐 |
