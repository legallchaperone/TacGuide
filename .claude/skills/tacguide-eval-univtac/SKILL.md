---
name: tacguide-eval-univtac
description: 在 autodl 4090 上用 SimpleTouch 官方评测器在 UniVTAC 仿真里评测 checkpoint（SimpleTouch / TacitTouch 官方 ckpt，或我们自己的方法），包括环境状态、已知坑和本地补丁、下载 ckpt、启动、Monitor 看护、读结果、收尾。
---

# 在 UniVTAC 上评测（autodl）

适用于任何要在 UniVTAC 任务上出成功率的 checkpoint。下面的公共部分（环境、补丁、看护、读结果）对所有模型都一样；
"接入模型"一节分官方 bundle 和我们自己的方法两种。

## 接入模型

- **官方 SimpleTouch / TacitTouch bundle**（`actor/model_state_dict/full_weights.pt` + `config.yaml` + `norm_stats.json` + `_SUCCESS`）：
  直接走下面的"评测一个任务"，`st_eval.sh` 用的就是这条路。HF `cyang203912/SimpleTouch`：根目录是 6 个任务的
  SimpleTouch 教师（含 insert_hole、pull_out_key），`tacittouch/` 下只有 4 个学生（lift_bottle、lift_can、
  put_bottle_in_shelf、insert_tube），**没有 insert_hole 学生**。
- **我们自己的方法（自建 policy server + UniVTAC 客户端插件，Simon 常用这条）**：TODO（Simon 之后补）。

UniVTAC 评测用 SimpleTouch 仓库（PIER-Lab/SimpleTouch = ccyydd/SimpleTouch，commit `212506b`）的评测器，
仿真环境和 OpenViTac 那套是**两套**，不要混用。

## 机器与路径（autodl，`ssh autodl`，按小时计费）

| 东西 | 路径 |
|---|---|
| SimpleTouch 仓库 + policy venv（py3.11, torch 2.7.1） | `/root/autodl-tmp/SimpleTouch`，`.venv/` |
| UniVTAC 仿真环境（Isaac Sim 4.5 + Isaac Lab + TacEx + cuRobo + libuipc） | `/root/autodl-tmp/simpletouch-univtac`（`env.sh`） |
| Vulkan 运行库 | `SimpleTouch/.runtime/vulkan/env.sh` |
| T3 / tokenizer | `SimpleTouch/assets/t3/models/t3_large`，`SimpleTouch/assets/paligemma_tokenizer.model` |
| ckpt | `/root/autodl-tmp/ckpt_tacittouch/tacittouch/<task>/global_step_20000` |
| 结果 | `/root/autodl-tmp/results_tacittouch/SimpleTac/<task>/<run-id>_managed/` |
| 启动脚本 | `/root/autodl-tmp/st_eval.sh <task> [n]` |
| 我们的包装 | `/root/autodl-tmp/bin/`（`uv`、`conda_wrap`、新版 `git-lfs`） |

数据盘 112 GB，常年紧张：每个 ckpt 13.4 GB，**一次只放一个**。旧 trace 已备份到
HF `cwx-umich/tacguide-eval-traces`（公开）。

## 本地补丁（报告结果时必须注明）

1. `SimpleTouch/examples/UniVTAC/plugin/policy/SimpleTac/deploy_policy.py`：触觉图像字段必须是 `rgb` 的检查
   改成只在 `use_tactile` 时做。TacitTouch 学生继承教师的 `legacy_imagenet_v1` 配置（字段 `rgb_marker`），
   原代码会在初始化时直接 `ValueError`。运行副本在 `simpletouch-univtac/runtime/.../policy/SimpleTac/`，两处都要有。
2. TacEx `tactile_sensor_sapienipc_modified.py::_gen_marker_weight`：`setup()` 时凝胶垫相对相机偏约 1.7°，
   20/63 个 marker 落在凸包外，原代码 `RuntimeError`。补丁把越界 marker 绑到最近的非退化三角形，
   重心坐标用顶点直接解（`Delaunay.transform` 会给 NaN）。日志里有 `[TacGuide patch] 20/63 markers ...`。
   只影响触觉 marker 图像，纯视觉学生输入不变。原文件备份：`/root/autodl-tmp/tmp/tactile_sensor_sapienipc_modified.py.orig`。
3. 安装偏差：CUDA 12.4.1 用清华 conda-forge 构建（头文件软链接进 `env/include`、`env/lib64`）；
   TacEx 的 114 个 LFS 资产用 `git update-index --assume-unchanged` 绕过安装脚本的改动检查；
   pip 走清华，torch 2.5.1+cu124 从阿里云本地 wheel 装。

## 评测一个任务（以官方 bundle 为例）

1. **确认没有残留进程**（Isaac 进程常常 SIGTERM 杀不掉，占着评测锁，下一次会 `Errno 11 Resource temporarily unavailable`）：
   ```bash
   ssh autodl 'tmux ls; pgrep -fa "[e]nv/bin/python"; nvidia-smi --query-gpu=memory.used --format=csv,noheader'
   # 有残留就: for p in $(pgrep -f "[e]nv/bin/python"); do kill -9 $p; done
   ```
   在 ssh 命令里写 `pkill -f` 时用 `[x]yz` 写法，否则会把 ssh 自己杀掉。
2. **下载 ckpt**（hf CLI 走 hf-mirror 很慢，用 aria2 + sha256 校验）：`bash /root/autodl-tmp/st_dl.sh <task>`，
   日志末尾 `SHA_OK_<task>` 才算完成。磁盘不够时先删上一个任务的本地 ckpt（HF 上有原件；删前问 Simon）。
3. **启动**（tmux，不要 nohup）：
   ```bash
   ssh autodl 'tmux new -d -s steval "bash /root/autodl-tmp/st_eval.sh <task> > /root/autodl-tmp/logs/eval_<task>.log 2>&1"'
   ```
   `st_eval.sh` 依次 source 仿真 `env.sh`、Vulkan `env.sh`、policy `.venv`，设 T3 / tokenizer / ckpt 路径，
   然后跑官方 `scripts/tacittouch/evaluate_univtac.sh`。**`TOTAL_NUM` 不生效**：总是跑官方 100 个种子
   （1000000–1000099），每个约 70–95 s，一个任务约 2 小时。
4. **看护用 Monitor**，不要 sleep 轮询。真正的报错和逐种子结果只在 worker 日志里，主日志看不到：
   `.eval_runs/<id>/logs/worker_0/univtac_eval.log`（另有 `policy_server.log`、`launcher.log`）。
   盯 `Seed N success|failed`、`Traceback`、`EVAL_EXIT`；Monitor 先 `sleep 60` 等新的 run 目录出现，
   否则会读到上一次的旧日志。ssh 入口偶尔会断几十分钟，Monitor 里用 `while true; do ssh ...; sleep 20; done` 自动重连。
5. **启动后核对设置**（`launcher.log`）：`use_tactile` 为 false（学生），`execution_horizon` 为
   insert_tube/insert_hole 25、其余 50；相机是 head（lift_bottle、put_bottle_in_shelf）或 head+wrist（lift_can、insert_tube）。
6. **读结果**：run 目录下 `metadata.json` / `merge.json` 的 `success`、`failed`、`error`；
   成功率分母是 success + failed，error 另报。视频在 `video/worker_0/<seed>_<result>.mp4`。

## 收尾

- 结束后确认没有残留 Isaac 进程、GPU 显存归零。
- 机器空闲就提醒 Simon 关机。
- 结果表里写明上面三处本地补丁。

## 参考数（TacitTouch 论文，UniVTAC 四任务平均）

vision-only π0.5 61.5，SimpleTouch 教师 79.5，TacitTouch 学生 77.5。
本机复现（带上面三处补丁，各 100 种子，error 0，2026-12-08）：TacitTouch lift_bottle 94/100、put_bottle_in_shelf 37/100；SimpleTouch 教师 insert_hole 83/100（论文 85）、pull_out_key 62/100（论文 62）；OPSD insert_hole 学生（纯视觉 head，H25）global_step_1000 26/100、global_step_2000 25/100、global_step_3000 30/100；全 q 版（query_mode=all）global_step_1000 27/100、global_step_2000 24/100。
SimpleTouch 教师评测入口：`TASK=<task> CKPT_PATH=<dir> SIMPLETOUCH_EVAL_GPUS=0 bash scripts/simpletouch/evaluate_univtac.sh`（触觉由服务端决定；launcher.log 里的 "use_tactile": false 只是 yml 默认值）。
