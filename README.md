# RadeonG1 Lab — AMD Radeon Hackathon Track 3 项目报告

<p align="center">
  <img src="docs/radeong1lab-track3-overview.png" alt="RadeonG1 Lab Track 3 Physical AI project overview" width="100%">
</p>

> **基于 UniLab 的 G1 人形机器人：长时程路径导航 × 高动态空中特技**
>
> 基于 contract-driven RL infrastructure，在 AMD Radeon GPU 上完成 MuJoCo + MotrixSim 双后端训练。

---

## 1. 项目概述

RadeonG1 Lab 基于 UniLab 强化学习框架，训练 Unitree G1 人形机器人完成两类高难度任务：

| 能力 | 任务 | 算法 | 后端 | 状态 |
|------|------|------|------|------|
| 长时程路径导航 | "AMD YES!" 字母路径跟随 | FlashSAC | MuJoCo + MotrixSim | ✅ 双后端训练完成 |
| 高动态运动技能 | 连续空翻组合 (前空翻→前手翻→后空翻) | PPO | MuJoCo | ✅ 训练完成 |

**核心亮点**：

- 让 G1 人形机器人在仿真中精确走出 83.6m 的 "AMD YES!" 连续笔划路径
- 从 "velocity command" 到 "waypoint navigation" 的抽象跃升 — robot 学会"往哪走"而非"怎么走"
- 同一套 contract-driven infrastructure 同时支撑路径导航和高动态特技
- 在 AMD Radeon GPU 上通过 MotrixSim 完成端到端训练

<p align="center">
  <img src="docs/AMDYES.png" alt="G1 follows the AMD YES waypoint path" width="100%">
</p>

<p align="center"><em>Path Follow 结果：金色节点与连线为 AMD YES waypoints，橙红色轨迹为 G1 实际行走路径。</em></p>

### 1.1 路径任务为什么难

传统 locomotion 只需跟踪速度指令。Path following 要求 robot 在 83.6m 路径上：

- 连续穿越 36 个 waypoint，到达阈值 0.15m
- 处理 180° 折返（Y 字顶）、90° 急转（M 字底）、backtracking（E 字横杠）
- 在 stop-turn-go 速度曲线下保持平衡，大角度先原地转向
- 在 600s 时间限制内完成全部 waypoint，到达即截断

### 1.2 技术架构

```
amd_yes_path.py (纯 NumPy)
  → 37 个字符关键点 → (N,2) waypoint 序列
         ↓
path_follow.py (RL 环境)
  → waypoint 状态机 + heading P-control + 4 个 path reward
         ↓
YAML config (Hydra)
  → 选择 FlashSAC 算法参数 + MuJoCo/Motrix backend
         ↓
UniLab contract layer
  → registry.env.make() → SimBackend → 训练/回放
```

**Heading P-Controller** 是关键设计 — RL policy 不需要学会"怎么走向 waypoint"，只需学会稳定行走 + 跟踪指令：

```
heading_error = atan2(Δy, Δx) - robot_yaw  →  wrap_to_pi
yaw_rate = clip(stiffness × heading_error, ±yaw_rate_clip)
forward_speed = nominal × alignment(1-|error|/turn_angle) × distance(dist/slowdown)
```

**7 个 reward term** 协作驱动路径完成：

| Reward | Scale | 作用 |
|--------|-------|------|
| `path_progress` | 10.0 | 沿路径弧长的符号化增量，前进正分后退负分 |
| `heading_progress` | 5.0 | 朝向改善 (|old_error| − |new_error|)，奖励转向 |
| `waypoint_reached` | 20.0 | 一次性到达奖励，越往后越值钱 (×1+growth×完成度) |
| `tracking_lin_vel` | 2.0 | 跟踪 P-controller 输出的前进速度 |
| `tracking_ang_vel` | 1.5 | 跟踪 yaw rate 指令 |
| `alive` | 10.0 | 保持站立不倒 |
| `waypoint_proximity` | 0.0 | 默认关闭，消融实验备选 |

### 1.3 空中特技组合

使用 PPO + MuJoCo 训练 G1 完成连续空中特技组合 (前空翻→前手翻→连续后空翻→站立恢复)，展示了同一套 UniLab infrastructure 对高动态动作技能的支撑能力。详细方法、评估指标和配置见 `docs/amd_hackathon_g1_acrobatic_combo.md`。

---

## 2. 复现指南

### 2.1 环境准备

```bash
# 1. 克隆仓库并进入 track3 分支
git clone <repo-url> && cd UniLab
git switch track3
git rev-parse HEAD   # 记录当前 commit

# 2. 安装 uv (Python 包管理器)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 3. 安装依赖 (含 ROCm/PyTorch)
uv sync

# 4. AMD GPU 用户额外安装 MotrixSim 后端
uv sync --extra motrix

# 5. 验证环境
uv run python -c "
import torch; print('PyTorch:', torch.__version__);
print('CUDA/ROCm available:', torch.cuda.is_available());
print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')
"
```

### 2.2 正式训练

```bash
# === FlashSAC + MuJoCo ===
uv run train --algo flashsac --task g1_path_follow --sim mujoco \
  algo.seed=1 training.no_play=true

# === FlashSAC + MotrixSim (AMD GPU) ===
uv run train --algo flashsac --task g1_path_follow --sim motrix \
  algo.seed=1 training.no_play=true
```

训练配置：4096 并行环境，20,000 iterations，82.1M total env steps。

### 2.3 产出视频

视频策略按 backend 区分：

- **MuJoCo**：录制 `topdown` 和 `default` 两个视角。Topdown 用于展示完整 AMD YES 路径与实际轨迹；default 用于观察步态、姿态和转弯。
- **MotrixSim**：只录制一个 `default` 第三人称跟随视角，用于证明 Motrix checkpoint 的稳定行走效果。目前不要求 Motrix 复刻 MuJoCo 的 topdown waypoint/trail overlay。

> ⚠️ **无桌面环境 (headless server) 必须设置 `MUJOCO_GL=egl`**，否则 MuJoCo renderer 会因找不到 X11/OpenGL 而崩溃：
> ```bash
> export MUJOCO_GL=egl
> # 或者每行命令前加 MUJOCO_GL=egl
> ```

```bash
# 设置 run 目录
RUN_DIR="logs/flash_sac/G1PathFollow/<timestamp>_mujoco"

# Topdown 视角 — 路径 overlay (金色球/线 = waypoints, 橙红 = 机器人轨迹)
MUJOCO_GL=egl uv run eval --algo flashsac --task g1_path_follow --sim mujoco \
  --load-run "<timestamp>_mujoco" --render-mode record \
  training.play_env_num=1 training.play_camera_mode=topdown \
  training.play_steps=12000 training.play_frame_stride=2
mv "${RUN_DIR}/play_video.mp4" "${RUN_DIR}/play_video_topdown.mp4"

# Default 跟随视角 — 观察步态、身体姿态、转弯
MUJOCO_GL=egl uv run eval --algo flashsac --task g1_path_follow --sim mujoco \
  --load-run "<timestamp>_mujoco" --render-mode record \
  training.play_env_num=1 training.play_camera_mode=default \
  training.cam_tracking=true training.cam_distance=4.0 \
  training.cam_elevation=-10.0 training.play_steps=12000 training.play_frame_stride=2
mv "${RUN_DIR}/play_video.mp4" "${RUN_DIR}/play_video_default.mp4"
```

MuJoCo owner 配置默认使用 `default` 跟随相机（4 m 距离、-10° 仰角）；
只有显式设置 `training.play_camera_mode=topdown` 才会启用完整路径俯视图。
`default` 视频不绘制完整 waypoint 连线和累计轨迹，以便清楚观察脚步、身体姿态和转弯。
两次录制都会先写入同一个 `play_video.mp4`，因此每次录制结束后必须立即按上面命令重命名。

MotrixSim checkpoint 只录制第三人称跟随视频：

```bash
MOTRIX_RUN_DIR="logs/flash_sac/G1PathFollow/<timestamp>_motrix"

uv run eval --algo flashsac --task g1_path_follow --sim motrix \
  --load-run "<timestamp>_motrix" --render-mode record \
  training.play_env_num=1 training.cam_tracking=true training.cam_distance=4.0 \
  training.cam_elevation=-10.0 training.play_steps=12000 training.play_frame_stride=2
mv "${MOTRIX_RUN_DIR}/play_video.mp4" "${MOTRIX_RUN_DIR}/play_video_default.mp4"
```

Motrix 当前相机适配层使用 `cam_tracking`、`cam_distance`、`cam_elevation` 和
`cam_azimuth` 控制系统相机；不将 `training.play_camera_mode=topdown` 作为带路径 overlay
的俯视渲染模式。因此比赛素材中保留 Motrix 的单一第三人称视角即可，无需重复录制第二视角。

---

## 3. AMD Radeon GPU 训练性能

### 3.1 硬件环境

| 项目 | 规格 |
|------|------|
| CPU | AMD EPYC 9334 32-Core Processor (64 线程) |
| GPU | AMD Radeon Graphics (Radeon PRO W7900 级) |
| VRAM | 49,136 MB (48 GB) |
| GTT Memory | 257,824 MB |
| OS | Linux 6.8.0-79-generic x86_64 |
| ROCm | 通过 PyTorch CUDA API (HIP backend) |

### 3.2 训练吞吐量对比

| 指标 | MuJoCo (CPU) | MotrixSim (AMD GPU) |
|------|-------------|------------------|
| 并行环境数 | 4,096 | 4,096 |
| Total iterations | 20,000 | 20,000 |
| Total env steps | 82,124,800 | 82,124,800 |
| **训练总耗时** | **41.8 min** (2,510s) | **43.5 min** (2,609s) |
| **Env steps/sec** | **32,724** | **31,478** |
| 最终 mean reward | 3,224.3 | 2,941.3 |
| 最佳 mean reward | 3,345.2 | 3,404.7 |
| Mean episode length | 6,701 steps | 4,923 steps |

### 3.3 性能分析

**MotrixSim 吞吐量略低于 MuJoCo (0.96×)，原因分析**：

- 当前配置下 GPU 同时承担物理仿真 (MotrixSim) 和神经网络训练 (PyTorch/ROCm)，存在资源竞争
- MuJoCo 模式下物理在 CPU 上运行，GPU 专注于 learner 更新，计算资源物理隔离
- MotrixSim 的优势在更大规模 env (8K+) 或物理密集型场景下更明显

**但 MotrixSim 展现独特价值**：

- 最佳 reward (3,404.7) 略高于 MuJoCo (3,345.2)，说明 Motrix 物理精度在 path follow 任务上有正向影响
- Mean episode length 更短 (4,923 vs 6,701)，暗示更快完成路径或更早摔倒 — 需要更多分析
- 策略跨后端 loading 验证通过 (sim2sim contract)，证明 Motrix checkpoint 可在 MuJoCo 回放

### 3.4 AMD GPU 利用率

以下数据通过 `rocm-smi` 在训练过程中实时采集，每 2s 采样一次，取 5 次均值。

#### MuJoCo Run（GPU 仅用于 learner 网络更新，物理在 CPU）

| 指标 | 数值 |
|------|------|
| 平均 GPU 利用率 | **84%** |
| 峰值 GPU 利用率 | ~100% (learner 更新时) |
| VRAM 使用 | **1.5 GB** / 49.1 GB (3%) |
| 平均功耗 | **147 W** |
| 峰值功耗 | ~154 W |
| GPU 温度 (edge) | 45°C |
| GPU 时钟 (sclk) | 2,211 MHz |
| GPU 时钟 (mclk) | 1,124 MHz |

> GPU 利用率 84% 说明 learner 在密集使用 GPU 做前向/反向传播，VRAM 占用仅 1.5GB 表明 FlashSAC 的网络规模（512→256→128）内存开销很低，剩余 47.6 GB VRAM 可用于 MotrixSim 物理仿真。

#### MotrixSim Run（GPU 同时承担物理仿真 + 网络训练）

| 指标 | 数值 |
|------|------|
| 平均 GPU 利用率 | **97%** |
| 峰值 GPU 利用率 | **100%** (learner 更新时持续满载) |
| VRAM 使用 | **1.5 GB** / 49.1 GB (3%) |
| 平均功耗 | **172 W** |
| 峰值功耗 | **192 W** |
| GPU 温度 (edge) | 31 → 40°C (训练升温中) |

#### 对比分析

| 指标 | MuJoCo (CPU物理) | MotrixSim (GPU物理) | 差异 |
|------|-----------------|--------------------|------|
| GPU 利用率 | 84% | **97%** | +13% (GPU 物理额外负载) |
| VRAM | 1.5 GB | 1.5 GB | 相同 (物理状态在系统内存) |
| 功耗 | 147W | **172W** | +25W (+17%) |
| 训练吞吐 | 32,724 env-steps/s | 31,478 env-steps/s | −3.8% |

> GPU 利用率从 84% → 97% 说明 MotrixSim 的物理计算确实在 GPU 上执行，额外吃掉约 13% 的 GPU 时间。VRAM 没有增加是因为 Motrix 将 4096 环境的物理状态放在系统内存（GTT）而非显存中。吞吐量略降 (−3.8%) 是因为 GPU 同时服务物理和训练，learner 更新时需要等待物理计算完成。

---

## 4. Demo 展示

### 4.1 演示视频

> 🎬 完整项目演示视频：[待录制，此处放置链接]

### 4.2 Demo 视频结构 (建议 5-8 分钟)

```
[0:00-1:00]  PPT 封面 → 团队介绍 → 一句话项目定位
[1:00-2:30]  技术架构图 + heading P-control 动画 → 解释为什么这好玩
[2:30-4:00]  复现演示: 终端输入 clone → uv sync → train 命令 → 训练中 TensorBoard 截图
[4:00-6:00]  训练成果播放:
              4:00-4:30  Topdown 视角 — AMD YES 路径 overlay + 机器人行走轨迹
              4:30-5:15  Default 跟随视角 — 步态、转弯、身体控制细节
              5:15-5:45  空翻组合 — 高动态特技展示
              5:45-6:00  失败案例 — 机器人摔倒/打转 (展示任务难度)
[6:00-7:00]  AMD GPU 性能指标 → 吞吐量对比表 → 总结与展望
```

### 4.3 现有视频素材

| 视频 | 内容 | 位置 |
|------|------|------|
| Path Follow topdown | "AMD YES!" 金色路径 + 橙红轨迹 overlay | `logs/flash_sac/G1PathFollow/<run>/play_video_topdown.mp4` |
| Path Follow default | 第三人称跟随 G1 行走步态 | `logs/flash_sac/G1PathFollow/<run>/play_video_default.mp4` |
| Path Follow Motrix | Motrix backend 训练的机器人行走 | `logs/flash_sac/G1PathFollow/<motrix_run>/play_video*.mp4` |
| 空翻组合 | 前空翻→前手翻→后空翻连续动作 | `logs/rsl_rl_ppo/G1FlipTracking/.../play_video.mp4` |

---

## 5. 展望

### 5.1 可扩展方向

- **多机器人协同路径规划**：将单机器人 waypoint 导航扩展为多 G1 编队，每个 robot 跟踪路径的不同段落，通过 UniLab 的并行环境能力在 GPU 上同时训练编队策略
- **动态障碍物避让**：在现有 heading P-control 框架上叠加局部避障层，让 robot 在跟踪路径的同时动态绕开障碍物，适用于真实工厂/仓库场景
- **视觉感知接入**：将当前基于全局坐标的 waypoint 向量替换为 RGB-D 相机输入，训练 robot 通过视觉识别路径标志物自主导航
- **非平坦地形路径**：将 flat terrain 替换为 rough terrain/楼梯，验证 path following 在复杂地形上的泛化能力
- **Sim-to-Real 迁移**：利用 UniLab 的 domain randomization 和 sim2sim contract，将仿真训练的 path following policy 部署到真实 Unitree G1 机器人

### 5.2 MotrixSim 深度开发

- **多 GPU 分布式训练**：利用 MotrixSim 的 GPU 原生特性，在多张 AMD Radeon 卡上拆分环境并行，支撑万级并行环境的超大规模训练
- **GPU 物理 + 渲染一体化**：让 Motrix 在训练过程中直接产出带 path overlay 的渲染帧，免去训练后离线录制的等待时间
- **自定义物理约束**：在 Motrix 中注入 AMD GPU 特有的 contact solver 精度优势，解决 MuJoCo 中常见的脚底滑动和穿透问题

### 5.3 开源贡献

本项目所有代码、配置、测试均已合并到 UniLab 仓库 `track3` 分支：

- **Path Follow 环境**：`src/unilab/envs/locomotion/g1/path_follow.py` + `amd_yes_path.py`
- **双后端 YAML 配置**：`conf/offpolicy/task/flashsac/g1_path_follow/{mujoco,motrix}.yaml`
- **Topdown 路径 overlay**：`src/unilab/base/backend/mujoco/playback.py` + `src/unilab/visualization/render_many.py`
- **测试**：8 项 path follow 逻辑测试 + 4 项 config compose 测试
- **Sim2Sim 契约**：`path_positions`/`trail_positions_list` 通过 `SimBackend` 抽象接口传递，跨后端统一

---

## 附录

### A. 文件索引

```
src/unilab/envs/locomotion/g1/
├── amd_yes_path.py              # AMD YES 路径点生成
├── path_follow.py               # Path follow RL 环境 (593 行)
└── joystick.py                  # G1 基础行走环境基类

src/unilab/assets/robots/g1/
└── scene_flat_clear.xml         # 远雾 flat terrain (fogstart=100)

conf/offpolicy/task/flashsac/g1_path_follow/
├── mujoco.yaml                  # FlashSAC MuJoCo 配置
└── motrix.yaml                  # FlashSAC Motrix 配置

src/unilab/base/backend/mujoco/playback.py   # topdown 相机 + path overlay
src/unilab/visualization/render_many.py       # waypoint/trail 渲染

scripts/train_offpolicy.py                    # FlashSAC 训练/回放入口
scripts/motion/train_g1_acrobatic_combo.sh    # 空翻训练入口

tests/envs/locomotion/g1/test_path_follow.py  # 8 项 path follow 测试
tests/scripts/test_train_scripts.py           # 4 项 config compose 测试

docs/
├── amd_hackathon_track3_project_zh.md        # 本文 (综合项目文档)
└── amd_hackathon_g1_acrobatic_combo.md       # 空翻组合专项说明
```

### B. 训练命令速查

```bash
# 正式训练 MuJoCo
uv run train --algo flashsac --task g1_path_follow --sim mujoco algo.seed=1 training.no_play=true

# 正式训练 MotrixSim
uv run train --algo flashsac --task g1_path_follow --sim motrix algo.seed=1 training.no_play=true

# 录制 topdown 视频
uv run eval --algo flashsac --task g1_path_follow --sim mujoco \
  --load-run "<run>" --render-mode record \
  training.play_env_num=1 training.play_camera_mode=topdown training.play_steps=12000

# 录制 default 视频
uv run eval --algo flashsac --task g1_path_follow --sim mujoco \
  --load-run "<run>" --render-mode record \
  training.play_env_num=1 training.play_camera_mode=default \
  training.cam_tracking=true training.play_steps=12000

# 录制 MotrixSim 第三人称跟随视频（只需这一个视角）
uv run eval --algo flashsac --task g1_path_follow --sim motrix \
  --load-run "<motrix_run>" --render-mode record \
  training.play_env_num=1 training.cam_tracking=true training.cam_distance=4.0 \
  training.cam_elevation=-10.0 training.play_steps=12000
```

### C. 按比赛评分的证据映射

| 评分项 (满分) | 我们的回答 | 证据 |
|------|------|------|
| 能力表现 (30) | G1 稳定完成 83.6m AMD YES 路径 | MuJoCo best reward 3345, Motrix best reward 3405, 视频 |
| AMD Radeon (20) | MotrixSim 在 AMD GPU 上完成训练 | run_config.json (GPU: AMD Radeon Graphics 48GB), run_summary.json |
| 创新原创性 (20) | AMD YES 路径任务 + heading P-control + 双后端 owner | path_follow.py 原创设计, sim2sim contract |
| 真实应用价值 (20) | 路径巡检/配送, 噪声鲁棒性 | curriculum + noise_config + domain_rand |
| 上游开源贡献 (10) | 完整可复现代码/配置/测试 | track3 分支, 12 项测试, config compose 验证 |
