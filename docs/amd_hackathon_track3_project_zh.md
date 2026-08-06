# RadeonG1 Lab — AMD Radeon Hackathon Track 3 项目报告

<p align="center">
  <img src="radeong1lab-track3-overview.png" alt="RadeonG1 Lab Track 3 Physical AI project overview" width="100%">
</p>

> **基于 UniLab 的 G1 人形机器人：长时程路径导航 × 高动态空中特技**
>
> 基于 contract-driven RL infrastructure，在 AMD Radeon GPU 上完成 MuJoCo + MotrixSim 双后端训练。

---

## 1. 项目概述

RadeonG1 Lab 基于 UniLab 强化学习框架，训练 Unitree G1 人形机器人完成路径导航与两类高动态运动技能：

| 能力 | 任务 | 算法 | 后端 | 状态 |
|------|------|------|------|------|
| 长时程路径导航 | "AMD YES!" 字母路径跟随 | FlashSAC | MuJoCo + MotrixSim | ✅ 双后端训练完成 |
| 高动态组合技能 | 前空翻→前手翻→连续后空翻→站立恢复 | PPO | MuJoCo | ✅ 确定性 rollout 验证 |
| 靠墙后空翻 | 靠墙起跳并完成后空翻着陆 | PPO | MuJoCo | ✅ 严格评估通过 |

**核心亮点**：

- 让 G1 人形机器人在仿真中精确走出 83.6m 的 "AMD YES!" 连续笔划路径
- 从 "velocity command" 到 "waypoint navigation" 的抽象跃升 — robot 学会"往哪走"而非"怎么走"
- 同一套 contract-driven infrastructure 同时支撑路径导航和高动态特技
- 在 AMD Radeon GPU 上通过 MotrixSim 完成端到端训练
- 两套 PPO 特技均提交 checkpoint、确定性 rollout、训练配置、参考动作与 SHA-256，可离线评估并继续开发

<p align="center">
  <img src="AMDYES.png" alt="G1 follows the AMD YES waypoint path" width="100%">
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

### 1.3 PPO 高动态运动技能

两项技能都使用 UniLab 的 G1 motion-tracking 环境、MuJoCo 刚体仿真和 RSL-RL-compatible PPO pipeline。提交视频是策略在物理仿真中的确定性 rollout，不是参考轨迹的运动学播放；参考动作提供训练目标与 policy conditioning，实际关节控制由 policy 根据当前仿真状态闭环输出。

#### 1.3.1 连续空中特技组合

`G1FlipTracking` 策略依次完成前空翻、前手翻、连续后空翻和站立恢复。最终阶段使用 512 个并行环境、seed 2、`1e-5` learning rate 和 16 s episode horizon，并通过 ROCm 在 AMD Radeon GPU 上优化。

| 确定性评估指标 | 结果 |
|------|------:|
| 完整 rollout | 726 / 726 frames（14.52 s） |
| 多环境名义完成 | 16 / 16 |
| Joint-position RMSE P95 | 0.5591 rad |
| 躯干、骨盆或头部非期望触地 | 0 steps |
| 最终双足接触率 | 100% |
| 最终最小 upright score | 0.9952 |

该策略是名义演示候选，不把它表述为强鲁棒控制器：随机初始化完成 32 / 64，周期性 1 N 推力测试完成 43 / 64。专项方法、复现命令和 provenance 见 [`amd_hackathon_g1_acrobatic_combo.md`](amd_hackathon_g1_acrobatic_combo.md)。

#### 1.3.2 靠墙后空翻

`G1WallFlipTracking` 策略利用墙面接触完成起跳、主轴旋转、落地和直立恢复。fine-tuning 使用 1,024 个并行环境、500 个额外 PPO iterations、12,288,000 environment steps 和 seed 1，并以 UniLab 官方 `wallflip` PPO checkpoint 初始化。

| 确定性评估指标 | 结果 |
|------|------:|
| Evaluation result | Pass（198 / 198 reference frames） |
| 墙面接触 | 13 control steps，1.34–1.58 s |
| 主轴累计旋转 | 5.8423 rad |
| Pelvis apex / landing height | 1.1878 m / 0.7558 m |
| Landing upright score | 0.9785 |
| 最终双足触地 | Yes |

该结果是确定性单 rollout，不代表 multi-seed robustness 或真实机器人验证。专项文档和完整评估口径见 [`amd_hackathon_g1_wall_flip_ppo.md`](amd_hackathon_g1_wall_flip_ppo.md)。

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

# 3. AMD GPU：同步 ROCm/PyTorch、MuJoCo 和 MotrixSim 依赖
# 该 target 内部已执行 uv sync --extra mujoco --extra motrix，勿再先跑普通 uv sync
make sync-rocm

# 4. 验证环境；--no-sync 防止运行时重新解析或覆盖 ROCm 环境
uv run --no-sync python -c "
import torch; print('PyTorch:', torch.__version__);
print('CUDA/ROCm available:', torch.cuda.is_available());
print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')
"
```

### 2.2 正式训练

```bash
# === FlashSAC + MuJoCo ===
uv run --no-sync train --algo flashsac --task g1_path_follow --sim mujoco \
  algo.seed=1 training.no_play=true

# === FlashSAC + MotrixSim (AMD GPU) ===
uv run --no-sync train --algo flashsac --task g1_path_follow --sim motrix \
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
MUJOCO_GL=egl uv run --no-sync eval --algo flashsac --task g1_path_follow --sim mujoco \
  --load-run "<timestamp>_mujoco" --render-mode record \
  training.play_env_num=1 training.play_camera_mode=topdown \
  training.play_steps=12000 training.play_frame_stride=2
mv "${RUN_DIR}/play_video.mp4" "${RUN_DIR}/play_video_topdown.mp4"

# Default 跟随视角 — 观察步态、身体姿态、转弯
MUJOCO_GL=egl uv run --no-sync eval --algo flashsac --task g1_path_follow --sim mujoco \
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

uv run --no-sync eval --algo flashsac --task g1_path_follow --sim motrix \
  --load-run "<timestamp>_motrix" --render-mode record \
  training.play_env_num=1 training.cam_tracking=true training.cam_distance=4.0 \
  training.cam_elevation=-10.0 training.play_steps=12000 training.play_frame_stride=2
mv "${MOTRIX_RUN_DIR}/play_video.mp4" "${MOTRIX_RUN_DIR}/play_video_default.mp4"
```

Motrix 当前相机适配层使用 `cam_tracking`、`cam_distance`、`cam_elevation` 和
`cam_azimuth` 控制系统相机；不将 `training.play_camera_mode=topdown` 作为带路径 overlay
的俯视渲染模式。因此比赛素材中保留 Motrix 的单一第三人称视角即可，无需重复录制第二视角。

### 2.4 PPO 特技评估与视频复现

两个 PPO artifact 已随仓库提交，不需要重新训练即可评估和渲染。连续空中特技组合：

```bash
mkdir -p outputs

uv run --no-sync scripts/motion/evaluate_g1_acrobatic_combo.py \
  logs/rsl_rl_ppo/G1FlipTracking/RadeonG1Lab_2026-08-06_mujoco/final_ppo_policy.pt \
  --steps 850 --num-envs 16 --require-completions 16 \
  --maximum-termination-fraction 0.10 --maximum-joint-rmse-p95 0.60 \
  --ee-body-pos-z-threshold 0.60 --anchor-pos-z-threshold 0.45 \
  --anchor-ori-threshold 1.20 \
  --json outputs/g1_acrobatic_combo_evaluation.json --strict

uv run --no-sync scripts/motion/render_g1_acrobatic_combo.py \
  logs/rsl_rl_ppo/G1FlipTracking/RadeonG1Lab_2026-08-06_mujoco/final_ppo_policy.pt \
  --steps 850 --video outputs/g1_acrobatic_combo.mp4 \
  --json outputs/g1_acrobatic_combo_rollout.json \
  --disable-reset-randomization --camera-distance 3.0
```

靠墙后空翻严格评估并重新渲染：

```bash
uv run --no-sync scripts/motion/evaluate_g1_wall_flip_ppo.py \
  logs/rsl_rl_ppo/G1WallFlipTracking/RadeonG1Lab_2026-07-26_mujoco/final_ppo_policy.pt \
  --motion-file logs/rsl_rl_ppo/G1WallFlipTracking/RadeonG1Lab_2026-07-26_mujoco/reference_motion.npz \
  --steps 250 --json outputs/g1_wall_flip_evaluation.json \
  --video outputs/g1_wall_flip_ppo.mp4 --strict
```

artifact 中的 `SHA256SUMS` 可用于验证 checkpoint、视频、参考动作和运行记录未被修改。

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

### 3.5 PPO 特技的 AMD/ROCm 证据

连续特技组合的最终训练阶段明确记录为 PyTorch + ROCm 在 AMD Radeon GPU 上运行，配置为 512 个并行环境、seed 2 和 `1e-5` learning rate。靠墙后空翻的提交 artifact 进一步保存了完整 `run_config.json` 与 `run_summary.json`：

| 指标 | 靠墙后空翻 PPO |
|------|------:|
| 并行环境数 | 1,024 |
| Fine-tuning iterations | 500 |
| Environment steps | 12,288,000 |
| Training wall time | 312.59 s |
| Final / best mean reward | 73.3958 / 73.9008 |
| PyTorch device | `cuda`（ROCm build 的设备字符串） |

该记录把训练配置、耗时、checkpoint、评估结果和视频关联在同一 artifact 目录中；比赛报告只将其作为仿真与 AMD/ROCm 训练证据，不外推为真实机器人部署结果。

---

## 4. Demo 展示

### 4.1 动态预览与完整演示

> 🎬 完整项目演示视频：[待录制，此处放置链接]

<table>
  <tr>
    <td align="center" colspan="2">
      <img src="media/path_follow_topdown_preview.gif" alt="AMD YES path-following top-down preview" width="100%"><br>
      <b>FlashSAC Path Follow</b><br>
      <sub>MuJoCo topdown time-lapse：金色 waypoint 路径与橙红色实际轨迹</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="media/g1_acrobatic_combo_preview.gif" alt="G1 acrobatic combo PPO rollout" width="100%"><br>
      <b>PPO 连续空中特技组合</b><br>
      <sub>前空翻 → 前手翻 → 连续后空翻 → 站立恢复</sub>
    </td>
    <td align="center" width="50%">
      <img src="media/g1_wall_flip_preview.gif" alt="G1 wall-assisted backflip PPO rollout" width="100%"><br>
      <b>PPO 靠墙后空翻</b><br>
      <sub>墙面接触 → 后空翻 → 双足落地</sub>
    </td>
  </tr>
</table>

GIF 仅用于 README 快速预览；正式证据仍使用 artifact 中的原始 MP4、checkpoint、评估 JSON 和 SHA-256 校验文件。

### 4.2 Demo 视频结构 (建议 5-8 分钟)

```
[0:00-1:00]  PPT 封面 → 团队介绍 → 一句话项目定位
[1:00-2:30]  技术架构图 + heading P-control 动画 → 解释为什么这好玩
[2:30-4:00]  复现演示: 终端输入 clone → make sync-rocm → train 命令 → 训练中 TensorBoard 截图
[4:00-6:20]  训练成果播放:
              4:00-4:30  Topdown 视角 — AMD YES 路径 overlay + 机器人行走轨迹
              4:30-5:15  Default 跟随视角 — 步态、转弯、身体控制细节
              5:15-5:50  连续空中特技组合 — 前空翻、前手翻、连续后空翻、恢复
              5:50-6:10  靠墙后空翻 — 墙面接触、旋转和双足落地
              6:10-6:20  失败案例与鲁棒性边界
[6:20-7:20]  AMD GPU 性能指标 → 吞吐量对比表 → 总结与展望
```

### 4.3 现有视频素材

| 视频 | 内容 | 位置 |
|------|------|------|
| Path Follow topdown | "AMD YES!" 金色路径 + 橙红轨迹 overlay | `logs/flash_sac/G1PathFollow/<run>/play_video_topdown.mp4` |
| Path Follow default | 第三人称跟随 G1 行走步态 | `logs/flash_sac/G1PathFollow/<run>/play_video_default.mp4` |
| Path Follow Motrix | Motrix backend 训练的机器人行走 | `logs/flash_sac/G1PathFollow/<motrix_run>/play_video*.mp4` |
| 连续空中特技组合 | 前空翻→前手翻→连续后空翻→站立恢复 | `logs/rsl_rl_ppo/G1FlipTracking/RadeonG1Lab_2026-08-06_mujoco/play_video.mp4` |
| 靠墙后空翻 | 墙面接触→后空翻→双足落地 | `logs/rsl_rl_ppo/G1WallFlipTracking/RadeonG1Lab_2026-07-26_mujoco/play_video.mp4` |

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
- **连续空中特技 artifact**：checkpoint、视频、reference motion、resolved config 与 SHA-256 完整提交
- **靠墙后空翻 artifact**：新增独立训练/评估脚本、严格成功门限、evaluation JSON、run summary、视频与 SHA-256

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
scripts/motion/
├── train_g1_acrobatic_combo.sh               # 连续空中特技组合训练
├── evaluate_g1_acrobatic_combo.py            # 连续组合严格评估
├── render_g1_acrobatic_combo.py              # 连续组合确定性视频
├── train_g1_wall_flip_ppo.sh                  # 靠墙后空翻 fine-tuning
└── evaluate_g1_wall_flip_ppo.py               # 靠墙后空翻评估与视频

logs/rsl_rl_ppo/
├── G1FlipTracking/RadeonG1Lab_2026-08-06_mujoco/
└── G1WallFlipTracking/RadeonG1Lab_2026-07-26_mujoco/

tests/envs/locomotion/g1/test_path_follow.py  # 8 项 path follow 测试
tests/scripts/test_train_scripts.py           # 4 项 config compose 测试

docs/
├── amd_hackathon_track3_project_zh.md        # 本文 (综合项目文档)
├── amd_hackathon_g1_acrobatic_combo.md       # 连续空中特技组合专项说明
├── amd_hackathon_g1_wall_flip_ppo.md          # 靠墙后空翻专项说明
└── media/                                     # README 动态预览 GIF
    ├── path_follow_topdown_preview.gif
    ├── g1_acrobatic_combo_preview.gif
    └── g1_wall_flip_preview.gif
```

### B. 训练命令速查

```bash
# 正式训练 MuJoCo
uv run --no-sync train --algo flashsac --task g1_path_follow --sim mujoco algo.seed=1 training.no_play=true

# 正式训练 MotrixSim
uv run --no-sync train --algo flashsac --task g1_path_follow --sim motrix algo.seed=1 training.no_play=true

# 录制 topdown 视频
uv run --no-sync eval --algo flashsac --task g1_path_follow --sim mujoco \
  --load-run "<run>" --render-mode record \
  training.play_env_num=1 training.play_camera_mode=topdown training.play_steps=12000

# 录制 default 视频
uv run --no-sync eval --algo flashsac --task g1_path_follow --sim mujoco \
  --load-run "<run>" --render-mode record \
  training.play_env_num=1 training.play_camera_mode=default \
  training.cam_tracking=true training.play_steps=12000

# 录制 MotrixSim 第三人称跟随视频（只需这一个视角）
uv run --no-sync eval --algo flashsac --task g1_path_follow --sim motrix \
  --load-run "<motrix_run>" --render-mode record \
  training.play_env_num=1 training.cam_tracking=true training.cam_distance=4.0 \
  training.cam_elevation=-10.0 training.play_steps=12000

# 评估连续空中特技组合
uv run --no-sync scripts/motion/evaluate_g1_acrobatic_combo.py \
  logs/rsl_rl_ppo/G1FlipTracking/RadeonG1Lab_2026-08-06_mujoco/final_ppo_policy.pt \
  --steps 850 --num-envs 16 --require-completions 16 \
  --maximum-termination-fraction 0.10 --maximum-joint-rmse-p95 0.60 \
  --ee-body-pos-z-threshold 0.60 --anchor-pos-z-threshold 0.45 \
  --anchor-ori-threshold 1.20 --json outputs/g1_acrobatic_combo_evaluation.json --strict

# 评估靠墙后空翻
uv run --no-sync scripts/motion/evaluate_g1_wall_flip_ppo.py \
  logs/rsl_rl_ppo/G1WallFlipTracking/RadeonG1Lab_2026-07-26_mujoco/final_ppo_policy.pt \
  --motion-file logs/rsl_rl_ppo/G1WallFlipTracking/RadeonG1Lab_2026-07-26_mujoco/reference_motion.npz \
  --steps 250 --json outputs/g1_wall_flip_evaluation.json --strict
```

### C. 按比赛评分的证据映射

| 评分项 (满分) | 我们的回答 | 证据 |
|------|------|------|
| 能力表现 (30) | G1 完成 AMD YES 路径、连续空中特技组合和靠墙后空翻 | 双后端 Path Follow 视频；combo 726/726 frames；wall flip strict evaluation pass |
| AMD Radeon (20) | FlashSAC 双后端与 PPO 特技均提供 AMD/ROCm 训练记录 | Path Follow ROCm telemetry；wall flip `run_config.json` / `run_summary.json`；combo resolved config |
| 创新原创性 (20) | AMD YES waypoint 任务 + heading P-control + 双后端 owner，并组合展示高动态技能 | `path_follow.py`、Sim2Sim contract、两类 PPO policy rollout |
| 真实应用价值 (20) | 路径巡检/配送与全身动态控制能力；明确标注仿真边界 | Path Follow 噪声/随机化配置；特技落地、接触与 upright 指标；未声称实机验证 |
| 上游开源贡献 (10) | 训练、评估、渲染、配置、checkpoint、视频和校验文件可继续开发 | `track3` 分支；专项文档；两个 PPO artifact 的 `SHA256SUMS` |
