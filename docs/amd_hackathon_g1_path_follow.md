# G1 Humanoid Path Following: Cross-Backend RL on AMD GPU

> **AMD Hackathon 2026 — UniLab Team**
>
> 让一个人形机器人在仿真里走出 "AMD YES!" — 并且用 AMD GPU 训练。

## 1. 动机：为什么这个任务好玩？

### 1.1 不只是"走过去"

传统 locomotion 任务关注的是"走得稳不稳、快不快"——给一个速度指令，让机器人尽可能接近。这很工程，但不够好玩。

我们想做的是：**让 G1 人形机器人精确地走出 "AMD YES!" 六个字母的连续笔划路径**。

这不是简单的直线行走。路径中有：

| 挑战 | 说明 |
|------|------|
| **急转弯 (sharp turn)** | Y 的顶部回到中心是 180° 折返，M 的 V 形底是 ~90° 急转 |
| **反向行走 (backtracking)** | E 的横杠需要走完→回头→再走，D 的弧线需要在狭窄空间掉头 |
| **精确停靠 (precise stopping)** | 每个 waypoint 到达都需要在 0.15m 阈值内判定 |
| **长距离连续行走** | scale=3.0 时总路径约 83.6m，需要 ~167s 连续行走 |

### 1.2 技术上有趣的地方

**Heading P-Control 替代 velocity commands。** 传统 locomotion 用 velocity commands（前进速度、侧移速度、转向速度）。Path following 改成了：给定 waypoint → 计算 heading error → P 控制器输出 yaw rate → stop-turn-go 速度曲线。这是一个从 "怎么做" 到 "往哪走" 的抽象跃升。

**7 个 reward terms 的协作设计：**

```
path_progress (10.0)    ← 沿路径弧长的正向推进，鼓励前进
heading_progress (5.0)  ← 朝向改善，鼓励转向正确方向
waypoint_reached (20.0) ← 一次性到达奖励，随进度线性增长
waypoint_proximity (0.0)← 默认关闭的距离奖励（消融实验备选）
tracking_lin_vel (2.0)  ← 跟踪速度指令
tracking_ang_vel (1.5)  ← 跟踪转向指令
alive (10.0)            ← 活着就是胜利
```

**Waypoint 切换的双重判定。** 到达 waypoint 不只是距离 < 阈值。我们还检查 robot 是否穿越了当前路径段终点的法线平面——这防止了 robot 在顶点附近"绕圈"但不真正前进。

## 2. 方法

### 2.1 任务定义

G1 人形机器人 (29-DoF) 在平坦地面上，从 (0, 0) 出发，跟踪一段由 36 个关键点组成的 "AMD YES!" 连续路径。

**Observation space** (100 dims for actor, 103 for critic):
- 基础 proprioception (98 dims): joint positions/velocities, base orientation, linear/angular velocity, gait phase, commands, last actions
- Waypoint vector (2 dims): 下一目标 waypoint 在 robot 自身坐标系下的 (dx, dy)

**Action space** (29 dims): 所有关节的 position targets

**State machine per env:**
```
waypoint_idx → heading P-control → stop-turn-go speed profile
     ↓                                        ↓
  advance when                       forward_speed ×
  (dist < 0.15m)                     distance_scale ×
  OR crossed normal plane            alignment_scale
```

### 2.2 Architecture: Heading P-Controller

```
target_heading = atan2(waypoint_y - robot_y, waypoint_x - robot_x)
heading_error  = wrap_to_pi(target_heading - robot_yaw)
yaw_rate       = clip(heading_stiffness × heading_error, ±yaw_rate_clip)

alignment = 1 - |heading_error| / turn_in_place_angle   # 0 → 1
distance  = dist_to_waypoint / slowdown_distance         # 0 → 1
forward_speed = nominal_speed × alignment × distance
```

关键洞察：robot 不需要学会"怎么走到 waypoint"——这是 P-controller 的工作。RL policy 只需要学会**稳定行走 + 跟踪指令**，路径跟踪能力被解耦到了 controller 层。

### 2.3 Reward 设计详解

`path_progress` 是最核心的 reward。它计算 robot 在有序路径弧长上的投影位置，reward 是投影位置的**符号化增量**——前进得正分，后退得负分。这个设计有两个好处：

1. **归一化**：reward = Δs / segment_length，不论段长，贡献一致
2. **符号化**：后退真的被惩罚，不只是"前进得少"

`heading_progress` 是辅助项：reward = |上一个 heading error| - |当前 heading error|。它奖励 policy 在任何导致朝向改善的行为——包括转向和行走。

`waypoint_reached` 提供稀疏但强烈的正面信号：`20.0 × (1.0 + growth × 完成度)`。越到后面越值钱，鼓励坚持到底。

## 3. 实验设计：四个维度的对比

### 3.1 算法对比：PPO vs FlashSAC

| 维度 | PPO | FlashSAC |
|------|-----|----------|
| 类型 | On-policy | Off-policy (distributional SAC + CDQ) |
| 样本效率 | 中等 (on-policy, 需要频繁收集) | 高 (replay buffer, 样本复用) |
| 训练稳定性 | 较好 (clipped objective) | 需要仔细调 tau/updates_per_step |
| 推理速度 | 相同架构下一致 | 相同架构下一致 |
| num_envs | 2048 | 4096 |
| updates/step | 1 (24-step rollout) | 8 |

**要回答的问题**：On-policy PPO 在这个有稀疏 reward 的长序列任务上，能不能比 Off-policy FlashSAC 更稳定地学到完整路径？

### 3.2 后端对比：MuJoCo vs Motrix (AMD GPU)

| 维度 | MuJoCo | Motrix |
|------|--------|--------|
| 计算后端 | CPU (单精度) | AMD GPU (HIP/ROCm) |
| 并行度 | CPU 核心数限制 | GPU warp 级并行 |
| 物理精度 | float32 | float32 (可配置) |
| 典型吞吐 (4096 envs) | ~50K FPS (32-core) | 待测 |
| 安装 | `pip install mujoco` | `uv sync --extra motrix` |

**要回答的问题**：Motrix 在 AMD GPU 上的训练吞吐量相比 MuJoCo CPU 有多少提升？策略能否跨后端 zero-shot 迁移？

### 3.3 Sim2Sim 迁移

跨后端 play 由 `sim2sim.py` 保证契约一致性。关键 DENYLIST 字段（差异即报错）：

- `env.control_config.action_scale` = 1.0 (MuJoCo 和 Motrix 必须一致)
- `algo.policy.actor_hidden_dims` = [512, 256, 128]
- `algo.policy.critic_hidden_dims` = [512, 256, 128]
- `algo.empirical_normalization` = false (MuJoCo) / true (Motrix) → 这个 **必须一致**

### 3.4 路径难度缩放 (curriculum)

`path_scale` 从 0.5 渐进到 3.0：

| scale | 路径长度 | 预估完成时间 |
|-------|---------|------------|
| 0.5 | ~13.9m | ~28s |
| 1.0 | ~27.9m | ~56s |
| 2.0 | ~55.7m | ~111s |
| 3.0 | ~83.6m | ~167s |

## 4. 训练命令

### 4.1 环境准备

```bash
# 安装依赖
uv sync

# AMD GPU 用户额外安装 Motrix 后端
uv sync --extra motrix

# 验证安装
uv run python -c "import motrixsim; print('Motrix OK:', motrixsim.__version__)"
```

### 4.2 FlashSAC 训练

```bash
# === FlashSAC + MuJoCo (已验证可行) ===
uv run scripts/train_offpolicy.py \
    algo=flashsac \
    task=flashsac/g1_path_follow/mujoco \
    headless=true

# === FlashSAC + Motrix (AMD GPU) ===
uv run scripts/train_offpolicy.py \
    algo=flashsac \
    task=flashsac/g1_path_follow/motrix \
    headless=true \
    training.sim_backend=motrix
```

### 4.3 PPO 训练

```bash
# === PPO + MuJoCo ===
uv run scripts/train_rsl_rl.py \
    task=g1_path_follow/mujoco \
    headless=true

# === PPO + Motrix (AMD GPU) ===
uv run scripts/train_rsl_rl.py \
    task=g1_path_follow/motrix \
    headless=true
```

### 4.4 Playback (可视化)

```bash
# 回放训练好的 checkpoint（topdown 视角显示路径 overlay）
uv run scripts/train_offpolicy.py \
    algo=flashsac \
    task=flashsac/g1_path_follow/mujoco \
    training.play_only=true \
    training.load_run=<wandb_run_name>
```

### 4.5 跨后端 Play (Sim2Sim 验证)

```bash
# MuJoCo checkpoint → Motrix 回放
uv run scripts/train_offpolicy.py \
    algo=flashsac \
    task=flashsac/g1_path_follow/motrix \
    training.play_only=true \
    training.load_run=<mujoco_trained_run>
```

## 5. 预期的 AMD GPU Performance 对比

### 5.1 为什么 Motrix 在 AMD GPU 上更快

1. **Warp-level parallelism**: 4096 个独立环境 → GPU 上同时步进，CPU 只能多核轮转
2. **Memory locality**: physics state 常驻 GPU memory，无需 CPU↔GPU 传输
3. **Rendering offload**: Motrix headless 模式的 rendering 也在 GPU 上，不占用 CPU

### 5.2 Benchmark 数据收集

训练时自动记录的关键指标：

| 指标 | 说明 | 获取方式 |
|------|------|---------|
| FPS (total) | 总环境步进吞吐 | TensorBoard `perf/fps_total` |
| Step time | 单步物理计算时间 | TensorBoard `perf/step_time_ms` |
| Collection time | rollout 收集耗时 | PPO: `perf/collection_time_ms` |
| Update time | 网络更新耗时 | PPO: `perf/update_time_ms` |

### 5.3 对比模板

训练完成后，填写以下对比表：

| 配置 | 后端 | FPS | 训练时长 | 路径完成率 |
|------|------|-----|---------|-----------|
| FlashSAC, 4096 envs | MuJoCo (CPU) | ___ | ___ h | ___% |
| FlashSAC, 4096 envs | Motrix (AMD GPU) | ___ | ___ h | ___% |
| PPO, 2048 envs | MuJoCo (CPU) | ___ | ___ h | ___% |
| PPO, 2048 envs | Motrix (AMD GPU) | ___ | ___ h | ___% |

## 6. 关键结果指标

### 6.1 路径完成率 (Path Completion Rate)

```
completion_rate = episodes_completed / total_episodes
```
最高 waypoint index 到达 35 (0-indexed, 共 36 个 keypoints)。

### 6.2 路径效率 (Path Efficiency)

```
efficiency = path_total_length / actual_distance_traveled
```
接近 1.0 表示 robot 走了近似最短路径。

### 6.3 Waypoint 到达时间分布

每个 waypoint 的到达时间分布——可以看出哪些字母/转角是瓶颈。

### 6.4 跨后端迁移成功率

```
transfer_success = completion_rate(motrix | mujoco_checkpoint)
```
接近 100% 说明 sim2sim 契约正确。

## 7. 文件索引

| 文件 | 作用 |
|------|------|
| `src/unilab/envs/locomotion/g1/amd_yes_path.py` | "AMD YES!" 路径点生成器 |
| `src/unilab/envs/locomotion/g1/path_follow.py` | Path following env (593 lines) |
| `src/unilab/envs/locomotion/g1/joystick.py` | G1WalkEnv 基类 |
| `conf/offpolicy/task/flashsac/g1_path_follow/mujoco.yaml` | FlashSAC MuJoCo 配置 |
| `conf/offpolicy/task/flashsac/g1_path_follow/motrix.yaml` | FlashSAC Motrix 配置 ✅ NEW |
| `conf/ppo/task/g1_path_follow/mujoco.yaml` | PPO MuJoCo 配置 ✅ NEW |
| `conf/ppo/task/g1_path_follow/motrix.yaml` | PPO Motrix 配置 ✅ NEW |
| `tests/envs/locomotion/g1/test_path_follow.py` | 8 项单元测试 |
| `tests/scripts/test_train_scripts.py` | 4 项 config compose 测试 |

## 8. 下一步

1. **[ ] 跑 PPO MuJoCo 训练** → 对比 FlashSAC baseline
2. **[ ] 跑 FlashSAC + Motrix 训练** → 收集 AMD GPU performance 数据
3. **[ ] 跑 PPO + Motrix 训练** → 完成 2×2 对比矩阵
4. **[ ] 跨后端 Sim2Sim 验证** → MuJoCo checkpoint 在 Motrix 回放
5. **[ ] Reward 消融实验** → 关闭 path_progress / heading_progress 看影响
6. **[ ] 扩展到 SAC / TD3** → 完成 4-algorithm 对比
7. **[ ] 撰写最终报告** → 填入 benchmark 数据, 准备 hackathon presentation
