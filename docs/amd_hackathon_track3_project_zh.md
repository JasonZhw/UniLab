# RadeonG1 Lab Track 3 项目、运行与报告总纲

> 本文是 AMD Radeon Hackathon Track 3 的主文档，也是项目事实、运行命令和最终报告
> 结构的唯一入口。AMD 性能采集细节见
> `docs/amd_hackathon_amd_evidence_runbook.md`；队友空翻组合的原始说明见
> `docs/amd_hackathon_g1_acrobatic_combo.md`。

## 1. 项目范围

RadeonG1 Lab 基于 UniLab 训练 Unitree G1 人形机器人，正式提交包含两类能力：

| 能力 | 算法 | 后端 | 当前定位 |
|---|---|---|---|
| “AMD YES!”路径跟随 | FlashSAC | MuJoCo、MotrixSim | 我们的主任务、双后端实验和原创 baseline |
| 连续空中特技组合 | PPO | MuJoCo | 队友已训练的独立 Physical AI 技能 |

路径任务不再做 PPO、SAC、TD3 算法横向比较。PPO 只用于如实说明队友空翻策略，不是
path-follow 的对比算法。最终叙事是：同一套 contract-driven RL infrastructure 支持
长时程路径导航和高动态动作技能，并在 AMD Radeon/ROCm 环境中留下可核验的训练证据。

## 2. 两台机器如何协作

个人电脑和 AMD GPU 机器应使用同一个远程仓库、同一个 `track3` 分支和同一个 Git
commit。代码和 Hydra 配置应一致，但以下内容本来就会不同：

- Python/ROCm/GPU 驱动环境；
- 本地缓存和虚拟环境；
- 训练生成的 TensorBoard、checkpoint、视频和 AMD SMI 日志；
- 尚未提交或尚未回传的 evidence 目录。

```text
个人电脑
  代码/配置/文档修改 -> 测试 -> commit -> push track3
                                      |
                                      v
GitHub track3（唯一代码事实来源）
                                      |
                                      v
AMD GPU 机器
  pull 同一 commit -> 环境确认 -> 正式训练 -> evidence/checkpoint/video 回传
```

### 2.1 个人电脑的开发流程

```bash
git switch track3
git pull --ff-only origin track3
git status --short --branch

# 修改代码、配置或文档，并运行对应测试
git add <明确的文件路径>
git diff --cached --check
git commit -m "<type>: <summary>"
git push origin track3
```

不要使用 `git add .` 混入虚拟环境、无关 lockfile 或大批本地训练产物。

### 2.2 AMD GPU 机器的正式运行流程

```bash
git switch track3
git fetch origin
git pull --ff-only origin track3
git status --short --branch
git rev-parse HEAD
```

正式训练前，`git status` 应当干净，并把 `git rev-parse HEAD` 的结果写入 evidence。AMD
机器如果已经有未提交修改，不要直接 pull；先确认这些修改属于代码、环境还是训练产物。

### 2.3 训练产物如何回传

Git 同步代码，不会自动同步所有本地 `logs/`。正式 run 应选择以下一种方式：

1. 把精选 checkpoint、配置和演示视频提交到仓库；
2. 把大文件放在 GitHub Release/外部制品存储，并在仓库记录 checksum；
3. 把完整 `evidence/<run_id>/` 从 AMD 机器复制回报告整理机器。

无论采用哪一种方式，报告必须能从 commit、命令、`run_config.json`、checkpoint SHA256
和 AMD 遥测定位到同一次正式运行。

## 3. 当前项目结构

```text
UniLab/
├── src/unilab/envs/locomotion/g1/
│   ├── amd_yes_path.py                 # 生成 AMD YES 二维路径点
│   ├── path_follow.py                  # 把路径变成 RL 环境
│   └── joystick.py                     # G1 基础行走环境与通用 locomotion reward
├── conf/offpolicy/task/flashsac/g1_path_follow/
│   ├── mujoco.yaml                     # FlashSAC + MuJoCo owner
│   └── motrix.yaml                     # FlashSAC + Motrix owner
├── scripts/train_offpolicy.py          # FlashSAC 训练、加载、导出和回放入口
├── src/unilab/base/backend/
│   ├── mujoco/playback.py              # MuJoCo 帧采集、相机与视频写入
│   └── motrix/                         # Motrix backend 和原生 recorder
├── src/unilab/visualization/render_many.py
│                                         # waypoint 连线和实际行走轨迹 overlay
├── scripts/motion/
│   ├── train_g1_acrobatic_combo.sh
│   ├── evaluate_g1_acrobatic_combo.py
│   └── render_g1_acrobatic_combo.py
├── logs/flash_sac/G1PathFollow/         # path-follow run
├── logs/rsl_rl_ppo/G1FlipTracking/
│   └── RadeonG1Lab_2026-08-06_mujoco/  # 队友 checkpoint/config/video
└── docs/
    ├── amd_hackathon_track3_project_zh.md
    ├── amd_hackathon_amd_evidence_runbook.md
    └── amd_hackathon_g1_acrobatic_combo.md
```

代码规则进入 `src/`、`conf/` 和 `scripts/`；训练结果进入 `logs/` 或 evidence；报告只引用
实际存在且能定位的代码与制品路径。

## 4. AMD YES Path Follow 完整工作流

### 4.1 `amd_yes_path.py`：生成路线

`src/unilab/envs/locomotion/g1/amd_yes_path.py` 是一个纯 NumPy 路径生成器：

- 按书写顺序定义 A、M、D、Y、E、S 六个字符；
- 合计 37 个粗粒度关键点；
- `build_amd_yes_path()` 可返回关键点或插值后的稠密路径；
- `get_path_bounds()` 计算路径包围盒，供相机和布局使用。

它不创建 RL 环境，不计算 reward，也不选择 MuJoCo/Motrix。它只回答“机器人应该按
什么顺序经过哪些二维位置”。

### 4.2 `path_follow.py`：把路径变成 RL 任务

`src/unilab/envs/locomotion/g1/path_follow.py` 在 `G1WalkEnv` 基础上增加路径状态和控制：

| 责任 | 实现内容 |
|---|---|
| 初始化 | 构建当前 task 实际使用的 waypoint、分段长度和累计弧长 |
| Reset | 从路径起点生成机器人，并朝向第一段路径 |
| Waypoint 状态 | 为每个并行环境保存当前目标、历史最大进度和完成标记 |
| 上层控制 | 根据目标方向计算 heading error，再生成前进速度与 yaw-rate 命令 |
| 转弯行为 | 大角度时先原地转向，接近 waypoint 时减速，避免绕点打圈 |
| Waypoint 切换 | 进入半径或越过 waypoint 平面时推进目标 |
| Observation | 在基础 G1 行走观测后增加机器人坐标系下的二维 waypoint 向量 |
| Reward | 注册 proximity、path progress、heading progress、waypoint reached |
| Episode 结束 | 超时、摔倒或完成最后一个 waypoint 时结束当前 episode |

因此两个文件的关系是：

```text
amd_yes_path.py
  37 个有序二维关键点
          |
          v
path_follow.py / G1PathFollowEnv
  waypoint 状态 + heading controller + observation + reward + termination
```

### 4.3 YAML：选择算法参数和 backend owner

正式路径任务只使用：

```text
conf/offpolicy/task/flashsac/g1_path_follow/mujoco.yaml
conf/offpolicy/task/flashsac/g1_path_follow/motrix.yaml
```

YAML 保存三类信息：

- `training`：registry task、backend 身份、回放相机；
- `algo`：并行环境数、iteration、replay 和更新参数；
- `env/reward`：路径控制、观测、噪声和 reward 权重。

backend 必须通过 CLI 的 `--sim mujoco|motrix` 选择。不能只覆盖
`training.sim_backend` 来伪装 backend 切换。

### 4.4 从命令到训练产物

```text
uv run train --algo flashsac --task g1_path_follow --sim <backend>
        |
        v
src/unilab/cli.py 解析 algo/task/sim
        |
        v
Hydra compose FlashSAC 公共配置 + backend owner YAML
        |
        v
registry.make("G1PathFollow", sim_backend=<backend>)
        |
        v
G1PathFollowEnv -> MuJoCo 或 Motrix backend
        |
        v
FlashSAC collector -> replay buffer -> learner/update
        |
        v
logs/flash_sac/G1PathFollow/<timestamp>_<backend>/
```

## 5. Path Follow 训练

### 5.1 短 smoke

MuJoCo：

```bash
uv run train --algo flashsac --task g1_path_follow --sim mujoco \
  algo.num_envs=2 \
  algo.max_iterations=3 \
  algo.learning_starts=1 \
  algo.batch_size=8 \
  algo.replay_buffer_n=32 \
  algo.updates_per_step=1 \
  algo.algo_params.use_compile=false \
  training.use_amp=false \
  training.no_play=true \
  training.log_root=/tmp/unilab-smoke-path-mujoco
```

MotrixSim：

```bash
uv run train --algo flashsac --task g1_path_follow --sim motrix \
  algo.num_envs=2 \
  algo.max_iterations=3 \
  algo.learning_starts=1 \
  algo.batch_size=8 \
  algo.replay_buffer_n=32 \
  algo.updates_per_step=1 \
  algo.algo_params.use_compile=false \
  training.use_amp=false \
  training.no_play=true \
  training.log_root=/tmp/unilab-smoke-path-motrix
```

smoke 只能证明代码路径可以构建、step 和 update，不能进入比赛性能表。

### 5.2 AMD 正式训练

MuJoCo：

```bash
uv run train --algo flashsac --task g1_path_follow --sim mujoco \
  algo.seed=1 \
  training.no_play=true
```

MotrixSim：

```bash
uv run train --algo flashsac --task g1_path_follow --sim motrix \
  algo.seed=1 \
  training.no_play=true
```

两次正式 run 使用相同 seed、训练预算和评估协议，一次只运行一个。训练与视频录制分开，
避免把渲染耗时混进训练 wall time 和 AMD SMI 区间。完整证据采集命令见
`docs/amd_hackathon_amd_evidence_runbook.md`。

### 5.3 训练输出

```text
logs/flash_sac/G1PathFollow/<timestamp>_<backend>/
├── events.out.tfevents.*
├── model_<iteration>.pt
├── run_config.json
├── run_summary.json
├── policy.onnx
└── play_video.mp4
```

`play_video.mp4` 是训练完成后或单独 eval 时录制的确定性 checkpoint rollout，不是训练
过程中每一步的屏幕录像。

## 6. 视频录制与查看

### 6.1 选择 checkpoint

```bash
ls -1 logs/flash_sac/G1PathFollow
```

正式录制不要依赖 `--load-run -1`，因为最新目录可能是 smoke 或失败 run。显式设置：

```bash
export PATH_RUN_NAME=<timestamp>_mujoco
export PATH_RUN_DIR="logs/flash_sac/G1PathFollow/${PATH_RUN_NAME}"
```

### 6.2 俯视路径证据视频

```bash
uv run eval --algo flashsac --task g1_path_follow --sim mujoco \
  --load-run "${PATH_RUN_NAME}" \
  --render-mode record \
  training.play_env_num=1 \
  training.play_camera_mode=topdown \
  training.play_steps=12000 \
  training.play_frame_stride=2

mv -i "${PATH_RUN_DIR}/play_video.mp4" "${PATH_RUN_DIR}/play_topdown.mp4"
```

MuJoCo playback 从环境已经 materialize 的 `_path_waypoints` 构造 overlay：

- 金色球和金色连线表示固定的 AMD YES waypoint 顺序；
- 橙红色小球表示机器人 base 实际走过的累计轨迹；
- `topdown` 相机会自动计算完整路径的包围盒。

### 6.3 正常步态视角

```bash
uv run eval --algo flashsac --task g1_path_follow --sim mujoco \
  --load-run "${PATH_RUN_NAME}" \
  --render-mode record \
  training.play_env_num=1 \
  training.play_camera_mode=default \
  training.cam_tracking=true \
  training.cam_distance=4.0 \
  training.cam_elevation=-10.0 \
  training.cam_azimuth=120.0 \
  training.play_steps=12000 \
  training.play_frame_stride=2

mv -i "${PATH_RUN_DIR}/play_video.mp4" "${PATH_RUN_DIR}/play_gait.mp4"
```

该视角用三分之四跟随相机观察脚步、身体高度、转弯和摔倒。当前 off-policy playback
会把 waypoint 和累计轨迹同时传给两种相机，因此普通视角也可能显示附近 overlay；这不
影响 gait 检查。如果最终展示要求完全无 overlay，需要另加明确的开关并测试后再写入命令。

### 6.4 Motrix checkpoint 的视频

Motrix 原生 recorder 可以录制 Motrix 画面，但当前不会绘制 MuJoCo 的 waypoint/trail
overlay。需要统一风格的俯视证据时，在 Sim2Sim contract 严格校验通过后，用 MuJoCo
owner 加载 Motrix run 录制。出现 `CrossBackendIncompatibleError` 时必须先修复配置，
不能通过关闭 strict 模式掩盖差异。

### 6.5 查看视频

```bash
ffplay "${PATH_RUN_DIR}/play_gait.mp4"
ffplay "${PATH_RUN_DIR}/play_topdown.mp4"
```

无桌面环境时：

```bash
ffprobe -v error \
  -show_entries stream=codec_name,width,height,r_frame_rate,nb_frames,duration \
  -of default=noprint_wrappers=1 \
  "${PATH_RUN_DIR}/play_topdown.mp4"
```

## 7. 队友空翻组合

### 7.1 当前已合并制品

动作由前空翻、前手翻、连续后空翻和直立恢复组成，实际算法/后端是 PPO + MuJoCo。

```text
logs/rsl_rl_ppo/G1FlipTracking/RadeonG1Lab_2026-08-06_mujoco/
├── final_ppo_policy.pt
├── play_video.mp4
└── run_config.json
```

| 项目 | 当前事实 |
|---|---|
| Checkpoint SHA256 | `61dd596aea6632a5218f39f42d5be10a4706eb58ceac722f69895f82b4cd379b` |
| 视频 | H.264、1280×720、50 FPS、725 帧、14.50 秒 |
| Artifact-reported rollout | 726/726 control states、14.52 秒 |
| Nominal completion | 16/16 |
| Joint-position RMSE P95 | 0.5591 rad |
| 非期望 pelvis/torso/head 触地 | 0 step |
| 最终双脚接触率 | 100% |
| 最小 upright score | 0.9952 |

上述能力数字来自队友提交文档和 run config；checkpoint checksum 与视频编码信息已在当前
仓库复核。详细方法、环境和限制以 `docs/amd_hackathon_g1_acrobatic_combo.md` 为准。

### 7.2 训练、评估和录制入口

```text
scripts/motion/train_g1_acrobatic_combo.sh
scripts/motion/evaluate_g1_acrobatic_combo.py
scripts/motion/render_g1_acrobatic_combo.py
```

### 7.3 “是否需要参考动作”的待确认项

队友口头说明新版动作可以不依赖外部参考动作，但当前合并代码仍然表现为 reference-
conditioned motion tracking：

- 训练脚本强制要求 `REFERENCE_MOTION` 并校验 SHA256；
- 评估脚本把 `--motion-file` 声明为必填；
- `run_config.json` 保存了外部 `motion_file` 和 continuation checkpoint 路径；
- 队友文档同样写明训练、评估需要授权 NPZ。

“视频不是 kinematic playback”只说明动作由 policy 在物理引擎中执行，不等于 policy
observation 不依赖 reference motion。正式报告目前应写成：已有 checkpoint 和视频可
验证；从零训练/重新评估的无 reference 路径等待队友提交新代码和成功命令。

如果队友确实重新设计了无 reference 任务，需要补交：

1. 最新 commit；
2. 不设置 `REFERENCE_MOTION` 的完整训练、评估和录制命令；
3. 新 task owner/config；
4. 新 checkpoint 对应的 `run_config.json` 和 checksum；
5. 在干净 checkout 上的复现记录。

在这些证据到位前，不删除队友原始文档中的 reference 限制。

## 8. AMD Radeon / ROCm 证据

比赛的 Radeon/ROCm 分数来自 AMD 机器正式 run，不来自当前非 AMD 电脑上的代码检查。
每个 FlashSAC backend 独立保存：

- commit、branch、dirty/clean 状态和完整命令；
- Python、PyTorch、`torch.version.hip`、ROCm、AMD SMI 和 GPU 型号；
- 训练 wall time、总 environment steps 和 end-to-end env-steps/s；
- AMD SMI 原始 CSV、平均/P95 GFX utilization、峰值 VRAM 和功耗；
- `run_config.json`、`run_summary.json`、TensorBoard 和 checkpoint SHA256；
- 固定评估 JSON/CSV 和两种视频；
- 可选的短 `rocprofv3` trace。

具体命令和 evidence 目录结构见 `docs/amd_hackathon_amd_evidence_runbook.md`。

## 9. 按比赛评分组织证据

| 评分项 | 报告要回答的问题 | 主要证据 |
|---|---|---|
| 能力表现 30 | 任务是否稳定完成 | path success、completion、fall rate、completion time；空翻完成和落地指标 |
| Radeon/ROCm 20 | 是否真实在 AMD 上训练 | ROCm/HIP 环境、训练耗时、利用率、峰值显存、profiler |
| 创新原创性 20 | 哪部分是我们提出的 | AMD YES 任务、ordered progress、heading control、waypoint 通过判定、双后端 owner |
| 真实应用价值 20 | 能否迁移到真实问题 | 路径巡检/配送含义、噪声/摩擦/推力鲁棒性、sim-to-real 限制 |
| 上游开源贡献 10 | 别人能否复现和继续开发 | registry/config/test、命令、checkpoint、checksum、PR/commit、已知限制 |

创新实验仍使用 FlashSAC，不增加算法对比。时间允许时采用固定预算 reward ablation：

| 实验 | 改动 | 解释目标 |
|---|---|---|
| A0 | 完整 reward | 当前 path baseline |
| A1 | `reward.scales.path_progress=0` | ordered path progress 的贡献 |
| A2 | `reward.scales.heading_progress=0` | 转弯 shaping 的贡献 |

短训练只能写成 early-learning ablation，不能外推最终收敛性能。

## 10. 最终技术报告框架

最终报告按以下结构写，避免把运行手册直接复制成论文正文。

### 10.1 摘要

用一段话说明 G1、AMD YES path、FlashSAC 双后端、空翻技能，以及最重要的量化结果。
结果未冻结前保留 `PENDING`，不使用估算数字。

### 10.2 问题与应用价值

说明路径任务为什么同时需要长时程执行、转弯、平衡和恢复；对应巡检、配送、工作站间
移动等真实场景。明确当前是仿真验证，不宣称已完成实机部署。

### 10.3 系统架构

介绍 UniLab contract、registry、Hydra owner、FlashSAC、MuJoCo/Motrix、checkpoint 和
playback。使用第 4.4 节的数据流图。

### 10.4 Path Follow 方法

分别写路径生成、waypoint state、heading/speed controller、observation、reward、终止和
backend isolation。不要把 `amd_yes_path.py` 描述成 RL 算法。

### 10.5 队友动态技能

写空翻组合的 PPO/MuJoCo 方法、实际 checkpoint、现有指标和视频。reference/no-reference
问题未解决前作为限制说明，不写成已经从零复现。

### 10.6 实验协议

固定训练 seed、预算和评估 episode；MuJoCo/Motrix 使用相同能力指标。视频只做可视化，
成功率和完成度来自 evaluator。

### 10.7 AMD Radeon/ROCm

填入 evidence runbook 返回的环境、耗时、吞吐、GPU utilization、VRAM 和 profiler。
物理 backend 和 PyTorch learner 的耗时/设备归因分开解释。

### 10.8 能力结果

| Method | Episodes | Success | Completion | Fall rate | Completion time |
|---|---:|---:|---:|---:|---:|
| FlashSAC + MuJoCo | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| FlashSAC + MotrixSim | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |

空翻组合单独报告确定性 rollout、nominal completion、RMSE、非期望接触和落地稳定性，
不把它放入 path backend 对比表。

### 10.9 性能结果

| Run | Backend | Envs | Steps | Wall time | Env-steps/s | Mean GPU util. | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|---:|
| R0 | MuJoCo | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| R1 | MotrixSim | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |

### 10.10 创新、消融和失败案例

解释原创路径任务和 reward ablation，并展示至少一个失败案例。没有固定预算结果时，
不要声称某个 reward 或 backend 更优。

### 10.11 真实迁移、开源贡献和限制

讨论摩擦、质量、观测噪声、action latency、外力扰动和实机安全链路；列出实际 PR、
配置、测试和可下载制品；最后明确未完成的实机验证、多 seed 和 reference 依赖。

### 10.12 结论与团队贡献

总结多技能 G1 系统和 AMD 运行证据，并按成员填写实际贡献，不使用笼统的“共同完成”。

## 11. 当前状态和下一步

| 项目 | 当前状态 | 下一步 |
|---|---|---|
| Path source/env | 已实现并注册 MuJoCo/Motrix | 保持 contract 测试通过 |
| FlashSAC + MuJoCo | 本地已有多次 checkpoint | 在 AMD 机冻结正式 run 和 evaluator 结果 |
| FlashSAC + Motrix | owner 配置存在 | AMD 机完成正式训练、checkpoint 和固定评估 |
| 双视角视频 | MuJoCo 回放链路存在 | 每个最佳 run 保存 topdown/gait 两份文件 |
| AMD 遥测 | 尚未完整回传 | 分别执行 R0/R1 evidence runbook |
| 空翻制品 | checkpoint/config/video 已合并 | 对齐“是否需要 reference”的代码与队友说法 |
| Reward ablation | 方案已定义 | 时间允许时固定预算运行 A0/A1/A2 |
| 最终报告 | 本文已定义框架 | evidence 返回后填表、删掉 `PENDING` |

## 12. 提交前检查表

- [ ] `track3` 在个人电脑和 AMD 机器指向同一正式 commit；
- [ ] FlashSAC MuJoCo/Motrix 各有一个冻结 checkpoint；
- [ ] 两个 run 均保存 config、summary、TensorBoard、command 和 checksum；
- [ ] AMD SMI CSV、ROCm/HIP 版本、wall time、利用率和峰值显存完整；
- [ ] path success/completion/fall rate 来自固定 evaluator；
- [ ] 每个最佳 path checkpoint 有 `play_topdown.mp4` 和 `play_gait.mp4`；
- [ ] 空翻 checkpoint、配置、视频和队友原始说明可定位；
- [ ] reference/no-reference 结论与最终代码和运行命令一致；
- [ ] 报告中的所有数字都能指向原始 artifact；
- [ ] 复现命令在干净 checkout 上验证；
- [ ] 最终仓库不包含重复、过期路径或互相矛盾的比赛文档。
