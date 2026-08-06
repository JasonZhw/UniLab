# RadeonG1 Lab Track 3 技术与运行指南

> 本文是当前有效的比赛技术文档。正式主线只包含：
>
> 1. FlashSAC 在 MuJoCo 和 MotrixSim 上训练 G1 “AMD YES!”路径跟随；
> 2. 队友提供的后空翻、Flip、Motion Tracking 等 Physical AI 技能；
> 3. AMD Radeon/ROCm 训练证据、固定评估、回放视频和复现材料。

## 1. 项目定位

RadeonG1 Lab 使用统一的强化学习基础设施训练 Unitree G1 人形机器人。路径任务把
有序二维路点转换为前进速度和转向速度指令，再由 FlashSAC 策略完成平衡、迈步和
转弯。MuJoCo 与 MotrixSim 使用独立的 backend owner 配置，但共享同一个任务定义、
训练入口和证据协议。

最终演示由两部分组成：

- 路径跟随：用俯视视频证明路线执行，用正常跟随视角证明步态和稳定性；
- 团队技能：加入后空翻、Flip、Motion Tracking 等队友结果，形成多技能人形机器人展示。

视频只能作为可视化证据。路径成功率、完成度、摔倒率和完成时间必须来自固定评估，
不能只根据一段成功视频填写。

## 2. 运行链路

```text
FlashSAC task/backend owner YAML
                |
                v
G1PathFollow environment
  waypoint / heading controller / reward / termination
                |
                v
MuJoCo 或 MotrixSim batched physics
                |
                v
FlashSAC collector / replay / learner
                |
                v
checkpoint + TensorBoard + run manifest
                |
                v
确定性 checkpoint 回放
  topdown 路径视角 + normal gait 跟随视角
```

正式 AMD 训练时，物理后端和神经网络 learner 的耗时应分开解释。不得仅凭项目设计
推断某个物理后端运行在 GPU；AMD/ROCm 结论以正式 run 的环境快照、AMD SMI 和
profiler 记录为准。

## 3. Path-follow 主要文件

### 3.1 任务实现

| 文件 | 所属职责 |
|---|---|
| `src/unilab/envs/locomotion/g1/amd_yes_path.py` | 生成“AMD YES!”有序二维路径 |
| `src/unilab/envs/locomotion/g1/path_follow.py` | 路点推进、航向控制、路径奖励、观测和成功终止 |
| `src/unilab/envs/locomotion/g1/joystick.py` | G1 基础步态、动作、通用 locomotion reward 和 reset contract |
| `src/unilab/assets/robots/g1/scene_flat_clear.xml` | 路径任务使用的 G1 平地场景 |
| `src/unilab/envs/locomotion/g1/__init__.py` | 环境模块注册入口 |

### 3.2 FlashSAC 双后端 owner

| 文件 | 用途 |
|---|---|
| `conf/offpolicy/task/flashsac/g1_path_follow/mujoco.yaml` | FlashSAC + MuJoCo 正式参数 |
| `conf/offpolicy/task/flashsac/g1_path_follow/motrix.yaml` | FlashSAC + MotrixSim 正式参数 |
| `conf/offpolicy/algo/flashsac.yaml` | FlashSAC 公共算法参数 |
| `conf/offpolicy/config.yaml` | off-policy 训练和回放公共配置 |

后端必须通过 `--sim mujoco|motrix` 选择对应 owner，不能只改
`training.sim_backend` 字段伪装成后端切换。

### 3.3 训练、回放与测试

| 文件 | 用途 |
|---|---|
| `src/unilab/cli.py` | `uv run train` / `uv run eval` 统一命令路由 |
| `scripts/train_offpolicy.py` | FlashSAC 训练、checkpoint 加载、ONNX 导出和视频回放 |
| `src/unilab/algos/torch/flash_sac/` | FlashSAC runner、learner、network、update 和 double buffer |
| `tests/envs/locomotion/g1/test_path_follow.py` | 路点、进度、成功终止等任务测试 |
| `tests/scripts/test_train_scripts.py` | FlashSAC 双后端 owner compose 测试 |
| `tests/visualization/test_render_many_path_overlay.py` | 路径 overlay 渲染测试 |

### 3.4 正式 run 目录

默认训练产物位于：

```text
logs/flash_sac/G1PathFollow/<timestamp>_<backend>/
```

一个可提交的正式 run 至少应包含：

```text
events.out.tfevents.*
model_*.pt
policy.onnx
run_config.json
run_summary.json
play_topdown.mp4
play_gait.mp4
```

训练脚本最初生成的视频名固定为 `play_video.mp4`。录制两个视角时，应在每次录制后
立刻改名，否则下一次回放会覆盖前一个视频。

### 3.5 当前项目目录与职责

```text
UniLab/
├── src/unilab/                         # 可继续开发的框架与任务源码
│   ├── envs/locomotion/g1/             # AMD YES path-follow
│   ├── envs/motion_tracking/g1/        # G1 flip/motion tracking
│   └── visualization/                  # waypoint、轨迹与相机渲染
├── conf/
│   ├── offpolicy/task/flashsac/g1_path_follow/
│   │   ├── mujoco.yaml
│   │   └── motrix.yaml
│   └── ppo/task/g1_flip_combo/mujoco.yaml
├── scripts/
│   ├── train_offpolicy.py
│   └── amd_hackathon/flip_combo.sh
├── tests/                               # task/config/playback contract 测试
├── logs/flash_sac/G1PathFollow/         # 路径任务本地 run；正式 run 另做证据归档
├── RadeonG1Lab_Submission_20260806/     # 队友空翻原始制品包，保持 checksum 不变
│   ├── checkpoints/
│   ├── demo/
│   ├── scripts/
│   ├── patches/
│   └── MANIFEST.sha256
└── docs/amd_hackathon_*.md              # 运行指南、报告、执行计划与 AMD 证据手册
```

这里刻意区分两层：可维护规则进入 `src/`、`conf/`、`scripts/` 和 `tests/`；队友提供的
checkpoint、原始配置、视频、许可证和 checksum 作为不可变证据包保留。没有把完整
`unilab_worktree.patch` 直接套到当前分支，因为其中还包含与本任务无关的 locomotion、
symmetry 和依赖锁文件变化；本次只把该 checkpoint 实际需要的 motion-tracking reward
接入 owner 层。

## 4. AMD 机器环境确认

正式训练前执行：

```bash
uv run python -c 'import torch, motrixsim, mujoco; print("torch", torch.__version__); print("hip", torch.version.hip); print("gpu", torch.cuda.get_device_name(0)); print("motrix", motrixsim.__version__); print("mujoco", mujoco.__version__)'
```

验收条件：

- `torch.version.hip` 非空；
- device 名称为 AMD Radeon；
- MuJoCo 和 MotrixSim 均能导入；
- 正式 run 保存 commit、dirty/clean 状态和完整命令。

AMD SMI、峰值显存、利用率和 ROCm profiler 的完整采集步骤见
`docs/amd_hackathon_amd_evidence_runbook.md`。

## 5. 启动训练

### 5.1 短 smoke

先验证 MuJoCo：

```bash
uv run train --algo flashsac --task g1_path_follow --sim mujoco \
  algo.num_envs=2 \
  algo.max_iterations=3 \
  algo.learning_starts=1 \
  algo.batch_size=8 \
  algo.replay_buffer_n=32 \
  algo.updates_per_step=1 \
  algo.save_interval=3 \
  algo.algo_params.use_compile=false \
  training.use_amp=false \
  training.no_play=true \
  training.log_root=/tmp/unilab-smoke-flashsac-mujoco
```

再验证 MotrixSim：

```bash
uv run train --algo flashsac --task g1_path_follow --sim motrix \
  algo.num_envs=2 \
  algo.max_iterations=3 \
  algo.learning_starts=1 \
  algo.batch_size=8 \
  algo.replay_buffer_n=32 \
  algo.updates_per_step=1 \
  algo.save_interval=3 \
  algo.algo_params.use_compile=false \
  training.use_amp=false \
  training.no_play=true \
  training.log_root=/tmp/unilab-smoke-flashsac-motrix
```

smoke 数据不得用于比赛性能表。

### 5.2 正式训练

MuJoCo：

```bash
uv run train --algo flashsac --task g1_path_follow --sim mujoco \
  training.no_play=true
```

MotrixSim：

```bash
uv run train --algo flashsac --task g1_path_follow --sim motrix \
  training.no_play=true
```

正式 run 一次只运行一个。`training.no_play=true` 会让训练完成后直接退出，不把视频
渲染混进外部 wall time 和 AMD SMI 主记录。训练和视频录制应分成两个阶段。

## 6. Checkpoint 回放与视频录制

### 6.1 回放实际做了什么

`uv run eval` 会：

1. 根据 task、backend 和 `--load-run` 找到 run 目录；
2. 选择该目录中数字编号最大的 `model_*.pt`；
3. 重建对应后端环境；
4. 加载 FlashSAC actor 和 observation normalizer；
5. 使用 `deterministic=True` 推理，不加入训练探索噪声；
6. 默认导出并校验 `policy.onnx`；
7. 按 `training.play_steps` 运行仿真并写入 `play_video.mp4`。

这不是“录制训练过程”，而是“录制训练完成后的确定性策略执行”。训练过程通过
TensorBoard event、checkpoint 和 run summary 保存。

### 6.2 选择正确的 run

先查看训练目录：

```bash
ls -1 logs/flash_sac/G1PathFollow
```

`--load-run -1` 会选择最新目录，但 smoke 或失败 run 也可能成为“最新”。正式录制建议
明确填写目录名，例如：

```text
2026-08-07_10-30-00_mujoco
```

`--load-run` 填目录名，不填完整路径。

### 6.3 俯视路径视频

MuJoCo 示例：

```bash
PATH_RUN_NAME=2026-08-07_10-30-00_mujoco
PATH_RUN_DIR="logs/flash_sac/G1PathFollow/${PATH_RUN_NAME}"

uv run eval --algo flashsac --task g1_path_follow --sim mujoco \
  --load-run "${PATH_RUN_NAME}" \
  --render-mode record \
  training.play_env_num=1 \
  training.play_camera_mode=topdown \
  training.play_path_overlay=true \
  training.play_trail_overlay=true \
  training.play_steps=12000 \
  training.play_frame_stride=2

mv -i "${PATH_RUN_DIR}/play_video.mp4" "${PATH_RUN_DIR}/play_topdown.mp4"
```

俯视画面中有两类不同证据：

- 金色节点和金色连线：环境中固定的 “AMD YES!” waypoint 顺序；
- 橙色小球：策略实际走过的 base 轨迹，随回放时间逐帧累积。

MotrixSim 原生 recorder 当前不渲染上述 MuJoCo overlay。要给 Motrix 训练出的 checkpoint
录制相同格式的正式证据，应按 Sim2Sim 契约用 MuJoCo owner 回放该 Motrix run：

```bash
PATH_RUN_NAME=2026-08-07_14-00-00_motrix
PATH_RUN_DIR="logs/flash_sac/G1PathFollow/${PATH_RUN_NAME}"

uv run eval --algo flashsac --task g1_path_follow --sim mujoco \
  --load-run "${PATH_RUN_NAME}" \
  --render-mode record \
  training.play_env_num=1 \
  training.play_camera_mode=topdown \
  training.play_path_overlay=true \
  training.play_trail_overlay=true \
  training.play_steps=12000 \
  training.play_frame_stride=2

mv -i "${PATH_RUN_DIR}/play_video.mp4" "${PATH_RUN_DIR}/play_topdown.mp4"
```

必须保留 Sim2Sim 校验输出；若出现 denylist incompatibility，不能用
`training.sim2sim_strict=false` 掩盖后继续制作正式证据。

### 6.4 正常步态跟随视角

该视角用于观察脚步、身体稳定性和转弯动作：

```bash
PATH_RUN_NAME=2026-08-07_10-30-00_mujoco
PATH_RUN_DIR="logs/flash_sac/G1PathFollow/${PATH_RUN_NAME}"

uv run eval --algo flashsac --task g1_path_follow --sim mujoco \
  --load-run "${PATH_RUN_NAME}" \
  --render-mode record \
  training.play_env_num=1 \
  training.play_camera_mode=default \
  training.play_path_overlay=false \
  training.play_trail_overlay=false \
  training.cam_tracking=true \
  training.cam_distance=4.0 \
  training.cam_elevation=-10.0 \
  training.cam_azimuth=120.0 \
  training.play_steps=12000 \
  training.play_frame_stride=2

mv -i "${PATH_RUN_DIR}/play_video.mp4" "${PATH_RUN_DIR}/play_gait.mp4"
```

Motrix checkpoint 同样用 MuJoCo owner 回放，只替换 `PATH_RUN_NAME`。视角可按需要调整：

- `cam_azimuth=90`：侧面；
- `cam_azimuth=120`：推荐的三分之四侧面；
- `cam_distance=3`：机器人更大；
- `cam_distance=4`：保留更多附近路径。

### 6.5 视频长度和文件大小

当前控制周期约为 0.02 秒：

| `play_steps` | 对应仿真时间 | 用途 |
|---:|---:|---|
| 3,000 | 约 60 秒 | 快速检查 gait 和 checkpoint |
| 12,000 | 约 240 秒 | 推荐的正式路径视频 |
| 15,000 | 约 300 秒 | 转弯较慢时的加长版本 |

`play_frame_stride=2` 约为 25 FPS，适合作为正式视频。增大 stride 会减小文件，但也会
降低流畅度。

回放按固定步数结束，不会在路径成功时主动结束录制。如果路径完成后环境 reset 并开始
第二次执行，提交视频应裁掉重复部分；原始完整视频仍保留作证据。

### 6.6 查看视频

有桌面环境时：

```bash
ffplay "${PATH_RUN_DIR}/play_gait.mp4"
ffplay "${PATH_RUN_DIR}/play_topdown.mp4"
```

也可以使用：

```bash
mpv "${PATH_RUN_DIR}/play_gait.mp4"
```

无桌面环境时先检查编码、时长和帧数：

```bash
ffprobe -v error \
  -show_entries stream=width,height,r_frame_rate,nb_frames,duration \
  -of default=noprint_wrappers=1 \
  "${PATH_RUN_DIR}/play_gait.mp4"
```

### 6.7 可选：训练完成后自动录制

如果不设置 `training.no_play=true`，训练脚本会在 learner 完成后自动进入回放。例如：

```bash
uv run train --algo flashsac --task g1_path_follow --sim mujoco \
  --render-mode record \
  training.play_env_num=1 \
  training.play_camera_mode=default \
  training.play_steps=3000
```

该方式适合普通开发，不推荐用于正式 AMD 性能采集。正式流程仍应是：训练并采集遥测，
确认 checkpoint，然后单独执行两次 `eval` 录制俯视和正常视角。

## 7. FlashSAC 双后端实验

正式核心表只保留两个训练组合：

| 算法 | Backend | 任务 | 主要目的 |
|---|---|---|---|
| FlashSAC | MuJoCo | AMD YES path-follow | 主要 baseline 和完整能力结果 |
| FlashSAC | MotrixSim | AMD YES path-follow | 双后端训练、性能与可复现性对比 |

两次正式训练必须采用相同的评估指标，但 backend owner 可以保留经过验证的后端专属
reward 和运行参数。不能只比较训练 reward；至少报告：

- 路径成功率；
- normalized path completion；
- 摔倒率；
- 完成时间；
- 端到端训练时间和 env-steps/s；
- 平均 GPU 利用率和峰值显存。

创新消融继续使用 FlashSAC，不增加算法对比。推荐固定预算：

| 实验 | `path_progress` | `heading_progress` | 说明 |
|---|---:|---:|---|
| A0 完整方法 | on | on | 当前 baseline |
| A1 无路径进度 | off | on | 验证有序路径 shaping |
| A2 无航向进度 | on | off | 验证转弯 shaping |

短预算结果只能写成 early-learning ablation，不能外推成最终收敛结论。

## 8. 队友技能接入

### 8.1 已接入动作与制品

当前接入的是一个连续空中特技 motion-tracking 策略：前空翻、前手翻、连续后空翻、直立
恢复。它的实际算法/后端是 PPO + MuJoCo；PPO 只作为队友动作的事实记录，不进入
path-follow 算法对比。

| 项目 | 已有证据 |
|---|---|
| Registry task | `G1FlipTracking` |
| 对应 owner | `conf/ppo/task/g1_flip_combo/mujoco.yaml` |
| 统一入口 | `scripts/amd_hackathon/flip_combo.sh` |
| Checkpoint | `RadeonG1Lab_Submission_20260806/checkpoints/final_ppo_policy.pt` |
| Checkpoint iteration | 17,298（checkpoint 内部 `iter`） |
| Checkpoint SHA256 | `61dd596aea6632a5218f39f42d5be10a4706eb58ceac722f69895f82b4cd379b` |
| 原始 run config | `RadeonG1Lab_Submission_20260806/checkpoints/run_config.json` |
| 演示视频 | `RadeonG1Lab_Submission_20260806/demo/front_aerial_front_handspring_consecutive_backflips_ppo.mp4` |
| 完整性验证 | `RadeonG1Lab_Submission_20260806/MANIFEST.sha256` 全部通过 |
| 训练环境记录 | AMD Radeon、ROCm 7.2、PyTorch 2.11.0+rocm7.2、MuJoCo 3.8.0 |

checkpoint 对应的最终 continuation profile 使用 512 个环境、seed 2、学习率 `1e-5`、
entropy coefficient `5e-4` 和 1,800 次追加 iteration。checkpoint 本身是一次 policy
blend 的最终制品，不能把这个 continuation 配置描述成“从零训练 1,800 iteration”。

### 8.2 已有能力结果

队友包记录的确定性 rollout 完成 726/726 控制状态（14.52 秒），没有 pelvis、torso 或
head 的非期望触地；落地末端窗口双脚接触率为 100%，最小 upright score 为 0.9952。
批量结果为 nominal 16/16、随机初始化 32/64；周期推力测试 1 N 为 43/64、5 N 为
38/64、10 N 为 35/64。这些数字来自队友制品报告，正式合并报告时应关联原始评估 JSON；
在原始 JSON 未提供前，不把摘要表述成我们在当前机器重新测得。

现有 MP4 已通过 `ffprobe` 检查：H.264、1280×720、50 FPS、725 个编码帧、14.50 秒。
编码帧数与评估记录的控制状态数不是同一个计数口径。

### 8.3 参考动作限制

checkpoint 的 policy observation 依赖训练参考动作。出于来源/再分发限制，NPZ 没有
包含在上传包中，因此当前仓库可以校验 checkpoint 和查看已有视频，但不能在缺少该
NPZ 时重新评估或录制。授权 NPZ 的预期 SHA256 为：

```text
69340d995aeac6f1a1d8ed85cec2b8220663c131024f40f013417381176f85af
```

拿到授权文件后先执行：

```bash
export REFERENCE_MOTION=/absolute/path/to/04_fourth_flip_upright_recovery_tracking.npz
bash scripts/amd_hackathon/flip_combo.sh verify
```

确定性评估和重新录制：

```bash
bash scripts/amd_hackathon/flip_combo.sh evaluate
bash scripts/amd_hackathon/flip_combo.sh render
```

继续训练最终阶段：

```bash
export INITIAL_CHECKPOINT=/absolute/path/to/initial_stage_checkpoint.pt
bash scripts/amd_hackathon/flip_combo.sh train
```

若只想查看已经交付的视频，不需要参考动作：

```bash
ffplay RadeonG1Lab_Submission_20260806/demo/front_aerial_front_handspring_consecutive_backflips_ppo.mp4
```

报告叙事不是简单罗列动作，而是：同一套 contract-driven Physical AI 训练基础设施，
支持路径导航、动态技能和运动跟踪，并能在 AMD Radeon/ROCm 环境中复现。

## 9. 正式提交检查表

- [ ] FlashSAC + MuJoCo 正式 run 完成并固定 checkpoint；
- [ ] FlashSAC + MotrixSim 正式 run 完成并固定 checkpoint；
- [ ] 两个 run 均保存 `run_config.json`、`run_summary.json` 和 TensorBoard；
- [ ] 两个 run 均保存 AMD SMI 原始时序、峰值显存和 ROCm 版本；
- [ ] 每个最佳 checkpoint 均有 `play_topdown.mp4` 和 `play_gait.mp4`；
- [ ] 路径成功率和完成度来自固定评估而不是视频判断；
- [ ] FlashSAC reward ablation 使用相同固定预算；
- [x] 队友空翻 checkpoint、配置、视频、checksum 和 owner profile 已接入；
- [ ] 获得授权参考动作后重新执行空翻固定评估并归档原始 JSON；
- [ ] 报告中的缺失数字保留 `pending`，不使用估算值；
- [ ] 提交仓库包含复现命令、测试、checkpoint checksum 和已知限制。
