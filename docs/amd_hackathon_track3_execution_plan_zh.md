# AMD Track 3 提交执行计划

## 1. 当前正式范围

项目主线固定为：

1. FlashSAC + MuJoCo：G1 “AMD YES!”路径跟随 baseline；
2. FlashSAC + MotrixSim：同一任务的双后端训练与性能结果；
3. 队友完成的后空翻、Flip、Motion Tracking 等人形机器人技能；
4. AMD Radeon/ROCm 训练证据、固定评估、视频和开源复现包。

不为增加表格数量额外引入算法对比。创新分数通过原创路径任务、双后端实现和
FlashSAC reward ablation 支撑。

## 2. 一句话项目定位

**RadeonG1 Lab 是一套在 AMD Radeon/ROCm 上可复现的人形机器人 Physical AI
训练与评估系统：以 FlashSAC 路径跟随作为原创长时序任务，以 MuJoCo/MotrixSim
双后端实验验证模块化能力，并集成团队的动态技能和运动跟踪结果。**

主叙事不是“我们收集了很多动作”，而是：

- 同一训练基础设施支持导航、动态动作和 motion tracking；
- task、reward 和 backend 都由 owner config 管理；
- 每个结论都有 checkpoint、固定指标、视频和 AMD 原始证据；
- 不把视频、README 或配置文件当成训练成功证明。

## 3. 当前证据状态

当前整理电脑不是 AMD GPU。正式硬件结论只来自 AMD 训练机生成并归档的 run。

| 项目 | 当前状态 | 进入报告的条件 |
|---|---|---|
| FlashSAC + MuJoCo path-follow | 已有训练产物 | 固定最佳 checkpoint，补齐 AMD 遥测和统一评估 |
| FlashSAC + MotrixSim path-follow | 配置与短训练链路已验证 | 完成正式 AMD run、回放和统一评估 |
| 连续空翻 Motion Tracking | 制品已接入；参考 NPZ 缺失 | checkpoint/config/video/checksum 已归档；拿到授权 NPZ 后重跑固定评估 |
| AMD GPU 利用率/峰值显存 | 不完整 | 使用 AMD SMI 连续采样归档原始 CSV/日志 |
| ROCm/PyTorch/Motrix 版本 | 待正式冻结 | 每个正式 run 保存环境快照 |

“configured”“smoke passed”“trained”“capability validated”必须分开使用。

## 4. 按评分项组织交付物

| 评分项 | 主证据 | 必须完成 |
|---|---|---|
| 能力表现 30 | 路径固定评估 + 团队技能评估 | 成功率、完成度、摔倒率、完成时间、失败案例和连续视频 |
| Radeon/ROCm 20 | 两个 FlashSAC 正式 run | ROCm/HIP 版本、训练耗时、吞吐、GPU 利用率、峰值显存、短 profiler trace |
| 创新原创性 20 | 原创路径任务 + reward shaping | A0 完整、A1 无 path progress、A2 无 heading progress 的固定预算消融 |
| 真实应用价值 20 | 双后端和鲁棒性评估 | 摩擦/噪声/负载/延迟中至少两类，不宣称未完成的实机部署 |
| 上游开源贡献 10 | 可复现仓库与 PR | owner YAML、测试、命令、checkpoint checksum、报告、license 和已知限制 |

## 5. 执行顺序

### P0：正式 FlashSAC 双后端训练

1. 在 AMD 训练机冻结 commit 和环境；
2. 先跑 MuJoCo smoke，再跑正式训练；
3. 单独采集正式训练区间的 AMD SMI；
4. 再跑 MotrixSim smoke 和正式训练；
5. 不并行两个正式任务，避免性能归因混乱；
6. 每次训练使用 `training.no_play=true`，训练完成后单独录视频。

正式命令：

```bash
uv run train --algo flashsac --task g1_path_follow --sim mujoco \
  training.no_play=true

uv run train --algo flashsac --task g1_path_follow --sim motrix \
  training.no_play=true
```

完整训练和视频操作见 `docs/amd_hackathon_g1_path_follow.md`。

### P0：固定能力评估

每个 backend 的最佳 checkpoint 使用相同 seed 列表和相同指标：

- path success rate；
- normalized path completion；
- cross-track error；
- fall rate；
- completion time；
- waypoint first-passage time。

一段成功视频不能替代批量评估。

### P1：录制两种视角

每个最佳 checkpoint 均录制：

- `play_topdown.mp4`：展示路径形状和有序执行；
- `play_gait.mp4`：三分之四跟随视角，展示脚步、姿态和转弯。

必须设置 `training.play_env_num=1`。回放默认输出 `play_video.mp4`，每个视角录完后
立即重命名，避免覆盖。

正式 overlay 视频统一由 MuJoCo renderer 生成：俯视画面的金色节点/连线表示固定
AMD YES waypoint，橙色小球表示策略实际走过的累计轨迹。Motrix checkpoint 需要在
Sim2Sim contract 通过后用 MuJoCo owner 回放；Motrix 原生 recorder 当前不绘制这些
overlay。

### P1：固定预算消融

| 实验 | 变化 |
|---|---|
| A0 | 完整 FlashSAC path-follow |
| A1 | `reward.scales.path_progress=0` |
| A2 | `reward.scales.heading_progress=0` |

三组保持 backend、seed、env 数量和训练预算一致。若使用短预算，报告标题明确写
“early-learning ablation”。

### P1：真实应用价值

至少选择两类：

- 摩擦变化；
- body mass/payload 变化；
- 观测噪声；
- action latency；
- 固定时间和方向的外力扰动。

报告成功率、完成度、摔倒率和恢复时间，不只展示最成功的一次。

### P2：队友技能接入

首个队友技能包 `RadeonG1Lab_Submission_20260806/` 已接入。实际任务是 G1 连续空中特技
motion tracking，使用 PPO + MuJoCo 在 AMD Radeon/ROCm 上训练；它不参与路径任务的
算法对比。checkpoint、run config、演示视频、license、NOTICE 和 manifest 已保留，
项目原生 profile 位于 `conf/ppo/task/g1_flip_combo/mujoco.yaml`。

当前唯一阻塞项是参考动作 NPZ 未分发。拿到授权文件后执行：

```bash
export REFERENCE_MOTION=/absolute/path/to/04_fourth_flip_upright_recovery_tracking.npz
bash scripts/amd_hackathon/flip_combo.sh verify
bash scripts/amd_hackathon/flip_combo.sh evaluate
bash scripts/amd_hackathon/flip_combo.sh render
```

后续队友动作继续按下面模板提交：

| 字段 | 要求 |
|---|---|
| Owner | 姓名/GitHub ID |
| Task | 动作名称和目标 |
| Robot | 型号和 DoF |
| Algorithm/backend | 实际训练组合 |
| Commit/command | 完整可复现信息 |
| Checkpoint | 文件和 SHA256 |
| Metric | 成功率、落地稳定性、跟踪误差等 |
| AMD evidence | 环境、耗时、利用率、峰值显存 |
| Video | 正常视角完整回放 |
| Asset source | 来源、license、转换和 checksum |

没有来源或运行证据的动作不进入定量结果表。

## 6. 每个正式 run 的证据结构

```text
evidence/<run_id>/
  manifest.json
  source/
    git_status.txt
    git_diff.patch
  environment/
    torch_rocm_gpu.txt
    packages.txt
    amd_smi_static.txt
  training/
    command.txt
    stdout.log
    wall_time.txt
    run_config.json
    run_summary.json
    checkpoint.sha256
  telemetry/
    amd_smi.csv
    amd_smi_raw.log
  profiler/
    rocprof_summary.csv
  evaluation/
    metrics.json
    episodes.csv
    play_topdown.mp4
    play_gait.mp4
```

## 7. 最终提交包

- 技术报告：`docs/amd_hackathon_track3_report_draft.md` 完成版；
- 技术与运行指南：`docs/amd_hackathon_g1_path_follow.md`；
- AMD 证据手册：`docs/amd_hackathon_amd_evidence_runbook.md`；
- FlashSAC 双后端 owner 和复现命令；
- 固定评估与 reward ablation 原始结果；
- 最佳 checkpoint、ONNX、checksum 和双视角视频；
- 队友技能的统一 manifest、视频和资产来源；
- 3–5 分钟最终剪辑：正常视角展示能力，俯视视角证明路径，最后展示团队技能组合。
