# UniLab 原生灵巧手手内/桌面操作基准与全引擎 OKR 评测体系 (`unilab.tasks.dexhand`)

本目录文档介绍嵌入 `UniLab` 的一等灵巧手操作任务域（`unilab.tasks.dexhand`）及覆盖全部 **10 个物理后端**（`mujoco`, `motrix`, `mtxwarp`, `mjwarp`, `newton`, `superdex`, `genesis`, `drake`, `isaacsim`, `isaacgym`）的四维度内部评测套件。

---

## 1. 仓库内原生模块分布

| 目录 / 包路径 | 职责边界 |
|---|---|
| `src/unilab/tasks/dexhand/` | **一等纯 PyTorch 运行时包**（零 NumPy 依赖，100% 遵循 `tests/tasks/test_package_boundary.py` 与 ADR-0022）：包含观测/指标项（`DexObjectState`, `DexMeanHeight`）、21+ 任务契约验证与评分器（`contracts.py`）、任务注册表（`registry.py`）与混合 Asset Hub 解析器（`asset_hub.py`） |
| `src/unilab/conf/dexhand/` | Hydra 环境模板（`floating_hand_env.yaml`）、三款悬浮手参数（`robots/floating_{wuji,allegro,sharpa}.json`）、21 个核心任务契约（`tasks/<cat>/<ID>.json`）、微基准与 OKR 矩阵配置 |
| `src/unilab/assets/dexhand/` | 三款悬浮灵巧手与 21 任务核心网格精简入库（已在 `pyproject.toml` `source-exclude` 中排除进 wheel）；支持 `DEXHAND_ASSETS_PATH` 覆盖与 HuggingFace `unilabsim/unilab-dexhand` 按需拉取 |
| `scripts/dexhand/` | 冷路径场景生成器（`floating_hand.py`, `floating_scenes.py`）、可插拔运动学求解器（`kinematics.py`）、UniLab 原生回放/录制（`native_playback.py`, `play_task.py`）及 **四维度 OKR 多引擎评测与诊断套件**（`okr_suite.py`, `accuracy_suite.py`, `stability_suite.py`, `throughput_suite.py`, `okr_report.py`） |
| `tests/dexhand/` | 单元与端到端集成测试套件（`test_dexhand_suite.py`） |

---

## 2. 快速上手命令

在仓库根目录 `/home/jason77/UniLab` 下通过 `uv run`（或当前 `.venv/bin/python`）执行：

```bash
# 1. 审计 21+ 任务、三款悬浮手及全部 10 个 UniSim 物理后端就绪状态
.venv/bin/python scripts/dexhand/floating_benchmark.py audit

# 2. 运行单个任务并使用 UniLab 原生桌面窗口交互查看 / 录制离线 MP4
.venv/bin/python scripts/dexhand/play_task.py --task H02 --robot sharpa --sim mujoco --render-mode interactive
.venv/bin/python scripts/dexhand/play_task.py --task G01 --robot sharpa --sim motrix --render-mode record

# 3. 一键运行子进程隔离的多引擎四维度评测矩阵并生成 report.html & report.md
.venv/bin/python scripts/dexhand/okr_suite.py \
  --sims all \
  --preset quick \
  --record-videos \
  --output runs/okr_eval

# 4. 跨虚拟环境异构多引擎联合评测（例如同时串联 CPU venv 与 CUDA venv）
.venv/bin/python scripts/dexhand/okr_suite.py \
  --sims all \
  --preset full \
  --python-map mujoco=.venv/bin/python,motrix=.venv/bin/python,mjwarp=.venv-cuda/bin/python,mtxwarp=.venv-cuda/bin/python,newton=.venv-cuda/bin/python \
  --output runs/okr_10engines
```

---

## 3. 四维度评测与科学归因准则

1. **物理准确性（`scripts/dexhand/accuracy_suite.py`）**：通过 `P_ACC_01`–`P_ACC_05`（斜面摩擦临界角、双指恒法向力拉脱、自由落体/静载穿透、铰链粘性阻尼 ODE 与干摩擦死区、`1.0mm/0.2mm` 精密插孔）严格对齐闭式解析真值（`physical_accuracy_vs_analytical_truth`）。
2. **数值稳定性（`scripts/dexhand/stability_suite.py`）**：固定 `ctrl_dt = 0.02 s` 扫描 `sim_dt ∈ [1..20] ms` 并执行多轮随机子集 `env.reset(env_ids)` 跨环境隔离压测。
3. **并发吞吐（`scripts/dexhand/throughput_suite.py`）**：剥离冷启动与渲染耗时（`include_render_time=False`），对比 `T0` 零接触、`T1` 手内中等接触、`T2` 双手高接触三档负载下的 `Total SPS` 与内存/显存扩展性。
4. **21+ 灵巧操作任务与开环一致性（`scripts/dexhand/floating_benchmark.py`）**：评分信号 100% 真实接线（79/79 零 `None`），跨引擎相同动作回放差异严格标记为 `simulation_consistency_not_physical_accuracy`，不支持的可选探针显式保留为 `null`（`unavailable`）。
