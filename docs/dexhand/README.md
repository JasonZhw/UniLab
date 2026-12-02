# UniLab Dexterous Hand Benchmark & Multi-Engine Evaluation Suite (`unilab.tasks.dexhand`)

`unilab.tasks.dexhand` 是原生内嵌于 `UniLab` 的灵巧手操作基准测试域与跨物理引擎四维度评测套件，支持在统一的 `ManagerBasedRLEnv` 契约与原生渲染管线下，自由切换 **10 大物理后端**（`mujoco`、`motrix`、`mtxwarp`、`mjwarp`、`newton`、`superdex`、`genesis`、`drake`、`isaacsim`、`isaacgym`）与 **4 种运动学求解后端**（`mujoco_dls`、`pinocchio`、`mink`、`curobo`）。

---

## 1. 架构分层与目录结构

为严格满足 `UniLab` 上游热路径纯张量边界守卫（`src/unilab/tasks/` 零 `numpy` 依赖，遵循 ADR-0022 旋转原语规范），项目划分为三个职责清晰的分层：

| 路径 | 角色定位 | 核心文件与职责 |
| :--- | :--- | :--- |
| `src/unilab/tasks/dexhand/` | **热路径一等任务包（纯 PyTorch）** | `mdp_terms.py`（设备驻留观测、指标与多实体 Reset）、`contracts.py`（79 路物理信号规则与阶段评估器）、`insert_geometry.py`（纯张量 OBB 插孔几何检测）、`registry.py`（21+ 任务注册表）、`asset_hub.py`（混合三级资产定位器） |
| `src/unilab/conf/dexhand/` | **配置与契约层（YAML / JSON）** | `task_eval.yaml`（单配置文件任务启动与多后端对比入口）、`floating_hand_env.yaml`（`ManagerBasedRLEnvCfg` 环境模板）、`floating_tasks.json` & `tasks/<cat>/<ID>.json`（21 任务物理参数与成功判据）、`accuracy_microbenchmarks.json`（5 项闭式解析微基准）、`eval_suite.json`（全量矩阵预设） |
| `src/unilab/assets/dexhand/` | **精简核心模型资产** | 收录 3 款悬浮灵巧手与 21 任务必需 MJCF / STL / SHA-256 清单（已在 `pyproject.toml` `source-exclude` 中隔离出 wheel 包）；支持 `DEXHAND_ASSETS_PATH` 本地覆盖与 HuggingFace Hub 按需拉取 |
| `scripts/dexhand/` | **冷路径构建、IK 与评测编排层** | `floating_hand.py` & `floating_scenes.py`（6-DoF 悬浮腕场景合成）、`kinematics.py`（多后端逆运动学）、`physics_backend.py`（10 引擎统一适配与能力探针）、`native_playback.py` & `play_task.py`（桌面交互查看器与跨后端 EGL 录屏）、`eval_task.py`（单配置多后端任务对比）、`eval_suite.py` & `eval_report.py`（四维全量评测与诊断报告） |
| `tests/dexhand/` | **自动化回归单测** | `test_dexhand_suite.py`（覆盖资产校验、79 信号非空接线、10 引擎探针、任务动态注册与报告归因守卫） |

---

## 2. 本体与任务资产概览

### 2.1 三款无臂 6-DoF 悬浮灵巧手
所有灵巧手统一挂载在带重力补偿（`gravcomp="1"`）的 6-DoF 串联虚拟手腕（`tx, ty, tz, rx, ry, rz`）上，消除机械臂构型奇异点对手内操作评测的干扰（纯手内重定向任务 `H01–H03` 自动锁定手腕自由度 `freeze_wrist=True`）：
- **`sharpa`**：Sharpa Wave（`6` 悬浮腕 + `22` 手指自由度 = `28 DoF`）
- **`wuji`**：Wuji Hand 2.2（`6` 悬浮腕 + `20` 手指自由度 = `26 DoF`）
- **`allegro`**：Allegro Hand v4（`6` 悬浮腕 + `16` 手指自由度 = `22 DoF`）

### 2.2 六大类 21 个灵巧操作任务
- **抓举类 (`G01`–`G06`)**：苹果、瓶身、小电池、螺丝刀柄、平底锅柄、捏苹果梗提起
- **手内重定向 (`H01`–`H03`)**：方块偏航旋转、长笔滚转、蛋形刚体多轴重定向
- **精密装配 (`I01`–`I03`)**：双手三试管插架、充电器插合、钥匙交接插入旋转
- **多阶段转运 (`M01`–`M03`)**：物体装箱、工具归位、双手积木堆叠
- **非抓持推滑 (`P01`–`P03`)**：推 T 形块、桌面圆盘推滑打靶、双手清扫入簸箕
- **铰接工具操作 (`R01`–`R03`)**：扳手拧螺母、旋转水龙头、压把解锁开门

---

## 3. `uv` 双虚拟环境说明

由于上游 `mujoco` / `mjwarp` 依赖 `mujoco==4.0.1`，而 `newton` / `superdex` 锁定 `mujoco==3.11.0`，仓库根目录下使用 `uv` 硬链接缓存管理两个无隐藏点号虚拟环境（共享底层 PyTorch CUDA 文件，不占双倍磁盘）：

- **`dexhand_main`**（主环境，附隐藏软链 `.venv -> dexhand_main`）：运行 **`mujoco`、`motrix`、`mjwarp`、`mtxwarp`**
- **`dexhand_newton`**（辅助环境）：运行 **`newton`、`superdex`**

> `scripts/dexhand/eval_task.py` 与 `scripts/dexhand/eval_suite.py` 均已内置自动环境路由：在 `dexhand_main` 中启动评测时，遇到 `newton` 或 `superdex` 会**自动调用 `dexhand_newton/bin/python`**，无需手动切换环境。

---

## 4. 启动方式与评测命令

以下命令均在仓库根目录 `/home/jason77/UniLab` 下执行（可先 `source dexhand_main/bin/activate`，或直接用 `dexhand_main/bin/python` 调用）：

### 4.1 通过单一配置文件启动任务并切换多后端对比（推荐日常使用）

默认配置文件位于 `src/unilab/conf/dexhand/task_eval.yaml`，既可直接修改 YAML 字段，也可在命令行传入 `key=value` 覆盖：

```bash
# 1. 按配置文件默认参数运行单任务并录制 MP4（默认 G01 + sharpa + mujoco）
dexhand_main/bin/python scripts/dexhand/eval_task.py

# 2. 一键切换物理后端或打开桌面原生交互窗口（空格暂停、N 单步、R 重置、+/- 倍速）
dexhand_main/bin/python scripts/dexhand/eval_task.py sim=mjwarp render_mode=interactive
dexhand_main/bin/python scripts/dexhand/eval_task.py sim=newton render_mode=record

# 3. 同一任务一键横向对比多个物理后端（同时执行闭环控制 + 参考动作带开环一致性回放 + 同视角视频生成）
dexhand_main/bin/python scripts/dexhand/eval_task.py \
  task=G01 robot=sharpa backends=[mujoco,motrix,mjwarp,mtxwarp,newton] render_mode=record
```

运行完成后，对比报告与各后端视频自动输出至 `runs/task_eval/<task>_<robot>/comparison_report.md`。

### 4.2 四维度全量引擎评测套件

面向引擎研发迭代，支持对全部已接入后端执行 **物理准确性、数值稳定性、并发吞吐性能、21 任务表现** 四维度子进程隔离评测，并生成自包含交互式网页 `report.html` 与 `report.md`：

```bash
# 快速回归预设（约数分钟）
dexhand_main/bin/python scripts/dexhand/eval_suite.py \
  --sims all --preset quick --robot sharpa --record-videos --output runs/eval_quick

# 全量发布预设（5 项解析真值 + 多任务 dt 扫描 + 512 并行吞吐 + 全部 21 任务）
dexhand_main/bin/python scripts/dexhand/eval_suite.py \
  --sims all --preset full --robot sharpa --record-videos --output runs/eval_full

# 单独运行任一评测维度
dexhand_main/bin/python scripts/dexhand/accuracy_suite.py --sim mjwarp --case all --output runs/acc_mjwarp
dexhand_main/bin/python scripts/dexhand/stability_suite.py --sim mujoco --tasks H01,G01 --output runs/stab_mujoco
dexhand_main/bin/python scripts/dexhand/throughput_suite.py --sim mjwarp --num-envs 1,16,64,256,512 --output runs/tp_mjwarp
```

### 4.3 运行单测与边界守卫

```bash
dexhand_main/bin/python -m pytest \
  tests/test_library_import_boundary.py \
  tests/tasks/test_package_boundary.py \
  tests/architecture/test_backend_public_contract_boundary.py \
  tests/architecture/test_host_rotation_sync_boundary.py \
  tests/dexhand/test_dexhand_suite.py -q
```

---

## 5. 科学归因准则与动态扩展

1. **严格区分「解析物理真值」与「跨引擎一致性」**：
   - 仅 `accuracy_suite.py`（`P_ACC_01`–`P_ACC_05` 对照闭式力学方程）标记为 `physical_accuracy_vs_analytical_truth`；
   - 跨后端相同控制序列回放的轨迹偏差统一标记为 `simulation_consistency_not_physical_accuracy`。
2. **缺失探针诚实留空**：后端未实现的接触力、穿透深度或滑移速度探针保持 `null` / `unavailable`，严禁以 `0.0` 伪造填充。
3. **动态接入新任务（Task #22+）**：无需改动环境主类，只需准备任务契约 JSON 并调用 `unilab.tasks.dexhand.register_floating_task(task_id, spec)` 即可自动接入全部运动学、回放与多后端评测管线。
