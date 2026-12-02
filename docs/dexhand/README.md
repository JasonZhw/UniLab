# UniLab Dexterous Hand Benchmark & Multi-Engine Evaluation Suite (`unilab.tasks.dexhand`)

`unilab.tasks.dexhand` 是原生内嵌于 `UniLab` 的灵巧手操作基准测试域与跨物理引擎四维度评测套件，支持在统一的 `ManagerBasedRLEnv` 契约与原生渲染管线下，自由切换 **10 大物理后端**（`mujoco`、`motrix`、`mtxwarp`、`mjwarp`、`newton`、`superdex`、`genesis`、`drake`、`isaacsim`、`isaacgym`）与 **4 种运动学求解后端**（`mujoco_dls`、`pinocchio`、`mink`、`curobo`）。

---

## 1. 架构分层与目录结构

为严格满足 `UniLab` 上游热路径纯张量边界守卫（`src/unilab/tasks/` 零 `numpy` 依赖，遵循 ADR-0022 旋转原语规范），项目划分为三个职责清晰的分层：

| 路径 | 角色定位 | 核心文件与职责 |
| :--- | :--- | :--- |
| `src/unilab/tasks/dexhand/` | **热路径一等任务包（纯 PyTorch）** | `policy_protocol.py`（`DexPolicy` 标准策略接口、Action Chunking 声明与观测模态透明追踪）、`mdp_terms.py`（设备驻留观测、指标与多实体 Reset）、`contracts.py`（79 路信号与 `0 ~ 100` 百分制阶段评分器）、`insert_geometry.py`（纯张量 OBB 插孔几何）、`registry.py`（`core` 12 + `challenge` 9 任务注册表）、`asset_hub.py`（三级资产定位） |
| `src/unilab/conf/dexhand/` | **配置与契约层（YAML / JSON）** | `task_eval.yaml`（单配置文件 Policy 评测与多物理后端切换入口）、`floating_hand_env.yaml`（`ManagerBasedRLEnvCfg` 模板）、`floating_tasks.json` & `tasks/<cat>/<ID>.json`（21 任务物理参数、双语指令与 `0 ~ 100` 里程碑权重）、`accuracy_microbenchmarks.json`（5 项闭式解析微基准）、`eval_suite.json`（全量矩阵预设） |
| `src/unilab/assets/dexhand/` | **精简核心模型资产** | 收录 3 款悬浮灵巧手与 21 任务必需 MJCF / STL / SHA-256 清单（已在 `pyproject.toml` `source-exclude` 中隔离出 wheel 包）；支持 `DEXHAND_ASSETS_PATH` 本地覆盖与 HuggingFace Hub 按需拉取 |
| `scripts/dexhand/` | **冷路径构建、Policy 服务与评测层** | `policy_runtime.py`（全模态 `obs_dict` 构造、双视角同源 EGL 相机、Action Chunking 执行器与零依赖本地 HTTP 策略服务）、`example_policies.py`（参考策略示例）、`floating_hand.py` & `floating_scenes.py`（6-DoF 悬浮腕合成与多随机种子微扰）、`kinematics.py`（逆运动学）、`physics_backend.py`（10 引擎适配与多物体便携拆分）、`eval_task.py`（Policy 评分与多后端对比）、`eval_suite.py` & `eval_report.py`（四维引擎评测） |
| `tests/dexhand/` | **自动化回归单测** | `test_dexhand_suite.py`（覆盖百分制分段打分、Python/HTTP 双模策略接入、视觉模态贴标、多随机种子微扰与 10 引擎探针） |

---

## 2. 本体与任务资产概览

### 2.1 三款无臂 6-DoF 悬浮灵巧手
所有灵巧手统一挂载在带重力补偿（`gravcomp="1"`）的 6-DoF 串联虚拟手腕（`tx, ty, tz, rx, ry, rz`）上，消除机械臂构型奇异点对手内操作评测的干扰（纯手内重定向任务 `H01–H03` 自动锁定手腕自由度 `freeze_wrist=True`）：
- **`sharpa`**：Sharpa Wave（`6` 悬浮腕 + `22` 手指自由度 = `28 DoF`）
- **`wuji`**：Wuji Hand 2.2（`6` 悬浮腕 + `20` 手指自由度 = `26 DoF`）
- **`allegro`**：Allegro Hand v4（`6` 悬浮腕 + `16` 手指自由度 = `22 DoF`）

### 2.2 两档分级 21 个灵巧操作任务（`0 ~ 100` 百分制阶段评分 + 通关率）
所有任务均内置中英双语自然语言指令（`instruction`）与里程碑阶段权重（如接触建联 → 初步抬升/对准 → 到位稳定保持满 `100` 分），按复杂度分为两档：
- **Core 核心集（12 个单物体/单机构任务）**：`G01–G06`（抓举苹果/瓶身/电池/螺丝刀柄/平底锅柄/细苹果梗）、`H01–H03`（锁腕方块/长笔/蛋形刚体重定向）、`P02`（推滑圆盘打靶）、`R02`（旋拧水龙头）、`R03`（压把开门）
- **Challenge 进阶集（9 个复杂/双手长时序任务）**：`I01–I03`（双手三试管插架/插充电器/钥匙插旋）、`M01–M03`（四物装箱/四工具归位/三积木堆叠）、`P01`（推 T 块）、`P03`（双手扫积木入簸箕）、`R01`（扳手拧螺母）

---

## 3. `uv` 双虚拟环境说明

由于上游 `mujoco` / `mjwarp` 依赖 `mujoco==4.0.1`，而 `newton` / `superdex` 锁定 `mujoco==3.11.0`，仓库根目录下使用 `uv` 硬链接缓存管理两个无隐藏点号虚拟环境（共享底层 PyTorch CUDA 文件，不占双倍磁盘）：

- **`dexhand_main`**（主环境，附隐藏软链 `.venv -> dexhand_main`）：运行 **`mujoco`、`motrix`、`mjwarp`、`mtxwarp`**
- **`dexhand_newton`**（辅助环境）：运行 **`newton`、`superdex`**

> `scripts/dexhand/eval_task.py` 与 `scripts/dexhand/eval_suite.py` 均已内置自动环境路由：在 `dexhand_main` 中启动评测时，遇到 `newton` 或 `superdex` 会**自动调用 `dexhand_newton/bin/python`**，无需手动切换环境。

---

## 4. 外部 Policy 接入与多后端评测指南

### 4.1 两种外部 Policy 接入方式（支持 Action Chunking 与跨环境零冲突）

被测策略只需继承 `unilab.tasks.dexhand.DexPolicy`，声明 `PolicySpec(name, action_mode='joint_pos'|'delta_joint_pos', chunk_size, action_horizon, enable_vision)` 并实现 `reset(...)` 与 `act(obs)`。每步传入的 `obs` 标准字典备齐五大模态（框架自动追踪被测策略实际读取的键，并在成绩单上透明标注 `sensor_only` 或 `privileged_state`）：
- `obs["proprio"]`：关节角 `joint_pos`、角速度 `joint_vel`、掌心位置、上一步动作
- `obs["vision"]`：按需开启（`enable_vision=true`）同源 EGL 双视角相机 `global_rgb` 与 `wrist_rgb`（跨所有物理后端画风 100% 一致）
- `obs["contact"]`：`hand_contact` 与五指指尖到目标物距离
- `obs["language"]`：中英双语自然语言指令 `{"en": ..., "zh": ...}`
- `obs["object_state"]`：受追踪刚体 13D 真值位姿/速度与机构关节角

```bash
# 方式 A：直接传入本地 Python 策略类（支持跨物理引擎横评）
dexhand_main/bin/python scripts/dexhand/eval_task.py \
  policy=scripts.dexhand.example_policies:AdaptiveChunkedGraspPolicy \
  'backends=[mujoco,mjwarp,newton]'

# 方式 B：在模型自有虚拟环境中启动本地 HTTP 策略服务（零依赖冲突通跑全部引擎）
dexhand_main/bin/python scripts/dexhand/policy_runtime.py serve \
  --policy scripts.dexhand.example_policies:AdaptiveChunkedGraspPolicy --port 8765
# 另一终端发起多随机种子防背板评测（eval_mode=standard，桌面位置/偏航微扰）：
dexhand_main/bin/python scripts/dexhand/eval_task.py \
  policy=http://127.0.0.1:8765 eval_mode=standard 'seeds=[0,1,2,3,4]' 'backends=[mujoco,mjwarp,newton]'
```

### 4.2 单配置文件日常启动与多后端对比

默认配置文件位于 `src/unilab/conf/dexhand/task_eval.yaml`，既可直接修改 YAML 字段，也可在命令行传入 `key=value` 覆盖：

```bash
# 1. 桌面原生交互窗口查看任务（空格暂停、N 单步、R 重置、+/- 倍速）
dexhand_main/bin/python scripts/dexhand/eval_task.py sim=mjwarp render_mode=interactive

# 2. 固定初态（eval_mode=deterministic）横向对比多个物理后端并生成同视角视频与轨迹一致性报告
dexhand_main/bin/python scripts/dexhand/eval_task.py \
  task=G01 robot=sharpa 'backends=[mujoco,motrix,mjwarp,mtxwarp,newton]' render_mode=record
```

运行完成后，对比报告与各后端视频自动输出至 `runs/task_eval/<task>_<robot>/comparison_report.md`。

### 4.3 四维度全量引擎评测套件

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

### 4.4 运行单测与边界守卫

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
