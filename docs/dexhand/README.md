# UniLab Dexterous Hand Benchmark & Multi-Engine Evaluation Suite
`unilab.tasks.dexhand` 是原生内嵌于 `UniLab` 的无机械臂五指灵巧手操作评测基准与跨物理引擎四维度验证套件。它在统一的 `ManagerBasedRLEnv` 纯张量运行时契约与原生渲染管线下，同时服务两类评测需求：
1. **灵巧操作策略闭环评测**：支持强化学习、模仿学习（ACT / Diffusion Policy）、视觉-语言-动作（VLA）及运动重定向控制器通过本地插件或零依赖 HTTP 服务接入，按 **`0 ~ 100` 百分制阶段里程碑得分 + 通关率** 在确定性初态或桌面随机微扰下自动出分；
2. **多物理引擎横向对比**：在同一套任务、控制频率与双视角 EGL 相机配置下，一键切换 **10 大物理后端**（已实测联通 `mujoco`、`mjwarp`、`newton`、`motrix`、`mtxwarp`、`superdex`，并预置 `genesis`、`drake`、`isaacsim`、`isaacgym` 适配器）与 **4 种运动学求解后端**（`mujoco_dls`、`pinocchio`、`mink`、`curobo`），定量诊断各引擎的接触物理表现、数值稳定性与并行吞吐性能。

---

## 1. 与现有基准的对比定位及生态协同

针对当前社区灵巧操作基准普遍存在的「绑定单一物理引擎」「依赖平行二指夹爪」或「仅评测人类动捕轨迹复刻」等局限，`unilab.tasks.dexhand` 在任务构造与评测维度上形成了明确的差异化补充：

| 对比维度 | `Bench2Dex` / `RoboDojo` | `DexRetargetBench` (`h2r-bench`) | `UniSim PhysBench` | **`unilab.tasks.dexhand`（本套件）** |
| :--- | :--- | :--- | :--- | :--- |
| **核心评测目标** | 单一引擎内策略学习与夹爪操作 | 人手到机械手动作复刻（Trajectory Tracking） | 底层接触刚度/阻尼/摩擦参数标定 | **任务目标达成评测 + 跨物理引擎/跨手构型横评** |
| **手部本体构型** | 带机械臂灵巧手 / 双指平行夹爪（RoboDojo） | 无臂悬浮拟人五指手（`Sharpa Wave`） | 基础几何体 + 无臂悬浮 `Sharpa` | **无臂 6-DoF 悬浮三手统一坐标系（`Sharpa` / `Wuji` / `Allegro` 四指异构手）** |
| **任务来源与接触复杂度** | 日常抓放与桌面操作 | 50 段现实人类动捕（`ARCTIC` / `OakInk2` / `HOT3D` / `TACO` / `DexterHand`） | 84 组球/块基础碰撞摩擦 + 4 段日常抓握动捕 | **5 项闭式解析真值 + 6 大类 21 项操作任务（补齐精密孔轴插装、多物分拣静稳与刚性工具机构）** |
| **核心评分机制** | 二值成功率或密集奖励 | 逐帧位姿跟踪误差（`ADD-AUC`）与平滑度 | 轨迹与接触力拟合损失 | **`0 ~ 100` 结果导向阶段里程碑分 + 通关率 + 多随机种子微扰（`standard` 模式）** |
| **支持物理后端** | 绑定单一引擎（如 `IsaacSim`） | 同源软接触引擎（`MuJoCo` / `MJWarp`） | 多引擎参数优化与回放对比 | **6+ 异构求解器实测联通（`MuJoCo` / `MJWarp` / `Newton` / `Motrix` / `MotrixWarp` / `SuperDex`）** |

### 核心互补关系说明
1. **对 `DexRetargetBench`（H2R 运动重定向基准）的四项补充**：
   - **补齐现实光学动捕难以覆盖的强几何约束任务**：现实动捕受限于指尖遮挡与 `2 ~ 3 mm` 实物配准误差，主要覆盖自由空间器皿抓握；本基准通过原生几何公差建模，补齐了**毫米级孔轴插装（`I01–I03`）**、**多刚体长时序装箱与松手零扰动叠高（`M01–M03`）**、**刚性扳手/水龙头/门锁联动机构（`R01–R03`）** 以及 **`5 mm` 细果梗捏提（`G06`）/ 锁腕纯手指步态转物（`H01–H03`）**。
   - **从「轨迹复刻」延伸至「泛化功能达成」**：逐帧跟踪指标（`ADD-AUC`）容易出现“前 95% 路径贴近但最终未插进锁孔”的假高分，或误伤采用不同抓握路径完成任务的自主 VLA / RL 策略；本基准以物理世界最终功能达成计分，并支持随机初始位姿微扰（`standard` 模式）与双目视觉/双语指令输入。
   - **检验跨构型形态鸿沟（Embodiment Gap）**：从 `1:1` 拟人五指手（`sharpa` 22-DoF）扩展至不同连杆五指手（`wuji` 20-DoF）与**非拟人四指手（`allegro` 16-DoF）**，直接量化重定向算法在异构手指拓扑下的迁移能力。
   - **跨求解器防过拟合检验**：避免控制器利用单一软接触模型（`MuJoCo` / `MJWarp`）的轻微穿模粘性伪影获取高分，支持一键切至 `Newton`、`Motrix`、`SuperDex` 等异构接触求解器做 Sim2Sim 交叉压力测试。
2. **与 `UniSim PhysBench`（物理参数标定模块）的双向闭环**：
   - **正向功能验收**：内置加载 `PhysBench` 标定产出的各引擎接触与摩擦参数（`physbench_calibrated` 预设或外部 `parameters.json`），在 21 项完整操作任务上执行「标定前 vs 标定后」任务得分与 `E4a` 接触保真度 `A/B` 验证；
   - **反向真值数据供给**：支持一键导出多物体位姿、`Uni-CHORD` 6-DoF 悬浮手腕关节映射与世界系分指接触力数据包（`trace.npz` + `metadata.json`），配合仿真内闭环遥操作扩充物理标定复杂接触算例库。

---

## 2. 架构分层与目录结构

为严格满足 `UniLab` 上游热路径纯张量边界守卫（`src/unilab/tasks/` 零 `numpy` 依赖，遵循 ADR-0022 旋转原语规范），项目划分为职责清晰的分层：

| 路径 | 角色定位 | 核心文件与职责 |
| :--- | :--- | :--- |
| `src/unilab/tasks/dexhand/` | **热路径一等任务包（纯 PyTorch）** | `policy_protocol.py`（`DexPolicy` 标准策略接口、Action Chunking 声明与观测模态透明追踪）、`mdp_terms.py`（设备驻留观测、指标与多自由体拆分 Reset）、`contracts.py`（79 路信号与 `0 ~ 100` 百分制阶段评分器）、`insert_geometry.py`（纯张量 OBB 插孔几何）、`registry.py`（`core` 12 + `challenge` 9 任务注册表）、`asset_hub.py`（三级资产定位） |
| `src/unilab/conf/dexhand/` | **配置与契约层（YAML / JSON）** | `task_eval.yaml`（单配置文件 Policy 评测、多后端对比与 `PhysBench` 参数/导出入口）、`physbench_profiles.json`（`UniSim PhysBench` 各引擎标定接触参数与步长预设库）、`floating_hand_env.yaml`（`ManagerBasedRLEnvCfg` 模板）、`floating_tasks.json` & `tasks/<cat>/<ID>.json`（21 任务物理参数、双语指令与 `0 ~ 100` 里程碑权重）、`accuracy_microbenchmarks.json`（5 项闭式解析微基准）、`eval_suite.json`（四维评测预设） |
| `src/unilab/assets/dexhand/` | **精简核心模型资产** | 收录 3 款悬浮灵巧手与 21 任务必需 MJCF / STL / SHA-256 清单（已在 `pyproject.toml` `source-exclude` 中隔离出 wheel 包）；支持 `DEXHAND_ASSETS_PATH` 本地覆盖与 HuggingFace Hub 按需拉取 |
| `scripts/dexhand/` | **冷路径构建、Policy 服务与评测层** | `physbench_bridge.py`（`PhysBench` 标定参数归一化与冷路径 MJCF 注入、世界系接触力采集与 `trace.npz` 导出、`E4a` 接触保真度计算及 `Sharpa` 6-DoF 悬浮手腕 `Uni-CHORD` 双向运动学转换）、`policy_runtime.py`（五模态 `obs_dict` 构造、双视角同源 EGL 相机、Action Chunking 执行器与零依赖本地 HTTP 策略服务）、`example_policies.py`（参考策略示例）、`floating_hand.py` & `floating_scenes.py`（6-DoF 悬浮腕合成、多物体自由关节拆分与多随机种子微扰）、`kinematics.py`（逆运动学）、`physics_backend.py`（10 引擎适配）、`eval_task.py`（Policy 评分、多后端对比与标定前后 `A/B` 评测）、`eval_suite.py` & `eval_report.py`（四维引擎评测） |
| `tests/dexhand/` | **自动化回归单测** | `test_dexhand_suite.py`（覆盖纯张量包边界、百分制分段打分、Python/HTTP 双模策略接入、观测模态审计、多随机种子微扰与后端探针） |

---

## 3. 本体、解析微基准与 21 项任务体系

### 3.1 三款无臂 6-DoF 悬浮灵巧手
所有灵巧手统一挂载在带重力补偿（`gravcomp="1"`，`nu == nq`）的 6-DoF 串联虚拟手腕（`3 slide + 3 hinge`）与标准手腕坐标系（`+X` 手指朝前、`+Z` 掌心法向朝上、`-Y/+Y` 右/左手拇指侧）下，消除机械臂构型奇异点对灵巧手接触评测的耦合干扰（纯手内重定向任务 `H01–H03` 自动锁定手腕自由度 `freeze_wrist=True`）：
- **`sharpa`**：Sharpa Wave（`6` 悬浮腕 + `22` 手指自由度 = `28 DoF`，双手场景 `56 DoF`）
- **`wuji`**：Wuji Hand 2.2（`6` 悬浮腕 + `20` 手指自由度 = `26 DoF`）
- **`allegro`**：Allegro Hand v4（`6` 悬浮腕 + `16` 四指自由度 = `22 DoF`）

### 3.2 5 项闭式解析物理真值微基准（`P_ACC_01`–`P_ACC_05`）
用于先验校验各物理引擎的基础接触与积分精度（唯一标注 `physical_accuracy_vs_analytical_truth` 的模块）：
- **`P_ACC_01`**：斜面静摩擦临界滑移角测试
- **`P_ACC_02`**：双指法向夹持力与切向抗滑阈值测试
- **`P_ACC_03`**：自由落体碰撞恢复系数验证
- **`P_ACC_04`**：单自由度铰链粘滞阻尼指数衰减验证
- **`P_ACC_05`**：`0.2 mm` 精密间隙孔轴插合防穿模与法向反力验证

### 3.3 6 大类 21 项灵巧操作任务与源流矩阵
任务精选重构自 **Bench2Dex**、**RoboDojo**（将原版双指平行夹爪任务全面升级为无臂五指单/双手协同操作，保留几何尺寸与装配公差判据）、**Gymnasium-Robotics / Adroit** 及高精度细部接触测试需求，按复杂度划分为 **`Core` 核心集（12 项）** 与 **`Challenge` 进阶集（9 项）**：

| 类别 | 任务编号与名称 | 手部模式 | 基准源流与重构方式 | 考核物理与操作特性 | 分级分布 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. 抓举保持类** | `G01` 抓苹果、`G02` 抓直立瓶、`G03` 捏小电池、`G04` 抓螺丝刀限定柄部、`G05` 提 `1.2 kg` 偏心平底锅、`G06` 三指捏 `5 mm` 细果梗提苹果 | 单手 | `G01–G05` 拆解/改编自 **Bench2Dex**；`G06` 为高精度细部接触自研算例 | 曲面包络闭合、倾角约束（`<15°`）、大偏心抗翻转扭转摩擦、细小高刚度部位限定抓持（禁触果肉） | `Core` × 6 |
| **2. 锁腕手内重定向** | `H01` 手内转方块、`H02` 手内转笔、`H03` 手内转椭球 | 单手锁死手腕 | 源自 **Gymnasium-Robotics** 与经典 **Adroit Pen** | 剥离手腕运动代偿，纯靠五指交替步态（Finger Gaiting）与掌内曲面滚动摩擦对齐三维目标朝向 | `Core` × 3 |
| **3. 精密装配插入类** | `I01` 双手三试管依次插架、`I02` 双手充电器插插座、`I03` 双手钥匙交接插锁旋拧 | 双手协同 | 全部由 **RoboDojo** 双臂平行夹爪任务升级为五指双手操作 | 多自由细长体孔壁对准、小间隙防卡阻插合、双手机间传递与完成后松手撤回复位 | `Challenge` × 3 |
| **4. 多阶段整理转运** | `M01` 四件异形物定向装箱、`M02` 四把工具分格归位、`M03` 三块积木垂直叠高 | 双手协同 | 全部由 **RoboDojo** 双臂平行夹爪任务升级为五指双手操作 | 长时序多自由刚体（玩具车/牙刷/锤/鞋/工具）异质重心抓放、窄槽归位与松手瞬间零扰动静平衡 | `Challenge` × 3 |
| **5. 非抓持推滑操作** | `P01` 推 T 形块对齐轮廓、`P02` 推冰球滑行打靶、`P03` 一手扶簸箕一手扫三积木 | 单手 / 双手 | `P01`/`P03` 升级自 **RoboDojo**；`P02` 源自 **Gymnasium-Robotics** | 准静态贴面推滑收敛（`<7 mm`）、瞬时冲量与桌面库仑动摩擦滑行停靠、双工具接触配合 | `Core` × 1 (`P02`)<br/>`Challenge` × 2 |
| **6. 铰接工具与机构** | `R01` 开口扳手咬合拧螺母、`R02` 水龙头旋开并回关、`R03` 下压把手解锁开门 | 单手 | `R01` 基于 **RoboDojo** 资产重构；`R02` 拆自 **Bench2Dex**；`R03` 源自 **Adroit Door** | 非凸凹槽刚性咬合力矩传递（`>60°`）、旋转铰链双向往复受控操作（防单向误碰得分）、门闩串联机构耦合 | `Core` × 2 (`R02`,`R03`)<br/>`Challenge` × 1 |

---

## 4. `uv` 环境管理与多后端自动路由

由于上游 `mujoco` / `mjwarp` 依赖 `mujoco==4.0.1`，而 `newton` / `superdex` 锁定 `mujoco==3.11.0`，仓库根目录下使用 `uv` 硬链接缓存维护两套虚拟环境（共享底层 PyTorch CUDA 文件，不占双倍磁盘）：

- **`dexhand_main`**（主环境，附软链 `.venv -> dexhand_main`，默认由 `uv run` 调用）：运行 **`mujoco`、`motrix`、`mjwarp`、`mtxwarp`**
- **`dexhand_newton`**（辅助环境）：运行 **`newton`、`superdex`**

> `scripts/dexhand/eval_task.py` 与 `scripts/dexhand/eval_suite.py` 均已内置子进程自动路由：通过 `uv run` 在主环境启动评测时，遇到 `newton` 或 `superdex` 会**自动调度 `dexhand_newton`** 执行并汇总到同一份报告中，无需手动切环境。

---

## 5. 外部 Policy 接入与多后端评测指南

### 5.1 两种外部 Policy 接入方式（支持 Action Chunking 与跨环境零冲突）

被测策略只需继承 `unilab.tasks.dexhand.DexPolicy`，声明 `PolicySpec(name, action_mode='joint_pos'|'delta_joint_pos', chunk_size, action_horizon, enable_vision)` 并实现 `reset(...)` 与 `act(obs)`。每步传入的 `obs` 标准字典备齐五大模态（框架自动追踪被测策略实际读取的键，并在成绩单上透明标注 `sensor_only` 或 `privileged_state`）：
- `obs["proprio"]`：关节角 `joint_pos`、角速度 `joint_vel`、掌心位置、上一步动作
- `obs["vision"]`：按需开启（`enable_vision=true`）同源 EGL 双视角相机 `global_rgb` 与 `wrist_rgb`（跨所有物理后端视觉外观一致）
- `obs["contact"]`：`hand_contact` 与五指指尖到目标物距离
- `obs["language"]`：中英双语自然语言指令 `{"en": ..., "zh": ...}`
- `obs["object_state"]`：受追踪刚体 13D 真值位姿/速度与机构关节角

```bash
# 方式 A：直接传入本地 Python 策略类（支持一键跨物理引擎横评）
uv run python scripts/dexhand/eval_task.py \
  policy=scripts.dexhand.example_policies:AdaptiveChunkedGraspPolicy \
  'backends=[mujoco,mjwarp,newton]'

# 方式 B：在模型自有虚拟环境中启动本地 HTTP 策略服务（零依赖冲突通跑全部引擎）
uv run python scripts/dexhand/policy_runtime.py serve \
  --policy scripts.dexhand.example_policies:AdaptiveChunkedGraspPolicy --port 8765

# 另一终端发起多随机种子微扰评测（eval_mode=standard，桌面 XY 位置与偏航角随机微扰）：
uv run python scripts/dexhand/eval_task.py \
  policy=http://127.0.0.1:8765 eval_mode=standard 'seeds=[0,1,2,3,4]' 'backends=[mujoco,mjwarp,newton,motrix]'
```

### 5.2 单配置文件日常启动与多后端对比

默认配置文件位于 `src/unilab/conf/dexhand/task_eval.yaml`，既可直接编辑 YAML 字段，也可通过命令行传入 `key=value` 覆盖：

```bash
# 1. 桌面原生交互窗口查看任务（空格暂停、N 单步、R 重置、+/- 倍速）
uv run python scripts/dexhand/eval_task.py sim=mjwarp render_mode=interactive

# 2. 固定初态（eval_mode=deterministic）横向对比多个物理后端并生成同视角视频与轨迹一致性报告
uv run python scripts/dexhand/eval_task.py \
  task=G01 robot=sharpa 'backends=[mujoco,motrix,mjwarp,mtxwarp,newton]' render_mode=record
```

运行完成后，对比报告与各后端视频自动输出至 `runs/task_eval/<task>_<robot>/comparison_report.md`。

### 5.3 四维度全量引擎评测套件

面向物理引擎研发迭代，支持对已接入后端执行 **物理准确性、数值稳定性、并发吞吐性能、21 任务表现** 四维度子进程隔离评测，自动输出自包含交互式网页 `report.html` 与 `report.md`：

```bash
# 快速回归预设（约数分钟）
uv run python scripts/dexhand/eval_suite.py \
  --sims all --preset quick --robot sharpa --record-videos --output runs/eval_quick

# 全量发布预设（5 项解析真值 + 多任务 dt 扫描 + 512 并行吞吐 + 全部 21 任务）
uv run python scripts/dexhand/eval_suite.py \
  --sims all --preset full --robot sharpa --record-videos --output runs/eval_full

# 单独运行任一评测维度
uv run python scripts/dexhand/accuracy_suite.py --sim mjwarp --case all --output runs/acc_mjwarp
uv run python scripts/dexhand/stability_suite.py --sim mujoco --tasks H01,G01 --output runs/stab_mujoco
uv run python scripts/dexhand/throughput_suite.py --sim mjwarp --num-envs 1,16,64,256,512 --output runs/tp_mjwarp
```

### 5.4 `UniSim PhysBench` 标定参数 A/B 验证与 `trace.npz` 真值包导出

`scripts/dexhand/physbench_bridge.py` 与 `eval_task.py` 已内置与 `UniSim PhysBench` 的双向数据互通：
- **参数加载（`contact_profile`）**：支持 `default`（默认未标定基线）、`physbench_calibrated`（内置 CMA-ES 标定预设 `src/unilab/conf/dexhand/physbench_profiles.json`），或直接传入外部 `parameters.json` 文件路径（兼容三阶段 `stages` JSON、`motrix` 4 参数阻抗字典与多引擎配置表）；
- **标定前后 `A/B` 对比（`compare_contact_profiles`）**：一键运行多套接触参数并生成 `physbench_ab_report.md`（统计标定前后 `0 ~ 100` 阶段分增益 $\Delta$ Score、通关率变化与 `E4a` 接触保真度）；
- **真值包导出与 `E4a` 接触保真度（`export_physbench_bundle=true`）**：为每个回合自动导出 `physbench_bundle/{trace.npz, metadata.json}`（含 `object_pos_w`、`object_quat_wxyz`、`unichord_qpos` 6-DoF 悬浮腕映射及世界系分指接触力 `contact_force_w`），并在多后端模式下自动计算 `Contact IoU`、`Net Force RMSE`、`Co-active Pos RMSE` 与 `Force Dir Cosine`。

```bash
# 1. 一键对比各物理后端在「默认未标定 vs PhysBench 标定参数」下的任务得分变化并导出 trace.npz
uv run python scripts/dexhand/eval_task.py \
  task=G01 robot=sharpa \
  policy=scripts.dexhand.example_policies:AdaptiveChunkedGraspPolicy \
  'backends=[mujoco,mjwarp,newton,motrix]' \
  'compare_contact_profiles=[default,physbench_calibrated]' \
  export_physbench_bundle=true

# 2. 直接传入外部标定产出的 parameters.json 并按 Uni-CHORD 50ms 控制节拍（2ms 物理步 × 25 子步）评测
uv run python scripts/dexhand/eval_task.py \
  task=G06 robot=sharpa \
  contact_profile=/path/to/parameters.json \
  timestep_preset=unichord_50ms \
  export_physbench_bundle=true
```
