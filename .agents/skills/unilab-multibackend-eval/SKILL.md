---
name: unilab-multibackend-eval
description: >-
  Use this skill when decoupling physics/kinematics backends under UniLab's native
  rendering pipeline (interactive desktop MuJoCo viewer, offscreen EGL record, or
  native viser), adding or switching SimBackend adapters (mujoco, motrix, superdex,
  mjwarp, newton, genesis, drake, isaacsim, isaacgym), or running cross-backend
  consistency and throughput benchmarks in dexhand_bench.
---

# UniLab Multi-Backend Physics & Native Rendering Skill

Use this workflow to run the same floating-dexterous-hand manipulation task across multiple physics backends and kinematics solvers while rendering uniformly through **UniLab's native playback architecture**.

## 1. Architecture of UniLab Native Rendering + Pluggable Solvers

In upstream `UniLab` (`third_party/UniLab` @ `1.5.9`, `unisim-core==2.7.1`), physics solving and 3D rendering are natively decoupled via `PhysicsStateApplier`:

1. **Authoritative Physics Solver (`unisim.backend.base.SimBackend`)**:
   - Steps kinematics/dynamics on CPU (`mujoco`, `motrix`, `superdex`, `drake`) or GPU (`mjwarp`, `newton`, `genesis`, `isaacsim`, `isaacgym`).
   - Exposes `play_capabilities.supports_physics_state_playback == True`, `get_physics_state_layout()`, `get_physics_state_snapshot()`, and `get_playback_model(env_index)`.
2. **UniLab's Upstream Native Render Modes (`interactive` / `record` / `none`)**:
   - **`interactive` (Local desktop debugging)**: Upstream MuJoCo passive OpenGL viewer (`mujoco.viewer` + `PhysicsStateApplier`, see `unilab/scripts/play_interactive.py`). Supports full textures, shadows, transparent collision group toggling, contact point/force visualization, and debug overlays (`debug_primitives.py`). Requires `DISPLAY`.
   - **`record` (Reproducible benchmark video evidence)**: Upstream `unilab.visualization.playback.render_play_mode` (`env.run_playback` / `unisim.visualization.render_many` with MuJoCo EGL or OSMesa). Headless-safe, deterministic MP4 output.
   - **`none` (Headless benchmark / throughput mode)**: Zero rendering overhead (`include_render_time: false`).
   - **Policy**: Downstream `viser` wrappers (`grasp_viewer.py`, browser Viser loop) are deprecated and removed in favor of upstream native `interactive` + `record`.
   - In **all** snapshot-driven modes, the MuJoCo playback `MjModel` acts **strictly as a kinematic geometric shell**: `PhysicsStateApplier` unpacks `(time, qpos, qvel, mocap)` via `layout.split_state(...)` and calls `mujoco.mj_forward(model, data)` — **never `mj_step`**.

## 2. Backend Platform & Process Matrix (`unisim-core==2.7.1`)

Before binding a task to a new backend, check its runtime constraints:

| Backend | Execution & Data Plane | Device / Worker Constraints | Key Solver Knobs in `EnvCfg` |
| :--- | :--- | :--- | :--- |
| `mujoco` | In-process Host Bridge | CPU physics; CPU/CUDA Torch buffers; supports selective `tracked_body_names` | `sim_dt`, solver, iterations, cone |
| `motrix` | In-process Host Bridge | CPU batched physics; CPU/CUDA Torch buffers | `motrix_max_iterations`, `cpu_ids` |
| `superdex` | In-process Host Bridge | CPU physics; supports `.superdex_bot` assets & contact options; derives body state from entities | `superdex_num_workers`, `superdex_execution_mode`, `superdex_effort_limits`, `superdex_allow_contact_approximation` |
| `drake` | In-process Host Bridge | CPU multibody plant (`reset_randomization` unsupported) | `drake_backend_mode`, `drake_nthread` |
| `mjwarp` | In-process Device Resident | **Linux CUDA Torch required**; supports selective `tracked_body_names` | `mjwarp_nconmax`, `mjwarp_njmax`, `mjwarp_validate_tensor_finite` |
| `newton` | In-process Device Resident | **Linux CUDA Torch required**; derives body state from compiled articulation | `newton_device`, `newton_nconmax`, `newton_njmax`, `newton_use_cuda_graph` |
| `genesis` | In-process Device Resident | **Linux CUDA (or ROCm) Torch required**; bind device before `gs.init` | `genesis_device_id`, `genesis_integrator`, `genesis_constraint_solver`, `genesis_friction_cone`, `genesis_solver_iterations` |
| `isaacsim` / `isaacgym` | External Worker + CUDA IPC | **Linux CUDA Torch + dedicated Python 3.11 / 3.8 worker**; learner & worker CUDA ordinal must match | `isaacsim_device_id`, `isaacsim_tensor_cuda_ipc`, `isaacsim_share_friction_materials` |

> **Important**: The root `.venv` in `dexhand_bench` currently pins `torch==2.11.0+cpu` for lightweight CPU `mujoco`/`motrix`/`superdex` verification. To run `mjwarp`/`newton`/`genesis`/`isaac*` on local NVIDIA GPUs, use a dedicated CUDA virtual environment (e.g. `.venv-cuda`) with matching `unisim-core==2.7.1` + CUDA PyTorch rather than breaking the locked CPU `.venv` without user confirmation.

## 3. Checklist for Adding a Second Backend to a Task

1. **Freeze Task Protocol First**: Identical `src/unilab/conf/dexhand/tasks/<cat>/<ID>.json`, `ctrl_dt`, action semantics, initial state (`qpos`/`qvel`), and goal pose.
2. **Verify Playback Layout Compatibility**:
   - Confirm `playback_model.nq == backend_layout.nq` and `playback_model.nv == backend_layout.nv`.
   - Ensure joint ordering and root freejoint quaternion convention (`wxyz`) match across the physics backend and the playback MJCF.
3. **Negotiate Capabilities Cleanly**:
   - Check `tracked_body_names` restrictions (`SELECTIVE_TRACKED_BODY_BACKENDS = {"mujoco", "mjwarp"}`; `newton`/`superdex` reconstruct body state natively; others reject `tracked_body_names` in `create_backend`).
   - Record unsupported physics probes (`contact_force_n`, `penetration_m`, `slip_m_s`) as `null` (`unavailable`), never `0.0`.
4. **Fair Timing & Trajectory Comparison**:
   - Run warmup steps before starting timers (essential for JIT/Warp/CUDA-graph compilation in `mjwarp`/`newton`/`genesis`).
   - Synchronize CUDA streams (`torch.cuda.synchronize()` / `backend.synchronize()`) on timing boundaries.
   - Keep rendering disabled (`include_render_time: false`) during throughput runs; test interactive rendering separately via `play_task.py`.
   - Label trajectory deltas across engines as `simulation_consistency_not_physical_accuracy`.

## 4. Multi-Engine Four-Pillar Evaluation Matrix & Root-Cause Reports

Use the subprocess-isolated evaluation suite to evaluate all 10 UniSim backends across accuracy, stability, throughput, and dexterous manipulation:

- **Matrix Runner**: `scripts/dexhand/eval_suite.py` (config: `src/unilab/conf/dexhand/eval_suite.json`; supports `--sims all`, `--preset quick|full`, `--python-map sim=/path/to/python`, `--record-videos`).
- **Pillar 1 (Analytical Accuracy)**: `scripts/dexhand/accuracy_suite.py` (`P_ACC_01`–`P_ACC_05` vs closed-form analytical truth).
- **Pillar 2 (Stability & Reset Stress)**: `scripts/dexhand/stability_suite.py` (sweeps `sim_dt` at fixed `ctrl_dt=0.02s` + subset `env.reset(env_ids)` cross-env leakage check).
- **Pillar 3 (Throughput Scaling)**: `scripts/dexhand/throughput_suite.py` (`T0_free_space`, `T1_in_hand_H01`, `T2_bimanual_I01` across `num_envs`).
- **Report Builder**: `scripts/dexhand/eval_report.py` (`report.html` + `report.md` + prioritized root-cause triage cards). See `docs/dexhand/README.md`.
