# GEMINI.md — UniLab Dexterous Hand Benchmark (`unilab.tasks.dexhand`) Rules

These rules govern development of the embedded dexterous manipulation benchmark (`src/unilab/tasks/dexhand/`, `src/unilab/conf/dexhand/`, `src/unilab/assets/dexhand/`, `scripts/dexhand/`, `tests/dexhand/`) inside `UniLab`, complementing root `AGENTS.md`.

## 1. Architectural & Boundary Invariants

1. **Pure-Torch Runtime Task Layer (`src/unilab/tasks/dexhand/`)**:
   - Modules inside `src/unilab/tasks/dexhand/` MUST NOT import `numpy`, `scripts`, or `unisim.utils.math` directly (consume quaternion/rotation operators via `unilab.utils.math` per ADR-0022), and MUST NOT call `.numpy()`, `.cpu().numpy()`, or `torch.from_numpy(`.
   - Cold-path MJCF composition, MuJoCo/Pinocchio IK solvers, playback drivers, and subprocess multi-engine evaluation runners belong in `scripts/dexhand/`.
2. **Arm-Free 6-DOF Floating Dexterous Hands**:
   - All tasks use standalone 6-DOF virtual serial wrists (`3 slide + 3 hinge`, `gravcomp=1`, `nu == nq`) + canonical wrist frame (`+X` fingers forward, `+Z` palm normal up, `-Y`/`+Y` right/left thumb) across `wuji` (20-DOF), `allegro` (16-DOF), and `sharpa` (22-DOF).
   - Pure in-hand tasks (`H01–H03`) lock wrist DOFs (`freeze_wrist=True`).
3. **UniLab Native Rendering Only**:
   - Use only `interactive` (`mujoco.viewer.launch_passive` + `PhysicsStateApplier`), `record` (`render_play_mode` / `unisim.visualization.render_many`), and `none`. Never introduce custom downstream Viser wrappers.
4. **Hybrid Asset Hub Policy**:
   - Essential 3-hand and 21-task meshes live under `src/unilab/assets/dexhand/` (excluded from wheel builds in `pyproject.toml` `source-exclude`); runtime-generated scenes live under `assets/generated/floating_*` (gitignored); additional heavy assets resolve via `unilab.tasks.dexhand.asset_hub.resolve_dexhand_asset` (`DEXHAND_ASSETS_PATH` / HuggingFace Hub).

## 2. Scientific Attribution & Multi-Backend Evaluation

1. **Analytical Accuracy vs Cross-Engine Consistency**:
   - Only `scripts/dexhand/accuracy_suite.py` (`P_ACC_01`–`P_ACC_05` against closed-form analytical equations) claims `physical_accuracy_vs_analytical_truth`.
   - Cross-engine trajectory deltas (`compare_trajectory_files`) MUST be labeled `simulation_consistency_not_physical_accuracy`.
2. **Honest Missing Probes**:
   - Unsupported optional contact probes (`contact_force_n`, `penetration_m`, `slip_m_s`) MUST remain `null` / `"unavailable"`, never `0.0`.
3. **Timestep Parity**:
   - Keep `ctrl_dt` constant across `sim_dt` sweeps by adjusting substep decimation (`ctrl_dt / sim_dt` integer).
