---
name: dexhand-task-onboarding
description: >-
  Use this skill when migrating, completing, auditing, or adding a dexterous hand
  manipulation task (among the 21 tasks G01-G06, H01-H03, I01-I03, M01-M03, P01-P03,
  R01-R03, or new tasks #22+) into dexhand_bench and UniLab ManagerBasedRlEnv.
---

# Dexterous Hand Task Onboarding & Expansion Skill

Follow this strict 7-stage pipeline whenever upgrading an existing task from diagnostic to full evaluation or adding a new task (`#22+`) to `dexhand_bench`. Never skip ahead to controller tuning or cross-backend benchmarking before Stages 1–4 pass.

## Stage 1: Task Contract & Provenance (`tasks/<category>/<ID>.json`)
1. Define or verify the task JSON under `tasks/<category>/<ID>.json` (`grasp`, `in_hand`, `insertion`, `transport`, `push`, `tool_rotation`, or a newly agreed category).
2. Pin exact upstream provenance (`source_url`, `source_revision`, `scoring_code_path`, `scoring_code_sha256`). Any local adaptation must be explicitly documented in `episode_protocol` — never claim silent equivalence to upstream benchmarks.
3. Declare measurable `signals` with explicit SI units (`m`, `rad`, `N`, `s`), `success` rules (`final` or `hold`), hard `failures`, `stages`, and `physics_observation_requests` (`missing_value: null`).
4. Validate immediately:
   ```bash
   uv run --locked python -m dexbench.evaluation audit
   ```

## Stage 2: Asset Pinning & Concave Contact Parity
1. Record external meshes/MJCFs/USDs in `asset_manifests/<ID>-*.json` with SHA256 checksums (`scripts/dexhand/task_assets.py`). Keep raw binaries out of Git.
2. **Audit physical parameters**: Verify mass, center of mass, inertia tensor, friction coefficients, and articulation joint damping/armature against the source asset. Do not leave zero-mass bodies or guessed scales undocumented.
3. **Audit collision geometry vs. visual geometry**:
   - Convex hull substitution breaks insertion holes (`I01–I03`), wrench jaws (`R01`), compartments (`M01/M02`), and thin stems (`G06`).
   - Run a **static geometric probe** (clearance check, ray/sphere probe, or analytic jaw-nut fit) to verify zero initial interpenetration and preserved functional clearance before building the UniLab scene.

## Stage 3: Embodiment & Action Space Binding
1. Explicitly select the hand/arm embodiment (`wuji`, `allegro`, `sharpa`, or standalone hand for pure in-hand tasks `H01–H03` if specified).
2. Verify joint ordering, joint limits, actuator gear/stiffness (`kp`)/damping (`kd`), and control timestep (`ctrl_dt = sim_dt * decimation`).
3. Keep keyframes and initial poses in the **task/scene fragment**, never inside shared robot asset XMLs.

## Stage 4: Deterministic Reset & Real Signal Wiring
1. Implement `reset` across `num_envs >= 2` and verify **independent per-env reset** (resetting env 0 must not perturb env 1's state or goal).
2. Wire every `benchmark.signals` entry in `tasks/<category>/<ID>.json` to real tensor views (`joint_tensor_view`, `body_tensor_view`, object-to-goal pose error via `wxyz` quaternion math).
3. Replace placeholder `null` signals one by one and update `score_signals_available` verification.

## Stage 5: Hydra Owner Registration (`conf/unilab/task_catalog/<ID>.yaml`)
1. Bind `id`, `contract`, `binding.kind`, `profile`, `robot`, `backend`, and `controller`.
2. Ensure `scripts/dexhand/task_owner.py` validates the binding without silent fallbacks.
3. Run contract + owner audit:
   ```bash
   uv run --locked python scripts/dexhand/task_owner.py audit --task <ID>
   ```

## Stage 6: Baseline Execution & Viser Playback Verification
1. Run 2-step smoke verification (`num_envs >= 2`, independent reset check, SHA256 scene receipt):
   ```bash
   uv run --locked python scripts/dexhand/task_owner.py smoke --task <ID> --output runs/<ID>-smoke --steps 2
   ```
2. Connect kinematic/IK baseline, teleop replay, or RL policy and run full episode evaluation:
   ```bash
   uv run --locked python scripts/dexhand/task_owner.py run --task <ID> --output runs/<ID>-full
   ```
3. Verify visual playback in UniLab's native Viser shell (`mj_forward` snapshot playback):
   ```bash
   uv run --locked python scripts/dexhand/play_task.py --task <ID> --port 8080
   ```

## Stage 7: Evidence Receipt & Honest Status Reporting
- Save compact verification receipts (`receipt.json`, `evaluation.json`) when freezing a milestone.
- Report exact status tier (`scene_diagnostic` vs. `contact_parity_verified` vs. `ik_baseline` vs. `benchmark_ready`) and list any remaining `unavailable` physics probes explicitly.
