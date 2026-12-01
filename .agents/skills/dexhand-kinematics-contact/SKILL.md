---
name: dexhand-kinematics-contact
description: >-
  Use this skill when implementing or debugging dexterous hand inverse kinematics (IK),
  in-hand finger retargeting, grasp/manipulation phase controllers, joint/actuator
  mappings (Wuji, Allegro, Sharpa, Shadow, X5 bimanual), or contact penetration and
  slip diagnostics in dexhand_bench.
---

# Dexterous Hand Kinematics & Contact Debugging Skill

Dexterous in-hand manipulation (`H01–H03`), precision tool rotation (`R01–R03`), tight-tolerance insertion (`I01–I03`), and grasp (`G01–G06`) fail rapidly when kinematics conventions or contact geometry are slightly misconfigured. Follow this runbook when building controllers or diagnosing failures.

## 1. Kinematic & Actuator Sanity Protocol

1. **Coordinate & Quaternion Discipline**:
   - Quaternions are **`(w, x, y, z)` (`wxyz`)** everywhere in `UniLab` and `unisim`. Never pass `(x, y, z, w)` from external libraries (like SciPy or ROS/Pinocchio) without explicit reordering at the boundary.
   - Use `unisim.utils.math` / `unilab.utils.math` for quaternion conjugate, multiplication, axis-angle error, and frame transforms.
2. **Floating Hand Embodiment & Joint Check (No Robotic Arm)**:
   - Benchmark embodiments use **standalone floating dexterous hands** (`wuji` 20-DOF, `allegro` 16-DOF, `sharpa` 22-DOF) without robotic arms.
   - Model the floating wrist with **6-DOF articulated root joints (`tx, ty, tz` slide + `rx, ry, rz` hinge + `gravcomp="1"`)** and independent position actuators (`nu == nq`), rather than MuJoCo-only `<mocap>` weld constraints, so the exact same joint layout runs identically across `mujoco`, `motrix`, `mjwarp`, `newton`, `superdex`, and `isaacsim`.
   - Before writing any IK or retargeting target, dump exact actuator names, controlled joint names, joint limits `[q_min, q_max]`, and home configuration (`q_home`).
3. **Pluggable Kinematics / IK Backend Interface**:
   - Wrap kinematics solvers behind a clean backend-agnostic protocol (e.g., `MuJoCoJacobianIK`, `PinocchioIK`, `MinkIK`, or analytical wrist+finger retargeting) so the same task trajectory can be solved by different kinematics libraries and executed on different physics engines.
   - Solve finger/wrist IK with damped least squares (DLS, $\Delta q = J^T (J J^T + \lambda^2 I)^{-1} e$) plus null-space posture regularization toward a natural pre-grasp curl, clamping both step $\Delta q$ and joint limits every control step.
   - For **in-hand reorientation (`H01–H03`)**, separate **support fingers** (maintaining stable force-closure under gravity/palm support) from **gaiting/pivoting fingers** (breaking and remaking contact), and monitor fingertip-to-object signed distance.
   - The kinematics solver consumes `(obs / joint_state / object_pose)` and outputs `action` tensors; it must never mutate `SimBackend` internal buffers directly.

## 2. Contact Geometry & Penetration Triage

When an object flies away (`NaN` / impulse spike), slips out of the hand, or fails to insert/engage:

1. **Static Clearance Audit First (Zero-Step Check)**:
   - Place the object at the target engagement pose (e.g., peg inside hole for `I01–I03`, wrench jaw around nut for `R01`, block in palm for `H01`) and evaluate signed contact distances at $t=0$.
   - If minimum signed distance $< -0.5\text{ mm}$ at rest, **stop controller tuning** — fix the collision approximation (e.g., CoACD parameters, primitive box/capsule decomposition, or dimensional mismatch) first.
2. **Contact Stiffness & Timestep Check**:
   - High-DOF fingertips pressing stiff objects create stiff contact constraints. Check `sim_dt` (typically `0.002s`–`0.005s` with substepping), solver iterations, friction cone (`elliptic` vs `pyramidal`), and actuator `kp` spikes.
   - Compare **requested action** vs. **clamped/applied actuator target** vs. **actual `qpos`**: large steady-state `(q_target - qpos)` drives excessive normal force and geometric penetration (as documented in `docs/x5-pick.md` where overly tight targets caused ~10 mm fingertip penetration).
3. **Diagnostic Envelope Recording**:
   - Record per-step peak penetration proxy ($\max(0, -d_{\text{signed}})$), per-finger contact boolean masks, and normal force sum (`normal_force_sum_N`, noting it is scalar sum of normal force magnitudes, not net wrench).
   - Verify whether failure happens during **approach**, **closure/engagement**, **lift/reorientation**, or **hold** phase before modifying trajectories.
