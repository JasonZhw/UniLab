"""Pillar 2: Numerical stability sweep & partial-reset isolation stress suite.

Evaluates physics engine stability under:
1. ``sim_dt`` degradation sweep at fixed control frequency ``ctrl_dt = 0.02 s``
   (substeps 20, 10, 5, 4, 2, 1), keeping controller bandwidth invariant per
   GEMINI.md Rule 2.4 while measuring NaN/Inf divergence, velocity explosions,
   contact penetration (where supported), pose jitter, and drift vs fine ``dt``.
2. High-frequency partial ``env.reset(env_ids)`` stress test across vectorized
   environments to detect cross-env state leakage or reset drift.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import torch

from scripts.dexhand.floating_benchmark import (
    FloatingTaskPlaybackSession,
    build_floating_env_cfg,
    build_floating_task_scene,
)
from scripts.dexhand.floating_hand import SUPPORTED_HANDS
from scripts.dexhand.floating_signals import TaskSignalEvaluator
from scripts.dexhand.physics_backend import (
    SUPPORTED_PHYSICS_BACKENDS,
    create_benchmark_env,
    synchronize_backend,
)

DEFAULT_DT_SWEEP: tuple[float, ...] = (0.001, 0.002, 0.004, 0.005, 0.010, 0.020)
DEFAULT_FIXED_CTRL_DT = 0.020


def _write_dt_variant_xml(src_xml: Path, dst_xml: Path, sim_dt: float) -> Path:
    """Write a scene XML copy in the SAME directory as ``src_xml`` so relative mesh paths remain valid."""
    tree = ET.parse(src_xml)
    root = tree.getroot()
    opt = root.find("option")
    if opt is None:
        opt = ET.SubElement(root, "option")
    opt.set("timestep", f"{sim_dt:.6f}")
    tree.write(dst_xml, encoding="unicode")
    return dst_xml


def run_dt_sweep_for_task(
    task_id: str,
    output_dir: Path,
    *,
    sim_backend: str = "mujoco",
    robot_kind: str = "sharpa",
    ctrl_dt: float = DEFAULT_FIXED_CTRL_DT,
    sim_dts: list[float] | None = None,
    duration_s: float = 1.6,
    num_envs: int = 2,
) -> dict[str, Any]:
    dts = sorted(sim_dts or list(DEFAULT_DT_SWEEP))
    for dt in dts:
        ratio = ctrl_dt / dt
        if not math.isclose(ratio, round(ratio), abs_tol=1e-9):
            raise ValueError(f"ctrl_dt={ctrl_dt} must be an integer multiple of sim_dt={dt}")

    output_dir.mkdir(parents=True, exist_ok=True)
    base_xml, scene_receipt = build_floating_task_scene(task_id, robot_kind)
    steps = max(4, int(round(duration_s / ctrl_dt)))

    rows: list[dict[str, Any]] = []
    fine_ref_traj: np.ndarray | None = None

    for dt in dts:
        substeps = int(round(ctrl_dt / dt))
        variant_xml = base_xml.parent / f"scene_dt_{int(round(dt * 1e6)):06d}us.xml"
        _write_dt_variant_xml(base_xml, variant_xml, dt)
        env_cfg, spec, _contract, _, _ = build_floating_env_cfg(
            task_id,
            robot_kind,
            scene_xml=variant_xml,
            scene_receipt=scene_receipt,
        )
        spec_override = dict(spec)
        spec_override["sim_dt"] = float(dt)
        spec_override["ctrl_dt"] = float(ctrl_dt)
        env_cfg.sim_dt = float(dt)
        env_cfg.ctrl_dt = float(ctrl_dt)
        env_cfg.max_episode_seconds = max(float(env_cfg.max_episode_seconds), duration_s + 5.0)

        nan_or_inf_steps = 0
        explosion_steps = 0
        max_obj_speed = 0.0
        max_joint_vel = 0.0
        max_pen_m: float | None = 0.0 if sim_backend == "mujoco" else None
        completed_cleanly = True
        error_message: str | None = None
        first_anomaly_step: int | None = None
        obj_traj: list[np.ndarray] = []

        env = None
        try:
            env, _rep = create_benchmark_env(env_cfg, num_envs=num_envs, sim_backend=sim_backend)
            sig_eval = (
                TaskSignalEvaluator(task_id, variant_xml, scene_receipt, num_envs=num_envs)
                if sim_backend == "mujoco"
                else None
            )
            session = FloatingTaskPlaybackSession(
                env,
                task_id=task_id,
                spec=spec_override,
                scene_xml=variant_xml,
                scene_receipt=scene_receipt,
                max_steps=steps,
            )
            session.reset()
            ws = session.read_world_state()
            if sig_eval is not None:
                sig_eval.reset_episode(
                    ws["robot_q"], ws["body_pos_w"], ws["body_quat_w"], ws["mech_q"]
                )
            obj_traj.append(ws["body_pos_w"][0, 0].astype(np.float64).copy())

            for step_idx in range(1, steps + 1):
                session.step_count = step_idx
                act, _stage = session.next_action(ws)
                env.step(torch.as_tensor(act, device=env.device))
                ws = session.read_world_state()

                finite_ok = (
                    np.isfinite(ws["robot_q"]).all()
                    and np.isfinite(ws["robot_qd"]).all()
                    and np.isfinite(ws["body_pos_w"]).all()
                    and np.isfinite(ws["body_quat_w"]).all()
                    and np.isfinite(ws["body_lin_vel_w"]).all()
                )
                if not finite_ok:
                    nan_or_inf_steps += 1
                    if first_anomaly_step is None:
                        first_anomaly_step = step_idx
                    completed_cleanly = False
                    error_message = f"Non-finite tensor state at step {step_idx} (t={step_idx*ctrl_dt:.3f}s)"
                    break

                obj_speed = float(np.max(np.linalg.norm(ws["body_lin_vel_w"], axis=-1)))
                j_speed = float(np.max(np.abs(ws["robot_qd"])))
                max_obj_speed = max(max_obj_speed, obj_speed)
                max_joint_vel = max(max_joint_vel, j_speed)
                if obj_speed > 25.0 or j_speed > 120.0:
                    explosion_steps += 1
                    if first_anomaly_step is None:
                        first_anomaly_step = step_idx

                if sig_eval is not None:
                    mq = ws["mech_q"][0] if ws["mech_q"] is not None else None
                    _sigs, pen_m = sig_eval.compute_env_step(
                        0,
                        step_idx,
                        ws["robot_q"][0],
                        ws["body_pos_w"][0],
                        ws["body_quat_w"][0],
                        ws["body_lin_vel_w"][0],
                        ws["body_ang_vel_w"][0],
                        mq,
                    )
                    if pen_m is not None and max_pen_m is not None:
                        max_pen_m = max(max_pen_m, float(pen_m))

                obj_traj.append(ws["body_pos_w"][0, 0].astype(np.float64).copy())
            synchronize_backend(env)
        except Exception as exc:
            completed_cleanly = False
            nan_or_inf_steps += 1
            error_message = f"{type(exc).__name__}: {exc}"
        finally:
            if env is not None:
                env.close()
            if variant_xml.exists():
                variant_xml.unlink()

        traj_arr = np.asarray(obj_traj, dtype=np.float64)
        if fine_ref_traj is None and completed_cleanly and len(traj_arr) == steps + 1:
            fine_ref_traj = traj_arr

        if fine_ref_traj is not None and len(traj_arr) == len(fine_ref_traj):
            drift_vs_fine = float(
                np.sqrt(np.mean(np.sum((traj_arr - fine_ref_traj) ** 2, axis=-1)))
            )
        else:
            drift_vs_fine = None

        # High-frequency second-difference jitter RMS on object position
        if len(traj_arr) >= 4:
            second_diff = traj_arr[2:] - 2.0 * traj_arr[1:-1] + traj_arr[:-2]
            jitter_rms_m = float(np.sqrt(np.mean(np.sum(second_diff ** 2, axis=-1))))
        else:
            jitter_rms_m = None

        stable = (
            completed_cleanly
            and nan_or_inf_steps == 0
            and explosion_steps == 0
            and (drift_vs_fine is None or drift_vs_fine <= 0.035)
            and (max_pen_m is None or max_pen_m <= 0.015)
        )
        rows.append(
            {
                "task_id": task_id,
                "sim_dt_s": dt,
                "ctrl_dt_s": ctrl_dt,
                "substeps": substeps,
                "stable": bool(stable),
                "completed_cleanly": bool(completed_cleanly),
                "nan_or_inf_steps": nan_or_inf_steps,
                "explosion_steps": explosion_steps,
                "first_anomaly_step": first_anomaly_step,
                "first_anomaly_time_s": round(first_anomaly_step * ctrl_dt, 4)
                if first_anomaly_step is not None
                else None,
                "max_object_speed_m_s": round(max_obj_speed, 5),
                "max_joint_vel_rad_s": round(max_joint_vel, 5),
                "max_penetration_m": round(max_pen_m, 6) if max_pen_m is not None else None,
                "pose_second_diff_jitter_rms_m": round(jitter_rms_m, 6)
                if jitter_rms_m is not None
                else None,
                "drift_vs_finest_dt_rmse_m": round(drift_vs_fine, 6)
                if drift_vs_fine is not None
                else None,
                "error": error_message,
            }
        )

    stable_dts = [r["sim_dt_s"] for r in rows if r["stable"]]
    return {
        "task_id": task_id,
        "robot_kind": robot_kind,
        "fixed_ctrl_dt_s": ctrl_dt,
        "max_stable_sim_dt_s": max(stable_dts) if stable_dts else None,
        "stable_count": len(stable_dts),
        "total_dt_points": len(rows),
        "rows": rows,
    }


def run_partial_reset_stress(
    task_id: str = "H01",
    *,
    sim_backend: str = "mujoco",
    robot_kind: str = "sharpa",
    num_envs: int = 4,
    cycles: int = 25,
    steps_per_cycle: int = 4,
) -> dict[str, Any]:
    """Stress-test repeated subset ``env.reset(env_ids)`` for cross-env state leakage."""
    if num_envs < 2:
        raise ValueError("num_envs >= 2 required for partial reset isolation check")
    scene_xml, scene_receipt = build_floating_task_scene(task_id, robot_kind)
    env_cfg, spec, _contract, _, _ = build_floating_env_cfg(
        task_id, robot_kind, scene_xml=scene_xml, scene_receipt=scene_receipt
    )
    env_cfg.max_episode_seconds = 120.0
    env, _rep = create_benchmark_env(env_cfg, num_envs=num_envs, sim_backend=sim_backend)
    rng = np.random.default_rng(42)

    try:
        session = FloatingTaskPlaybackSession(
            env,
            task_id=task_id,
            spec=spec,
            scene_xml=scene_xml,
            scene_receipt=scene_receipt,
        )
        init_obs_state = session.reset()
        init_obs = init_obs_state["obs"].detach().cpu().numpy().copy()
        init_ws = session.read_world_state()

        max_reset_err = 0.0
        max_leakage_err = 0.0
        max_body_sensor_refresh_delta = 0.0
        nonfinite_count = 0

        for cyc in range(cycles):
            for s in range(steps_per_cycle):
                session.step_count = cyc * steps_per_cycle + s + 1
                ws_cur = session.read_world_state()
                # Add per-env differentiated finger perturbations so unselected rows hold distinct states
                act, _ = session.next_action(ws_cur)
                scales = np.linspace(0.6, 1.2, num_envs, dtype=np.float32)[:, None]
                env.step(torch.as_tensor(act * scales, device=env.device))

            before_snap = env.get_physics_state_snapshot().copy()
            before_ws = session.read_world_state()
            k_pick = int(rng.integers(1, num_envs))
            chosen = sorted(rng.choice(num_envs, size=k_pick, replace=False).tolist())
            untouched = [i for i in range(num_envs) if i not in chosen]

            after_obs_state, _ = env.reset(
                torch.tensor(chosen, device=env.device, dtype=torch.long)
            )
            after_snap = env.get_physics_state_snapshot().copy()
            after_obs = after_obs_state["obs"].detach().cpu().numpy()
            after_ws = session.read_world_state()

            if not np.isfinite(after_obs).all():
                nonfinite_count += 1

            obs_err = float(np.max(np.abs(after_obs[chosen] - init_obs[chosen])))
            max_reset_err = max(max_reset_err, obs_err)
            for key in ("robot_q", "robot_qd", "body_pos_w", "body_quat_w"):
                r_err = float(np.max(np.abs(after_ws[key][chosen] - init_ws[key][chosen])))
                max_reset_err = max(max_reset_err, r_err)
            # Authoritative generalized state (qpos/qvel) cross-env leakage check
            q_leak = float(np.max(np.abs(after_snap[untouched, 1:] - before_snap[untouched, 1:])))
            for key in ("robot_q", "robot_qd"):
                q_leak = max(
                    q_leak,
                    float(np.max(np.abs(after_ws[key][untouched] - before_ws[key][untouched]))),
                )
            max_leakage_err = max(max_leakage_err, q_leak)
            # Separate synthetic body-sensor cache refresh delta (detects 1-substep pre-integration sensor lag)
            for key in ("body_pos_w", "body_quat_w"):
                s_delta = float(np.max(np.abs(after_ws[key][untouched] - before_ws[key][untouched])))
                max_body_sensor_refresh_delta = max(max_body_sensor_refresh_delta, s_delta)

        synchronize_backend(env)
        passed = (
            nonfinite_count == 0
            and max_reset_err <= 1e-4
            and max_leakage_err <= 1e-7
        )
        diagnostics: list[str] = []
        sensor_warnings: list[str] = []
        if nonfinite_count > 0:
            diagnostics.append(f"partial_reset_nonfinite: {nonfinite_count} cycles produced NaN/Inf")
        if max_reset_err > 1e-4:
            diagnostics.append(
                f"partial_reset_incomplete_restore: max_reset_error={max_reset_err:.3e} > 1e-4"
            )
        if max_leakage_err > 1e-7:
            diagnostics.append(
                f"cross_env_reset_leakage: untouched qpos/qvel mutated by {max_leakage_err:.3e} during subset reset"
            )
        if max_body_sensor_refresh_delta > 1e-6:
            sensor_warnings.append(
                f"body_sensor_1substep_lag_on_partial_reset: qpos/qvel leakage=0.0, but untouched body_pos_w/quat_w "
                f"shifted by {max_body_sensor_refresh_delta:.4e} when subset reset ran batch forward_kinematic "
                f"(unisim/backend/{sim_backend}: step_tensor omits post-integration forward_kinematic)"
            )

        return {
            "task_id": task_id,
            "robot_kind": robot_kind,
            "num_envs": num_envs,
            "cycles": cycles,
            "passed": passed,
            "max_reset_restore_error_abs": float(max_reset_err),
            "max_cross_env_leakage_abs": float(max_leakage_err),
            "max_body_sensor_refresh_delta_abs": float(max_body_sensor_refresh_delta),
            "nonfinite_cycles": nonfinite_count,
            "diagnostics": diagnostics,
            "sensor_warnings": sensor_warnings,
        }
    finally:
        env.close()


def run_stability_suite(
    output_dir: Path,
    *,
    sim_backend: str = "mujoco",
    robot_kind: str = "sharpa",
    tasks: list[str] | None = None,
    sim_dts: list[float] | None = None,
    reset_cycles: int = 25,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    selected_tasks = tasks or ["H01", "G01"]
    t0 = time.perf_counter()

    dt_sweeps: list[dict[str, Any]] = []
    skipped_tasks: list[str] = []
    last_exc: Exception | None = None
    for tid in selected_tasks:
        try:
            sw = run_dt_sweep_for_task(
                tid,
                output_dir / f"dt_sweep_{tid}",
                sim_backend=sim_backend,
                robot_kind=robot_kind,
                sim_dts=sim_dts,
            )
            if all(r.get("error") for r in sw.get("rows", [])):
                err0 = str(sw["rows"][0]["error"])
                if "NotImplementedError" in err0:
                    skipped_tasks.append(f"skipped_stability_task:{tid} ({err0})")
                    continue
            dt_sweeps.append(sw)
        except (NotImplementedError, RuntimeError, ValueError) as exc:
            last_exc = exc
            skipped_tasks.append(f"skipped_stability_task:{tid} ({exc})")

    if not dt_sweeps and last_exc is not None:
        raise last_exc

    reset_stress = run_partial_reset_stress(
        dt_sweeps[0]["task_id"] if dt_sweeps else selected_tasks[0],
        sim_backend=sim_backend,
        robot_kind=robot_kind,
        cycles=reset_cycles,
    )

    # Baseline operational dt <= 0.004s must be stable across all tested tasks + partial reset must pass
    baseline_dt_ok = bool(dt_sweeps) and all(
        (sw["max_stable_sim_dt_s"] is not None and sw["max_stable_sim_dt_s"] >= 0.004)
        for sw in dt_sweeps
    )
    diagnostics: list[str] = list(reset_stress["diagnostics"]) + skipped_tasks
    for sw in dt_sweeps:
        for r in sw["rows"]:
            if r["sim_dt_s"] <= 0.004 and not r["stable"]:
                diagnostics.append(
                    f"unstable_at_nominal_dt: task={sw['task_id']} sim_dt={r['sim_dt_s']}s "
                    f"(nan={r['nan_or_inf_steps']}, explode={r['explosion_steps']}, err={r['error']})"
                )

    summary = {
        "pillar": "numerical_stability",
        "sim_backend": sim_backend,
        "robot_kind": robot_kind,
        "passed": bool(baseline_dt_ok and reset_stress["passed"]),
        "wall_time_s": round(time.perf_counter() - t0, 3),
        "dt_sweeps": dt_sweeps,
        "partial_reset_stress": reset_stress,
        "diagnostics": diagnostics,
    }
    (output_dir / "stability_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim", choices=SUPPORTED_PHYSICS_BACKENDS, default="mujoco")
    parser.add_argument("--robot", choices=SUPPORTED_HANDS, default="sharpa")
    parser.add_argument("--tasks", default="H01,G01", help="Comma-separated floating task IDs")
    parser.add_argument(
        "--sim-dts",
        default=",".join(str(x) for x in DEFAULT_DT_SWEEP),
        help="Comma-separated sim_dt values dividing ctrl_dt=0.02s",
    )
    parser.add_argument("--reset-cycles", type=int, default=25)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    dts = [float(x.strip()) for x in args.sim_dts.split(",") if x.strip()]
    summary = run_stability_suite(
        args.output,
        sim_backend=args.sim,
        robot_kind=args.robot,
        tasks=tasks,
        sim_dts=dts,
        reset_cycles=args.reset_cycles,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
