"""Pillar 1: Closed-form analytical ground-truth physics accuracy micro-benchmarks.

Executes 5 controlled physics experiments (``P_ACC_01`` - ``P_ACC_05``) through
UniLab's ``ManagerBasedRlEnv`` / ``unisim`` ``SimBackend`` interface so every
physics engine integrated in UniSim is evaluated against exact analytical
equations rather than cross-engine trajectory similarity.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from hydra import compose, initialize_config_dir
import numpy as np
from omegaconf import OmegaConf
import torch

from scripts.dexhand.physics_backend import (
    SUPPORTED_PHYSICS_BACKENDS,
    create_benchmark_env,
    synchronize_backend,
)

from unilab.tasks.dexhand import DEXHAND_CONF_ROOT, load_accuracy_profiles





def _reset_zero_counters(env: Any) -> None:
    env.reset()
    env.reset(torch.arange(env.num_envs, device=env.device, dtype=torch.long))



def _build_micro_env(
    xml_path: Path,
    xml_content: str,
    *,
    sim_backend: str,
    sim_dt: float,
    ctrl_dt: float,
    robot_root: str,
    robot_joints: list[str],
    robot_actuators: list[str],
    robot_bodies: list[str],
    object_root: str,
    object_bodies: list[str],
    num_envs: int = 2,
    timeout_s: float = 5.0,
) -> tuple[Any, dict[str, Any], str]:
    xml_path.parent.mkdir(parents=True, exist_ok=True)
    xml_path.write_text(xml_content, encoding="utf-8")
    sha256 = hashlib.sha256(xml_path.read_bytes()).hexdigest()

    with initialize_config_dir(version_base=None, config_dir=str(DEXHAND_CONF_ROOT)):
        cfg = compose(config_name="floating_hand_env")
    OmegaConf.set_struct(cfg, False)
    cfg.env.scene.model_file = str(xml_path.resolve())
    cfg.env.scene.entities.robot.root_body_name = robot_root
    cfg.env.scene.entities.robot.joint_names = robot_joints
    cfg.env.scene.entities.robot.actuator_names = robot_actuators
    cfg.env.scene.entities.robot.body_names = robot_bodies
    cfg.env.scene.entities.objects.root_body_name = object_root
    cfg.env.scene.entities.objects.body_names = object_bodies
    cfg.env.observations.policy.terms.object_state.params.body_names = object_bodies
    cfg.env.metrics.object_height_m.params.body_names = object_bodies
    cfg.env.sim_dt = float(sim_dt)
    cfg.env.ctrl_dt = float(ctrl_dt)
    cfg.env.max_episode_seconds = float(timeout_s)
    cfg.env.is_finite_horizon = True

    env, backend_report = create_benchmark_env(
        cfg.env,
        num_envs=num_envs,
        sim_backend=sim_backend,
    )
    return env, backend_report, sha256


def _run_ramp_subcase(
    out_dir: Path,
    *,
    sim_backend: str,
    sim_dt: float,
    ctrl_dt: float,
    angle_deg: float,
    mu: float,
    mass_kg: float,
    half_extents: list[float],
    gravity: float,
    duration_s: float,
    tag: str,
) -> dict[str, Any]:
    theta = math.radians(angle_deg)
    qw = math.cos(0.5 * theta)
    qy = math.sin(0.5 * theta)
    normal = np.array([math.sin(theta), 0.0, math.cos(theta)], dtype=np.float64)
    tangent_down = np.array([math.cos(theta), 0.0, -math.sin(theta)], dtype=np.float64)

    ramp_center = np.array([0.0, 0.0, 0.55], dtype=np.float64)
    ramp_half_thick = 0.05
    hx, hy, hz = [float(v) for v in half_extents]
    box_pos0 = ramp_center + (ramp_half_thick + hz) * normal

    xml = f"""<mujoco model="p_acc_01_{tag}">
  <option timestep="{sim_dt}" gravity="0 0 -{gravity}" integrator="implicitfast" cone="elliptic" iterations="80"/>
  <worldbody>
    <body name="rig" pos="-0.8 0 0.8">
      <joint name="rig_j" type="slide" axis="0 0 1" damping="5.0"/>
      <geom name="rig_g" type="sphere" size="0.01" mass="0.05" contype="0" conaffinity="0"/>
    </body>
    <body name="ramp" pos="{ramp_center[0]:.6f} {ramp_center[1]:.6f} {ramp_center[2]:.6f}" quat="{qw:.8f} 0 {qy:.8f} 0">
      <geom name="ramp_geom" type="box" size="1.2 0.35 {ramp_half_thick}" friction="{mu} 0.005 0.0001"/>
    </body>
    <body name="slider" pos="{box_pos0[0]:.8f} {box_pos0[1]:.8f} {box_pos0[2]:.8f}" quat="{qw:.8f} 0 {qy:.8f} 0">
      <joint name="slider_free" type="free"/>
      <geom name="slider_geom" type="box" size="{hx} {hy} {hz}" mass="{mass_kg}" friction="{mu} 0.005 0.0001"/>
    </body>
  </worldbody>
  <actuator>
    <position name="rig_act" joint="rig_j" kp="10.0"/>
  </actuator>
</mujoco>
"""
    env, backend_rep, sha = _build_micro_env(
        out_dir / f"scene_{tag}.xml",
        xml,
        sim_backend=sim_backend,
        sim_dt=sim_dt,
        ctrl_dt=ctrl_dt,
        robot_root="rig",
        robot_joints=["rig_j"],
        robot_actuators=["rig_act"],
        robot_bodies=["rig"],
        object_root="slider",
        object_bodies=["slider"],
        timeout_s=duration_s + 1.0,
    )
    try:
        _reset_zero_counters(env)
        zero_act = torch.zeros((2, 1), device=env.device)
        p0 = (
            env.scene.read_plan.body_tensor_view(env.scene["objects"], ("slider",))
            .pos_w[0, 0]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64)
            .copy()
        )
        steps = int(round(duration_s / ctrl_dt))
        times = [0.0]
        sim_s = [0.0]
        normal_err = [0.0]
        for k in range(1, steps + 1):
            env.step(zero_act)
            bv = env.scene.read_plan.body_tensor_view(env.scene["objects"], ("slider",))
            pos = bv.pos_w[0, 0].detach().cpu().numpy().astype(np.float64)
            delta = pos - p0
            times.append(k * ctrl_dt)
            sim_s.append(float(np.dot(delta, tangent_down)))
            normal_err.append(float(np.dot(delta, normal)))
        synchronize_backend(env)
        return {
            "scene_sha256": sha,
            "backend": backend_rep["backend"],
            "times_s": times,
            "sim_disp_m": sim_s,
            "normal_offset_m": normal_err,
        }
    finally:
        env.close()


def run_p_acc_01(spec: dict[str, Any], out_dir: Path, *, sim_backend: str) -> dict[str, Any]:
    p = spec["params"]
    th = spec["thresholds"]
    g = float(p["gravity_m_s2"])
    mu = float(p["mu"])

    stick = _run_ramp_subcase(
        out_dir,
        sim_backend=sim_backend,
        sim_dt=float(spec["sim_dt"]),
        ctrl_dt=float(spec["ctrl_dt"]),
        angle_deg=float(p["stick_angle_deg"]),
        mu=mu,
        mass_kg=float(p["box_mass_kg"]),
        half_extents=list(p["box_half_extents_m"]),
        gravity=g,
        duration_s=float(p["stick_duration_s"]),
        tag="stick",
    )
    slide = _run_ramp_subcase(
        out_dir,
        sim_backend=sim_backend,
        sim_dt=float(spec["sim_dt"]),
        ctrl_dt=float(spec["ctrl_dt"]),
        angle_deg=float(p["slide_angle_deg"]),
        mu=mu,
        mass_kg=float(p["box_mass_kg"]),
        half_extents=list(p["box_half_extents_m"]),
        gravity=g,
        duration_s=float(p["slide_duration_s"]),
        tag="slide",
    )

    stick_creep_m = float(abs(stick["sim_disp_m"][-1]))
    theta_slide = math.radians(float(p["slide_angle_deg"]))
    a_true = g * (math.sin(theta_slide) - mu * math.cos(theta_slide))
    t_arr = np.asarray(slide["times_s"], dtype=np.float64)
    s_sim = np.asarray(slide["sim_disp_m"], dtype=np.float64)
    s_true = 0.5 * a_true * (t_arr ** 2)
    slide_rmse_m = float(np.sqrt(np.mean((s_sim - s_true) ** 2)))

    # Fit s(t) ~ 0.5 * a_hat * t^2 after initial contact settle window
    mask = t_arr >= float(p["settle_ignore_s"])
    x = 0.5 * (t_arr[mask] ** 2)
    a_hat = float(np.dot(x, s_sim[mask]) / max(float(np.dot(x, x)), 1e-12))
    mu_hat = math.tan(theta_slide) - a_hat / (g * math.cos(theta_slide))
    mu_err = abs(mu_hat - mu)

    diagnostics: list[str] = []
    if stick_creep_m > float(th["max_stick_creep_m"]):
        diagnostics.append(
            f"sub_critical_friction_creep: creep={stick_creep_m*1000:.2f}mm > {th['max_stick_creep_m']*1000:.1f}mm "
            "(solver friction cone over-regularized or impratio too soft)"
        )
    if slide_rmse_m > float(th["max_slide_rmse_m"]) or mu_err > float(th["max_effective_mu_error"]):
        diagnostics.append(
            f"kinetic_friction_mismatch: mu_effective={mu_hat:.4f} vs truth={mu:.4f} (rmse={slide_rmse_m*1000:.2f}mm); "
            "check friction combine mode or cone type (pyramidal vs elliptic)"
        )

    passed = len(diagnostics) == 0
    return {
        "id": spec["id"],
        "name": spec["name"],
        "zh_name": spec["zh_name"],
        "scope": "physical_accuracy_vs_analytical_truth",
        "related_dex_tasks": spec["related_dex_tasks"],
        "passed": passed,
        "metrics": {
            "critical_angle_truth_deg": round(math.degrees(math.atan(mu)), 4),
            "stick_creep_m": round(stick_creep_m, 6),
            "slide_accel_truth_m_s2": round(a_true, 6),
            "slide_accel_sim_m_s2": round(a_hat, 6),
            "slide_trajectory_rmse_m": round(slide_rmse_m, 6),
            "effective_mu_sim": round(mu_hat, 5),
            "effective_mu_abs_error": round(mu_err, 5),
        },
        "thresholds": th,
        "diagnostics": diagnostics,
    }


def _run_pinch_subcase(
    out_dir: Path,
    *,
    sim_backend: str,
    sim_dt: float,
    ctrl_dt: float,
    mu: float,
    kp: float,
    damping: float,
    squeeze_cmd_m: float,
    obj_mass_kg: float,
    gravity: float,
    duration_s: float,
    tag: str,
) -> dict[str, Any]:
    # Pads at y = +/-0.040 with half-width 0.010 touch object of half-width 0.030 at y = +/-0.030.
    # Tall bar half-height 0.26 m keeps full pad overlap throughout controlled slip window.
    xml = f"""<mujoco model="p_acc_02_{tag}">
  <option timestep="{sim_dt}" gravity="0 0 -{gravity}" integrator="implicitfast" cone="elliptic" iterations="100"/>
  <worldbody>
    <body name="pinch_rig" pos="0 0 0.55">
      <body name="pad_left" pos="0 0.040 0">
        <joint name="j_left" type="slide" axis="0 -1 0" range="-0.01 0.04" damping="{damping}"/>
        <geom name="pad_left_g" type="box" size="0.035 0.010 0.040" mass="0.15" friction="{mu} 0.005 0.0001"/>
      </body>
      <body name="pad_right" pos="0 -0.040 0">
        <joint name="j_right" type="slide" axis="0 1 0" range="-0.01 0.04" damping="{damping}"/>
        <geom name="pad_right_g" type="box" size="0.035 0.010 0.040" mass="0.15" friction="{mu} 0.005 0.0001"/>
      </body>
    </body>
    <body name="workpiece" pos="0 0 0.55">
      <joint name="workpiece_free" type="free"/>
      <geom name="workpiece_g" type="box" size="0.025 0.030 0.260" mass="{obj_mass_kg}" friction="{mu} 0.005 0.0001"/>
    </body>
  </worldbody>
  <actuator>
    <position name="act_left" joint="j_left" kp="{kp}"/>
    <position name="act_right" joint="j_right" kp="{kp}"/>
  </actuator>
</mujoco>
"""
    env, _rep, sha = _build_micro_env(
        out_dir / f"scene_{tag}.xml",
        xml,
        sim_backend=sim_backend,
        sim_dt=sim_dt,
        ctrl_dt=ctrl_dt,
        robot_root="pinch_rig",
        robot_joints=["j_left", "j_right"],
        robot_actuators=["act_left", "act_right"],
        robot_bodies=["pinch_rig", "pad_left", "pad_right"],
        object_root="workpiece",
        object_bodies=["workpiece"],
        timeout_s=duration_s + 1.0,
    )
    try:
        _reset_zero_counters(env)
        act = torch.full((2, 2), float(squeeze_cmd_m), device=env.device, dtype=torch.float32)
        z0 = float(
            env.scene.read_plan.body_tensor_view(env.scene["objects"], ("workpiece",))
            .pos_w[0, 0, 2]
            .item()
        )
        steps = int(round(duration_s / ctrl_dt))
        times = [0.0]
        z_drop = [0.0]
        vz_hist = [0.0]
        fn_realized = [kp * squeeze_cmd_m]
        for k in range(1, steps + 1):
            env.step(act)
            jv = env.scene.read_plan.joint_tensor_view(env.scene["robot"])
            bv = env.scene.read_plan.body_tensor_view(env.scene["objects"], ("workpiece",))
            q = jv.joint_pos[0].detach().cpu().numpy().astype(np.float64)
            z = float(bv.pos_w[0, 0, 2].item())
            vz = float(bv.lin_vel_w[0, 0, 2].item())
            fn = 0.5 * kp * ((squeeze_cmd_m - q[0]) + (squeeze_cmd_m - q[1]))
            times.append(k * ctrl_dt)
            z_drop.append(z0 - z)
            vz_hist.append(-vz)
            fn_realized.append(float(max(0.0, fn)))
        synchronize_backend(env)
        return {
            "scene_sha256": sha,
            "times_s": times,
            "downward_slip_m": z_drop,
            "downward_speed_m_s": vz_hist,
            "fn_realized_n": fn_realized,
        }
    finally:
        env.close()


def run_p_acc_02(spec: dict[str, Any], out_dir: Path, *, sim_backend: str) -> dict[str, Any]:
    p = spec["params"]
    th = spec["thresholds"]
    g = float(p["gravity_m_s2"])
    mu = float(p["mu"])
    kp = float(p["finger_kp_n_per_m"])
    squeeze = float(p["squeeze_cmd_m"])
    m_light = float(p["light_mass_kg"])
    m_heavy = float(p["heavy_mass_kg"])

    light = _run_pinch_subcase(
        out_dir,
        sim_backend=sim_backend,
        sim_dt=float(spec["sim_dt"]),
        ctrl_dt=float(spec["ctrl_dt"]),
        mu=mu,
        kp=kp,
        damping=float(p["finger_damping_ns_per_m"]),
        squeeze_cmd_m=squeeze,
        obj_mass_kg=m_light,
        gravity=g,
        duration_s=float(p["duration_s"]),
        tag="light_hold",
    )
    heavy = _run_pinch_subcase(
        out_dir,
        sim_backend=sim_backend,
        sim_dt=float(spec["sim_dt"]),
        ctrl_dt=float(spec["ctrl_dt"]),
        mu=mu,
        kp=kp,
        damping=float(p["finger_damping_ns_per_m"]),
        squeeze_cmd_m=squeeze,
        obj_mass_kg=m_heavy,
        gravity=g,
        duration_s=0.42,
        tag="heavy_slip",
    )

    t_l = np.asarray(light["times_s"], dtype=np.float64)
    z_l = np.asarray(light["downward_slip_m"], dtype=np.float64)
    idx_l0 = int(np.searchsorted(t_l, 0.12))
    light_post_clamp_slip_m = float( abs(z_l[-1] - z_l[idx_l0]) )

    t_h = np.asarray(heavy["times_s"], dtype=np.float64)
    v_h = np.asarray(heavy["downward_speed_m_s"], dtype=np.float64)
    fn_h = np.asarray(heavy["fn_realized_n"], dtype=np.float64)
    win = (t_h >= 0.10) & (t_h <= 0.34)
    # Linear regression on downward speed v(t) = v0 + a_down * t
    a_down_sim = float(np.polyfit(t_h[win], v_h[win], 1)[0])
    fn_mean = float(np.mean(fn_h[win]))
    ft_truth_n = 2.0 * mu * fn_mean
    ft_sim_n = m_heavy * (g - a_down_sim)
    pullout_rel_err = abs(ft_sim_n - ft_truth_n) / max(ft_truth_n, 1e-6)
    heavy_total_slip_m = float(heavy["downward_slip_m"][-1])

    diagnostics: list[str] = []
    if light_post_clamp_slip_m > float(th["max_light_hold_slip_m"]):
        diagnostics.append(
            f"pinch_grasp_premature_slip: sub-critical mass ({m_light}kg, mg={m_light*g:.2f}N < {ft_truth_n:.2f}N) "
            f"slipped {light_post_clamp_slip_m*1000:.2f}mm; explains G01-G06 / H01-H03 drop failures"
        )
    if heavy_total_slip_m < float(th["min_heavy_slip_m"]):
        diagnostics.append(
            f"pinch_grasp_over_sticky: super-critical mass ({m_heavy}kg, mg={m_heavy*g:.2f}N > {ft_truth_n:.2f}N) "
            f"only slipped {heavy_total_slip_m*1000:.2f}mm"
        )
    if pullout_rel_err > float(th["max_pullout_force_rel_error"]):
        diagnostics.append(
            f"tangential_pullout_force_error: F_t_sim={ft_sim_n:.3f}N vs 2*mu*F_n={ft_truth_n:.3f}N "
            f"(rel_err={pullout_rel_err*100:.1f}%)"
        )

    return {
        "id": spec["id"],
        "name": spec["name"],
        "zh_name": spec["zh_name"],
        "scope": "physical_accuracy_vs_analytical_truth",
        "related_dex_tasks": spec["related_dex_tasks"],
        "passed": len(diagnostics) == 0,
        "metrics": {
            "realized_normal_force_per_finger_n": round(fn_mean, 4),
            "pullout_capacity_truth_n": round(ft_truth_n, 4),
            "pullout_friction_sim_n": round(ft_sim_n, 4),
            "pullout_force_rel_error": round(pullout_rel_err, 5),
            "light_mass_post_clamp_slip_m": round(light_post_clamp_slip_m, 6),
            "heavy_mass_downward_accel_sim_m_s2": round(a_down_sim, 5),
            "heavy_mass_total_slip_m": round(heavy_total_slip_m, 5),
        },
        "thresholds": th,
        "diagnostics": diagnostics,
    }


def run_p_acc_03(spec: dict[str, Any], out_dir: Path, *, sim_backend: str) -> dict[str, Any]:
    p = spec["params"]
    th = spec["thresholds"]
    g = float(p["gravity_m_s2"])
    r = float(p["sphere_radius_m"])
    h0 = float(p["drop_clearance_m"])
    sim_dt = float(spec["sim_dt"])
    ctrl_dt = float(spec["ctrl_dt"])

    def _sphere_case(z_init: float, mass: float, dur: float, tag: str) -> dict[str, Any]:
        xml = f"""<mujoco model="p_acc_03_{tag}">
  <option timestep="{sim_dt}" gravity="0 0 -{g}" integrator="implicitfast" iterations="80"/>
  <worldbody>
    <body name="rig" pos="-0.5 0 0.5">
      <joint name="rig_j" type="slide" axis="0 0 1" damping="5.0"/>
      <geom name="rig_g" type="sphere" size="0.01" mass="0.05" contype="0" conaffinity="0"/>
    </body>
    <geom name="anvil" type="box" pos="0 0 -0.05" size="0.6 0.6 0.05" friction="0.5 0.005 0.0001"/>
    <body name="orb" pos="0 0 {z_init:.6f}">
      <joint name="orb_free" type="free"/>
      <geom name="orb_g" type="sphere" size="{r}" mass="{mass}" friction="0.5 0.005 0.0001"/>
    </body>
  </worldbody>
  <actuator>
    <position name="rig_act" joint="rig_j" kp="10.0"/>
  </actuator>
</mujoco>
"""
        env, _rep, sha = _build_micro_env(
            out_dir / f"scene_{tag}.xml",
            xml,
            sim_backend=sim_backend,
            sim_dt=sim_dt,
            ctrl_dt=ctrl_dt,
            robot_root="rig",
            robot_joints=["rig_j"],
            robot_actuators=["rig_act"],
            robot_bodies=["rig"],
            object_root="orb",
            object_bodies=["orb"],
            timeout_s=dur + 1.0,
        )
        try:
            _reset_zero_counters(env)
            zero_act = torch.zeros((2, 1), device=env.device)
            steps = int(round(dur / ctrl_dt))
            times = [0.0]
            zs = [
                float(
                    env.scene.read_plan.body_tensor_view(env.scene["objects"], ("orb",))
                    .pos_w[0, 0, 2]
                    .item()
                )
            ]
            for k in range(1, steps + 1):
                env.step(zero_act)
                bv = env.scene.read_plan.body_tensor_view(env.scene["objects"], ("orb",))
                times.append(k * ctrl_dt)
                zs.append(float(bv.pos_w[0, 0, 2].item()))
            synchronize_backend(env)
            return {"scene_sha256": sha, "times_s": times, "z_m": zs}
        finally:
            env.close()

    drop = _sphere_case(r + h0, float(p["drop_mass_kg"]), float(p["drop_duration_s"]), "freefall")
    stat = _sphere_case(r, float(p["static_heavy_mass_kg"]), float(p["static_duration_s"]), "static_eq")

    t_impact_truth = math.sqrt(2.0 * h0 / g)
    t_d = np.asarray(drop["times_s"], dtype=np.float64)
    z_d = np.asarray(drop["z_m"], dtype=np.float64)
    pre = t_d < (t_impact_truth - 0.010)
    z_true = (r + h0) - 0.5 * g * (t_d[pre] ** 2)
    freefall_rmse_m = float(np.sqrt(np.mean((z_d[pre] - z_true) ** 2)))

    post = t_d > (t_impact_truth + 0.020)
    max_rebound_clearance_m = float(max(0.0, float(np.max(z_d[post])) - r))
    restitution_ratio = max_rebound_clearance_m / max(h0, 1e-9)

    z_eq_final = float(np.mean(stat["z_m"][-25:]))
    static_penetration_m = max(0.0, r - z_eq_final)

    diagnostics: list[str] = []
    if freefall_rmse_m > float(th["max_freefall_rmse_m"]):
        diagnostics.append(
            f"ballistic_integration_drift: freefall_rmse={freefall_rmse_m*1000:.3f}mm > {th['max_freefall_rmse_m']*1000:.2f}mm "
            "(unexpected linear damping or gravity mismatch)"
        )
    if restitution_ratio > float(th["max_restitution_overshoot"]):
        diagnostics.append(
            f"active_contact_energy_injection: rebound_ratio={restitution_ratio:.3f} > 1.0 (unstable impact restitution)"
        )
    if static_penetration_m > float(th["max_static_penetration_m"]):
        diagnostics.append(
            f"excessive_static_penetration: delta_eq={static_penetration_m*1000:.3f}mm > {th['max_static_penetration_m']*1000:.2f}mm "
            "(contact impedance / solref too soft under 2kg load)"
        )

    return {
        "id": spec["id"],
        "name": spec["name"],
        "zh_name": spec["zh_name"],
        "scope": "physical_accuracy_vs_analytical_truth",
        "related_dex_tasks": spec["related_dex_tasks"],
        "passed": len(diagnostics) == 0,
        "metrics": {
            "impact_time_truth_s": round(t_impact_truth, 5),
            "freefall_trajectory_rmse_m": round(freefall_rmse_m, 6),
            "post_impact_max_rebound_m": round(max_rebound_clearance_m, 6),
            "effective_energy_rebound_ratio": round(restitution_ratio, 5),
            "heavy_load_static_penetration_m": round(static_penetration_m, 6),
        },
        "thresholds": th,
        "diagnostics": diagnostics,
    }


def run_p_acc_04(spec: dict[str, Any], out_dir: Path, *, sim_backend: str) -> dict[str, Any]:
    p = spec["params"]
    th = spec["thresholds"]
    sim_dt = float(spec["sim_dt"])
    ctrl_dt = float(spec["ctrl_dt"])
    inertia = float(p["inertia_kg_m2"])
    kp = float(p["kp_nm_per_rad"])
    b_visc = float(p["damping_nms_per_rad"])
    q_cmd = float(p["step_cmd_rad"])

    def _run_hinge(damping_val: float, frictionloss_val: float, cmds: list[tuple[float, float]], tag: str):
        total_s = sum(d for d, _ in cmds)
        xml = f"""<mujoco model="p_acc_04_{tag}">
  <option timestep="{sim_dt}" gravity="0 0 -9.81" integrator="implicitfast" iterations="80"/>
  <worldbody>
    <body name="rotor" pos="0 0 0.30">
      <inertial pos="0 0 0" mass="1.0" diaginertia="{inertia} {inertia} {inertia}"/>
      <joint name="rotor_hinge" type="hinge" axis="0 0 1" damping="{damping_val}" frictionloss="{frictionloss_val}"/>
      <geom name="rotor_vis" type="cylinder" size="0.06 0.01" mass="0.0" contype="0" conaffinity="0"/>
    </body>
    <body name="marker_obj" pos="0.4 0 0.05">
      <geom name="marker_g" type="sphere" size="0.02" mass="0.1"/>
    </body>
  </worldbody>
  <actuator>
    <position name="rotor_act" joint="rotor_hinge" kp="{kp}"/>
  </actuator>
</mujoco>
"""
        env, _rep, sha = _build_micro_env(
            out_dir / f"scene_{tag}.xml",
            xml,
            sim_backend=sim_backend,
            sim_dt=sim_dt,
            ctrl_dt=ctrl_dt,
            robot_root="rotor",
            robot_joints=["rotor_hinge"],
            robot_actuators=["rotor_act"],
            robot_bodies=["rotor"],
            object_root="marker_obj",
            object_bodies=["marker_obj"],
            timeout_s=total_s + 1.0,
        )
        try:
            _reset_zero_counters(env)
            times = [0.0]
            qs = [
                float(
                    env.scene.read_plan.joint_tensor_view(env.scene["robot"])
                    .joint_pos[0, 0]
                    .item()
                )
            ]
            t_cur = 0.0
            for phase_dur, target_q in cmds:
                act = torch.full((2, 1), float(target_q), device=env.device, dtype=torch.float32)
                n_steps = int(round(phase_dur / ctrl_dt))
                for _ in range(n_steps):
                    env.step(act)
                    jv = env.scene.read_plan.joint_tensor_view(env.scene["robot"])
                    t_cur += ctrl_dt
                    times.append(round(t_cur, 6))
                    qs.append(float(jv.joint_pos[0, 0].item()))
            synchronize_backend(env)
            return {"scene_sha256": sha, "times_s": times, "q_rad": qs}
        finally:
            env.close()

    # Case A: Linear 2nd-order underdamped step response I*q'' + b*q' + kp*q = kp*q_cmd
    damped = _run_hinge(b_visc, 0.0, [(float(p["damped_duration_s"]), q_cmd)], "viscous_ode")
    wn = math.sqrt(kp / inertia)
    zeta = b_visc / (2.0 * math.sqrt(kp * inertia))
    wd = wn * math.sqrt(max(1e-9, 1.0 - zeta * zeta))
    t_arr = np.asarray(damped["times_s"], dtype=np.float64)
    q_sim = np.asarray(damped["q_rad"], dtype=np.float64)
    q_true = q_cmd * (
        1.0
        - np.exp(-zeta * wn * t_arr)
        * (np.cos(wd * t_arr) + (zeta / math.sqrt(1.0 - zeta * zeta)) * np.sin(wd * t_arr))
    )
    ode_rmse_rad = float(np.sqrt(np.mean((q_sim - q_true) ** 2)))

    # Case B: Dry Coulomb frictionloss deadband truth
    tau_f = float(p["dry_frictionloss_nm"])
    sub_cmd = float(p["sub_deadband_cmd_rad"])
    sup_cmd = float(p["super_deadband_cmd_rad"])
    phase_s = float(p["deadband_phase_s"])
    dry = _run_hinge(
        float(p["dry_damping_nms_per_rad"]),
        tau_f,
        [(phase_s, sub_cmd), (phase_s + 0.30, sup_cmd)],
        "dry_frictionloss",
    )
    n_phase1 = int(round(phase_s / ctrl_dt))
    sub_deadband_q = float(abs(dry["q_rad"][n_phase1]))
    final_dry_q = float(dry["q_rad"][-1])
    expected_lower_edge = sup_cmd - tau_f / kp
    super_deadband_err = abs(final_dry_q - expected_lower_edge)

    diagnostics: list[str] = []
    if ode_rmse_rad > float(th["max_damped_ode_rmse_rad"]):
        diagnostics.append(
            f"hinge_viscous_ode_mismatch: rmse={ode_rmse_rad:.4f}rad > {th['max_damped_ode_rmse_rad']}rad "
            "(check joint damping, armature, or position kp import)"
        )
    if sub_deadband_q > float(th["max_sub_deadband_creep_rad"]):
        diagnostics.append(
            f"hinge_frictionloss_ignored_or_soft: torque={kp*sub_cmd:.2f}Nm < frictionloss={tau_f:.2f}Nm "
            f"moved {sub_deadband_q:.4f}rad (expected 0.0rad; affects R01-R03 mechanism latches/valves)"
        )
    if super_deadband_err > float(th["max_super_deadband_band_err_rad"]):
        diagnostics.append(
            f"hinge_dry_equilibrium_offset: q_final={final_dry_q:.4f}rad vs truth={expected_lower_edge:.4f}rad"
        )

    return {
        "id": spec["id"],
        "name": spec["name"],
        "zh_name": spec["zh_name"],
        "scope": "physical_accuracy_vs_analytical_truth",
        "related_dex_tasks": spec["related_dex_tasks"],
        "passed": len(diagnostics) == 0,
        "metrics": {
            "natural_freq_rad_s": round(wn, 4),
            "damping_ratio_zeta": round(zeta, 4),
            "viscous_step_ode_rmse_rad": round(ode_rmse_rad, 6),
            "sub_deadband_creep_rad": round(sub_deadband_q, 6),
            "super_deadband_equilibrium_truth_rad": round(expected_lower_edge, 5),
            "super_deadband_equilibrium_sim_rad": round(final_dry_q, 5),
            "super_deadband_abs_error_rad": round(super_deadband_err, 6),
        },
        "thresholds": th,
        "diagnostics": diagnostics,
    }


def _run_peg_case(
    out_dir: Path,
    *,
    sim_backend: str,
    sim_dt: float,
    ctrl_dt: float,
    gravity: float,
    hole_width: float,
    peg_width: float,
    peg_length: float,
    peg_mass: float,
    floor_z: float,
    rim_z: float,
    lateral_offset_m: float,
    duration_s: float,
    tag: str,
) -> dict[str, Any]:
    wall_half_thick = 0.020
    wall_center_xy = 0.5 * hole_width + wall_half_thick
    wall_half_h = 0.5 * (rim_z - floor_z)
    wall_z = 0.5 * (rim_z + floor_z)
    peg_half_w = 0.5 * peg_width
    peg_half_l = 0.5 * peg_length
    peg_z0 = rim_z + 0.002 + peg_half_l

    xml = f"""<mujoco model="p_acc_05_{tag}">
  <option timestep="{sim_dt}" gravity="0 0 -{gravity}" integrator="implicitfast" iterations="100"/>
  <worldbody>
    <body name="rig" pos="-0.4 0 0.4">
      <joint name="rig_j" type="slide" axis="0 0 1" damping="5.0"/>
      <geom name="rig_g" type="sphere" size="0.01" mass="0.05" contype="0" conaffinity="0"/>
    </body>
    <body name="socket" pos="0 0 0">
      <geom name="socket_floor" type="box" pos="0 0 {0.5*floor_z:.6f}" size="0.08 0.08 {0.5*floor_z:.6f}" friction="0.12 0.002 0.0001"/>
      <geom name="wall_px" type="box" pos="{wall_center_xy:.6f} 0 {wall_z:.6f}" size="{wall_half_thick:.6f} 0.06 {wall_half_h:.6f}" friction="0.12 0.002 0.0001"/>
      <geom name="wall_nx" type="box" pos="-{wall_center_xy:.6f} 0 {wall_z:.6f}" size="{wall_half_thick:.6f} 0.06 {wall_half_h:.6f}" friction="0.12 0.002 0.0001"/>
      <geom name="wall_py" type="box" pos="0 {wall_center_xy:.6f} {wall_z:.6f}" size="{0.5*hole_width:.6f} {wall_half_thick:.6f} {wall_half_h:.6f}" friction="0.12 0.002 0.0001"/>
      <geom name="wall_ny" type="box" pos="0 -{wall_center_xy:.6f} {wall_z:.6f}" size="{0.5*hole_width:.6f} {wall_half_thick:.6f} {wall_half_h:.6f}" friction="0.12 0.002 0.0001"/>
    </body>
    <body name="peg" pos="{lateral_offset_m:.6f} 0 {peg_z0:.6f}">
      <joint name="peg_free" type="free"/>
      <geom name="peg_g" type="box" size="{peg_half_w:.6f} {peg_half_w:.6f} {peg_half_l:.6f}" mass="{peg_mass}" friction="0.12 0.002 0.0001"/>
    </body>
  </worldbody>
  <actuator>
    <position name="rig_act" joint="rig_j" kp="10.0"/>
  </actuator>
</mujoco>
"""
    env, _rep, sha = _build_micro_env(
        out_dir / f"scene_{tag}.xml",
        xml,
        sim_backend=sim_backend,
        sim_dt=sim_dt,
        ctrl_dt=ctrl_dt,
        robot_root="rig",
        robot_joints=["rig_j"],
        robot_actuators=["rig_act"],
        robot_bodies=["rig"],
        object_root="peg",
        object_bodies=["peg"],
        timeout_s=duration_s + 1.0,
    )
    try:
        _reset_zero_counters(env)
        zero_act = torch.zeros((2, 1), device=env.device)
        steps = int(round(duration_s / ctrl_dt))
        min_bot_z = peg_z0 - peg_half_l
        for _ in range(steps):
            env.step(zero_act)
            bv = env.scene.read_plan.body_tensor_view(env.scene["objects"], ("peg",))
            z_center = float(bv.pos_w[0, 0, 2].item())
            min_bot_z = min(min_bot_z, z_center - peg_half_l)
        bv_final = env.scene.read_plan.body_tensor_view(env.scene["objects"], ("peg",))
        z_final_bot = float(bv_final.pos_w[0, 0, 2].item()) - peg_half_l
        synchronize_backend(env)
        return {
            "scene_sha256": sha,
            "final_bottom_z_m": z_final_bot,
            "min_bottom_z_m": min_bot_z,
            "insertion_depth_m": max(0.0, rim_z - z_final_bot),
        }
    finally:
        env.close()


def run_p_acc_05(spec: dict[str, Any], out_dir: Path, *, sim_backend: str) -> dict[str, Any]:
    p = spec["params"]
    th = spec["thresholds"]
    floor_z = float(p["socket_floor_z_m"])
    rim_z = float(p["socket_rim_z_m"])
    common = dict(
        sim_backend=sim_backend,
        sim_dt=float(spec["sim_dt"]),
        ctrl_dt=float(spec["ctrl_dt"]),
        gravity=float(p["gravity_m_s2"]),
        hole_width=float(p["hole_width_m"]),
        peg_length=float(p["peg_length_m"]),
        peg_mass=float(p["peg_mass_kg"]),
        floor_z=floor_z,
        rim_z=rim_z,
        duration_s=float(p["duration_s"]),
    )
    c_1mm = _run_peg_case(
        out_dir,
        peg_width=float(p["clearance_1mm_peg_width_m"]),
        lateral_offset_m=0.0003,
        tag="clearance_1mm",
        **common,
    )
    c_0p2mm = _run_peg_case(
        out_dir,
        peg_width=float(p["clearance_0p2mm_peg_width_m"]),
        lateral_offset_m=0.00005,
        tag="clearance_0p2mm",
        **common,
    )
    c_over = _run_peg_case(
        out_dir,
        peg_width=float(p["oversize_peg_width_m"]),
        lateral_offset_m=0.0,
        tag="oversize_blocked",
        **common,
    )

    steady_floor_pen_m = max(
        0.0,
        floor_z - min(c_1mm["final_bottom_z_m"], c_0p2mm["final_bottom_z_m"]),
    )
    peak_impact_comp_m = max(
        0.0,
        floor_z - min(c_1mm["min_bottom_z_m"], c_0p2mm["min_bottom_z_m"]),
    )
    tunneled_through_floor = min(c_1mm["min_bottom_z_m"], c_0p2mm["min_bottom_z_m"]) < 0.0
    oversize_sink_m = max(0.0, rim_z - c_over["min_bottom_z_m"])

    diagnostics: list[str] = []
    if c_1mm["insertion_depth_m"] < float(th["min_1mm_insertion_depth_m"]):
        diagnostics.append(
            f"clearance_1mm_jammed: depth={c_1mm['insertion_depth_m']*1000:.2f}mm < 55mm "
            "(severe collision margin bloat > 1.0mm; blocks I01-I03)"
        )
    if c_0p2mm["insertion_depth_m"] < float(th["min_0p2mm_insertion_depth_m"]):
        diagnostics.append(
            f"sub_mm_clearance_0p2mm_jammed: depth={c_0p2mm['insertion_depth_m']*1000:.2f}mm < 55mm "
            "(solver contact thickness/margin > 0.2mm jams tight I01-I03 insertions)"
        )
    if tunneled_through_floor or peak_impact_comp_m > float(th["max_impact_floor_compression_m"]):
        diagnostics.append(
            f"socket_floor_tunneling_or_punchthrough: peak_compression={peak_impact_comp_m*1000:.2f}mm "
            f"(tunneled={tunneled_through_floor}) against 10mm bottom plate"
        )
    if steady_floor_pen_m > float(th["max_steady_floor_penetration_m"]):
        diagnostics.append(
            f"socket_floor_steady_penetration: {steady_floor_pen_m*1000:.2f}mm > {th['max_steady_floor_penetration_m']*1000:.1f}mm"
        )
    if oversize_sink_m > float(th["max_oversize_rim_sink_m"]):
        diagnostics.append(
            f"oversize_peg_tunneled_into_rim: sank {oversize_sink_m*1000:.2f}mm below rim"
        )

    return {
        "id": spec["id"],
        "name": spec["name"],
        "zh_name": spec["zh_name"],
        "scope": "physical_accuracy_vs_analytical_truth",
        "related_dex_tasks": spec["related_dex_tasks"],
        "passed": len(diagnostics) == 0,
        "metrics": {
            "target_full_insertion_depth_m": round(rim_z - floor_z, 5),
            "clearance_1mm_insertion_depth_m": round(c_1mm["insertion_depth_m"], 6),
            "clearance_0p2mm_insertion_depth_m": round(c_0p2mm["insertion_depth_m"], 6),
            "steady_floor_penetration_m": round(steady_floor_pen_m, 6),
            "peak_impact_floor_compression_m": round(peak_impact_comp_m, 6),
            "tunneled_through_floor": bool(tunneled_through_floor),
            "oversize_rim_sink_m": round(oversize_sink_m, 6),
        },
        "thresholds": th,
        "diagnostics": diagnostics,
    }


_RUNNERS = {
    "P_ACC_01": run_p_acc_01,
    "P_ACC_02": run_p_acc_02,
    "P_ACC_03": run_p_acc_03,
    "P_ACC_04": run_p_acc_04,
    "P_ACC_05": run_p_acc_05,
}


def run_accuracy_suite(
    output_dir: Path,
    *,
    sim_backend: str = "mujoco",
    case_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Execute analytical ground-truth micro-benchmarks on ``sim_backend``."""
    profiles = load_accuracy_profiles()
    selected = sorted(profiles) if not case_ids or case_ids == ["all"] else list(case_ids)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    for cid in selected:
        if cid not in _RUNNERS:
            raise ValueError(f"Unknown accuracy micro-benchmark {cid!r}; known: {sorted(_RUNNERS)}")
        case_out = output_dir / cid
        case_out.mkdir(parents=True, exist_ok=True)
        res = _RUNNERS[cid](profiles[cid], case_out, sim_backend=sim_backend)
        (case_out / "result.json").write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        results.append(res)

    passed_count = sum(1 for r in results if r["passed"])
    summary = {
        "pillar": "physical_accuracy",
        "scope": "physical_accuracy_vs_analytical_truth",
        "sim_backend": sim_backend,
        "total_cases": len(results),
        "passed_cases": passed_count,
        "pass_rate": round(passed_count / max(len(results), 1), 4),
        "wall_time_s": round(time.perf_counter() - t0, 3),
        "cases": results,
    }
    (output_dir / "accuracy_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim", choices=SUPPORTED_PHYSICS_BACKENDS, default="mujoco")
    parser.add_argument("--case", default="all", help="Comma-separated IDs (e.g. P_ACC_01,P_ACC_04) or 'all'")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = ["all"] if args.case == "all" else [c.strip() for c in args.case.split(",") if c.strip()]
    summary = run_accuracy_suite(args.output, sim_backend=args.sim, case_ids=cases)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
