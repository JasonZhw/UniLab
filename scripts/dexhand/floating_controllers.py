"""Pluggable-kinematics controllers for floating dexterous hand benchmark tasks.

Every controller depends strictly on :class:`dexbench.kinematics.KinematicsBackend`
(e.g. ``mujoco_dls``, ``pinocchio``, ``mink``) and outputs joint-position offset
actions ``(q_target - q_home)`` without mutating ``SimBackend`` state buffers.
"""

from __future__ import annotations

import math
from typing import Any

import mujoco
import numpy as np

from scripts.dexhand.kinematics import KinematicsBackend
from scripts.dexhand.floating_signals import quat_geodesic_rad, quat_to_rotmat


def _smoothstep(u: float) -> float:
    x = float(np.clip(u, 0.0, 1.0))
    return x * x * (3.0 - 2.0 * x)


class FloatingGraspIKController:
    """Configurable top/side/pinch grasp controller for G01-G06."""

    PHASES = ("settle", "pregrasp", "descend", "close", "lift", "hold")

    def __init__(
        self,
        kinematics: KinematicsBackend,
        robot_meta: dict[str, Any],
        q_home_batch: np.ndarray,
        object_pose_w: np.ndarray,
        spec: dict[str, Any],
        scene_receipt: dict[str, Any],
    ) -> None:
        self.kin = kinematics
        self.robot = robot_meta
        self.home = np.asarray(q_home_batch, dtype=np.float64).copy()
        kind = robot_meta["kind"]
        plan_cfg = spec["grasp_plan"]

        self.durations = np.array([float(plan_cfg["phases_s"][p]) for p in self.PHASES])
        self.ends = np.cumsum(self.durations)
        self.total_duration_s = float(self.ends[-1])

        grasp_quat = np.asarray(
            plan_cfg.get("grasp_quat_wxyz", [0.0, 1.0, 0.0, 0.0]), dtype=np.float64
        )
        grasp_quat /= np.linalg.norm(grasp_quat)

        obj_origin = np.asarray(object_pose_w[0, :3], dtype=np.float64)
        ref_z = float(
            plan_cfg.get(
                "target_local_z_m",
                scene_receipt["extra"].get("object_center_z_local_m", 0.035),
            )
        )
        anchor = np.array([obj_origin[0], obj_origin[1], obj_origin[2] + ref_z], dtype=np.float64)
        anchor += np.asarray(plan_cfg.get("target_xy_shift_m", [0.0, 0.0, 0.0]), dtype=np.float64)

        raw_off = plan_cfg["grasp_palm_offset_m"]
        palm_offset = np.asarray(
            raw_off[kind] if isinstance(raw_off, dict) else raw_off, dtype=np.float64
        )
        approach_delta = np.asarray(
            plan_cfg.get("pregrasp_delta_m", [0.0, 0.0, 0.09]), dtype=np.float64
        )
        lift_dz = float(plan_cfg.get("lift_delta_z_m", 0.10))

        p_pre = anchor + palm_offset + approach_delta
        p_grasp = anchor + palm_offset
        p_lift = p_grasp + np.array([0.0, 0.0, lift_dz])

        q0 = self.home[0].copy()
        ik_pre = self.kin.solve_wrist_pose(q0, "right", p_pre, grasp_quat)
        ik_grasp = self.kin.solve_wrist_pose(ik_pre.joint_positions, "right", p_grasp, grasp_quat)
        ik_lift = self.kin.solve_wrist_pose(ik_grasp.joint_positions, "right", p_lift, grasp_quat)

        raw_scale = plan_cfg.get("closure_scale", 1.0)
        closure_scale = float(raw_scale[kind] if isinstance(raw_scale, dict) else raw_scale)
        active_fingers = set(
            plan_cfg.get("active_fingers", ["thumb", "index", "middle", "ring", "little"])
        )

        jnames = list(self.kin.joint_names)
        q_open_grasp = ik_grasp.joint_positions.copy()
        if "pre_open_scale" in plan_cfg:
            pre_s = float(plan_cfg["pre_open_scale"])
            for jn, val in robot_meta["grasp_closure_rad"]["right"].items():
                idx = jnames.index(jn)
                q_open_grasp[idx] = np.clip(
                    val * pre_s, self.kin.lower_limits[idx], self.kin.upper_limits[idx]
                )

        q_closed_grasp = ik_grasp.joint_positions.copy()
        finger_Map = {
            "thumb": ("thumb", "thj"),
            "index": ("index", "ffj"),
            "middle": ("middle", "mfj"),
            "ring": ("ring", "rfj"),
            "little": ("pinky", "lfj"),
        }
        allowed_tokens = tuple(tok for f in active_fingers for tok in finger_Map.get(f, (f,)))
        for jn, val in robot_meta["grasp_closure_rad"]["right"].items():
            idx = jnames.index(jn)
            if any(tok in jn.lower() for tok in allowed_tokens):
                q_closed_grasp[idx] = np.clip(
                    val * closure_scale, self.kin.lower_limits[idx], self.kin.upper_limits[idx]
                )

        # Optional Cartesian fingertip pinch refinement (e.g. G06 stem pinch)
        pinch_mode = plan_cfg.get("pinch_to_anchor", False)
        ik_finger_residuals: dict[str, float] = {}
        if pinch_mode:
            pinch_fingers = [
                f for f in ("thumb", "index", "middle") if f in robot_meta["hands"]["right"]["tip_sites"] and f in active_fingers
            ]
            pinch_targets = {
                f: anchor + np.array([0.004 if f != "thumb" else -0.004, 0.003 if f == "thumb" else -0.003, 0.0])
                for f in pinch_fingers
            }
            ik_f = self.kin.solve_fingertip_targets(
                q_closed_grasp,
                "right",
                pinch_targets,
                freeze_wrist=True,
                posture_ref=q_closed_grasp,
                posture_weight=0.10,
            )
            q_closed_grasp = ik_f.joint_positions.copy()
            for wn in robot_meta["wrist_joint_names"]["right"]:
                w_idx = jnames.index(wn)
                q_closed_grasp[w_idx] = ik_grasp.joint_positions[w_idx]
            ik_finger_residuals = ik_f.residuals
        else:
            sites_closed = self.kin.forward_sites(
                q_closed_grasp, list(robot_meta["hands"]["right"]["tip_sites"].values())
            )
            ik_f = self.kin.solve_fingertip_targets(
                ik_grasp.joint_positions,
                "right",
                {fl: sites_closed[sn][0] for fl, sn in robot_meta["hands"]["right"]["tip_sites"].items()},
                freeze_wrist=True,
                posture_ref=q_closed_grasp,
                posture_weight=0.25,
            )
            ik_finger_residuals = ik_f.residuals

        q_pre_wp = q_open_grasp.copy()
        for wn in robot_meta["wrist_joint_names"]["right"]:
            w_idx = jnames.index(wn)
            q_pre_wp[w_idx] = ik_pre.joint_positions[w_idx]

        q_closed_lift = q_closed_grasp.copy()
        for wn in robot_meta["wrist_joint_names"]["right"]:
            w_idx = jnames.index(wn)
            q_closed_lift[w_idx] = ik_lift.joint_positions[w_idx]

        self.waypoints = [
            q0,
            q_pre_wp,
            q_open_grasp,
            q_closed_grasp,
            q_closed_lift,
            q_closed_lift,
        ]
        self.report = {
            "controller": "floating_grasp_ik",
            "kinematics_backend": self.kin.name,
            "wrist_pregrasp_converged": ik_pre.converged,
            "wrist_grasp_converged": ik_grasp.converged,
            "wrist_lift_converged": ik_lift.converged,
            "finger_ik_residuals": ik_finger_residuals,
        }

    def action(self, time_s: float, _state: dict[str, Any] | None = None) -> tuple[np.ndarray, str]:
        idx = min(int(np.searchsorted(self.ends, time_s, side="right")), len(self.PHASES) - 1)
        t_start = 0.0 if idx == 0 else float(self.ends[idx - 1])
        smooth = _smoothstep((time_s - t_start) / self.durations[idx])
        q_prev = self.home[0] if idx == 0 else self.waypoints[idx - 1]
        q_target = q_prev + smooth * (self.waypoints[idx] - q_prev)
        act = np.zeros_like(self.home, dtype=np.float32)
        act[0] = (q_target - self.home[0]).astype(np.float32)
        return act, self.PHASES[idx]


class FloatingInHandReorientController:
    """Closed-loop in-hand reorientation controller for H01 (Block), H02 (Pen), and H03 (Egg).

    Strictly locks all 6 wrist DOFs (``freeze_wrist=True``) and drives fingertip
    trajectories via :meth:`KinematicsBackend.solve_fingertip_targets`.
    """

    def __init__(
        self,
        task_id: str,
        kinematics: KinematicsBackend,
        robot_meta: dict[str, Any],
        q_home_batch: np.ndarray,
        spec: dict[str, Any],
        scene_receipt: dict[str, Any],
    ) -> None:
        self.task_id = task_id
        self.kin = kinematics
        self.robot = robot_meta
        self.home = np.asarray(q_home_batch, dtype=np.float64).copy()
        plan = spec["in_hand_plan"]
        self.duration_s = float(plan["duration_s"])
        self.gait_cycles = int(plan["gait_cycles"])
        self.extra = scene_receipt["extra"]

        jnames = list(self.kin.joint_names)
        self.wrist_indices = [jnames.index(n) for n in robot_meta["wrist_joint_names"]["right"]]

        raw_scale = plan["cradle_closure_scale"]
        scale = float(raw_scale[robot_meta["kind"]] if isinstance(raw_scale, dict) else raw_scale)
        self.q_cradle = self.home[0].copy()
        for jn, val in robot_meta["grasp_closure_rad"]["right"].items():
            idx = jnames.index(jn)
            self.q_cradle[idx] = np.clip(
                val * scale, self.kin.lower_limits[idx], self.kin.upper_limits[idx]
            )
        self.q_current = self.q_cradle.copy()
        self.ik_calls = 0
        self.last_residuals: dict[str, float] = {}

    @property
    def report(self) -> dict[str, Any]:
        return {
            "controller": f"in_hand_{self.task_id.lower()}_ik",
            "kinematics_backend": self.kin.name,
            "freeze_wrist_enforced": True,
            "ik_calls": self.ik_calls,
            "last_residuals": self.last_residuals,
        }

    def action(self, time_s: float, state: dict[str, Any] | None = None) -> tuple[np.ndarray, str]:
        act = np.zeros_like(self.home, dtype=np.float32)
        if time_s < 0.24 or state is None:
            alpha = min(1.0, time_s / 0.24)
            q_cmd = self.home[0] + alpha * (self.q_cradle - self.home[0])
            q_cmd[self.wrist_indices] = self.home[0, self.wrist_indices]
            act[0] = (q_cmd - self.home[0]).astype(np.float32)
            return act, "cradle_settle"

        obj_pos = np.asarray(state["body_pos_w"][0, 0], dtype=np.float64)
        obj_quat = np.asarray(state["body_quat_w"][0, 0], dtype=np.float64)

        if self.task_id == "H02":
            goal_ax = np.asarray(self.extra["goal_axis_w"], dtype=np.float64)
            cur_ax = quat_to_rotmat(obj_quat)[:, 2]
            axis_dot = float(np.clip(np.dot(cur_ax, goal_ax), -1.0, 1.0))
            if axis_dot > 0.962:
                q_cmd = self.q_current.copy()
                q_cmd[self.wrist_indices] = self.home[0, self.wrist_indices]
                act[0] = (q_cmd - self.home[0]).astype(np.float32)
                return act, "in_hand_hold"
            cross_z = float(np.cross(cur_ax, goal_ax)[2])
            yaw_sign = 1.0 if cross_z >= 0.0 else -1.0
            ang_err = math.acos(max(-1.0, min(1.0, axis_dot)))
            gain = min(1.0, ang_err / 0.25)
            r_contact = 0.036
            sweep_amp = 0.020
        else:
            goal_quat = np.asarray(self.extra["goal_quat_wxyz"], dtype=np.float64)
            rot_err = quat_geodesic_rad(obj_quat, goal_quat)
            if rot_err < 0.092:
                q_cmd = self.q_current.copy()
                q_cmd[self.wrist_indices] = self.home[0, self.wrist_indices]
                act[0] = (q_cmd - self.home[0]).astype(np.float32)
                return act, "in_hand_hold"
            cq = obj_quat / max(np.linalg.norm(obj_quat), 1e-12)
            gq = goal_quat / max(np.linalg.norm(goal_quat), 1e-12)
            if np.dot(cq, gq) < 0.0:
                cq = -cq
            rv = np.zeros(3, dtype=np.float64)
            mujoco.mju_subQuat(rv, gq, cq)
            rw = quat_to_rotmat(cq) @ rv
            yaw_sign = 1.0 if rw[2] >= 0.0 else -1.0
            gain = min(1.0, rot_err / 0.25)
            r_contact = 0.023 if self.task_id == "H01" else 0.027
            sweep_amp = 0.0162 if self.task_id == "H01" else 0.019

        phase_u = ((time_s - 0.24) / max(self.duration_s - 0.24, 0.2)) * self.gait_cycles
        frac = phase_u - math.floor(phase_u)
        if frac < 0.65:
            s = (frac / 0.65) * 2.0 - 1.0
            radial = r_contact
            z_off = 0.002
            stage = "finger_pivot_stroke"
        else:
            u_ret = (frac - 0.65) / 0.35
            s = 1.0 - 2.0 * u_ret
            radial = r_contact + 0.014
            z_off = 0.012
            stage = "finger_gait_reposition"

        if self.task_id == "H02":
            # Pen lies along Y; push -Y end from -X->+X*yaw_sign with thumb and +Y end oppositely with ring
            if frac < 0.65:
                p_x = (-0.022 + 0.032 * (frac / 0.65)) * yaw_sign
                zf = 0.000
            else:
                p_x = (0.010 - 0.032 * ((frac - 0.65) / 0.35)) * yaw_sign
                zf = 0.018
            finger_targets: dict[str, np.ndarray] = {
                "thumb": obj_pos + np.array([p_x, -0.042, zf]),
                "index": obj_pos + np.array([0.024, -0.015, 0.004]),
                "middle": obj_pos + np.array([0.024, 0.010, 0.004]),
            }
            if "ring" in self.robot["hands"]["right"]["tip_sites"]:
                finger_targets["ring"] = obj_pos + np.array([-p_x, 0.038, zf])
        else:
            sweep = sweep_amp * gain * yaw_sign * s
            x_extra = 0.0 if self.task_id == "H01" else 0.0
            finger_targets = {
                "thumb": obj_pos + np.array([sweep, -radial, z_off]),
                "index": obj_pos + np.array([radial + x_extra, sweep, z_off]),
                "middle": obj_pos + np.array([radial * 0.92 + x_extra, sweep - 0.008, z_off + 0.004]),
            }
            if "ring" in self.robot["hands"]["right"]["tip_sites"]:
                r_rad = (radial + 0.002) if frac >= 0.65 else (radial + 0.010)
                finger_targets["ring"] = obj_pos + np.array([0.012, r_rad, 0.002])

        ik_res = self.kin.solve_fingertip_targets(
            self.q_current,
            "right",
            finger_targets,
            freeze_wrist=True,
            posture_ref=self.q_cradle,
            posture_weight=0.06,
            max_iters=45,
        )
        self.ik_calls += 1
        self.last_residuals = ik_res.residuals
        self.q_current = ik_res.joint_positions.copy()
        self.q_current[self.wrist_indices] = self.home[0, self.wrist_indices]
        act[0] = (self.q_current - self.home[0]).astype(np.float32)
        return act, stage


class FloatingPushSlideController:
    """Floating-hand strike/slide controller for P02 (Fetch Slide puck to goal)."""

    def __init__(
        self,
        kinematics: KinematicsBackend,
        robot_meta: dict[str, Any],
        q_home_batch: np.ndarray,
        spec: dict[str, Any],
        scene_receipt: dict[str, Any],
    ) -> None:
        self.kin = kinematics
        self.robot = robot_meta
        self.home = np.asarray(q_home_batch, dtype=np.float64).copy()
        s_cfg = spec["slide"]
        self.duration_s = float(s_cfg.get("duration_s", 2.6))

        top = float(s_cfg["table_top_m"])
        px, py = s_cfg["puck_xy_m"]
        gx, gy = s_cfg["goal_xy_m"]
        palm_down = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)

        # Form a compact curled push posture so rigid finger backs push the puck cleanly
        jnames = list(self.kin.joint_names)
        q_fist = self.home[0].copy()
        for jn, val in robot_meta["grasp_closure_rad"]["right"].items():
            idx = jnames.index(jn)
            q_fist[idx] = np.clip(0.85 * val, self.kin.lower_limits[idx], self.kin.upper_limits[idx])

        z_push = top + 0.068
        p_behind = np.array([px - 0.10, py, z_push])
        # Push smoothly right up to goal - 0.065 m so puck coasts & stops on goal!
        stop_x = float(s_cfg.get("push_stop_x_m", gx - 0.068))
        p_push_end = np.array([stop_x, gy, z_push])
        p_retract = np.array([stop_x - 0.04, gy, z_push + 0.08])

        ik_behind = self.kin.solve_wrist_pose(q_fist, "right", p_behind, palm_down)
        ik_push = self.kin.solve_wrist_pose(ik_behind.joint_positions, "right", p_push_end, palm_down)
        ik_ret = self.kin.solve_wrist_pose(ik_push.joint_positions, "right", p_retract, palm_down)

        self.phases = ("fist", "descend_behind", "push_stroke", "retract_and_coast")
        self.durations = np.array([0.25, 0.45, 0.85, max(0.5, self.duration_s - 1.55)])
        self.ends = np.cumsum(self.durations)
        self.waypoints = [q_fist, ik_behind.joint_positions, ik_push.joint_positions, ik_ret.joint_positions]
        self.report = {
            "controller": "floating_push_slide_ik",
            "kinematics_backend": self.kin.name,
            "ik_converged": bool(ik_behind.converged and ik_push.converged),
        }

    def action(self, time_s: float, _state: dict[str, Any] | None = None) -> tuple[np.ndarray, str]:
        idx = min(int(np.searchsorted(self.ends, time_s, side="right")), len(self.phases) - 1)
        t_start = 0.0 if idx == 0 else float(self.ends[idx - 1])
        smooth = _smoothstep((time_s - t_start) / self.durations[idx])
        q_prev = self.home[0] if idx == 0 else self.waypoints[idx - 1]
        q_target = q_prev + smooth * (self.waypoints[idx] - q_prev)
        act = np.zeros_like(self.home, dtype=np.float32)
        act[0] = (q_target - self.home[0]).astype(np.float32)
        return act, self.phases[idx]


class FloatingFaucetSequenceController:
    """Two-stage faucet lever controller for R02 (open >= 1.0 rad -> close < 0.52 rad)."""

    def __init__(
        self,
        kinematics: KinematicsBackend,
        robot_meta: dict[str, Any],
        q_home_batch: np.ndarray,
        spec: dict[str, Any],
    ) -> None:
        self.kin = kinematics
        self.robot = robot_meta
        self.home = np.asarray(q_home_batch, dtype=np.float64).copy()
        self.duration_s = float(spec.get("duration_s", 3.4))

        palm_down = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
        jnames = list(self.kin.joint_names)
        q_poke = self.home[0].copy()
        for jn, val in robot_meta["grasp_closure_rad"]["right"].items():
            idx = jnames.index(jn)
            q_poke[idx] = np.clip(0.55 * val, self.kin.lower_limits[idx], self.kin.upper_limits[idx])

        # Faucet handle_0 pivot at [-0.133, -0.083, 0.882], lever points -X at q=0 and swings toward -Y as q increases
        z_h = 0.928
        pts = [
            np.array([-0.21, -0.03, z_h + 0.05]),   # 0: approach +Y side of lever
            np.array([-0.21, -0.045, z_h]),         # 1: engage +Y side of lever
            np.array([-0.145, -0.155, z_h]),        # 2: sweep -Y/+X to push joint_0 > 1.10 rad
            np.array([-0.145, -0.155, z_h + 0.06]), # 3: lift clear
            np.array([-0.130, -0.165, z_h]),        # 4: engage -Y/+X side of lever
            np.array([-0.205, -0.065, z_h]),        # 5: push back toward +Y/-X so joint_0 < 0.40 rad
            np.array([-0.205, -0.065, z_h]),        # 6: hold
        ]
        self.phases = ("approach_open", "engage_open", "push_open", "reposition", "engage_close", "push_close", "hold")
        self.durations = np.array([0.35, 0.35, 0.80, 0.40, 0.35, 0.80, 0.35])
        self.ends = np.cumsum(self.durations)

        self.waypoints = []
        q_seed = q_poke.copy()
        for pt in pts:
            ik = self.kin.solve_wrist_pose(q_seed, "right", pt, palm_down)
            q_wp = q_poke.copy()
            for wn in robot_meta["wrist_joint_names"]["right"]:
                w_idx = jnames.index(wn)
                q_wp[w_idx] = ik.joint_positions[w_idx]
            self.waypoints.append(q_wp)
            q_seed = q_wp
        self.report = {
            "controller": "floating_faucet_sequence_ik",
            "kinematics_backend": self.kin.name,
        }

    def action(self, time_s: float, _state: dict[str, Any] | None = None) -> tuple[np.ndarray, str]:
        idx = min(int(np.searchsorted(self.ends, time_s, side="right")), len(self.phases) - 1)
        t_start = 0.0 if idx == 0 else float(self.ends[idx - 1])
        smooth = _smoothstep((time_s - t_start) / self.durations[idx])
        q_prev = self.home[0] if idx == 0 else self.waypoints[idx - 1]
        q_target = q_prev + smooth * (self.waypoints[idx] - q_prev)
        act = np.zeros_like(self.home, dtype=np.float32)
        act[0] = (q_target - self.home[0]).astype(np.float32)
        return act, self.phases[idx]


class FloatingDoorUnlatchController:
    """Adroit door unlatch + circular hinge pull controller for R03 (door_hinge_rad >= 1.35)."""

    def __init__(
        self,
        kinematics: KinematicsBackend,
        robot_meta: dict[str, Any],
        q_home_batch: np.ndarray,
        spec: dict[str, Any],
    ) -> None:
        self.kin = kinematics
        self.robot = robot_meta
        self.home = np.asarray(q_home_batch, dtype=np.float64).copy()
        self.duration_s = float(spec.get("duration_s", 3.6))

        # Orient palm facing +Y (toward door surface at y=+0.044) with fingers curling upward/inward to hook handle!
        # Canonical +Z (palm normal) -> +Y: rotation -90 deg around X -> wxyz = [0.70710678, -0.70710678, 0, 0]
        hook_quat = np.array([0.70710678, -0.70710678, 0.0, 0.0], dtype=np.float64)
        jnames = list(self.kin.joint_names)
        q_hook = self.home[0].copy()
        for jn, val in robot_meta["grasp_closure_rad"]["right"].items():
            idx = jnames.index(jn)
            q_hook[idx] = np.clip(0.85 * val, self.kin.lower_limits[idx], self.kin.upper_limits[idx])

        # Door hinge at [0.293, 0.044], handle bar at [-0.067, -0.106, 1.022] (radius ~ 0.39 m)
        hinge_xy = np.array([0.293, 0.044])
        r_vec0 = np.array([-0.10, -0.06]) - hinge_xy  # behind handle (+Y side of handle bar y=-0.106)

        def _arc_pt(theta_rad: float, z_val: float) -> np.ndarray:
            c, s = math.cos(theta_rad), math.sin(theta_rad)
            rot2 = np.array([[c, -s], [s, c]])
            xy = hinge_xy + rot2 @ r_vec0
            return np.array([xy[0], xy[1], z_val])

        pts = [
            np.array([-0.12, -0.06, 1.09]),  # above latch bar
            np.array([-0.12, -0.05, 0.93]),  # press latch down (-Z) and hook behind handle bar
            _arc_pt(0.50, 0.93),             # pull arc 0.50 rad
            _arc_pt(1.00, 0.93),             # pull arc 1.00 rad
            _arc_pt(1.48, 0.93),             # pull arc 1.48 rad (> 1.35 rad goal!)
            _arc_pt(1.50, 0.93),             # hold open
        ]
        self.phases = ("above_latch", "depress_latch", "pull_arc_1", "pull_arc_2", "pull_arc_3", "hold_open")
        self.durations = np.array([0.35, 0.45, 0.65, 0.65, 0.85, 0.65])
        self.ends = np.cumsum(self.durations)

        self.waypoints = []
        q_seed = q_hook.copy()
        for i, pt in enumerate(pts):
            # Rotate wrist yaw along the door arc so hook stays normal to the door!
            yaw = [0.0, 0.0, 0.50, 1.00, 1.48, 1.50][i]
            qz = np.zeros(4, dtype=np.float64)
            mujoco.mju_axisAngle2Quat(qz, np.array([0.0, 0.0, 1.0]), yaw)
            q_orient = np.zeros(4, dtype=np.float64)
            mujoco.mju_mulQuat(q_orient, qz, hook_quat)
            ik = self.kin.solve_wrist_pose(q_seed, "right", pt, q_orient)
            q_wp = q_hook.copy() if i >= 1 else self.home[0].copy()
            for wn in robot_meta["wrist_joint_names"]["right"]:
                w_idx = jnames.index(wn)
                q_wp[w_idx] = ik.joint_positions[w_idx]
            self.waypoints.append(q_wp)
            q_seed = q_wp
        self.report = {
            "controller": "floating_door_unlatch_ik",
            "kinematics_backend": self.kin.name,
        }

    def action(self, time_s: float, _state: dict[str, Any] | None = None) -> tuple[np.ndarray, str]:
        idx = min(int(np.searchsorted(self.ends, time_s, side="right")), len(self.phases) - 1)
        t_start = 0.0 if idx == 0 else float(self.ends[idx - 1])
        smooth = _smoothstep((time_s - t_start) / self.durations[idx])
        q_prev = self.home[0] if idx == 0 else self.waypoints[idx - 1]
        q_target = q_prev + smooth * (self.waypoints[idx] - q_prev)
        act = np.zeros_like(self.home, dtype=np.float32)
        act[0] = (q_target - self.home[0]).astype(np.float32)
        return act, self.phases[idx]
