#!/usr/bin/env python3
"""Evaluate and record the RadeonG1Lab acrobatic-combo PPO rollout."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import deque
from pathlib import Path

import mujoco
import numpy as np
import torch
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REFERENCE_MOTION = (
    REPO_ROOT / "logs/rsl_rl_ppo/G1FlipTracking/RadeonG1Lab_2026-08-06_mujoco/reference_motion.npz"
)
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from rsl_rl.runners import OnPolicyRunner  # noqa: E402
from train_rsl_rl import (  # noqa: E402
    _algo_config_dict,
    _resolve_ppo_wrapper_cls,
    apply_ppo_runtime_flags,
    build_ppo_play_env_cfg_override,
)

from unilab.training import create_env, ensure_registries  # noqa: E402
from unilab.training.rsl_rl import normalize_ppo_train_cfg  # noqa: E402
from unilab.utils.device import get_default_device  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--motion-file", type=Path, default=DEFAULT_REFERENCE_MOTION)
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--disable-reference-error-terminations", action="store_true")
    parser.add_argument("--disable-undesired-contact-termination", action="store_true")
    parser.add_argument("--disable-reset-randomization", action="store_true")
    parser.add_argument("--camera-distance", type=float, default=3.0)
    parser.add_argument("--camera-tracking", action="store_true")
    return parser.parse_args()


def load_config(checkpoint: Path, motion_file: Path | None = None):
    payload = json.loads((checkpoint.parent / "run_config.json").read_text(encoding="utf-8"))
    cfg = OmegaConf.create(payload["config"])
    if motion_file is not None:
        cfg.env.motion_file = str(motion_file.resolve())
    return cfg


def quat_increment_world(previous: np.ndarray, current: np.ndarray) -> np.ndarray:
    previous = previous / np.linalg.norm(previous)
    current = current / np.linalg.norm(current)
    prev_w, prev_v = previous[0], previous[1:]
    curr_w, curr_v = current[0], current[1:]
    delta_w = curr_w * prev_w + float(np.dot(curr_v, prev_v))
    delta_v = -curr_w * prev_v + prev_w * curr_v - np.cross(curr_v, prev_v)
    if delta_w < 0.0:
        delta_w = -delta_w
        delta_v = -delta_v
    vector_norm = float(np.linalg.norm(delta_v))
    if vector_norm < 1.0e-9:
        return np.zeros(3, dtype=np.float64)
    angle = 2.0 * math.atan2(vector_norm, max(delta_w, 0.0))
    return delta_v * (angle / vector_norm)


def pelvis_up_z(quaternion_wxyz: np.ndarray) -> float:
    q = quaternion_wxyz / np.linalg.norm(quaternion_wxyz)
    return float(1.0 - 2.0 * (q[1] * q[1] + q[2] * q[2]))


class ContactInspector:
    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        self.data = mujoco.MjData(model)
        self.floor_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor"))
        self.left_foot_ids = self._prefixed_geoms("left_foot")
        self.right_foot_ids = self._prefixed_geoms("right_foot")
        self.critical_ids = self._prefixed_geoms("pelvis")
        self.critical_ids |= self._prefixed_geoms("torso")
        self.critical_ids |= self._prefixed_geoms("head")

    def _prefixed_geoms(self, prefix: str) -> set[int]:
        result: set[int] = set()
        for geom_id in range(self.model.ngeom):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
            if name and name.startswith(prefix):
                result.add(geom_id)
        return result

    def inspect(self, physics_state: np.ndarray) -> tuple[bool, bool, bool]:
        mujoco.mj_setState(
            self.model,
            self.data,
            np.asarray(physics_state, dtype=np.float64),
            mujoco.mjtState.mjSTATE_FULLPHYSICS,
        )
        mujoco.mj_forward(self.model, self.data)
        left_foot = right_foot = undesired = False
        for contact in self.data.contact[: self.data.ncon]:
            geom1, geom2 = int(contact.geom1), int(contact.geom2)
            if self.floor_id not in (geom1, geom2):
                continue
            other = geom2 if geom1 == self.floor_id else geom1
            left_foot |= other in self.left_foot_ids
            right_foot |= other in self.right_foot_ids
            undesired |= other in self.critical_ids
        return left_foot, right_foot, undesired


def evaluate(env, wrapped_env, policy, checkpoint: Path, steps: int) -> dict:
    obs, _ = wrapped_env.reset()
    inspector = ContactInspector(env.get_playback_model(0))
    clip_end_frame = int(env.motion_loader.clip_end_frames[0])
    ctrl_dt = float(env.cfg.ctrl_dt)
    previous_quat: np.ndarray | None = None
    accumulated_rotation = np.zeros(3, dtype=np.float64)
    rotation_path = 0.0
    reward_sum = 0.0
    apex_height = -math.inf
    airborne_steps = undesired_steps = 0
    final_heights: deque[float] = deque(maxlen=15)
    final_up: deque[float] = deque(maxlen=15)
    final_linear_speeds: deque[float] = deque(maxlen=15)
    final_angular_speeds: deque[float] = deque(maxlen=15)
    final_double_contact: deque[bool] = deque(maxlen=15)
    endpoint = "step_limit"
    endpoint_frame = 0
    evaluated_steps = 0

    with torch.inference_mode():
        for _ in range(steps):
            current_frame = int(env.motion_sampler.current_frames[0])
            physics_state = env.get_physics_state_snapshot()[0]
            qpos_start = 1
            qvel_start = qpos_start + inspector.model.nq
            qpos = np.asarray(physics_state[qpos_start:qvel_start], dtype=np.float64)
            qvel = np.asarray(
                physics_state[qvel_start : qvel_start + inspector.model.nv], dtype=np.float64
            )
            pelvis_height = float(qpos[2])
            pelvis_quat = qpos[3:7]
            left_foot, right_foot, undesired = inspector.inspect(physics_state)
            apex_height = max(apex_height, pelvis_height)
            airborne_steps += int(not left_foot and not right_foot)
            undesired_steps += int(undesired)
            final_heights.append(pelvis_height)
            final_up.append(pelvis_up_z(pelvis_quat))
            final_linear_speeds.append(float(np.linalg.norm(qvel[:3])))
            final_angular_speeds.append(float(np.linalg.norm(qvel[3:6])))
            final_double_contact.append(left_foot and right_foot)
            if previous_quat is not None:
                increment = quat_increment_world(previous_quat, pelvis_quat)
                accumulated_rotation += increment
                rotation_path += float(np.linalg.norm(increment))
            previous_quat = pelvis_quat.copy()

            actions = policy(obs)
            obs, reward, done, info = wrapped_env.step(actions)
            reward_sum += float(reward[0].item())
            evaluated_steps += 1
            endpoint_frame = current_frame
            if bool(done[0].item()):
                timeout = info.get("time_outs")
                is_timeout = bool(timeout[0].item()) if isinstance(timeout, torch.Tensor) else False
                if is_timeout and current_frame >= clip_end_frame:
                    endpoint = "clip_complete"
                else:
                    endpoint = "timeout" if is_timeout else "terminated"
                break

    denominator = max(evaluated_steps, 1)
    pitch_rotation = float(abs(accumulated_rotation[0]))
    checks = {
        "clip_complete": endpoint == "clip_complete",
        "pitch_rotation_ge_5p0": pitch_rotation >= 5.0,
        "rotation_path_ge_6p0": rotation_path >= 6.0,
        "apex_pelvis_height_ge_0p79": apex_height >= 0.79,
        "airborne_rate_ge_0p20": airborne_steps / denominator >= 0.20,
        "no_undesired_ground_contact": undesired_steps == 0,
        "final_pelvis_height_ge_0p65": min(final_heights, default=-math.inf) >= 0.65,
        "final_up_z_ge_0p80": min(final_up, default=-math.inf) >= 0.80,
        "final_double_foot_contact_rate_ge_0p40": (
            sum(final_double_contact) / max(len(final_double_contact), 1) >= 0.40
        ),
        "final_linear_speed_le_1p5": (
            float(np.mean(final_linear_speeds)) if final_linear_speeds else math.inf
        )
        <= 1.5,
        "final_angular_speed_le_3p0": (
            float(np.mean(final_angular_speeds)) if final_angular_speeds else math.inf
        )
        <= 3.0,
    }
    return {
        "checkpoint": str(checkpoint),
        "success": all(checks.values()),
        "checks": checks,
        "evaluated_steps": evaluated_steps,
        "evaluated_seconds": evaluated_steps * ctrl_dt,
        "endpoint": endpoint,
        "endpoint_frame": endpoint_frame,
        "clip_end_frame": clip_end_frame,
        "mean_reward_per_step": reward_sum / denominator,
        "accumulated_rotation_xyz_rad": accumulated_rotation.tolist(),
        "pitch_rotation_rad": pitch_rotation,
        "rotation_path_rad": rotation_path,
        "apex_pelvis_height_m": apex_height,
        "airborne_rate": airborne_steps / denominator,
        "undesired_ground_contact_steps": undesired_steps,
        "minimum_final_pelvis_height_m": min(final_heights, default=-math.inf),
        "minimum_final_up_z": min(final_up, default=-math.inf),
        "final_double_foot_contact_rate": (
            sum(final_double_contact) / max(len(final_double_contact), 1)
        ),
        "mean_final_linear_speed_mps": (
            float(np.mean(final_linear_speeds)) if final_linear_speeds else math.inf
        ),
        "mean_final_angular_speed_radps": (
            float(np.mean(final_angular_speeds)) if final_angular_speeds else math.inf
        ),
    }


def record_video(
    env,
    wrapped_env,
    policy,
    output: Path,
    steps: int,
    camera_distance: float,
    camera_tracking: bool,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        video_path = env.run_playback_mode(
            play_render_mode="record",
            play_steps=steps,
            output_video=output,
            render_spacing=1.0,
            initialize=lambda: wrapped_env.reset()[0],
            step=lambda current_obs: wrapped_env.step(policy(current_obs))[0],
            camera_kwargs={
                "cam_distance": camera_distance,
                "cam_elevation": -10.0,
                "cam_azimuth": 90.0,
                "cam_lookat": None if camera_tracking else [0.4, 0.0, 0.8],
                "cam_tracking": camera_tracking,
                "cam_tracking_env_idx": 0,
                "cam_tracking_extra_envs": 0,
            },
        )
    if video_path is None:
        raise RuntimeError("MuJoCo playback did not produce a video")
    print(f"video={video_path}")


def main() -> None:
    args = parse_args()
    checkpoint = args.checkpoint.resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    cfg = load_config(checkpoint, args.motion_file)
    cfg.training.play_env_num = 1
    cfg.env.sampling_mode = "start"
    if args.disable_reference_error_terminations:
        cfg.env.anchor_pos_z_threshold = 1.0e9
        cfg.env.anchor_ori_threshold = 1.0e9
        cfg.env.ee_body_pos_z_threshold = 1.0e9
    if args.disable_undesired_contact_termination:
        cfg.env.terminate_on_undesired_contacts = False
    if args.disable_reset_randomization:
        for group in ("pose_randomization", "velocity_randomization"):
            for axis in ("x", "y", "z", "roll", "pitch", "yaw"):
                OmegaConf.update(cfg, f"env.{group}.{axis}", [0.0, 0.0])
        OmegaConf.update(cfg, "env.joint_position_range", [0.0, 0.0])
    np.random.seed(int(cfg.algo.seed))
    torch.manual_seed(int(cfg.algo.seed))
    device = get_default_device()
    ensure_registries()
    rl_cfg = _algo_config_dict(cfg)
    wrapper_cls = _resolve_ppo_wrapper_cls(rl_cfg)
    env = create_env(cfg, num_envs=1, env_cfg_override=build_ppo_play_env_cfg_override(cfg))
    try:
        wrapped_env = wrapper_cls(env, device=device)
        train_cfg = normalize_ppo_train_cfg(rl_cfg)
        apply_ppo_runtime_flags(train_cfg, cfg, training_enabled=False)
        train_cfg.setdefault("runner", {})["logger"] = "none"
        runner = OnPolicyRunner(wrapped_env, train_cfg, log_dir=None, device=device)
        runner.load(str(checkpoint), map_location=device)
        policy = runner.get_inference_policy(device=device)
        metrics = evaluate(env, wrapped_env, policy, checkpoint, args.steps)
        metrics["reset_randomization_disabled"] = bool(args.disable_reset_randomization)
        metrics["undesired_contact_termination_disabled"] = bool(
            args.disable_undesired_contact_termination
        )
        print(json.dumps(metrics, indent=2, ensure_ascii=True))
        if args.json is not None:
            output_json = args.json.resolve()
            output_json.parent.mkdir(parents=True, exist_ok=True)
            output_json.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        if args.video is not None:
            video_steps = int(metrics["evaluated_steps"])
            if metrics["endpoint"] in {"clip_complete", "terminated", "timeout"}:
                video_steps = max(1, video_steps - 1)
            record_video(
                env,
                wrapped_env,
                policy,
                args.video.resolve(),
                video_steps,
                args.camera_distance,
                args.camera_tracking,
            )
    finally:
        env.close()


if __name__ == "__main__":
    main()
