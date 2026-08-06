#!/usr/bin/env python3
"""Evaluate a G1 wall-flip PPO checkpoint in MuJoCo."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MOTION_FILE = (
    REPO_ROOT
    / "logs/rsl_rl_ppo/G1WallFlipTracking/RadeonG1Lab_2026-07-26_mujoco"
    / "reference_motion.npz"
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--motion-file", type=Path, default=DEFAULT_MOTION_FILE)
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--json", type=Path)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with status 2 when the rollout does not pass every success gate.",
    )
    return parser.parse_args()


def load_config(checkpoint: Path, motion_file: Path):
    config_path = checkpoint.parent / "run_config.json"
    if config_path.is_file():
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        if isinstance(payload.get("config"), dict):
            cfg = OmegaConf.create(payload["config"])
        else:
            raise ValueError(f"Missing config object in {config_path}")
    else:
        with initialize_config_dir(
            config_dir=str(REPO_ROOT / "conf" / "ppo"), version_base="1.3"
        ):
            cfg = compose("config", overrides=["task=g1_wall_flip_tracking/mujoco"])
    OmegaConf.update(cfg, "env.motion_file", str(motion_file), force_add=True)
    return cfg


def quat_increment_world(previous: np.ndarray, current: np.ndarray) -> np.ndarray:
    """Return the shortest world-frame rotation vector between two wxyz quaternions."""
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
        self.floor_id = self._named_geom("floor")
        self.wall_id = self._named_geom("wall_collision")
        self.left_foot_ids = self._prefixed_geoms("left_foot")
        self.right_foot_ids = self._prefixed_geoms("right_foot")

    def _named_geom(self, name: str) -> int:
        geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if geom_id < 0:
            raise ValueError(f"Required geom not found: {name}")
        return int(geom_id)

    def _prefixed_geoms(self, prefix: str) -> set[int]:
        result: set[int] = set()
        for geom_id in range(self.model.ngeom):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
            if name and name.startswith(prefix):
                result.add(geom_id)
        return result

    def inspect(self, physics_state: np.ndarray) -> tuple[bool, bool, bool, bool]:
        mujoco.mj_setState(
            self.model,
            self.data,
            np.asarray(physics_state, dtype=np.float64),
            mujoco.mjtState.mjSTATE_FULLPHYSICS,
        )
        mujoco.mj_forward(self.model, self.data)
        left_wall = right_wall = left_ground = right_ground = False
        for contact in self.data.contact[: self.data.ncon]:
            geom1, geom2 = int(contact.geom1), int(contact.geom2)
            pair = {geom1, geom2}
            if self.wall_id in pair:
                other = geom2 if geom1 == self.wall_id else geom1
                left_wall |= other in self.left_foot_ids
                right_wall |= other in self.right_foot_ids
            if self.floor_id in pair:
                other = geom2 if geom1 == self.floor_id else geom1
                left_ground |= other in self.left_foot_ids
                right_ground |= other in self.right_foot_ids
        return left_wall, right_wall, left_ground, right_ground


def evaluate(env, wrapped_env, policy, checkpoint: Path, steps: int) -> dict:
    obs, _ = wrapped_env.reset()
    inspector = ContactInspector(env.get_playback_model(0))
    ctrl_dt = float(env.cfg.ctrl_dt)
    previous_quat: np.ndarray | None = None
    accumulated_rotation = np.zeros(3, dtype=np.float64)
    rotation_path = 0.0
    reward_sum = 0.0
    wall_contact_frames: list[int] = []
    left_wall_any = right_wall_any = False
    apex_height = -math.inf
    landing_height = 0.0
    landing_up = -1.0
    landing_left_ground = landing_right_ground = False
    endpoint = "step_limit"
    endpoint_frame = 0
    evaluated_steps = 0

    with torch.inference_mode():
        for _ in range(steps):
            current_frame = int(env.motion_sampler.current_frames[0])
            physics_state = env.get_physics_state_snapshot()[0]
            qpos = physics_state[1 : 1 + inspector.model.nq]
            pelvis_height = float(qpos[2])
            pelvis_quat = np.asarray(qpos[3:7], dtype=np.float64)
            left_wall, right_wall, left_ground, right_ground = inspector.inspect(physics_state)

            if left_wall or right_wall:
                wall_contact_frames.append(current_frame)
            left_wall_any |= left_wall
            right_wall_any |= right_wall
            apex_height = max(apex_height, pelvis_height)
            landing_height = pelvis_height
            landing_up = pelvis_up_z(pelvis_quat)
            landing_left_ground = left_ground
            landing_right_ground = right_ground

            if previous_quat is not None:
                increment = quat_increment_world(previous_quat, pelvis_quat)
                accumulated_rotation += increment
                rotation_path += float(np.linalg.norm(increment))
            previous_quat = pelvis_quat.copy()

            actions = policy(obs)
            obs, reward, done, info = wrapped_env.step(actions)
            evaluated_steps += 1
            reward_sum += float(reward[0].item())
            next_frame = int(env.motion_sampler.current_frames[0])
            endpoint_frame = current_frame

            if bool(done[0].item()):
                timeout = info.get("time_outs")
                is_timeout = bool(timeout[0].item()) if isinstance(timeout, torch.Tensor) else False
                endpoint = "timeout" if is_timeout else "terminated"
                break
            if next_frame < current_frame:
                endpoint = "clip_complete"
                break

    first_contact = wall_contact_frames[0] * ctrl_dt if wall_contact_frames else None
    last_contact = wall_contact_frames[-1] * ctrl_dt if wall_contact_frames else None
    success = bool(
        endpoint == "clip_complete"
        and wall_contact_frames
        and float(accumulated_rotation[0]) >= 5.5
        and landing_up >= 0.75
        and landing_height >= 0.60
        and landing_left_ground
        and landing_right_ground
    )
    return {
        "checkpoint": str(checkpoint),
        "evaluated_steps": evaluated_steps,
        "endpoint": endpoint,
        "endpoint_frame": endpoint_frame,
        "mean_reward_per_step": reward_sum / max(evaluated_steps, 1),
        "wall_contact_steps": len(wall_contact_frames),
        "first_wall_contact_seconds": first_contact,
        "last_wall_contact_seconds": last_contact,
        "left_wall_contact": left_wall_any,
        "right_wall_contact": right_wall_any,
        "accumulated_rotation_xyz_rad": accumulated_rotation.tolist(),
        "rotation_path_rad": rotation_path,
        "apex_pelvis_height_m": apex_height,
        "landing_pelvis_height_m": landing_height,
        "landing_up_z": landing_up,
        "landing_left_ground_contact": landing_left_ground,
        "landing_right_ground_contact": landing_right_ground,
        "success": success,
    }


def record_video(env, wrapped_env, policy, output: Path, steps: int) -> None:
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
                "cam_distance": 4.0,
                "cam_elevation": -10.0,
                "cam_azimuth": 90.0,
                "cam_lookat": [0.0, 0.1, 1.0],
                "cam_tracking": False,
            },
        )
    if video_path is None:
        raise RuntimeError("MuJoCo playback did not produce a video")
    print(f"video={video_path}")


def main() -> None:
    args = parse_args()
    checkpoint = args.checkpoint.resolve()
    motion_file = args.motion_file.resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if not motion_file.is_file():
        raise FileNotFoundError(motion_file)

    cfg = load_config(checkpoint, motion_file)
    cfg.training.play_env_num = 1
    cfg.env.sampling_mode = "start"
    np.random.seed(int(cfg.algo.seed))
    torch.manual_seed(int(cfg.algo.seed))
    device = get_default_device()
    ensure_registries()

    rl_cfg = _algo_config_dict(cfg)
    wrapper_cls = _resolve_ppo_wrapper_cls(rl_cfg)
    env = create_env(
        cfg,
        num_envs=1,
        env_cfg_override=build_ppo_play_env_cfg_override(cfg),
    )
    try:
        wrapped_env = wrapper_cls(env, device=device)
        train_cfg = normalize_ppo_train_cfg(rl_cfg)
        apply_ppo_runtime_flags(train_cfg, cfg, training_enabled=False)
        train_cfg.setdefault("runner", {})["logger"] = "none"
        runner = OnPolicyRunner(wrapped_env, train_cfg, log_dir=None, device=device)
        runner.load(str(checkpoint), map_location=device)
        policy = runner.get_inference_policy(device=device)
        metrics = evaluate(env, wrapped_env, policy, checkpoint, args.steps)
        print(json.dumps(metrics, indent=2, ensure_ascii=True))

        if args.json is not None:
            output_json = args.json.resolve()
            output_json.parent.mkdir(parents=True, exist_ok=True)
            output_json.write_text(
                json.dumps(metrics, indent=2, ensure_ascii=True) + "\n",
                encoding="utf-8",
            )
        if args.video is not None:
            video_steps = args.steps
            if metrics["endpoint"] == "clip_complete":
                # The next step resamples the reference and teleports back to frame 0.
                video_steps = int(metrics["endpoint_frame"])
            elif metrics["endpoint"] in {"terminated", "timeout"}:
                video_steps = int(metrics["evaluated_steps"]) - 1
            record_video(env, wrapped_env, policy, args.video.resolve(), video_steps)
    finally:
        env.close()
    if args.strict and not metrics["success"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
