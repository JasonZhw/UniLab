#!/usr/bin/env python3
"""Evaluate the RadeonG1Lab acrobatic-combo PPO checkpoint."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--motion-file", type=Path, default=DEFAULT_REFERENCE_MOTION)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--maximum-joint-rmse-p95", type=float, default=0.6)
    parser.add_argument("--require-completions", type=int, default=16)
    parser.add_argument("--maximum-termination-fraction", type=float, default=0.10)
    parser.add_argument("--ee-body-pos-z-threshold", type=float)
    parser.add_argument("--anchor-pos-z-threshold", type=float)
    parser.add_argument("--anchor-ori-threshold", type=float)
    parser.add_argument("--strict", action="store_true")
    return parser.parse_args()


def load_config(
    checkpoint: Path,
    motion_file: Path,
    num_envs: int,
    ee_body_pos_z_threshold: float | None = None,
    anchor_pos_z_threshold: float | None = None,
    anchor_ori_threshold: float | None = None,
):
    config_path = checkpoint.parent / "run_config.json"
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    cfg = OmegaConf.create(payload["config"])
    cfg.training.play_env_num = num_envs
    OmegaConf.update(cfg, "env.motion_file", str(motion_file), force_add=True)
    OmegaConf.update(cfg, "env.sampling_mode", "start", force_add=True)
    OmegaConf.update(cfg, "env.sampling_start_ratio", 0.0, force_add=True)
    OmegaConf.update(cfg, "env.truncate_on_clip_end", True, force_add=True)
    if ee_body_pos_z_threshold is not None:
        OmegaConf.update(
            cfg,
            "env.ee_body_pos_z_threshold",
            ee_body_pos_z_threshold,
            force_add=True,
        )
    if anchor_pos_z_threshold is not None:
        OmegaConf.update(
            cfg,
            "env.anchor_pos_z_threshold",
            anchor_pos_z_threshold,
            force_add=True,
        )
    if anchor_ori_threshold is not None:
        OmegaConf.update(
            cfg,
            "env.anchor_ori_threshold",
            anchor_ori_threshold,
            force_add=True,
        )
    return cfg


def main() -> None:
    args = parse_args()
    checkpoint = args.checkpoint.resolve()
    motion_file = args.motion_file.resolve()
    if not checkpoint.is_file() or not motion_file.is_file():
        raise FileNotFoundError(checkpoint if not checkpoint.is_file() else motion_file)
    if args.steps <= 0 or args.num_envs <= 0:
        raise ValueError("steps and num-envs must be positive")

    cfg = load_config(
        checkpoint,
        motion_file,
        args.num_envs,
        args.ee_body_pos_z_threshold,
        args.anchor_pos_z_threshold,
        args.anchor_ori_threshold,
    )
    seed = int(cfg.algo.seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = get_default_device()
    ensure_registries()
    rl_cfg = _algo_config_dict(cfg)
    wrapper_cls = _resolve_ppo_wrapper_cls(rl_cfg)
    env_cfg_override = build_ppo_play_env_cfg_override(cfg)
    env = create_env(
        cfg,
        num_envs=args.num_envs,
        env_cfg_override=env_cfg_override,
    )

    try:
        wrapped_env = wrapper_cls(env, device=device)
        train_cfg = normalize_ppo_train_cfg(rl_cfg)
        apply_ppo_runtime_flags(train_cfg, cfg, training_enabled=False)
        train_cfg.setdefault("runner", {})["logger"] = "none"
        runner = OnPolicyRunner(wrapped_env, train_cfg, log_dir=None, device=device)
        runner.load(str(checkpoint), map_location=device)
        policy = runner.get_inference_policy(device=device)
        obs, _ = wrapped_env.reset()
        reward_samples: list[float] = []
        joint_rmse_samples: list[float] = []
        terminated_count = 0
        timeout_count = 0
        terminated_frames: list[int] = []

        with torch.inference_mode():
            for _ in range(args.steps):
                frames = np.asarray(env.motion_sampler.current_frames, dtype=np.int32).copy()
                reference = env.motion_loader.get_motion_at_frame(frames)
                joint_error = np.asarray(env.get_dof_pos()) - reference.joint_pos
                joint_rmse_samples.extend(np.sqrt(np.mean(np.square(joint_error), axis=1)).tolist())
                actions = policy(obs)
                obs, reward, done, info = wrapped_env.step(actions)
                reward_samples.extend(reward.detach().cpu().numpy().tolist())
                done_np = done.detach().cpu().numpy().astype(bool)
                timeout = info.get("time_outs")
                timeout_np = (
                    timeout.detach().cpu().numpy().astype(bool)
                    if isinstance(timeout, torch.Tensor)
                    else np.zeros(args.num_envs, dtype=bool)
                )
                terminated_frames.extend(frames[done_np & ~timeout_np].tolist())
                timeout_count += int(np.count_nonzero(done_np & timeout_np))
                terminated_count += int(np.count_nonzero(done_np & ~timeout_np))

        rewards = np.asarray(reward_samples, dtype=np.float64)
        joint_rmse = np.asarray(joint_rmse_samples, dtype=np.float64)
        completed_episodes = terminated_count + timeout_count
        termination_fraction = terminated_count / max(1, completed_episodes)
        checks = {
            "finite": bool(np.isfinite(rewards).all() and np.isfinite(joint_rmse).all()),
            "termination_rate": (termination_fraction <= args.maximum_termination_fraction),
            "clip_completions": timeout_count >= args.require_completions,
            "joint_tracking": (
                float(np.percentile(joint_rmse, 95.0)) <= args.maximum_joint_rmse_p95
            ),
        }
        checks = {name: bool(value) for name, value in checks.items()}
        passed = all(checks.values())
        report = {
            "evaluation_passed": passed,
            "checks": checks,
            "checkpoint": str(checkpoint),
            "motion_file": str(motion_file),
            "metrics": {
                "num_envs": args.num_envs,
                "steps_per_env": args.steps,
                "mean_reward_per_step": float(rewards.mean()),
                "joint_rmse_mean_rad": float(joint_rmse.mean()),
                "joint_rmse_p95_rad": float(np.percentile(joint_rmse, 95.0)),
                "joint_rmse_max_rad": float(joint_rmse.max()),
                "terminated_count": terminated_count,
                "terminated_frame_min": (
                    int(min(terminated_frames)) if terminated_frames else None
                ),
                "terminated_frame_median": (
                    float(np.median(terminated_frames)) if terminated_frames else None
                ),
                "terminated_frame_max": (
                    int(max(terminated_frames)) if terminated_frames else None
                ),
                "termination_fraction": termination_fraction,
                "timeout_or_clip_completion_count": timeout_count,
            },
            "thresholds": {
                "maximum_joint_rmse_p95_rad": args.maximum_joint_rmse_p95,
                "required_clip_completions": args.require_completions,
                "maximum_termination_fraction": (args.maximum_termination_fraction),
                "ee_body_pos_z_threshold_m": float(cfg.env.ee_body_pos_z_threshold),
                "anchor_pos_z_threshold_m": float(cfg.env.anchor_pos_z_threshold),
                "anchor_ori_threshold": float(cfg.env.anchor_ori_threshold),
            },
        }
        rendered = json.dumps(report, indent=2, sort_keys=True)
        args.json.resolve().parent.mkdir(parents=True, exist_ok=True)
        args.json.resolve().write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
        if args.strict and not passed:
            raise SystemExit(2)
    finally:
        env.close()


if __name__ == "__main__":
    main()
