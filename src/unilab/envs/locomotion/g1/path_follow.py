"""G1 path-following locomotion environment.

Extends the joystick-walk G1 env with waypoint-based path navigation.
The robot follows a sequence of 2D waypoints using heading P-control
while maintaining forward walking gait.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from unilab.assets import ASSETS_ROOT_PATH
from unilab.base import registry
from unilab.base.np_env import NpEnvState
from unilab.base.scene import SceneCfg
from unilab.dr import ResetPlan
from unilab.dr.dr_utils import build_common_reset_randomization, zero_actions
from unilab.dtype_config import get_global_dtype
from unilab.envs.locomotion.common.rewards import RewardContext
from unilab.envs.locomotion.g1.amd_yes_path import build_amd_yes_path
from unilab.envs.locomotion.g1.joystick import (
    CurriculumConfig,
    G1WalkControlConfig,
    G1WalkDomainRandomizationProvider,
    G1WalkEnv,
    G1WalkEnvCfg,
    G1WalkRewardConfig,
)
from unilab.utils.rotation import np_quat_mul, np_wrap_to_pi, np_yaw_from_quat, np_yaw_to_quat

# ── Path-following config dataclasses ────────────────────────────────


@dataclass
class PathFollowConfig:
    """Configuration for waypoint-based path following."""

    # Waypoint advance threshold (meters) — when the robot's base is within
    # this distance of the current waypoint, advance to the next one.
    waypoint_threshold: float = 0.15

    # Constant forward speed command (m/s) while following the path.
    forward_speed: float = 0.3

    # P-gain for heading-to-waypoint → yaw-rate control.
    heading_stiffness: float = 3.0

    # Whether to include the waypoint vector in the observation.
    waypoint_info_in_obs: bool = True

    # Whether to loop back to the first waypoint after reaching the end.
    path_loop: bool = True

    # Maximum yaw-rate clip (rad/s).
    yaw_rate_clip: float = 2.0

    # Waypoint proximity reward sigma (for exponential reward).
    waypoint_sigma: float = 1.0

    # Uniform scale factor applied to all path coordinates.
    # > 1.0 spreads keypoints apart, reducing ambiguity at repeated vertices.
    path_scale: float = 3.0


@dataclass
class G1PathFollowRewardConfig(G1WalkRewardConfig):
    """Extends G1 walking reward config with path-following terms."""

    waypoint_proximity_sigma: float = 0.5


# ── DR Provider ──────────────────────────────────────────────────────


class G1PathFollowDRProvider(G1WalkDomainRandomizationProvider):
    """DR provider that initialises waypoint tracking for path following.

    Overrides ``build_reset_plan`` to spawn the robot at the path origin
    (0, 0) facing the first waypoint, instead of applying the random
    position / heading offsets used by joystick-walk tasks.
    """

    def build_reset_plan(self, env: Any, env_ids: np.ndarray) -> ResetPlan:
        num_reset = len(env_ids)
        qpos = np.tile(env._init_qpos, (num_reset, 1))
        qvel = np.tile(env._init_qvel, (num_reset, 1))

        # Spawn at path origin — no random position offset.
        waypoints = env._path_waypoints
        if len(waypoints) >= 2:
            direction = waypoints[1] - waypoints[0]
            yaw = np.full((num_reset,), np.arctan2(direction[1], direction[0]), dtype=get_global_dtype())
        else:
            yaw = np.zeros((num_reset,), dtype=get_global_dtype())

        qpos[:, 3:7] = np_quat_mul(qpos[:, 3:7], np_yaw_to_quat(yaw))
        env._spawn.record_episode_start(env_ids, qpos[:, 0:3])

        limit = self._get_qvel_limit(env)
        qvel[:, 0:6] = np.asarray(
            np.random.uniform(-limit, limit, size=(num_reset, 6)), dtype=get_global_dtype()
        )

        info_updates: dict[str, Any] = {
            "commands": self._sample_commands(env, num_reset),
            "current_actions": zero_actions(num_reset, env._num_action),
            "last_actions": zero_actions(num_reset, env._num_action),
        }
        info_updates.update(self._build_extra_info_updates(env, num_reset))

        base_kp, base_kd = self._get_base_actuator_gains(env)
        base_body_mass, base_geom_friction, ground_geom_id, base_dof_armature = (
            self._get_reset_randomization_baselines(env)
        )

        return ResetPlan(
            env_ids=env_ids,
            qpos=qpos,
            qvel=qvel,
            info_updates=info_updates,
            randomization=build_common_reset_randomization(
                env,
                num_reset,
                base_kp=base_kp,
                base_kd=base_kd,
                base_body_mass=base_body_mass,
                base_geom_friction=base_geom_friction,
                ground_geom_id=ground_geom_id,
                base_dof_armature=base_dof_armature,
            ),
        )

    def _build_extra_info_updates(self, env: Any, num_reset: int) -> dict[str, np.ndarray]:
        updates = super()._build_extra_info_updates(env, num_reset)
        # Initialise waypoint index to 0 for all reset envs.
        updates["waypoint_idx"] = np.zeros(num_reset, dtype=np.int32)
        return updates

    def _compute_reset_obs(
        self,
        env: Any,
        env_ids: np.ndarray,
        info_updates: dict,
        linvel: np.ndarray,
        gyro: np.ndarray,
        gravity: np.ndarray,
        dof_pos: np.ndarray,
        dof_vel: np.ndarray,
    ) -> dict[str, np.ndarray]:
        # Compute base obs (without waypoint info) via the parent env's obs logic.
        # We temporarily disable waypoint_info_in_obs so the parent _compute_obs
        # doesn't try to call backend getters that return all-env arrays.
        path_cfg = env._path_cfg
        saved = path_cfg.waypoint_info_in_obs
        path_cfg.waypoint_info_in_obs = False
        try:
            obs = env._compute_obs(info_updates, linvel, gyro, gravity, dof_pos, dof_vel)
        finally:
            path_cfg.waypoint_info_in_obs = saved

        if not saved:
            return obs

        # Append waypoint vector for the reset env subset.
        base_pos = env._backend.get_base_pos()[env_ids]  # (n_reset, 3)
        base_quat = env._backend.get_base_quat()[env_ids]  # (n_reset, 4)
        base_yaw = np_yaw_from_quat(np.asarray(base_quat, dtype=get_global_dtype()))
        waypoint_idx = np.asarray(
            info_updates.get("waypoint_idx", np.zeros(len(env_ids), dtype=np.int32)),
            dtype=np.int32,
        )
        target_xy = env._path_waypoints[waypoint_idx % env._num_waypoints]
        delta = target_xy - base_pos[:, :2]
        cos_yaw = np.cos(-base_yaw)
        sin_yaw = np.sin(-base_yaw)
        local_dx = cos_yaw * delta[:, 0] - sin_yaw * delta[:, 1]
        local_dy = sin_yaw * delta[:, 0] + cos_yaw * delta[:, 1]
        waypoint_vec = np.column_stack([local_dx, local_dy]).astype(get_global_dtype())

        obs["obs"] = np.concatenate([obs["obs"], waypoint_vec], axis=1, dtype=get_global_dtype())
        obs["critic"] = np.concatenate([obs["critic"], waypoint_vec], axis=1, dtype=get_global_dtype())
        return obs


# ── Env Config ───────────────────────────────────────────────────────


@dataclass
class G1PathFollowEnvCfg(G1WalkEnvCfg):
    """Configuration for the G1 path-following environment."""

    # Full AMD YES path ≈ 27 m at 0.5 m/s → ~55 s per lap;
    # 120 s gives margin for turning / backtrack delays.
    max_episode_seconds: float = 120.0

    scene: SceneCfg = field(
        default_factory=lambda: SceneCfg(
            model_file=str(ASSETS_ROOT_PATH / "robots" / "g1" / "scene_flat_clear.xml")
        )
    )
    reward_config: G1PathFollowRewardConfig | None = None
    control_config: G1WalkControlConfig = field(default_factory=G1WalkControlConfig)
    path_follow: PathFollowConfig = field(default_factory=PathFollowConfig)
    curriculum: CurriculumConfig = field(default_factory=lambda: CurriculumConfig(enabled=False))


# ── Env ──────────────────────────────────────────────────────────────


class G1PathFollowEnv(G1WalkEnv):
    """G1 locomotion environment that follows a 2D waypoint path.

    Extends :class:`G1WalkEnv` with waypoint-based navigation:
    - Computes heading from robot base to the current waypoint.
    - Uses P-control to convert heading error to yaw-rate commands.
    - Advances the waypoint index when the robot gets close enough.
    - Optionally loops the path.
    - Adds a waypoint-proximity reward term.
    - Extends the observation with the waypoint vector (robot-local frame).
    """

    _cfg: G1PathFollowEnvCfg

    def __init__(self, cfg: G1PathFollowEnvCfg, num_envs=1, backend_type="mujoco"):
        super().__init__(cfg, num_envs, backend_type)
        self._path_cfg = cfg.path_follow
        # Use keypoints only (no interpolation) so the robot walks strict
        # straight-line segments between consecutive keypoints.
        self._path_waypoints: np.ndarray = build_amd_yes_path(
            interpolate=False, scale=self._path_cfg.path_scale
        )
        self._num_waypoints = self._path_waypoints.shape[0]

    # ── Obs spec (extended with waypoint vector) ─────────────────

    @property
    def obs_groups_spec(self) -> dict[str, int]:
        base_spec = super().obs_groups_spec  # {"obs": 98, "critic": 101}
        if self._path_cfg.waypoint_info_in_obs:
            # Add 2 dims for waypoint vector in robot-local frame.
            return {
                "obs": base_spec["obs"] + 2,
                "critic": base_spec["critic"] + 2,
            }
        return base_spec

    # ── Command update (heading to waypoint) ────────────────────

    def _update_commands(self, info: dict) -> None:
        """Update velocity commands to steer toward the current waypoint.

        Uses pure heading P-control with constant forward speed.
        Speed is only reduced when the robot is very close to the
        waypoint (< 0.2 m), acting as a precision-approach brake.
        """
        commands = info.get("commands")
        if commands is None:
            return

        commands_arr = np.asarray(commands, dtype=get_global_dtype())
        num_envs = commands_arr.shape[0]

        # Get current waypoint index per env.
        waypoint_idx = np.asarray(
            info.get("waypoint_idx", np.zeros(num_envs, dtype=np.int32)), dtype=np.int32
        )

        # Get robot base position and yaw in world frame.
        base_pos = np.asarray(self._backend.get_base_pos(), dtype=get_global_dtype())  # (N, 3)
        base_quat = np.asarray(self._backend.get_base_quat(), dtype=get_global_dtype())  # (N, 4)

        # Compute heading to current waypoint.
        waypoints = self._path_waypoints  # (M, 2)
        target_xy = waypoints[waypoint_idx % self._num_waypoints]  # (N, 2)
        delta = target_xy - base_pos[:, :2]  # (N, 2)
        target_heading = np.arctan2(delta[:, 1], delta[:, 0])  # (N,)
        dist_to_waypoint = np.linalg.norm(delta, axis=1)  # (N,)

        # P-control: heading error → yaw rate.
        current_yaw = np_yaw_from_quat(base_quat)
        heading_error = np_wrap_to_pi(target_heading - current_yaw)
        yaw_rate = np.clip(
            self._path_cfg.heading_stiffness * heading_error,
            -self._path_cfg.yaw_rate_clip,
            self._path_cfg.yaw_rate_clip,
        )

        # Constant forward speed, reduced only within 0.2 m of the
        # waypoint so the robot can hit the tight 0.05 m threshold.
        distance_scale = np.clip(dist_to_waypoint / 0.2, 0.3, 1.0)
        commands_arr[:, 0] = self._path_cfg.forward_speed * distance_scale
        commands_arr[:, 1] = 0.0
        commands_arr[:, 2] = yaw_rate
        info["commands"] = commands_arr

        # Advance waypoint index for envs that are close enough.
        advanced = dist_to_waypoint < self._path_cfg.waypoint_threshold
        if np.any(advanced):
            waypoint_idx = waypoint_idx.copy()
            waypoint_idx[advanced] += 1
            if self._path_cfg.path_loop:
                waypoint_idx %= self._num_waypoints
            else:
                waypoint_idx = np.minimum(waypoint_idx, self._num_waypoints - 1)
            info["waypoint_idx"] = waypoint_idx

        # Store waypoint info for observation and reward.
        info["_waypoint_delta"] = delta
        info["_waypoint_dist"] = dist_to_waypoint

    # ── Observation ──────────────────────────────────────────────

    def _compute_obs(
        self, info: dict, linvel, gyro, gravity, dof_pos, dof_vel
    ) -> dict[str, np.ndarray]:
        obs_dict = super()._compute_obs(info, linvel, gyro, gravity, dof_pos, dof_vel)

        if not self._path_cfg.waypoint_info_in_obs:
            return obs_dict

        # Compute waypoint vector in robot-local frame.
        base_quat = np.asarray(self._backend.get_base_quat(), dtype=get_global_dtype())
        base_yaw = np_yaw_from_quat(base_quat)
        delta = info.get("_waypoint_delta")
        if delta is None:
            # Should not happen during normal operation — _update_commands
            # always sets _waypoint_delta.  Guard with zeros.
            delta = np.zeros((obs_dict["obs"].shape[0], 2), dtype=get_global_dtype())

        # Rotate delta by -yaw to get robot-local frame.
        cos_yaw = np.cos(-base_yaw)
        sin_yaw = np.sin(-base_yaw)
        local_dx = cos_yaw * delta[:, 0] - sin_yaw * delta[:, 1]
        local_dy = sin_yaw * delta[:, 0] + cos_yaw * delta[:, 1]
        waypoint_vec = np.column_stack([local_dx, local_dy]).astype(get_global_dtype())

        obs_dict["obs"] = np.concatenate([obs_dict["obs"], waypoint_vec], axis=1, dtype=get_global_dtype())
        obs_dict["critic"] = np.concatenate([obs_dict["critic"], waypoint_vec], axis=1, dtype=get_global_dtype())
        return obs_dict

    # ── Reward: waypoint proximity ───────────────────────────────

    def _reward_waypoint_proximity(self, ctx: RewardContext) -> np.ndarray:
        """Exponential reward based on distance to the current waypoint."""
        dist = ctx.info.get("_waypoint_dist")
        if dist is None:
            return np.zeros(ctx.num_envs, dtype=get_global_dtype())
        sigma = getattr(
            getattr(self, "_reward_cfg", None),
            "waypoint_proximity_sigma",
            self._path_cfg.waypoint_sigma,
        )
        return np.exp(-(dist**2) / sigma)

    # ── Reward dispatch override ─────────────────────────────────

    def _init_reward_functions(self):
        super()._init_reward_functions()
        self._reward_fns["waypoint_proximity"] = self._reward_waypoint_proximity

    # ── DR provider override ─────────────────────────────────────

    def _init_domain_randomization(self, dr_provider=None):
        # Always wrap with path-follow provider so waypoint_idx is
        # initialised during env reset.
        base_kp = getattr(dr_provider, '_base_kp', None) if dr_provider is not None else None
        base_kd = getattr(dr_provider, '_base_kd', None) if dr_provider is not None else None
        super()._init_domain_randomization(G1PathFollowDRProvider(base_kp=base_kp, base_kd=base_kd))

    # ── State update (inject command update) ─────────────────────

    def update_state(self, state: NpEnvState) -> NpEnvState:
        self._update_commands(state.info)
        return super().update_state(state)


# ── Registered configs ───────────────────────────────────────────────


@registry.envcfg("G1PathFollow")
@dataclass
class G1PathFollowFlatCfg(G1PathFollowEnvCfg):
    """Registered config for G1 path-following on flat terrain."""

    reward_config: G1PathFollowRewardConfig | None = None
    scene: SceneCfg = field(
        default_factory=lambda: SceneCfg(
            model_file=str(ASSETS_ROOT_PATH / "robots" / "g1" / "scene_flat_clear.xml")
        )
    )


# ── Registry ─────────────────────────────────────────────────────────

registry.register_env("G1PathFollow", G1PathFollowEnv, sim_backend="mujoco")
