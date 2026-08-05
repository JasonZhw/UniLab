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
    path_loop: bool = False

    # Linear growth applied to the one-shot waypoint completion bonus.  A
    # value of 1.0 grows the multiplier from ~1x at the first target to 2x at
    # the final target.
    waypoint_reward_growth: float = 1.0

    # Maximum yaw-rate clip (rad/s).
    yaw_rate_clip: float = 2.0

    # Stop translating and turn in place when the target is farther than this
    # angle from the robot's forward direction.
    turn_in_place_angle: float = 0.8

    # Reduce forward speed inside this radius for a controlled approach.
    slowdown_distance: float = 0.5

    # A waypoint also counts as reached after crossing its normal plane while
    # staying within this lateral distance of the inbound segment.  This keeps
    # a small overshoot from trapping the controller in an orbit around a
    # vertex.
    waypoint_pass_distance: float = 0.4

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
            yaw = np.full(
                (num_reset,), np.arctan2(direction[1], direction[0]), dtype=get_global_dtype()
            )
        else:
            yaw = np.zeros((num_reset,), dtype=get_global_dtype())

        qpos[:, 3:7] = np_quat_mul(qpos[:, 3:7], np_yaw_to_quat(yaw))
        env._spawn.record_episode_start(env_ids, qpos[:, 0:3])

        limit = self._get_qvel_limit(env)
        qvel[:, 0:6] = np.asarray(
            np.random.uniform(-limit, limit, size=(num_reset, 6)), dtype=get_global_dtype()
        )

        info_updates: dict[str, Any] = {
            "commands": np.tile(
                np.asarray([env._path_cfg.forward_speed, 0.0, 0.0], dtype=get_global_dtype()),
                (num_reset, 1),
            ),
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
        # Waypoint zero is the spawn point; target the first actual segment.
        initial_idx = 1 if env._num_waypoints > 1 else 0
        updates["waypoint_idx"] = np.full(num_reset, initial_idx, dtype=np.int32)
        updates["max_waypoint_idx"] = np.zeros(num_reset, dtype=np.int32)
        updates["_path_complete"] = np.zeros(num_reset, dtype=bool)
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
        obs["critic"] = np.concatenate(
            [obs["critic"], waypoint_vec], axis=1, dtype=get_global_dtype()
        )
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
        segment_vectors = np.diff(self._path_waypoints, axis=0)
        self._path_segment_lengths = np.linalg.norm(segment_vectors, axis=1).astype(
            get_global_dtype()
        )
        self._path_cumulative_lengths = np.concatenate(
            [
                np.zeros(1, dtype=get_global_dtype()),
                np.cumsum(self._path_segment_lengths, dtype=get_global_dtype()),
            ]
        )
        self._path_total_length = float(self._path_cumulative_lengths[-1])

    def _path_arc_position(self, base_xy: np.ndarray, waypoint_idx: np.ndarray) -> np.ndarray:
        """Project positions onto their active ordered path segments."""
        target_idx = np.clip(waypoint_idx, 1, self._num_waypoints - 1)
        start_idx = target_idx - 1
        start_xy = self._path_waypoints[start_idx]
        segment = self._path_waypoints[target_idx] - start_xy
        segment_len_sq = np.sum(np.square(segment), axis=1)
        projection = np.divide(
            np.sum((base_xy - start_xy) * segment, axis=1),
            segment_len_sq,
            out=np.zeros(len(base_xy), dtype=get_global_dtype()),
            where=segment_len_sq > 1.0e-8,
        )
        projection = np.clip(projection, 0.0, 1.0)
        return np.asarray(
            self._path_cumulative_lengths[start_idx]
            + projection * self._path_segment_lengths[start_idx],
            dtype=get_global_dtype(),
        )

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

        Uses heading P-control and a stop-turn-go speed profile.  Translation
        goes to zero for large heading errors, so a sharp vertex or backtrack
        cannot make the robot drive circles around a target behind it.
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

        # Measure progress against the target used by the previous update.
        waypoints = self._path_waypoints  # (M, 2)
        target_xy = waypoints[waypoint_idx % self._num_waypoints]  # (N, 2)
        delta = target_xy - base_pos[:, :2]  # (N, 2)
        dist_to_waypoint = np.linalg.norm(delta, axis=1)  # (N,)

        previous_target_idx = np.asarray(
            info.get("_waypoint_target_idx", waypoint_idx), dtype=np.int32
        )

        previous_xy = waypoints[(waypoint_idx - 1) % self._num_waypoints]
        inbound = target_xy - previous_xy
        inbound_len_sq = np.sum(np.square(inbound), axis=1)
        from_previous = base_pos[:, :2] - previous_xy
        projection = np.divide(
            np.sum(from_previous * inbound, axis=1),
            inbound_len_sq,
            out=np.zeros_like(dist_to_waypoint),
            where=inbound_len_sq > 1.0e-8,
        )
        cross_track = np.linalg.norm(from_previous - projection[:, None] * inbound, axis=1)
        reached = np.logical_or(
            dist_to_waypoint < self._path_cfg.waypoint_threshold,
            np.logical_and(
                projection >= 1.0,
                cross_track < self._path_cfg.waypoint_pass_distance,
            ),
        )

        # Advance before producing commands/observations so every consumer sees
        # the same current target.  Previously they observed the old vertex for
        # one extra step after waypoint_idx had already changed.
        can_advance = np.logical_and(
            reached,
            np.logical_or(self._path_cfg.path_loop, waypoint_idx < self._num_waypoints - 1),
        )
        completed_idx = waypoint_idx.copy()
        path_complete = np.asarray(
            info.get("_path_complete", np.zeros(num_envs, dtype=bool)), dtype=bool
        )
        completed_final = (
            reached
            & (waypoint_idx == self._num_waypoints - 1)
            & (not self._path_cfg.path_loop)
            & np.logical_not(path_complete)
        )
        waypoint_completed = np.logical_or(can_advance, completed_final)

        max_waypoint_idx = np.asarray(
            info.get("max_waypoint_idx", np.zeros(num_envs, dtype=np.int32)), dtype=np.int32
        )
        new_frontier = np.logical_and(waypoint_completed, completed_idx > max_waypoint_idx)
        if np.any(new_frontier):
            max_waypoint_idx = max_waypoint_idx.copy()
            max_waypoint_idx[new_frontier] = completed_idx[new_frontier]
            info["max_waypoint_idx"] = max_waypoint_idx

        completion_fraction = completed_idx.astype(get_global_dtype()) / max(
            self._num_waypoints - 1, 1
        )
        waypoint_reward_multiplier = np.where(
            new_frontier,
            1.0 + self._path_cfg.waypoint_reward_growth * completion_fraction,
            0.0,
        ).astype(get_global_dtype())

        if np.any(can_advance):
            waypoint_idx = waypoint_idx.copy()
            waypoint_idx[can_advance] += 1
            if self._path_cfg.path_loop:
                waypoint_idx %= self._num_waypoints
            info["waypoint_idx"] = waypoint_idx

            target_xy = waypoints[waypoint_idx % self._num_waypoints]
            delta = target_xy - base_pos[:, :2]
            dist_to_waypoint = np.linalg.norm(delta, axis=1)

        if np.any(completed_final):
            path_complete = path_complete.copy()
            path_complete[completed_final] = True
            info["_path_complete"] = path_complete

        path_s = self._path_arc_position(base_pos[:, :2], waypoint_idx)
        previous_path_s = np.asarray(info.get("_path_s", path_s), dtype=get_global_dtype())
        path_progress = path_s - previous_path_s

        target_heading = np.arctan2(delta[:, 1], delta[:, 0])  # (N,)

        # P-control: heading error → yaw rate.
        current_yaw = np_yaw_from_quat(base_quat)
        heading_error = np_wrap_to_pi(target_heading - current_yaw)
        previous_heading_error = np.asarray(
            info.get("_heading_error", heading_error), dtype=get_global_dtype()
        )
        same_heading_target = previous_target_idx == waypoint_idx
        heading_progress = np.where(
            same_heading_target,
            np.abs(previous_heading_error) - np.abs(heading_error),
            0.0,
        )
        yaw_rate = np.clip(
            self._path_cfg.heading_stiffness * heading_error,
            -self._path_cfg.yaw_rate_clip,
            self._path_cfg.yaw_rate_clip,
        )

        turn_angle = max(float(self._path_cfg.turn_in_place_angle), 1.0e-6)
        alignment_scale = np.clip(1.0 - np.abs(heading_error) / turn_angle, 0.0, 1.0)
        distance_scale = np.clip(
            dist_to_waypoint / max(float(self._path_cfg.slowdown_distance), 1.0e-6),
            0.0,
            1.0,
        )
        commands_arr[:, 0] = self._path_cfg.forward_speed * distance_scale * alignment_scale
        commands_arr[:, 1] = 0.0
        commands_arr[:, 2] = yaw_rate
        info["commands"] = commands_arr

        # Store coherent target state plus transition-based reward signals.
        info["_waypoint_delta"] = delta
        info["_waypoint_dist"] = dist_to_waypoint
        info["_waypoint_target_idx"] = waypoint_idx.copy()
        info["_path_s"] = path_s
        info["_path_progress"] = path_progress
        info["_heading_error"] = heading_error
        info["_heading_progress"] = heading_progress
        info["_waypoint_reached"] = new_frontier
        info["_waypoint_reward_multiplier"] = waypoint_reward_multiplier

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

        obs_dict["obs"] = np.concatenate(
            [obs_dict["obs"], waypoint_vec], axis=1, dtype=get_global_dtype()
        )
        obs_dict["critic"] = np.concatenate(
            [obs_dict["critic"], waypoint_vec], axis=1, dtype=get_global_dtype()
        )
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

    def _reward_path_progress(self, ctx: RewardContext) -> np.ndarray:
        """Signed, normalized reduction in distance to the active waypoint."""
        progress = np.asarray(
            ctx.info.get("_path_progress", np.zeros(ctx.num_envs)),
            dtype=get_global_dtype(),
        )
        expected_step = max(self._path_cfg.forward_speed * self._cfg.ctrl_dt, 1.0e-6)
        return np.clip(progress / expected_step, -1.0, 1.0)

    def _reward_waypoint_reached(self, ctx: RewardContext) -> np.ndarray:
        """Progressively larger one-shot bonus for each new path frontier."""
        reached = np.asarray(
            ctx.info.get("_waypoint_reached", np.zeros(ctx.num_envs, dtype=bool)), dtype=bool
        )
        multiplier = np.asarray(
            ctx.info.get("_waypoint_reward_multiplier", np.ones(ctx.num_envs)),
            dtype=get_global_dtype(),
        )
        return np.asarray(reached * multiplier, dtype=get_global_dtype())

    def _reward_heading_progress(self, ctx: RewardContext) -> np.ndarray:
        """Reward reduction in absolute heading error for the active segment."""
        progress = np.asarray(
            ctx.info.get("_heading_progress", np.zeros(ctx.num_envs)),
            dtype=get_global_dtype(),
        )
        expected_step = max(self._path_cfg.yaw_rate_clip * self._cfg.ctrl_dt, 1.0e-6)
        return np.clip(progress / expected_step, -1.0, 1.0)

    # ── Reward dispatch override ─────────────────────────────────

    def _init_reward_functions(self):
        super()._init_reward_functions()
        self._reward_fns["waypoint_proximity"] = self._reward_waypoint_proximity
        self._reward_fns["path_progress"] = self._reward_path_progress
        self._reward_fns["heading_progress"] = self._reward_heading_progress
        self._reward_fns["waypoint_reached"] = self._reward_waypoint_reached

    # ── DR provider override ─────────────────────────────────────

    def _init_domain_randomization(self, dr_provider=None):
        # Always wrap with path-follow provider so waypoint_idx is
        # initialised during env reset.
        base_kp = getattr(dr_provider, "_base_kp", None) if dr_provider is not None else None
        base_kd = getattr(dr_provider, "_base_kd", None) if dr_provider is not None else None
        super()._init_domain_randomization(G1PathFollowDRProvider(base_kp=base_kp, base_kd=base_kd))

    # ── State update (inject command update) ─────────────────────

    def update_state(self, state: NpEnvState) -> NpEnvState:
        self._update_commands(state.info)
        return super().update_state(state)

    def _compute_truncated(self, state: NpEnvState) -> np.ndarray:
        """End an episode on either timeout or successful path completion."""
        truncated = super()._compute_truncated(state)
        path_complete = np.asarray(
            state.info.get("_path_complete", np.zeros(self._num_envs, dtype=bool)), dtype=bool
        )
        np.logical_or(truncated, path_complete, out=truncated)
        return truncated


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
registry.register_env("G1PathFollow", G1PathFollowEnv, sim_backend="motrix")
