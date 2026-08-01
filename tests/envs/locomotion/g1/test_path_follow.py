from types import SimpleNamespace

import numpy as np
import pytest

from unilab.envs.locomotion.common.rewards import RewardContext
from unilab.envs.locomotion.g1.path_follow import G1PathFollowEnv, PathFollowConfig


class _Backend:
    def __init__(self, pos: tuple[float, float], yaw: float = 0.0) -> None:
        self._pos = np.asarray([[pos[0], pos[1], 0.75]], dtype=np.float32)
        self._quat = np.asarray(
            [[np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)]], dtype=np.float32
        )

    def get_base_pos(self) -> np.ndarray:
        return self._pos

    def get_base_quat(self) -> np.ndarray:
        return self._quat


def _env_at(pos: tuple[float, float]) -> G1PathFollowEnv:
    env = object.__new__(G1PathFollowEnv)
    env._backend = _Backend(pos)
    env._path_cfg = PathFollowConfig(
        waypoint_threshold=0.15,
        forward_speed=0.3,
        heading_stiffness=3.0,
        turn_in_place_angle=0.8,
        slowdown_distance=0.5,
        waypoint_pass_distance=0.4,
        path_loop=False,
    )
    env._path_waypoints = np.asarray([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]], dtype=np.float32)
    env._num_waypoints = len(env._path_waypoints)
    env._path_segment_lengths = np.asarray([1.0, 1.0], dtype=np.float32)
    env._path_cumulative_lengths = np.asarray([0.0, 1.0, 2.0], dtype=np.float32)
    env._path_total_length = 2.0
    env._num_envs = 1
    env._cfg = SimpleNamespace(ctrl_dt=0.02, max_episode_steps=60_000)
    return env


def test_vertex_switch_stops_forward_motion_until_aligned() -> None:
    env = _env_at((1.0, 0.0))
    info = {
        "commands": np.zeros((1, 3), dtype=np.float32),
        "waypoint_idx": np.asarray([1], dtype=np.int32),
        "_waypoint_dist": np.asarray([0.1], dtype=np.float32),
        "_waypoint_target_idx": np.asarray([1], dtype=np.int32),
    }

    env._update_commands(info)

    assert info["waypoint_idx"].tolist() == [2]
    assert info["_waypoint_reached"].tolist() == [True]
    assert info["_waypoint_reward_multiplier"][0] == pytest.approx(1.5)
    np.testing.assert_allclose(info["_waypoint_delta"], [[0.0, 1.0]])
    assert info["commands"][0, 0] == pytest.approx(0.0)
    assert info["commands"][0, 2] == pytest.approx(2.0)


def test_crossing_waypoint_plane_advances_after_small_overshoot() -> None:
    env = _env_at((1.1, 0.2))
    info = {
        "commands": np.zeros((1, 3), dtype=np.float32),
        "waypoint_idx": np.asarray([1], dtype=np.int32),
    }

    env._update_commands(info)

    assert info["waypoint_idx"].tolist() == [2]
    assert info["_waypoint_reached"].tolist() == [True]


def test_ordered_arc_progress_is_continuous_across_corner() -> None:
    env = _env_at((1.0, 0.0))
    info = {
        "commands": np.zeros((1, 3), dtype=np.float32),
        "waypoint_idx": np.asarray([1], dtype=np.int32),
        "_path_s": np.asarray([0.9], dtype=np.float32),
    }

    env._update_commands(info)

    assert info["waypoint_idx"].tolist() == [2]
    assert info["_path_s"][0] == pytest.approx(1.0)
    assert info["_path_progress"][0] == pytest.approx(0.1)


def test_final_waypoint_bonus_is_one_shot_when_path_does_not_loop() -> None:
    env = _env_at((1.0, 1.0))
    info = {
        "commands": np.zeros((1, 3), dtype=np.float32),
        "waypoint_idx": np.asarray([2], dtype=np.int32),
        "max_waypoint_idx": np.asarray([1], dtype=np.int32),
    }

    env._update_commands(info)
    assert info["_waypoint_reached"].tolist() == [True]
    assert info["_waypoint_reward_multiplier"][0] == pytest.approx(2.0)

    env._update_commands(info)
    assert info["_waypoint_reached"].tolist() == [False]
    assert info["_waypoint_reward_multiplier"][0] == pytest.approx(0.0)


def test_path_completion_truncates_successful_episode() -> None:
    env = _env_at((0.0, 0.0))
    state = SimpleNamespace(
        info={
            "steps": np.asarray([100], dtype=np.uint32),
            "_path_complete": np.asarray([True]),
        }
    )

    assert env._compute_truncated(state).tolist() == [True]


def test_path_progress_reward_is_signed_and_normalized() -> None:
    env = _env_at((0.0, 0.0))
    ctx = RewardContext(
        info={"_path_progress": np.asarray([0.006, -0.003], dtype=np.float32)},
        linvel=np.zeros((2, 3), dtype=np.float32),
        gyro=np.zeros((2, 3), dtype=np.float32),
        dof_pos=np.zeros((2, 1), dtype=np.float32),
        num_envs=2,
    )

    reward = env._reward_path_progress(ctx)

    np.testing.assert_allclose(reward, [1.0, -0.5], atol=1.0e-6)


def test_heading_progress_rewards_turning_toward_segment() -> None:
    env = _env_at((1.0, 0.0))
    info = {
        "commands": np.zeros((1, 3), dtype=np.float32),
        "waypoint_idx": np.asarray([2], dtype=np.int32),
        "_waypoint_target_idx": np.asarray([2], dtype=np.int32),
        "_heading_error": np.asarray([1.7], dtype=np.float32),
    }

    env._update_commands(info)

    assert info["_heading_error"][0] == pytest.approx(np.pi / 2.0)
    assert info["_heading_progress"][0] == pytest.approx(1.7 - np.pi / 2.0)


def test_heading_progress_reward_is_signed_and_normalized() -> None:
    env = _env_at((0.0, 0.0))
    ctx = RewardContext(
        info={"_heading_progress": np.asarray([0.04, -0.02], dtype=np.float32)},
        linvel=np.zeros((2, 3), dtype=np.float32),
        gyro=np.zeros((2, 3), dtype=np.float32),
        dof_pos=np.zeros((2, 1), dtype=np.float32),
        num_envs=2,
    )

    reward = env._reward_heading_progress(ctx)

    np.testing.assert_allclose(reward, [1.0, -0.5], atol=1.0e-6)
