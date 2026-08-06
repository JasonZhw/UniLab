from types import SimpleNamespace

import numpy as np
import pytest

from unilab.base.backend.mujoco import playback


class _FakeBackend:
    def get_base_pos(self) -> np.ndarray:
        return np.zeros((1, 3), dtype=np.float32)


class _FakeEnv:
    cfg = SimpleNamespace(ctrl_dt=0.01, render_spacing=1.0)
    _backend = _FakeBackend()


def test_frame_stride_steps_full_episode_and_preserves_video_duration(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    step_count = 0
    rendered_state_count = 0
    written_fps = 0

    def step(obs: int) -> int:
        nonlocal step_count
        step_count += 1
        return obs + 1

    def render_states(state_list, *_args, **_kwargs):
        nonlocal rendered_state_count
        rendered_state_count = len(state_list)
        return [np.zeros((2, 2, 3), dtype=np.uint8) for _ in state_list]

    def write_video(_path: str, _frames, *, fps: int) -> None:
        nonlocal written_fps
        written_fps = fps

    monkeypatch.setattr(playback, "resolve_render_play_model_files", lambda *_a, **_kw: "x.xml")
    monkeypatch.setattr(playback, "write_playback_video", write_video)
    from unilab.visualization import render_many

    monkeypatch.setattr(render_many, "render_states_get_frames", render_states)

    output = tmp_path / "play.mp4"
    result = playback.run_mujoco_playback(
        env=_FakeEnv(),
        initialize=lambda: 0,
        step=step,
        num_steps=25,
        output_video=output,
        render_spacing=None,
        headless=True,
        record_video=True,
        frame_state_getter=lambda: np.zeros((1, 2), dtype=np.float32),
        camera_kwargs={"frame_stride": 10},
    )

    assert result == str(output)
    assert step_count == 25
    assert rendered_state_count == 3
    assert written_fps == 10


def test_frame_stride_must_be_positive(tmp_path) -> None:
    with pytest.raises(ValueError, match="frame_stride must be at least 1"):
        playback.run_mujoco_playback(
            env=_FakeEnv(),
            initialize=lambda: 0,
            step=lambda obs: obs,
            num_steps=1,
            output_video=tmp_path / "play.mp4",
            render_spacing=None,
            headless=True,
            record_video=True,
            frame_state_getter=lambda: np.zeros((1, 2), dtype=np.float32),
            camera_kwargs={"frame_stride": 0},
        )


def test_topdown_camera_replaces_default_video_camera(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    render_calls: list[dict] = []
    written_paths: list[str] = []

    def render_states(_states, *_args, **kwargs):
        render_calls.append(kwargs)
        return [np.zeros((2, 2, 3), dtype=np.uint8)]

    def write_video(path: str, _frames, *, fps: int) -> None:
        assert fps == 100
        written_paths.append(path)

    monkeypatch.setattr(playback, "resolve_render_play_model_files", lambda *_a, **_kw: "x.xml")
    monkeypatch.setattr(playback, "write_playback_video", write_video)
    from unilab.visualization import render_many

    monkeypatch.setattr(render_many, "render_states_get_frames", render_states)

    output = tmp_path / "play.mp4"
    path_positions = np.array([[-4.0, -2.0, 0.01], [4.0, 2.0, 0.01]], dtype=np.float32)
    playback.run_mujoco_playback(
        env=_FakeEnv(),
        initialize=lambda: 0,
        step=lambda obs: obs,
        num_steps=1,
        output_video=output,
        render_spacing=None,
        headless=True,
        record_video=True,
        frame_state_getter=lambda: np.zeros((1, 2), dtype=np.float32),
        camera_kwargs={
            "camera_mode": "topdown",
            "topdown_margin": 1.2,
        },
        path_positions=path_positions,
    )

    assert written_paths == [str(output)]
    assert len(render_calls) == 1
    assert render_calls[0]["cam_elevation"] == -90.0
    assert render_calls[0]["cam_lookat"] == [0.0, 0.0, 0.0]
    assert render_calls[0]["cam_distance"] > 0.0


def test_default_camera_uses_tracking_view_without_topdown_overlays(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    tracking_calls: list[dict] = []

    def render_tracking(_states, *_args, **kwargs):
        tracking_calls.append(kwargs)
        return [np.zeros((2, 2, 3), dtype=np.uint8)]

    def fail_free_camera(*_args, **_kwargs):
        raise AssertionError("default tracking mode must not use the top-down/free-camera renderer")

    monkeypatch.setattr(playback, "resolve_render_play_model_files", lambda *_a, **_kw: "x.xml")
    monkeypatch.setattr(playback, "write_playback_video", lambda *_a, **_kw: None)
    from unilab.visualization import render_many

    monkeypatch.setattr(render_many, "render_states_get_frames", fail_free_camera)
    monkeypatch.setattr(render_many, "render_states_get_frames_tracking", render_tracking)

    path_positions = np.array([[-4.0, -2.0, 0.01], [4.0, 2.0, 0.01]], dtype=np.float32)
    playback.run_mujoco_playback(
        env=_FakeEnv(),
        initialize=lambda: 0,
        step=lambda obs: obs,
        num_steps=1,
        output_video=tmp_path / "play.mp4",
        render_spacing=None,
        headless=True,
        record_video=True,
        frame_state_getter=lambda: np.zeros((1, 2), dtype=np.float32),
        camera_kwargs={
            "camera_mode": "default",
            "cam_tracking": True,
            "cam_distance": 4.0,
            "cam_elevation": -10.0,
            "cam_azimuth": 90.0,
        },
        path_positions=path_positions,
        trail_positions_list=[path_positions],
    )

    assert len(tracking_calls) == 1
    assert tracking_calls[0]["cam_distance"] == pytest.approx(4.0)
    assert tracking_calls[0]["cam_elevation"] == pytest.approx(-10.0)
    assert tracking_calls[0]["cam_azimuth"] == pytest.approx(90.0)
    assert tracking_calls[0]["path_positions"] is None
    assert tracking_calls[0]["trail_positions_list"] is None
