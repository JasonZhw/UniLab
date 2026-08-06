"""MuJoCo-owned playback execution helpers."""

from __future__ import annotations

import tempfile
from os import PathLike
from pathlib import Path
from typing import Any, Callable, TypeVar

import numpy as np

from unilab.base.backend.playback_common import env_cfg_value, write_playback_video
from unilab.base.scene import SceneCfg

ObsT = TypeVar("ObsT")

_VIDEO_WIDTH = 1280
_VIDEO_HEIGHT = 720
_DEFAULT_FREE_CAMERA_FOVY_DEG = 45.0


def resolve_topdown_camera(
    path_positions: np.ndarray,
    *,
    margin: float,
    width: int = _VIDEO_WIDTH,
    height: int = _VIDEO_HEIGHT,
) -> tuple[float, list[float]]:
    """Fit a vertical free camera around the complete XY path."""
    points = np.asarray(path_positions, dtype=np.float32)
    if points.ndim != 2 or points.shape[0] == 0 or points.shape[1] < 2:
        raise ValueError("Top-down playback requires non-empty path_positions with XY data.")
    if margin < 1.0:
        raise ValueError("Top-down playback margin must be at least 1.0.")

    xy_min = np.min(points[:, :2], axis=0)
    xy_max = np.max(points[:, :2], axis=0)
    center = (xy_min + xy_max) * 0.5
    half_extent = (xy_max - xy_min) * 0.5
    aspect = float(width) / float(height)
    required_vertical_half_extent = max(
        float(half_extent[1]), float(half_extent[0]) / aspect, 1.0
    )
    half_fovy = np.deg2rad(_DEFAULT_FREE_CAMERA_FOVY_DEG * 0.5)
    distance = margin * required_vertical_half_extent / float(np.tan(half_fovy))
    return distance, [float(center[0]), float(center[1]), 0.0]


def run_mujoco_playback(
    *,
    env: Any,
    initialize: Callable[[], ObsT],
    step: Callable[[ObsT], ObsT],
    num_steps: int | None,
    output_video: str | PathLike[str] | None,
    render_spacing: float | None,
    headless: bool,
    record_video: bool,
    frame_state_getter: Callable[[], np.ndarray] | None,
    camera_kwargs: dict[str, Any] | None,
    extra_data_getter: Callable[[], np.ndarray | None] | None = None,
    path_positions: np.ndarray | None = None,
    trail_positions_list: list | None = None,
) -> str | None:
    if not headless:
        raise NotImplementedError("MuJoCo play mode does not support interactive rendering here.")
    if not record_video:
        raise ValueError("MuJoCo play rendering requires record_video=true.")
    if num_steps is None:
        raise ValueError("MuJoCo play rendering requires a finite num_steps value.")
    if output_video is None:
        raise ValueError("MuJoCo play rendering requires an output_video path.")
    if frame_state_getter is None:
        frame_state_getter = env.get_physics_state_snapshot
    assert frame_state_getter is not None

    cam_kw = dict(camera_kwargs or {})
    frame_stride = int(cam_kw.pop("frame_stride", 1))
    if frame_stride < 1:
        raise ValueError("MuJoCo playback frame_stride must be at least 1.")
    camera_mode = str(cam_kw.pop("camera_mode", "default")).strip().lower()
    if camera_mode not in {"default", "topdown"}:
        raise ValueError("MuJoCo playback camera_mode must be 'default' or 'topdown'.")
    topdown_margin = float(cam_kw.pop("topdown_margin", 1.15))
    if camera_mode == "topdown" and path_positions is None:
        raise ValueError("Top-down playback requires path_positions.")

    obs = initialize()
    state_list = []
    marker_list: list[np.ndarray | None] = []
    trail_frames: list[np.ndarray] = []
    for step_idx in range(num_steps):
        obs = step(obs)
        # Step the policy at the full control frequency, but allow long
        # recordings to retain only a subset of frames. MuJoCo renders after
        # collection, so retaining every frame can otherwise consume tens of
        # gigabytes before video encoding starts.
        capture_frame = (step_idx + 1) % frame_stride == 0 or step_idx + 1 == num_steps
        if not capture_frame:
            continue
        state_list.append(np.asarray(frame_state_getter(), dtype=np.float32).copy())
        if extra_data_getter is not None:
            marker = extra_data_getter()
            marker_list.append(
                np.asarray(marker, dtype=np.float32).copy() if marker is not None else None
            )
        else:
            marker_list.append(None)
        # Collect robot base position for trail rendering.
        try:
            bp = np.asarray(env._backend.get_base_pos(), dtype=np.float32).copy()
            trail_frames.append(bp)  # (num_envs, 3)
        except Exception:
            trail_frames.append(np.zeros((state_list[0].shape[0], 3), dtype=np.float32))

    marker_positions_list = (
        marker_list if any(marker is not None for marker in marker_list) else None
    )

    # Build cumulative trail: frame i shows positions from step 0..i.
    if trail_positions_list is None and trail_frames:
        trail_positions_list = [
            np.concatenate(trail_frames[: i + 1], axis=0) for i in range(len(trail_frames))
        ]

    from unilab.visualization import render_many

    use_tracking = bool(cam_kw.pop("cam_tracking", False))
    tracking_env_idx = int(cam_kw.pop("cam_tracking_env_idx", 0))
    tracking_extra_envs = int(cam_kw.pop("cam_tracking_extra_envs", 2))
    effective_spacing = (
        float(render_spacing)
        if render_spacing is not None
        else float(env_cfg_value(env, "render_spacing", 1.0))
    )
    with tempfile.TemporaryDirectory(prefix="unilab-playback-models-") as tmp_dir:
        model_files = resolve_render_play_model_files(
            env,
            num_envs=state_list[0].shape[0],
            tmp_dir=tmp_dir,
        )

        if camera_mode == "topdown":
            assert path_positions is not None
            topdown_distance, topdown_lookat = resolve_topdown_camera(
                path_positions,
                margin=topdown_margin,
                width=_VIDEO_WIDTH,
                height=_VIDEO_HEIGHT,
            )
            frames = render_many.render_states_get_frames(
                state_list,
                model_files,
                width=_VIDEO_WIDTH,
                height=_VIDEO_HEIGHT,
                camera_id=-1,
                cam_distance=topdown_distance,
                cam_elevation=-90.0,
                cam_azimuth=90.0,
                cam_lookat=topdown_lookat,
                render_spacing=effective_spacing,
                marker_positions_list=marker_positions_list,
                path_positions=path_positions,
                trail_positions_list=trail_positions_list,
            )
        elif use_tracking:
            frames = render_many.render_states_get_frames_tracking(
                state_list,
                model_files,
                width=_VIDEO_WIDTH,
                height=_VIDEO_HEIGHT,
                tracking_env_idx=tracking_env_idx,
                max_extra_envs=tracking_extra_envs,
                cam_distance=cam_kw.get("cam_distance", 2.0),
                cam_elevation=cam_kw.get("cam_elevation", -20),
                cam_azimuth=cam_kw.get("cam_azimuth", 90),
                render_spacing=effective_spacing,
                marker_positions_list=marker_positions_list,
                # The full route and accumulated trail belong to the top-down
                # evidence view.  Omitting them here keeps the default tracking
                # view focused on gait, posture, and turning behaviour.
                path_positions=None,
                trail_positions_list=None,
            )
        else:
            frames = render_many.render_states_get_frames(
                state_list,
                model_files,
                width=_VIDEO_WIDTH,
                height=_VIDEO_HEIGHT,
                camera_id=-1,
                render_spacing=effective_spacing,
                marker_positions_list=marker_positions_list,
                path_positions=None,
                trail_positions_list=None,
                **cam_kw,
            )

        if not frames:
            # Rendering was skipped (e.g. no usable off-screen GL backend on a
            # headless host). render_many already warned with actionable guidance;
            # don't fail the eval/play run — just skip the video export.
            print(f"[playback] No frames rendered; skipping video export to {output_video}.")
            return None

        ctrl_dt = float(env_cfg_value(env, "ctrl_dt", 1.0 / 60.0))
        video_fps = max(1, int(round(1.0 / (ctrl_dt * frame_stride))))
        write_playback_video(str(output_video), frames, fps=video_fps)
    return str(output_video)


def _configured_model_file(env: Any) -> str | None:
    cfg = getattr(env, "cfg", None)
    scene = getattr(cfg, "scene", None) if cfg is not None else None
    if scene is None:
        return None
    if not isinstance(scene, SceneCfg):
        raise TypeError("env.cfg.scene must be a SceneCfg")
    return scene.model_file


def _visual_model_file(env: Any) -> str | None:
    backend = getattr(env, "_backend", None)
    backend_visual_model_file = getattr(backend, "scene_visual_model_file", None)
    if backend_visual_model_file:
        return str(backend_visual_model_file)
    return _configured_model_file(env)


def resolve_render_play_model_files(
    env: Any,
    *,
    num_envs: int,
    tmp_dir: str | Path,
) -> str | list[str]:
    """Resolve visual MuJoCo model files for offline play/video export."""
    visual_model_file = _visual_model_file(env)
    if not hasattr(env, "get_playback_model"):
        if visual_model_file is None:
            raise ValueError("MuJoCo playback requires either cfg.scene or get_playback_model().")
        return visual_model_file

    first_model = env.get_playback_model(0)
    if isinstance(first_model, (str, Path)):
        return str(first_model)

    import mujoco as _mujoco

    mujoco: Any = _mujoco

    visual_base = (
        mujoco.MjModel.from_xml_path(visual_model_file) if visual_model_file is not None else None
    )
    tmp_root = Path(tmp_dir)
    path_by_model_id: dict[int, str] = {}
    model_files: list[str] = []
    for env_idx in range(num_envs):
        playback_model = env.get_playback_model(env_idx)
        if isinstance(playback_model, (str, Path)):
            model_files.append(str(playback_model))
            continue
        key = id(playback_model)
        saved = path_by_model_id.get(key)
        if saved is None:
            output_path = tmp_root / f"model_{len(path_by_model_id)}.mjb"
            if visual_model_file is None or visual_base is None:
                mujoco.mj_saveModel(playback_model, str(output_path))
                saved = str(output_path)
            else:
                saved = materialize_visual_playback_model(
                    visual_model_file=visual_model_file,
                    visual_base_model=visual_base,
                    playback_model=playback_model,
                    output_path=output_path,
                )
            path_by_model_id[key] = saved
        model_files.append(saved)

    if len(set(model_files)) == 1:
        return model_files[0]
    return model_files


def materialize_visual_playback_model(
    *,
    visual_model_file: str,
    visual_base_model: Any,
    playback_model: Any,
    output_path: str | Path,
) -> str:
    """Compile a visual MuJoCo model using geom sizes from a playback model."""
    import mujoco as _mujoco

    mujoco: Any = _mujoco

    spec = mujoco.MjSpec.from_file(visual_model_file)
    for geom_id in range(visual_base_model.ngeom):
        geom_name = mujoco.mj_id2name(visual_base_model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
        if not geom_name:
            continue
        playback_geom_id = mujoco.mj_name2id(playback_model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
        if playback_geom_id < 0:
            continue
        geom = spec.geom(geom_name)
        if geom is None:
            continue
        geom.size = list(np.asarray(playback_model.geom_size[playback_geom_id], dtype=np.float64))

    visual_model = spec.compile()
    output = Path(output_path)
    mujoco.mj_saveModel(visual_model, str(output))
    return str(output)
