"""UniLab native desktop interactive and offscreen video playback helpers.

Routes any ``dexhand_bench`` task session through upstream UniLab's native
playback primitives (``PhysicsStateApplier``, ``PlaybackControls``, and
``render_play_mode``) without downstream Viser servers:

- ``interactive``: Native desktop MuJoCo passive OpenGL window
  (``mujoco.viewer.launch_passive``) driven strictly by backend state snapshots
  (``get_physics_state_snapshot`` -> ``PhysicsStateApplier`` -> ``mj_forward``).
- ``record``: Native headless video capture via ``unilab.visualization.playback.render_play_mode``
  (``env.run_playback(..., record_video=True)`` / MuJoCo EGL or OSMesa).
- ``none``: Headless execution with zero rendering overhead.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import mujoco
import mujoco.viewer
import numpy as np
import torch
from unisim.backend.base import CameraCfg

from unilab.visualization.interactive_playback import PlaybackControls
from unilab.visualization.playback_state import (
    PhysicsStateApplier,
    assert_physics_state_playback_supported,
)

SUPPORTED_RENDER_MODES: tuple[str, ...] = ("interactive", "record", "none")


def resolve_playback_mj_model(env: Any, env_index: int = 0) -> mujoco.MjModel:
    """Resolve a MuJoCo ``MjModel`` shell for snapshot playback."""
    model = env.get_playback_model(env_index)
    if isinstance(model, mujoco.MjModel):
        return model
    if isinstance(model, str):
        if model.lower().endswith(".mjb"):
            return mujoco.MjModel.from_binary_path(model)
        return mujoco.MjModel.from_xml_path(model)
    raise TypeError(f"Expected mujoco.MjModel or path from get_playback_model, got {type(model)!r}")


def build_camera_cfg(camera: dict[str, Any] | None) -> CameraCfg | None:
    """Convert a profile camera dict into UniSim's typed ``CameraCfg``."""
    if not camera:
        return None
    kwargs: dict[str, Any] = {
        "cam_distance": float(camera.get("distance", 0.55)),
        "cam_elevation": float(camera.get("elevation", -30.0)),
        "cam_azimuth": float(camera.get("azimuth", 125.0)),
    }
    if "lookat" in camera and camera["lookat"] is not None:
        look = [float(x) for x in camera["lookat"]]
        kwargs["cam_lookat"] = (look[0], look[1], look[2])
    return CameraCfg.from_kwargs(kwargs)


def run_interactive_playback(
    session: Any,
    *,
    env_index: int = 0,
    camera: dict[str, Any] | None = None,
    speed: float = 1.0,
    start_paused: bool = False,
) -> None:
    """Open UniLab's native MuJoCo passive desktop viewer for ``session``."""
    if sys.platform.startswith("linux") and not (
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    ):
        raise RuntimeError(
            "Native interactive rendering requires a desktop display (DISPLAY / WAYLAND_DISPLAY). "
            "Use --render-mode record to render an MP4 headlessly via EGL/OSMesa."
        )
    env = session.env
    assert_physics_state_playback_supported(env, entrypoint="dexhand_bench interactive")
    mj_model = resolve_playback_mj_model(env, env_index)
    viz_data = mujoco.MjData(mj_model)
    applier = PhysicsStateApplier(env, mj_model, env_index=env_index)
    controls = PlaybackControls(paused=start_paused, speed=speed)
    ctrl_dt = float(env.cfg.ctrl_dt)

    session.reset()

    def _on_key(keycode: int) -> None:
        if keycode == ord(" "):
            paused = controls.toggle_pause()
            print(f"[interactive] {'paused' if paused else 'resumed'} (Space)")
        elif keycode in (ord("N"), ord("n")):
            controls.request_single_step()
            if not controls.paused:
                controls.pause()
            print("[interactive] single step (N)")
        elif keycode in (ord("R"), ord("r"), 259):  # R or Backspace
            session.reset()
            print("[interactive] reset (R)")
        elif keycode in (ord("+"), ord("=")):
            controls.set_speed(controls.speed * 1.25)
            print(f"[interactive] speed={controls.speed:.2f}x")
        elif keycode in (ord("-"), ord("_")):
            controls.set_speed(controls.speed / 1.25)
            print(f"[interactive] speed={controls.speed:.2f}x")

    print("[interactive] Opening native MuJoCo viewer (Space=pause, N=step, R=reset, +/-=speed)")
    with mujoco.viewer.launch_passive(mj_model, viz_data, key_callback=_on_key) as viewer:
        viewer.opt.geomgroup[3] = 0
        state0 = session.physics_state()[env_index]
        applier.apply(state0, viz_data)
        if camera and hasattr(viewer, "cam"):
            if "lookat" in camera and camera["lookat"] is not None:
                viewer.cam.lookat[:] = np.asarray(camera["lookat"], dtype=np.float64)
            viewer.cam.distance = float(camera.get("distance", 0.55))
            viewer.cam.azimuth = float(camera.get("azimuth", 125.0))
            viewer.cam.elevation = float(camera.get("elevation", -30.0))
        viewer.sync()

        with torch.inference_mode():
            while viewer.is_running():
                t0 = time.perf_counter()
                if session.advance(controls):
                    snap = session.physics_state()[env_index]
                    applier.apply(snap, viz_data)
                    viewer.sync()
                target_dt = ctrl_dt / max(controls.speed, 1e-6)
                rem = target_dt - (time.perf_counter() - t0)
                if rem > 0:
                    time.sleep(min(rem, 0.05))


def _encode_frames_ffmpeg(frames: list[np.ndarray], output_video: Path, fps: int) -> str:
    """Encode RGB uint8 frames to H.264 MP4 using system ffmpeg when imageio-ffmpeg is absent."""
    import subprocess

    if not frames:
        raise RuntimeError("No frames captured from UniLab playback renderer")
    h, w = frames[0].shape[:2]
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{w}x{h}",
        "-framerate",
        str(max(1, int(fps))),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(output_video),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for frame in frames:
            proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
    finally:
        proc.stdin.close()
        ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg exited with status {ret} writing {output_video}")
    return str(output_video)


def run_record_playback(
    session: Any,
    *,
    output_video: Path | str,
    num_steps: int,
    camera: dict[str, Any] | None = None,
    render_spacing: float = 0.8,
    pre_recorded_states: list[np.ndarray] | None = None,
) -> str:
    """Record offscreen MP4 uniformly across all physics backends via ``unisim.visualization.render_many``."""
    from importlib.util import find_spec

    from unisim.visualization import render_many

    out_path = Path(output_video)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cam_cfg = build_camera_cfg(camera)
    always_step = PlaybackControls(paused=False, speed=1.0)

    env = session.env
    assert_physics_state_playback_supported(env, entrypoint="dexhand record")

    def _snap_np(val: Any) -> np.ndarray:
        if isinstance(val, torch.Tensor):
            return val.detach().cpu().numpy().copy()
        return np.asarray(val).copy()

    if pre_recorded_states is not None:
        state_list = list(pre_recorded_states)
    else:
        state_list = []
        with torch.inference_mode():
            session.reset()
            state_list.append(_snap_np(session.physics_state()))
            for _ in range(int(num_steps)):
                session.advance(always_step)
                state_list.append(_snap_np(session.physics_state()))

    model_file = str(
        env.cfg.scene.model_file
        or getattr(env.cfg.scene, "visual_model_file", None)
        or env.get_playback_model(0)
    )
    model_files = [model_file for _ in range(int(env.num_envs))]
    frames = render_many.render_states_get_frames(
        state_list,
        model_files,
        width=1280,
        height=720,
        camera_id=-1,
        cam_distance=cam_cfg.cam_distance if cam_cfg else 0.55,
        cam_elevation=cam_cfg.cam_elevation if cam_cfg else -30.0,
        cam_azimuth=cam_cfg.cam_azimuth if cam_cfg else 125.0,
        cam_lookat=cam_cfg.cam_lookat if cam_cfg else None,
        cam_fov=cam_cfg.cam_fov if cam_cfg else None,
        render_spacing=render_spacing,
    )
    fps = max(1, int(round(1.0 / float(getattr(env.cfg, "ctrl_dt", 1.0 / 60.0)))))
    if find_spec("imageio_ffmpeg") is not None:
        import imageio.v2 as imageio

        imageio.mimsave(
            str(out_path),
            [np.ascontiguousarray(f, dtype=np.uint8) for f in frames],
            fps=fps,
        )
        return str(out_path)
    return _encode_frames_ffmpeg(list(frames), out_path, fps=fps)


class NativePassiveViewer:
    """Thin step-by-step MuJoCo passive viewer backed by ``PhysicsStateApplier``."""

    def __init__(self, env: Any, *, env_index: int = 0, camera: dict[str, Any] | None = None):
        if sys.platform.startswith("linux") and not (
            os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
        ):
            raise RuntimeError(
                "Native desktop viewer requires DISPLAY / WAYLAND_DISPLAY; use --render-mode record."
            )
        assert_physics_state_playback_supported(env, entrypoint="dexhand_bench native viewer")
        self.env = env
        self.env_index = int(env_index)
        self.model = resolve_playback_mj_model(env, self.env_index)
        self.data = mujoco.MjData(self.model)
        self.applier = PhysicsStateApplier(env, self.model, env_index=self.env_index)
        self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
        self._viewer.opt.geomgroup[3] = 0
        if camera and hasattr(self._viewer, "cam"):
            if "lookat" in camera and camera["lookat"] is not None:
                self._viewer.cam.lookat[:] = np.asarray(camera["lookat"], dtype=np.float64)
            self._viewer.cam.distance = float(camera.get("distance", 0.55))
            self._viewer.cam.azimuth = float(camera.get("azimuth", 125.0))
            self._viewer.cam.elevation = float(camera.get("elevation", -30.0))

    def update(self) -> None:
        if self._viewer.is_running():
            snap = self.env.get_physics_state_snapshot()[self.env_index]
            self.applier.apply(snap, self.data)
            self._viewer.sync()

    def is_running(self) -> bool:
        return bool(self._viewer.is_running())

    def close(self) -> None:
        self._viewer.close()


__all__ = [
    "NativePassiveViewer",
    "SUPPORTED_RENDER_MODES",
    "build_camera_cfg",
    "resolve_playback_mj_model",
    "run_interactive_playback",
    "run_record_playback",
]
