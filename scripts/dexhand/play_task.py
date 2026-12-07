"""Play a floating dexterous-hand task through UniLab's native playback modes.

Supports UniLab's native desktop ``interactive`` viewer (MuJoCo passive OpenGL
window via ``PhysicsStateApplier``) and native headless ``record`` mode
(``unilab.visualization.playback.render_play_mode``). Downstream Viser wrappers
have been removed.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import torch

from scripts.dexhand.floating_benchmark import (
    FloatingTaskPlaybackSession,
    build_floating_env_cfg,
    build_floating_task_scene,
    load_floating_registry,
)
from scripts.dexhand.floating_hand import SUPPORTED_HANDS
from scripts.dexhand.kinematics import available_kinematics_backends
from scripts.dexhand.native_playback import (
    run_interactive_playback,
    run_record_playback,
)
from scripts.dexhand.physbench_bridge import (
    prepare_physbench_scene_xml,
    resolve_physbench_contact_profile,
    resolve_timestep_preset,
)
from scripts.dexhand.physics_backend import (
    SUPPORTED_PHYSICS_BACKENDS,
    create_benchmark_env,
)
from unilab.tasks.dexhand import get_floating_task_spec


class InsertionDiagnosticPlaybackSession:
    """Backward-compatible native playback session for legacy diagnostic scenes."""

    def __init__(self, env, profile, robot):
        self.env = env
        self.profile = profile
        self.robot = robot
        self.step_count = 0
        self.joint_index = {name: index for index, name in enumerate(robot["joint_names"])}

    def reset(self):
        obs, _info = self.env.reset()
        self.step_count = 0
        return obs

    def advance(self, controls) -> bool:
        if not controls.consume_step_permission():
            return False
        if self.step_count >= self.profile["steps"]:
            self.reset()
            return True
        self.step_count += 1
        action = torch.zeros((self.env.num_envs, len(self.joint_index)), device=self.env.device)
        amplitude = np.sin(np.pi * self.step_count / (self.profile["steps"] + 1)) ** 2
        for name, offset in self.robot["probe_joint_offsets"].items():
            action[0, self.joint_index[name]] = offset * amplitude
        result = self.env.step(action)
        if result.terminated.any() or result.truncated.any():
            self.reset()
        return True

    def physics_state(self):
        return self.env.get_physics_state_snapshot()


def main() -> int:
    known_tasks = tuple(sorted(load_floating_registry()))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=known_tasks)
    parser.add_argument("--robot", choices=SUPPORTED_HANDS, default="wuji")
    parser.add_argument("--sim", choices=SUPPORTED_PHYSICS_BACKENDS, default="mujoco")
    parser.add_argument("--kinematics", choices=available_kinematics_backends(), default="mujoco_dls")
    parser.add_argument(
        "--render-mode",
        choices=("interactive", "record", "none"),
        default="interactive",
        help="UniLab native desktop viewer ('interactive'), headless MP4 capture ('record'), or headless step ('none')",
    )
    parser.add_argument(
        "--output-video",
        type=Path,
        default=None,
        help="Output MP4 path when --render-mode=record (defaults to runs/<task>_<robot>/preview.mp4)",
    )
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--num-envs", type=int, default=2)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--start-paused", action="store_true")
    parser.add_argument("--contact-profile", default="default")
    parser.add_argument("--timestep-preset", default="dexhand_default")
    parser.add_argument("--sim-dt", type=float, default=None)
    parser.add_argument("--ctrl-dt", type=float, default=None)
    args = parser.parse_args()

    raw_spec, _ = get_floating_task_spec(args.task)
    eff_sim_dt, eff_ctrl_dt, _ = resolve_timestep_preset(
        args.timestep_preset,
        default_sim_dt=float(raw_spec["sim_dt"]),
        default_ctrl_dt=float(raw_spec["ctrl_dt"]),
        sim_dt_override=args.sim_dt,
        ctrl_dt_override=args.ctrl_dt,
    )
    contact_profile_spec = resolve_physbench_contact_profile(args.contact_profile, args.sim)
    scene_xml, scene_receipt = build_floating_task_scene(args.task, args.robot)
    eff_scene_xml = scene_xml
    if contact_profile_spec is not None:
        tmp_dir = Path(tempfile.mkdtemp(prefix=f"dexhand_play_{args.task}_"))
        eff_scene_xml, _, _ = prepare_physbench_scene_xml(
            scene_xml,
            scene_receipt,
            sim_backend=args.sim,
            output_dir=tmp_dir,
            contact_profile_spec=contact_profile_spec,
            inject_contact_sensors=False,
        )
    env_cfg, spec, _contract, _, _ = build_floating_env_cfg(
        args.task,
        args.robot,
        scene_xml=eff_scene_xml,
        scene_receipt=scene_receipt,
        sim_dt_override=eff_sim_dt,
        ctrl_dt_override=eff_ctrl_dt,
        env_cfg_overrides=(contact_profile_spec or {}).get("env_cfg"),
    )
    env, _backend_report = create_benchmark_env(
        env_cfg,
        num_envs=args.num_envs,
        sim_backend=args.sim,
    )
    try:
        session = FloatingTaskPlaybackSession(
            env,
            task_id=args.task,
            spec=spec,
            scene_xml=eff_scene_xml,
            scene_receipt=scene_receipt,
            kinematics_backend=args.kinematics,
            max_steps=args.steps,
        )
        if args.render_mode == "record":
            out_video = args.output_video or (
                REPO_ROOT / f"runs/play_{args.task}_{args.robot}/preview.mp4"
            )
            saved = run_record_playback(
                session,
                output_video=out_video,
                num_steps=session.max_steps,
                camera=spec.get("camera"),
            )
            print(f"[record] Saved native UniLab playback video: {saved}")
        elif args.render_mode == "none":
            from unilab.visualization.interactive_playback import PlaybackControls

            ctl = PlaybackControls(paused=False, speed=1.0)
            with torch.inference_mode():
                session.reset()
                for _ in range(int(session.max_steps)):
                    session.advance(ctl)
            print(f"[none] Completed {session.max_steps} headless steps on {args.sim} ({args.task})")
        else:
            run_interactive_playback(
                session,
                camera=spec.get("camera"),
                speed=args.speed,
                start_paused=args.start_paused,
            )
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
