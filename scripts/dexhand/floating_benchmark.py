"""End-to-end arm-free floating dexterous hand benchmark runner and task registry.

Supports all 21 core tasks (G01-G06, H01-H03, I01-I03, M01-M03, P01-P03, R01-R03)
plus extensible tasks (#22+) across:
- Multiple floating hand embodiments (``wuji``, ``allegro``, ``sharpa``)
- Pluggable kinematics backends (``mujoco_dls``, ``pinocchio``, ``mink``, ``curobo``)
- Pluggable physics backends (``mujoco``, ``motrix``, ``mjwarp``, ``newton``, ``superdex``, ...)
- UniLab native rendering (``interactive`` desktop viewer, ``record`` MP4, ``none``)
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from scripts.dexhand.floating_controllers import (
    FloatingDoorUnlatchController,
    FloatingFaucetSequenceController,
    FloatingGraspIKController,
    FloatingInHandReorientController,
    FloatingPushSlideController,
)
from scripts.dexhand.floating_hand import SUPPORTED_HANDS
from scripts.dexhand.floating_scenes import build_floating_scene, floating_scene_dir
from scripts.dexhand.floating_signals import TaskSignalEvaluator, quat_geodesic_rad
from scripts.dexhand.kinematics import (
    available_kinematics_backends,
    create_kinematics_backend,
    inspect_kinematics_backends,
)
from scripts.dexhand.native_playback import (
    SUPPORTED_RENDER_MODES,
    run_interactive_playback,
    run_record_playback,
)
from scripts.dexhand.physics_backend import (
    SUPPORTED_PHYSICS_BACKENDS,
    create_benchmark_env,
    inspect_all_physics_backends,
    read_tracked_objects_state,
    resolve_entity_body_names,
    synchronize_backend,
)
from unilab.tasks.dexhand import (
    DEXHAND_CONF_ROOT,
    evaluate,
    get_floating_task_spec,
    get_task_instruction,
    load_floating_registry,
    register_floating_task,
    validate_spec,
)

quat_rotation_error_rad = quat_geodesic_rad


def build_floating_task_scene(
    task_id: str,
    robot_kind: str = "wuji",
    *,
    output_dir: Path | None = None,
    seed: int = 0,
    perturb_xy_m: float = 0.0,
    perturb_yaw_rad: float = 0.0,
) -> tuple[Path, dict[str, Any]]:
    """Compose a floating-hand MJCF scene for ``task_id`` and ``robot_kind``."""
    spec, _contract = get_floating_task_spec(task_id)
    return build_floating_scene(
        task_id,
        spec,
        robot_kind=robot_kind,
        output_dir=output_dir,
        seed=seed,
        perturb_xy_m=perturb_xy_m,
        perturb_yaw_rad=perturb_yaw_rad,
    )


def build_floating_env_cfg(
    task_id: str,
    robot_kind: str = "wuji",
    *,
    scene_xml: Path | None = None,
    scene_receipt: dict[str, Any] | None = None,
    sim_dt_override: float | None = None,
    ctrl_dt_override: float | None = None,
    env_cfg_overrides: dict[str, Any] | None = None,
):
    spec, contract = get_floating_task_spec(task_id)
    if scene_xml is None or scene_receipt is None:
        scene_xml, scene_receipt = build_floating_task_scene(task_id, robot_kind)
    robot_meta = scene_receipt["robot"]
    entity_bodies = list(scene_receipt["entity_bodies"])
    entity_joints = list(scene_receipt["entity_joints"])

    with initialize_config_dir(version_base=None, config_dir=str(DEXHAND_CONF_ROOT)):
        cfg = compose(config_name="floating_hand_env")
    OmegaConf.set_struct(cfg, False)
    cfg.env.scene.model_file = str(Path(scene_xml).resolve())
    for key in ("root_body_name", "joint_names", "actuator_names", "body_names"):
        cfg.env.scene.entities.robot[key] = robot_meta[key]
    cfg.env.scene.entities.objects.root_body_name = entity_bodies[0]
    cfg.env.scene.entities.objects.body_names = entity_bodies
    if entity_joints:
        cfg.env.scene.entities.objects.joint_names = entity_joints
    cfg.env.observations.policy.terms.object_state.params.body_names = entity_bodies
    cfg.env.metrics.object_height_m.params.body_names = entity_bodies
    eff_sim_dt = float(sim_dt_override) if sim_dt_override is not None else float(spec["sim_dt"])
    eff_ctrl_dt = float(ctrl_dt_override) if ctrl_dt_override is not None else float(spec["ctrl_dt"])
    cfg.env.sim_dt = eff_sim_dt
    cfg.env.ctrl_dt = eff_ctrl_dt
    cfg.env.max_episode_seconds = float(contract["benchmark"]["episode"]["timeout_s"])
    for ov_k, ov_v in (env_cfg_overrides or {}).items():
        cfg.env[ov_k] = ov_v
    spec_eff = {**spec, "sim_dt": eff_sim_dt, "ctrl_dt": eff_ctrl_dt}
    return cfg.env, spec_eff, contract, scene_xml, scene_receipt


class FloatingTaskPlaybackSession:
    """UniLab native playback session supporting all 21+ tasks & pluggable backends."""

    def __init__(
        self,
        env: Any,
        *,
        task_id: str,
        spec: dict[str, Any],
        scene_xml: Path,
        scene_receipt: dict[str, Any],
        kinematics_backend: str = "mujoco_dls",
        max_steps: int | None = None,
    ) -> None:
        self.env = env
        self.task_id = task_id
        self.spec = spec
        self.scene_xml = Path(scene_xml)
        self.scene_receipt = scene_receipt
        self.robot = scene_receipt["robot"]
        self.entity_bodies = tuple(scene_receipt["entity_bodies"])
        self.entity_joints = tuple(scene_receipt["entity_joints"])
        self.kinematics = create_kinematics_backend(kinematics_backend, self.scene_xml, self.robot)
        self.ctrl_dt = float(spec["ctrl_dt"])
        self.step_count = 0
        self.home: np.ndarray | None = None
        self.controller: Any = None
        self.max_steps = max_steps or self._default_steps()

    def _default_steps(self) -> int:
        ctrl = self.spec["controller"]
        if ctrl == "floating_grasp_ik":
            dur = sum(float(v) for v in self.spec["grasp_plan"]["phases_s"].values())
            return int(math.ceil(dur / self.ctrl_dt))
        if ctrl in ("in_hand_reorient_ik", "in_hand_block_ik"):
            dur = float(self.spec["in_hand_plan"]["duration_s"])
            return int(math.ceil(dur / self.ctrl_dt))
        if ctrl == "floating_push_slide_ik":
            dur = float(self.spec["slide"].get("duration_s", 2.6))
            return int(math.ceil(dur / self.ctrl_dt))
        if ctrl in ("floating_faucet_sequence_ik", "floating_door_unlatch_ik"):
            dur = float(self.spec.get("duration_s", 3.5))
            return int(math.ceil(dur / self.ctrl_dt))
        return 60

    def read_world_state(self) -> dict[str, Any]:
        joints = self.env.scene.read_plan.joint_tensor_view(self.env.scene["robot"])
        obj_state = read_tracked_objects_state(
            self.env,
            self.entity_bodies,
            self.entity_joints,
        )
        return {
            "robot_q": joints.joint_pos.detach().cpu().numpy().copy(),
            "robot_qd": joints.joint_vel.detach().cpu().numpy().copy(),
            "body_pos_w": obj_state["body_pos_w"],
            "body_quat_w": obj_state["body_quat_w"],
            "body_lin_vel_w": obj_state["body_lin_vel_w"],
            "body_ang_vel_w": obj_state["body_ang_vel_w"],
            "mech_q": obj_state["mech_q"],
        }

    def reset(self):
        self.env.reset()
        obs, _info = self.env.reset(
            torch.arange(self.env.num_envs, device=self.env.device, dtype=torch.long)
        )
        self.step_count = 0
        ws = self.read_world_state()
        self.home = ws["robot_q"].copy()
        ctrl = self.spec["controller"]
        if ctrl == "floating_grasp_ik":
            obj_pose0 = np.concatenate((ws["body_pos_w"][:, 0], ws["body_quat_w"][:, 0]), axis=-1)
            self.controller = FloatingGraspIKController(
                self.kinematics,
                self.robot,
                self.home,
                obj_pose0,
                self.spec,
                self.scene_receipt,
            )
        elif ctrl in ("in_hand_reorient_ik", "in_hand_block_ik"):
            self.controller = FloatingInHandReorientController(
                self.task_id,
                self.kinematics,
                self.robot,
                self.home,
                self.spec,
                self.scene_receipt,
            )
        elif ctrl == "floating_push_slide_ik":
            self.controller = FloatingPushSlideController(
                self.kinematics,
                self.robot,
                self.home,
                self.spec,
                self.scene_receipt,
            )
        elif ctrl == "floating_faucet_sequence_ik":
            self.controller = FloatingFaucetSequenceController(
                self.kinematics,
                self.robot,
                self.home,
                self.spec,
            )
        elif ctrl == "floating_door_unlatch_ik":
            self.controller = FloatingDoorUnlatchController(
                self.kinematics,
                self.robot,
                self.home,
                self.spec,
            )
        else:
            self.controller = None
        return obs

    def next_action(self, ws: dict[str, Any] | None = None) -> tuple[np.ndarray, str]:
        if self.home is None:
            raise RuntimeError("Session must reset() before computing actions")
        t_s = self.step_count * self.ctrl_dt
        if self.controller is not None:
            return self.controller.action(t_s, ws or self.read_world_state())
        act = np.zeros_like(self.home, dtype=np.float32)
        amp = float(math.sin(math.pi * self.step_count / max(self.max_steps, 1)) ** 2)
        jnames = self.robot["joint_names"]
        for jn, delta in self.robot["probe_joint_offsets"].items():
            act[0, jnames.index(jn)] = float(delta) * amp
        return act, "probe"

    def advance(self, controls: Any) -> bool:
        if not controls.consume_step_permission():
            return False
        if self.step_count >= self.max_steps:
            self.reset()
            return True
        self.step_count += 1
        act, _stage = self.next_action()
        res = self.env.step(torch.as_tensor(act, device=self.env.device))
        if res.terminated.any() or res.truncated.any():
            self.reset()
        return True

    def physics_state(self) -> np.ndarray:
        return self.env.get_physics_state_snapshot()


def run_floating_benchmark(
    task_id: str,
    output: Path,
    *,
    robot_kind: str = "wuji",
    sim_backend: str = "mujoco",
    kinematics_backend: str = "mujoco_dls",
    render_mode: str = "none",
    steps: int | None = None,
    num_envs: int = 2,
    warmup_steps: int = 8,
    replay_actions_path: Path | None = None,
    policy_uri: str = "builtin",
    enable_vision: bool | None = None,
    seed: int = 0,
    perturb_xy_m: float = 0.0,
    perturb_yaw_rad: float = 0.0,
    contact_profile: str | None = None,
    export_physbench_bundle_flag: bool = False,
    timestep_preset: str | None = None,
    sim_dt: float | None = None,
    ctrl_dt: float | None = None,
) -> dict[str, Any]:
    """Build scene, run floating-hand rollout, compute all real signals, and score contract."""
    from scripts.dexhand.physbench_bridge import (
        PhysBenchContactRecorder,
        export_physbench_bundle,
        prepare_physbench_scene_xml,
        resolve_physbench_contact_profile,
        resolve_timestep_preset,
    )
    from scripts.dexhand.policy_runtime import (
        DexObservationBuilder,
        PolicyActionExecutor,
        resolve_policy,
    )

    if render_mode not in SUPPORTED_RENDER_MODES:
        raise ValueError(f"Unsupported render_mode {render_mode!r}; choose from {SUPPORTED_RENDER_MODES}")
    if num_envs < 2:
        raise ValueError("num_envs >= 2 required to verify independent environment reset")

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    raw_spec, _ = get_floating_task_spec(task_id)
    eff_sim_dt, eff_ctrl_dt, eff_substeps = resolve_timestep_preset(
        timestep_preset,
        default_sim_dt=float(raw_spec["sim_dt"]),
        default_ctrl_dt=float(raw_spec["ctrl_dt"]),
        sim_dt_override=sim_dt,
        ctrl_dt_override=ctrl_dt,
    )
    contact_profile_spec = resolve_physbench_contact_profile(contact_profile, sim_backend)

    scene_xml, scene_receipt = build_floating_task_scene(
        task_id,
        robot_kind,
        seed=seed,
        perturb_xy_m=perturb_xy_m,
        perturb_yaw_rad=perturb_yaw_rad,
    )
    contact_slots = []
    physbench_scene_summary: dict[str, Any] | None = None
    active_scene_xml = scene_xml
    if contact_profile_spec is not None or export_physbench_bundle_flag:
        active_scene_xml, contact_slots, physbench_scene_summary = prepare_physbench_scene_xml(
            scene_xml,
            scene_receipt,
            sim_backend=sim_backend,
            output_dir=output,
            contact_profile_spec=contact_profile_spec,
            inject_contact_sensors=bool(export_physbench_bundle_flag),
        )

    env_cfg, spec, contract, _, _ = build_floating_env_cfg(
        task_id,
        robot_kind,
        scene_xml=active_scene_xml,
        scene_receipt=scene_receipt,
        sim_dt_override=eff_sim_dt,
        ctrl_dt_override=eff_ctrl_dt,
        env_cfg_overrides=(contact_profile_spec or {}).get("env_cfg"),
    )
    bench_spec = contract["benchmark"]
    robot_meta = scene_receipt["robot"]
    ext_policy, policy_source = resolve_policy(policy_uri)
    vision_active = (
        bool(enable_vision)
        if enable_vision is not None
        else bool(ext_policy.spec.enable_vision if ext_policy is not None else False)
    )

    env, backend_report = create_benchmark_env(
        env_cfg,
        num_envs=num_envs,
        sim_backend=sim_backend,
    )
    contact_recorder = PhysBenchContactRecorder(
        env,
        sim_backend=sim_backend,
        slots=contact_slots,
    )
    if contact_recorder.available:
        backend_report["optional_physics_probes"]["contact_force_n"] = "supported"
    signal_eval = TaskSignalEvaluator(task_id, active_scene_xml, scene_receipt, num_envs=num_envs)
    obs_builder: DexObservationBuilder | None = None

    try:
        session = FloatingTaskPlaybackSession(
            env,
            task_id=task_id,
            spec=spec,
            scene_xml=active_scene_xml,
            scene_receipt=scene_receipt,
            kinematics_backend=kinematics_backend,
            max_steps=steps,
        )
        if steps is not None:
            run_steps = int(steps)
        elif ext_policy is not None and spec["controller"] == "probe":
            run_steps = int(math.ceil(4.0 / session.ctrl_dt))
        else:
            run_steps = int(session.max_steps)
        is_full_episode = (steps is None) and (
            ext_policy is not None or replay_actions_path is not None or spec["controller"] != "probe"
        )

        policy_exec: PolicyActionExecutor | None = None
        if ext_policy is not None:
            obs_builder = DexObservationBuilder(
                env,
                task_id=task_id,
                spec=spec,
                scene_xml=active_scene_xml,
                scene_receipt=scene_receipt,
                enable_vision=vision_active,
            )
            policy_exec = PolicyActionExecutor(
                ext_policy,
                policy_source=policy_source,
                scene_xml=active_scene_xml,
                robot_meta=robot_meta,
                num_envs=num_envs,
            )

        env.reset()
        zero_act = torch.zeros((num_envs, len(robot_meta["joint_names"])), device=env.device)
        for _ in range(max(0, int(warmup_steps))):
            env.step(zero_act)
        synchronize_backend(env)

        initial_obs_dict = session.reset()
        initial_obs0 = initial_obs_dict["obs"][0].detach().clone()
        init_ws = session.read_world_state()
        signal_eval.reset_episode(
            init_ws["robot_q"], init_ws["body_pos_w"], init_ws["body_quat_w"], init_ws["mech_q"]
        )
        if policy_exec is not None:
            policy_exec.reset(task_id=task_id, instruction=get_task_instruction(task_id))

        traces = [
            {
                "task_id": task_id,
                "protocol_version": bench_spec["protocol_version"],
                "kind": "recorded",
                "complete": False,
                "frames": [],
            }
            for _ in range(num_envs)
        ]
        physics_rows: list[dict[str, Any]] = []
        step_times_s: list[float] = []
        wrist_indices = [
            robot_meta["joint_names"].index(n)
            for s in robot_meta["sides"]
            for n in robot_meta["wrist_joint_names"][s]
        ]
        max_wrist_drift = 0.0
        physbench_step_records: list[dict[str, Any]] = []

        def _record_step(step_idx: int, ws: dict[str, Any]) -> None:
            nonlocal max_wrist_drift
            drift = float(np.max(np.abs(ws["robot_q"][0, wrist_indices] - init_ws["robot_q"][0, wrist_indices])))
            max_wrist_drift = max(max_wrist_drift, drift)
            t_s = round(step_idx * session.ctrl_dt, 6)
            c_env0 = contact_recorder.read_env0_step()
            if export_physbench_bundle_flag:
                physbench_step_records.append(
                    {
                        "step": step_idx,
                        "t_s": t_s,
                        "robot_q": ws["robot_q"][0].copy(),
                        "robot_qd": ws["robot_qd"][0].copy(),
                        "body_pos_w": ws["body_pos_w"][0].copy(),
                        "body_quat_w": ws["body_quat_w"][0].copy(),
                        "body_lin_vel_w": ws["body_lin_vel_w"][0].copy(),
                        "body_ang_vel_w": ws["body_ang_vel_w"][0].copy(),
                        "contact": c_env0,
                    }
                )

            for env_i in range(num_envs):
                mq = ws["mech_q"][env_i] if ws["mech_q"] is not None else None
                sigs, pen_m = signal_eval.compute_env_step(
                    env_i,
                    step_idx,
                    ws["robot_q"][env_i],
                    ws["body_pos_w"][env_i],
                    ws["body_quat_w"][env_i],
                    ws["body_lin_vel_w"][env_i],
                    ws["body_ang_vel_w"][env_i],
                    mq,
                )
                traces[env_i]["frames"].append({"t_s": t_s, "signals": sigs})
                physics_rows.append(
                    {
                        "step": step_idx,
                        "env_id": env_i,
                        "t_s": t_s,
                        "contact_force_n": c_env0["scalar_force_sum_n"]
                        if (env_i == 0 and c_env0["available"])
                        else None,
                        "penetration_m": pen_m if sim_backend == "mujoco" else None,
                        "slip_m_s": None,
                        "step_time_s": step_times_s[-1] if step_idx > 0 else None,
                    }
                )

        cur_ws = init_ws
        recorded_actions: list[list[float]] = []
        trajectory_frames: list[dict[str, Any]] = []
        replay_actions: list[list[float]] | None = None
        if replay_actions_path is not None:
            replay_payload = json.loads(Path(replay_actions_path).read_text(encoding="utf-8"))
            replay_actions = list(replay_payload["actions"])
            run_steps = len(replay_actions)

        def _append_traj(step_idx: int, ws: dict[str, Any]) -> None:
            trajectory_frames.append(
                {
                    "step": step_idx,
                    "t_s": round(step_idx * session.ctrl_dt, 6),
                    "body_pos_w": ws["body_pos_w"][0].tolist(),
                    "body_quat_w": ws["body_quat_w"][0].tolist(),
                    "signals": traces[0]["frames"][-1]["signals"],
                }
            )

        _record_step(0, cur_ws)
        _append_traj(0, cur_ws)
        recorded_states: list[np.ndarray] | None = (
            [np.asarray(session.physics_state()).copy()] if render_mode == "record" else None
        )
        last_act_env0 = init_ws["robot_q"][0].astype(np.float32).copy()
        for step_idx in range(1, run_steps + 1):
            session.step_count = step_idx
            if replay_actions is not None:
                act_row = np.asarray(replay_actions[step_idx - 1], dtype=np.float32)
                act = np.broadcast_to(act_row[None, :], (num_envs, act_row.shape[0])).copy()
                _stage = "open_loop_replay"
            elif policy_exec is not None and obs_builder is not None:
                obs_step = obs_builder.build(
                    step_idx - 1,
                    cur_ws,
                    traces[0]["frames"][-1]["signals"],
                    last_act_env0,
                )
                act = policy_exec.step_action(obs_step, cur_ws["robot_q"][0])
                _stage = "external_policy"
            else:
                act, _stage = session.next_action(cur_ws)
            last_act_env0 = act[0].astype(np.float32).copy()
            recorded_actions.append(act[0].astype(float).tolist())
            act_tensor = torch.as_tensor(act, device=env.device)
            synchronize_backend(env)
            t0 = time.perf_counter()
            step_res = env.step(act_tensor)
            synchronize_backend(env)
            step_times_s.append(time.perf_counter() - t0)
            if recorded_states is not None:
                recorded_states.append(np.asarray(session.physics_state()).copy())
            if step_res.terminated.any() or step_res.truncated.any():
                break
            cur_ws = session.read_world_state()
            _record_step(step_idx, cur_ws)
            _append_traj(step_idx, cur_ws)

        # Verify independent partial reset (env 0 resets to exact init, env 1 authoritative qpos/qvel untouched)
        before_reset_snap = env.get_physics_state_snapshot().copy()
        before_reset_ws = session.read_world_state()
        after_obs_dict, _ = env.reset(torch.tensor([0], device=env.device))
        after_reset_snap = env.get_physics_state_snapshot().copy()
        after_reset_ws = session.read_world_state()
        torch.testing.assert_close(after_obs_dict["obs"][0], initial_obs0, atol=1e-4, rtol=0)
        for key in ("robot_q", "robot_qd", "body_pos_w", "body_quat_w"):
            np.testing.assert_allclose(after_reset_ws[key][0], init_ws[key][0], atol=1e-4, rtol=0)
        for key in ("robot_q", "robot_qd"):
            np.testing.assert_array_equal(after_reset_ws[key][1:], before_reset_ws[key][1:])
        # Compare generalized state (qpos + qvel, excluding column 0 simulation clock) on untouched envs
        np.testing.assert_array_equal(after_reset_snap[1:, 1:], before_reset_snap[1:, 1:])
        body_sensor_refresh_delta = float(
            max(
                np.max(np.abs(after_reset_ws["body_pos_w"][1:] - before_reset_ws["body_pos_w"][1:])),
                np.max(np.abs(after_reset_ws["body_quat_w"][1:] - before_reset_ws["body_quat_w"][1:])),
            )
        )

        for tr in traces:
            tr["complete"] = bool(is_full_episode)

        scores = [evaluate(task_id, bench_spec, tr) for tr in traces]
        signals_non_null = sum(
            1 for k, v in traces[0]["frames"][-1]["signals"].items() if v is not None
        )

        video_path: str | None = None
        if render_mode == "record":
            video_path = run_record_playback(
                session,
                output_video=output / "preview.mp4",
                num_steps=run_steps,
                camera=spec.get("camera"),
                pre_recorded_states=recorded_states,
            )
        elif render_mode == "interactive":
            run_interactive_playback(
                session,
                camera=spec.get("camera"),
            )

        kin_report = (
            session.controller.report
            if session.controller is not None and hasattr(session.controller, "report")
            else {"controller": "probe", "kinematics_backend": kinematics_backend}
        )
        policy_report = (
            policy_exec.summary_report()
            if policy_exec is not None
            else {
                "policy_name": "builtin_replay" if replay_actions is not None else str(spec["controller"]),
                "policy_source": "open_loop_replay" if replay_actions is not None else "builtin_controller",
                "action_mode": "joint_pos",
                "chunk_size": 1,
                "action_horizon": 1,
                "enable_vision": False,
                "accessed_modalities": ["proprio"] if replay_actions is not None else ["proprio", "object_state"],
                "information_tier": "proprio_only" if replay_actions is not None else "privileged_state",
            }
        )
        ctrl_mode_label = (
            "open_loop_replay"
            if replay_actions is not None
            else ("external_policy" if policy_exec is not None else "closed_loop_ik")
        )
        physbench_bundle_report: dict[str, Any] | None = None
        if export_physbench_bundle_flag:
            physbench_bundle_report = export_physbench_bundle(
                output / "physbench_bundle",
                task_id=task_id,
                sim_backend=sim_backend,
                robot_kind=robot_kind,
                sim_dt=eff_sim_dt,
                ctrl_dt=eff_ctrl_dt,
                robot_meta=robot_meta,
                entity_bodies=session.entity_bodies,
                slots=contact_slots,
                contact_mode=contact_recorder.mode,
                step_records=physbench_step_records,
                recorded_actions=recorded_actions,
                contact_profile_summary=physbench_scene_summary,
                evaluation_env0=scores[0],
            )

        receipt = {
            "task_id": task_id,
            "name": contract["name"],
            "category": contract["category"],
            "suite_tier": spec.get("suite_tier", "core"),
            "tier": spec["tier"],
            "seed": int(seed),
            "perturbation": scene_receipt.get("extra", {}).get("perturbation"),
            "policy": policy_report,
            "physbench": {
                "contact_profile": (physbench_scene_summary or {}).get("profile_name", "default"),
                "contact_profile_sha256": (physbench_scene_summary or {}).get("profile_sha256"),
                "timestep_preset": timestep_preset or "dexhand_default",
                "sim_dt": eff_sim_dt,
                "ctrl_dt": eff_ctrl_dt,
                "substeps": eff_substeps,
                "bundle": physbench_bundle_report,
            },
            "embodiment": {
                "architecture": "floating_hand_no_arm",
                "robot_kind": robot_kind,
                "hand_mode": spec["hand_mode"],
                "freeze_wrist": bool(spec["freeze_wrist"]),
                "max_wrist_drift": max_wrist_drift,
            },
            "physics_backend": backend_report,
            "kinematics_backend": kin_report,
            "render_mode": render_mode,
            "video_path": video_path,
            "num_envs": num_envs,
            "steps": run_steps,
            "simulated_seconds": round(run_steps * session.ctrl_dt, 6),
            "mean_step_time_ms": round(1000.0 * float(np.mean(step_times_s)), 4) if step_times_s else None,
            "independent_reset_verified": True,
            "unselected_env_body_sensor_refresh_delta": round(body_sensor_refresh_delta, 8),
            "score_signal_count": len(bench_spec["signals"]),
            "score_signals_wired": signals_non_null,
            "missing_signals_env0": scores[0]["missing_signals"],
            "task_success": [s["success"] for s in scores],
            "score_0_100": [s["score_0_100"] for s in scores],
            "stage_points_env0": scores[0]["stage_points"],
            "failure_reasons": [s["failure_reason"] for s in scores],
            "metrics_env0": scores[0]["metrics"],
            "scene_sha256": scene_receipt["scene_sha256"],
            "versions": {
                pkg: (version(pkg) if pkg else None) for pkg in ("unisim-core", "torch")
            },
            "platform": platform.platform(),
        }
        (output / "evaluation.json").write_text(
            json.dumps(scores, indent=2) + "\n", encoding="utf-8"
        )
        (output / "physics.json").write_text(
            json.dumps(physics_rows, indent=2) + "\n", encoding="utf-8"
        )
        (output / "physics-backend.json").write_text(
            json.dumps(backend_report, indent=2) + "\n", encoding="utf-8"
        )
        (output / "kinematics-report.json").write_text(
            json.dumps(kin_report, indent=2) + "\n", encoding="utf-8"
        )
        (output / "actions.json").write_text(
            json.dumps(
                {
                    "task_id": task_id,
                    "robot_kind": robot_kind,
                    "ctrl_dt": session.ctrl_dt,
                    "control_mode": ctrl_mode_label,
                    "joint_names": robot_meta["joint_names"],
                    "actions": recorded_actions,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        (output / "trajectory.json").write_text(
            json.dumps(
                {
                    "task_id": task_id,
                    "sim_backend": sim_backend,
                    "robot_kind": robot_kind,
                    "ctrl_dt": session.ctrl_dt,
                    "control_mode": ctrl_mode_label,
                    "entity_bodies": list(session.entity_bodies),
                    "frames": trajectory_frames,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        (output / "receipt.json").write_text(
            json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
        )
        return receipt
    finally:
        if obs_builder is not None:
            obs_builder.close()
        env.close()


def audit_floating_benchmark() -> dict[str, Any]:
    """Audit all 21+ registered floating-hand tasks, hands, physics & kinematics backends."""
    tasks = load_floating_registry()
    rows = []
    for tid in sorted(tasks):
        spec, contract = get_floating_task_spec(tid)
        rows.append(
            {
                "task_id": tid,
                "name": contract["name"],
                "category": contract["category"],
                "hand_mode": spec["hand_mode"],
                "freeze_wrist": bool(spec["freeze_wrist"]),
                "tier": spec["tier"],
                "scene_builder": spec["scene_builder"],
                "controller": spec["controller"],
                "signal_count": len(contract["benchmark"]["signals"]),
            }
        )
    return {
        "architecture": "floating_dexterous_hand_benchmark",
        "task_count": len(rows),
        "supported_robots": list(SUPPORTED_HANDS),
        "physics_backends": inspect_all_physics_backends(),
        "kinematics_backends": inspect_kinematics_backends(),
        "render_modes": list(SUPPORTED_RENDER_MODES),
        "tasks": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("audit", help="Audit 21+ tasks, floating hands, physics & kinematics backends")

    for cmd in ("smoke", "run"):
        p = sub.add_parser(cmd)
        p.add_argument("--task", required=True, help="Task ID (e.g. G01, H02, R03, or 'all')")
        p.add_argument("--robot", choices=SUPPORTED_HANDS, default="wuji")
        p.add_argument("--sim", choices=SUPPORTED_PHYSICS_BACKENDS, default="mujoco")
        p.add_argument("--kinematics", choices=available_kinematics_backends(), default="mujoco_dls")
        p.add_argument("--render-mode", choices=SUPPORTED_RENDER_MODES, default="none")
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--steps", type=int, default=2 if cmd == "smoke" else None)
        p.add_argument("--num-envs", type=int, default=2)
        p.add_argument(
            "--warmup-steps",
            type=int,
            default=0 if cmd == "smoke" else 8,
            help="Physics warmup steps before episode timing",
        )
        p.add_argument("--replay-actions", type=Path, default=None, help="Optional actions.json for open-loop replay")
        p.add_argument("--policy", default="builtin", help="Policy target ('builtin', 'module:Class', or 'http://host:port')")
        p.add_argument("--enable-vision", action="store_true", help="Force rendering dual RGB views into obs['vision']")
        p.add_argument("--seed", type=int, default=0, help="Episode seed for initial pose perturbation")
        p.add_argument("--perturb-xy-m", type=float, default=0.0, help="Tabletop XY uniform perturbation half-range (m)")
        p.add_argument("--perturb-yaw-rad", type=float, default=0.0, help="Yaw uniform perturbation half-range (rad)")
        p.add_argument(
            "--contact-profile",
            default="default",
            help="Contact parameter profile ('default', 'physbench_calibrated', or path to PhysBench parameters.json)",
        )
        p.add_argument(
            "--export-physbench-bundle",
            action="store_true",
            help="Export UniSim PhysBench trace.npz + metadata.json bundle",
        )
        p.add_argument(
            "--timestep-preset",
            default="dexhand_default",
            help="Timestep preset ('dexhand_default', 'physbench_primitive', 'unichord_50ms')",
        )
        p.add_argument("--sim-dt", type=float, default=None, help="Optional sim_dt override (s)")
        p.add_argument("--ctrl-dt", type=float, default=None, help="Optional ctrl_dt override (s, integer multiple of sim_dt)")

    args = parser.parse_args()
    if args.command == "audit":
        print(json.dumps(audit_floating_benchmark(), indent=2, ensure_ascii=False))
        return 0

    task_ids = sorted(load_floating_registry()) if args.task == "all" else [args.task]
    results = []
    for tid in task_ids:
        out_dir = args.output / tid if len(task_ids) > 1 else args.output
        rec = run_floating_benchmark(
            tid,
            out_dir,
            robot_kind=args.robot,
            sim_backend=args.sim,
            kinematics_backend=args.kinematics,
            render_mode=args.render_mode,
            steps=args.steps,
            num_envs=args.num_envs,
            warmup_steps=args.warmup_steps,
            replay_actions_path=args.replay_actions,
            policy_uri=args.policy,
            enable_vision=True if args.enable_vision else None,
            seed=args.seed,
            perturb_xy_m=args.perturb_xy_m,
            perturb_yaw_rad=args.perturb_yaw_rad,
            contact_profile=args.contact_profile,
            export_physbench_bundle_flag=bool(args.export_physbench_bundle),
            timestep_preset=args.timestep_preset,
            sim_dt=args.sim_dt,
            ctrl_dt=args.ctrl_dt,
        )
        results.append(rec)
    print(
        json.dumps(
            results[0] if len(results) == 1 else {"count": len(results), "results": results},
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
