"""Reference ``DexPolicy`` implementations for local plugin & HTTP server testing.

Provides two self-contained example policies illustrating the ``DexPolicy`` contract:
1. ``AdaptiveChunkedGraspPolicy``: Action-Chunking (``chunk_size=8, action_horizon=4``)
   closed-loop grasp policy using ``proprio + object_state + language`` (automatically
   tagged ``privileged_state`` by ``ObservationAccessTracker``), capable of adapting
   to randomized tabletop object placements in ``eval_mode=standard``.
2. ``VisionSensorDemoPolicy``: ``delta_joint_pos`` policy with ``enable_vision=True``
   that reads only ``proprio + vision + contact + language`` without touching
   ``object_state`` (automatically tagged ``sensor_only``).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from scripts.dexhand.floating_benchmark import build_floating_task_scene
from scripts.dexhand.floating_controllers import FloatingGraspIKController
from scripts.dexhand.kinematics import create_kinematics_backend
from unilab.tasks.dexhand.policy_protocol import DexPolicy, PolicySpec
from unilab.tasks.dexhand.registry import get_floating_task_spec


class AdaptiveChunkedGraspPolicy(DexPolicy):
    """Closed-loop Action-Chunking grasp policy adapting to live initial object pose."""

    spec = PolicySpec(
        name="adaptive_chunked_grasp",
        action_mode="joint_pos",
        chunk_size=8,
        action_horizon=4,
        enable_vision=False,
    )

    def __init__(self) -> None:
        self._task_id = "G01"
        self._robot_kind = "sharpa"
        self._controller: FloatingGraspIKController | None = None
        self._ctrl_dt = 0.004

    def reset(
        self,
        *,
        task_id: str,
        robot_kind: str,
        instruction: Mapping[str, str],
        joint_names: tuple[str, ...],
    ) -> None:
        self._task_id = task_id
        self._robot_kind = robot_kind
        self._controller = None

    def act(self, obs: Mapping[str, Any]) -> np.ndarray:
        proprio = obs["proprio"]
        _lang = obs["language"]
        obj_state = obs["object_state"]

        q_curr = np.asarray(proprio["joint_pos"], dtype=np.float32)
        t_now = float(proprio["t_s"])
        self._ctrl_dt = float(proprio["ctrl_dt"])

        if self._controller is None:
            task_spec, _ = get_floating_task_spec(self._task_id)
            scene_xml, scene_receipt = build_floating_task_scene(self._task_id, self._robot_kind)
            kin = create_kinematics_backend("mujoco_dls", scene_xml, scene_receipt["robot"])
            pos0 = np.asarray(obj_state["pos_w"][0], dtype=np.float64)
            quat0 = np.asarray(obj_state["quat_wxyz"][0], dtype=np.float64)
            obj_pose0 = np.concatenate((pos0, quat0), axis=-1)[None, :]
            self._controller = FloatingGraspIKController(
                kin,
                scene_receipt["robot"],
                q_curr[None, :],
                obj_pose0,
                task_spec,
                scene_receipt,
            )

        ws_stub = {
            "robot_q": q_curr[None, :],
            "body_pos_w": np.asarray(obj_state["pos_w"], dtype=np.float64)[None, :, :],
            "body_quat_w": np.asarray(obj_state["quat_wxyz"], dtype=np.float64)[None, :, :],
        }
        chunk_rows = []
        for k in range(self.spec.chunk_size):
            act_k, _ = self._controller.action(t_now + k * self._ctrl_dt, ws_stub)
            chunk_rows.append(act_k[0].astype(np.float32))
        return np.stack(chunk_rows, axis=0)


class VisionSensorDemoPolicy(DexPolicy):
    """Sensor-only ``delta_joint_pos`` policy inspecting dual EGL RGB cameras + contact."""

    spec = PolicySpec(
        name="vision_sensor_demo",
        action_mode="delta_joint_pos",
        chunk_size=4,
        action_horizon=2,
        enable_vision=True,
    )

    def __init__(self) -> None:
        self._joint_names: tuple[str, ...] = ()

    def reset(
        self,
        *,
        task_id: str,
        robot_kind: str,
        instruction: Mapping[str, str],
        joint_names: tuple[str, ...],
    ) -> None:
        self._joint_names = tuple(joint_names)

    def act(self, obs: Mapping[str, Any]) -> np.ndarray:
        proprio = obs["proprio"]
        vision = obs["vision"]
        contact = obs["contact"]
        _lang = obs["language"]
        # Deliberately NEVER reads obs["object_state"] -> classified as sensor_only!

        dof = len(proprio["joint_pos"])
        delta = np.zeros((self.spec.chunk_size, dof), dtype=np.float32)
        if vision is not None and "global_rgb" in vision:
            img_mean = float(np.mean(vision["global_rgb"])) / 255.0
        else:
            img_mean = 0.5
        closing_step = 0.008 if not contact["hand_contact"] else 0.002
        for idx, jn in enumerate(self._joint_names):
            if jn.endswith("_tz"):
                delta[:, idx] = -0.0015 if proprio["t_s"] < 0.8 else 0.001
            elif not any(jn.endswith(s) for s in ("_tx", "_ty", "_tz", "_rx", "_ry", "_rz")):
                delta[:, idx] = closing_step * (0.8 + 0.4 * img_mean)
        return delta


__all__ = [
    "AdaptiveChunkedGraspPolicy",
    "VisionSensorDemoPolicy",
]
