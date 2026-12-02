"""Unified Policy runtime: multimodal observation builder, Action Chunking executor, and HTTP bridge.

Supports evaluating policies across all UniLab physics backends via:
1. In-process Python classes (``python:<module_or_file>:<ClassName>``)
2. Local lightweight HTTP policy servers (``http://127.0.0.1:<port>``) for zero
   dependency conflicts across ``dexhand_main``, ``dexhand_newton``, and external
   VLA / Diffusion / ACT environments.
"""

from __future__ import annotations

import argparse
import base64
from collections import deque
from collections.abc import Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from typing import Any
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

if sys.platform.startswith("linux") and "MUJOCO_GL" not in os.environ and not os.environ.get("DISPLAY"):
    os.environ["MUJOCO_GL"] = "egl"

import mujoco
import numpy as np

from scripts.dexhand.native_playback import resolve_playback_mj_model
from unilab.tasks.dexhand.policy_protocol import (
    DexPolicy,
    ObservationAccessTracker,
    PolicySpec,
    classify_information_tier,
)
from unilab.tasks.dexhand.registry import get_task_instruction
from unilab.visualization.playback_state import PhysicsStateApplier


def _encode_json_safe(obj: Any) -> Any:
    """Recursively encode numpy arrays and primitives into JSON-safe objects."""
    if isinstance(obj, np.ndarray):
        if obj.dtype == np.uint8 and obj.ndim == 3:
            return {
                "__ndarray_b64__": base64.b64encode(np.ascontiguousarray(obj).tobytes()).decode("ascii"),
                "dtype": "uint8",
                "shape": list(obj.shape),
            }
        return obj.tolist()
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, Mapping):
        return {str(k): _encode_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_encode_json_safe(v) for v in obj]
    return obj


def _decode_json_obs(obj: Any) -> Any:
    """Reconstruct ``uint8`` RGB arrays and nested dicts on the HTTP server side."""
    if isinstance(obj, dict):
        if "__ndarray_b64__" in obj:
            raw = base64.b64decode(obj["__ndarray_b64__"])
            return np.frombuffer(raw, dtype=np.dtype(obj["dtype"])).reshape(tuple(obj["shape"])).copy()
        return {k: _decode_json_obs(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_decode_json_obs(v) for v in obj]
    return obj


class DexObservationBuilder:
    """Constructs the standardized multimodal ``obs_dict`` with optional EGL cameras."""

    def __init__(
        self,
        env: Any,
        *,
        task_id: str,
        spec: dict[str, Any],
        scene_xml: Path,
        scene_receipt: dict[str, Any],
        enable_vision: bool = False,
        image_width: int = 224,
        image_height: int = 224,
        env_index: int = 0,
    ) -> None:
        self.env = env
        self.task_id = task_id
        self.spec = spec
        self.scene_xml = Path(scene_xml)
        self.scene_receipt = scene_receipt
        self.robot = scene_receipt["robot"]
        self.entity_bodies = list(scene_receipt["entity_bodies"])
        self.instruction = get_task_instruction(task_id)
        self.enable_vision = bool(enable_vision)
        self.image_width = int(image_width)
        self.image_height = int(image_height)
        self.env_index = int(env_index)
        self.ctrl_dt = float(spec["ctrl_dt"])

        # Lightweight MuJoCo kinematic helper for fingertip positions
        self._kin_model = mujoco.MjModel.from_xml_path(str(self.scene_xml.resolve()))
        self._kin_data = mujoco.MjData(self._kin_model)
        self._robot_qpos_adr = np.array(
            [int(self._kin_model.joint(jn).qposadr[0]) for jn in self.robot["joint_names"]],
            dtype=int,
        )
        side = self.robot["designated_hand"]
        self._palm_site_id = int(self._kin_model.site(self.robot["hands"][side]["palm_site"]).id)
        self._tip_site_ids = [
            int(self._kin_model.site(self.robot["hands"][side]["tip_sites"][f]).id)
            for f in ("thumb", "index", "middle", "ring", "little")
            if f in self.robot["hands"][side].get("tip_sites", {})
        ]

        self._renderer: mujoco.Renderer | None = None
        self._viz_model: mujoco.MjModel | None = None
        self._viz_data: mujoco.MjData | None = None
        self._applier: PhysicsStateApplier | None = None
        self._global_cam = mujoco.MjvCamera()
        self._wrist_cam = mujoco.MjvCamera()

        if self.enable_vision:
            self._viz_model = resolve_playback_mj_model(env, self.env_index)
            self._viz_data = mujoco.MjData(self._viz_model)
            self._applier = PhysicsStateApplier(env, self._viz_model, env_index=self.env_index)
            self._renderer = mujoco.Renderer(
                self._viz_model, height=self.image_height, width=self.image_width
            )
            mujoco.mjv_defaultFreeCamera(self._viz_model, self._global_cam)
            cam_cfg = spec.get("camera") or {}
            if "lookat" in cam_cfg:
                self._global_cam.lookat[:] = [float(x) for x in cam_cfg["lookat"]]
            self._global_cam.distance = float(cam_cfg.get("distance", 0.55))
            self._global_cam.azimuth = float(cam_cfg.get("azimuth", 132.0))
            self._global_cam.elevation = float(cam_cfg.get("elevation", -25.0))
            mujoco.mjv_defaultFreeCamera(self._viz_model, self._wrist_cam)

    def build(
        self,
        step_idx: int,
        ws: dict[str, Any],
        signals: dict[str, Any],
        last_action: np.ndarray,
    ) -> dict[str, Any]:
        """Build the standardized 5-modality observation dictionary for ``env_index``."""
        ei = self.env_index
        q = ws["robot_q"][ei].astype(np.float32)
        qd = ws["robot_qd"][ei].astype(np.float32)

        self._kin_data.qpos[self._robot_qpos_adr] = q
        mujoco.mj_kinematics(self._kin_model, self._kin_data)
        palm_pos = self._kin_data.site_xpos[self._palm_site_id].copy()
        palm_mat = self._kin_data.site_xmat[self._palm_site_id].reshape(3, 3).copy()
        primary_obj_pos = ws["body_pos_w"][ei, 0]
        tip_dists = [
            round(float(np.linalg.norm(self._kin_data.site_xpos[sid] - primary_obj_pos)), 6)
            for sid in self._tip_site_ids
        ]

        vision_dict: dict[str, Any] | None = None
        if self.enable_vision and self._renderer is not None and self._applier is not None and self._viz_data is not None:
            snap = self.env.get_physics_state_snapshot()[ei]
            self._applier.apply(snap, self._viz_data)
            self._renderer.update_scene(self._viz_data, camera=self._global_cam)
            global_rgb = self._renderer.render().copy()

            # Eye-in-hand camera looking forward from palm toward fingertips (+X)
            forward = palm_mat[:, 0]
            up_normal = palm_mat[:, 2]
            cam_eye = palm_pos - 0.04 * forward + 0.05 * up_normal
            cam_target = palm_pos + 0.10 * forward
            delta = cam_target - cam_eye
            dist = float(max(np.linalg.norm(delta), 0.08))
            self._wrist_cam.lookat[:] = cam_target
            self._wrist_cam.distance = dist
            self._wrist_cam.azimuth = float(np.degrees(np.arctan2(delta[1], delta[0])))
            self._wrist_cam.elevation = float(np.degrees(np.arcsin(np.clip(delta[2] / dist, -1.0, 1.0))))
            self._renderer.update_scene(self._viz_data, camera=self._wrist_cam)
            wrist_rgb = self._renderer.render().copy()
            vision_dict = {
                "global_rgb": global_rgb,
                "wrist_rgb": wrist_rgb,
            }

        return {
            "proprio": {
                "joint_pos": q.tolist(),
                "joint_vel": qd.tolist(),
                "palm_pos_w": palm_pos.astype(float).tolist(),
                "last_action": last_action.astype(float).tolist(),
                "joint_names": list(self.robot["joint_names"]),
                "robot_kind": str(self.robot["kind"]),
                "step": int(step_idx),
                "t_s": round(step_idx * self.ctrl_dt, 6),
                "ctrl_dt": self.ctrl_dt,
            },
            "vision": vision_dict,
            "contact": {
                "hand_contact": bool(signals.get("hand_contact", False)),
                "fingertip_object_dist_m": tip_dists,
            },
            "language": {
                "en": self.instruction["en"],
                "zh": self.instruction["zh"],
                "task_id": self.task_id,
            },
            "object_state": {
                "body_names": list(self.entity_bodies),
                "pos_w": ws["body_pos_w"][ei].astype(float).tolist(),
                "quat_wxyz": ws["body_quat_w"][ei].astype(float).tolist(),
                "lin_vel_w": ws["body_lin_vel_w"][ei].astype(float).tolist(),
                "ang_vel_w": ws["body_ang_vel_w"][ei].astype(float).tolist(),
                "mech_joint_pos": (
                    ws["mech_q"][ei].astype(float).tolist() if ws["mech_q"] is not None else None
                ),
            },
        }

    def close(self) -> None:
        """Release offscreen EGL/OSMesa renderer resources."""
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


class HttpPolicyClient(DexPolicy):
    """Zero-dependency HTTP client talking to an external ``serve_policy_http`` process."""

    def __init__(self, base_url: str, timeout_s: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = float(timeout_s)
        self.remote_accessed_modalities: set[str] = set()
        spec_payload = self._get("/spec")
        self.spec = PolicySpec(
            name=str(spec_payload["name"]),
            action_mode=str(spec_payload.get("action_mode", "joint_pos")),
            chunk_size=int(spec_payload.get("chunk_size", 1)),
            action_horizon=int(spec_payload.get("action_horizon", 1)),
            enable_vision=bool(spec_payload.get("enable_vision", False)),
        )

    def _get(self, route: str) -> dict[str, Any]:
        req = urllib.request.Request(f"{self.base_url}{route}", method="GET")
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _post(self, route: str, body: dict[str, Any]) -> dict[str, Any]:
        data = json.dumps(_encode_json_safe(body)).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{route}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def reset(
        self,
        *,
        task_id: str,
        robot_kind: str,
        instruction: Mapping[str, str],
        joint_names: tuple[str, ...],
    ) -> None:
        self.remote_accessed_modalities.clear()
        self._post(
            "/reset",
            {
                "task_id": task_id,
                "robot_kind": robot_kind,
                "instruction": dict(instruction),
                "joint_names": list(joint_names),
            },
        )

    def act(self, obs: Mapping[str, Any]) -> Any:
        # Read raw dict without triggering client-side all-keys serialization tracking
        raw_payload = obs._payload if isinstance(obs, ObservationAccessTracker) else dict(obs)
        res = self._post("/act", {"obs": raw_payload})
        for mod in res.get("accessed_modalities", []):
            self.remote_accessed_modalities.add(str(mod))
        return np.asarray(res["action"], dtype=np.float32)


def load_python_policy(spec_str: str) -> DexPolicy:
    """Load a ``DexPolicy`` class from ``module.path:ClassName`` or ``/path/file.py:ClassName``."""
    cleaned = spec_str[len("python:") :] if spec_str.startswith("python:") else spec_str
    if ":" not in cleaned:
        raise ValueError(
            f"Expected policy target '<module_or_file.py>:<ClassName>', got {spec_str!r}"
        )
    mod_part, cls_name = cleaned.rsplit(":", 1)
    file_cand = Path(mod_part)
    if mod_part.endswith(".py") or file_cand.is_file():
        if not file_cand.is_absolute():
            file_cand = (REPO_ROOT / file_cand).resolve()
        mod_spec = importlib.util.spec_from_file_location("user_dex_policy", file_cand)
        if mod_spec is None or mod_spec.loader is None:
            raise ImportError(f"Cannot load policy module from {file_cand}")
        module = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(mod_part)
    cls_obj = getattr(module, cls_name)
    inst = cls_obj()
    if not isinstance(inst, DexPolicy):
        raise TypeError(f"{cls_name} must inherit from unilab.tasks.dexhand.DexPolicy")
    return inst


def resolve_policy(policy_uri: str) -> tuple[DexPolicy | None, str]:
    """Resolve ``policy`` config value into ``(DexPolicy | None, policy_source_kind)``."""
    uri = str(policy_uri or "builtin").strip()
    if uri in ("", "builtin", "default"):
        return None, "builtin_controller"
    if uri.startswith(("http://", "https://")):
        return HttpPolicyClient(uri), f"http_service ({uri})"
    return load_python_policy(uri), f"python_plugin ({uri})"


class PolicyActionExecutor:
    """Executes single-step or Action-Chunking ``DexPolicy`` outputs with joint clamping and modality audit."""

    def __init__(
        self,
        policy: DexPolicy,
        *,
        policy_source: str,
        scene_xml: Path,
        robot_meta: dict[str, Any],
        num_envs: int,
    ) -> None:
        self.policy = policy
        self.policy_source = policy_source
        self.robot_meta = robot_meta
        self.num_envs = int(num_envs)
        self.joint_names = tuple(robot_meta["joint_names"])
        self.dof = len(self.joint_names)

        mj_m = mujoco.MjModel.from_xml_path(str(Path(scene_xml).resolve()))
        lows, highs = [], []
        for jn in self.joint_names:
            j = mj_m.joint(jn)
            if int(j.limited[0]):
                lows.append(float(j.range[0]))
                highs.append(float(j.range[1]))
            else:
                lows.append(-10.0)
                highs.append(10.0)
        self.q_low = np.asarray(lows, dtype=np.float32)
        self.q_high = np.asarray(highs, dtype=np.float32)

        self._queue: deque[np.ndarray] = deque()
        self.accessed_modalities: set[str] = set()
        self.query_times_s: list[float] = []

    def reset(self, *, task_id: str, instruction: Mapping[str, str]) -> None:
        """Clear chunk buffer and reset wrapped policy."""
        self._queue.clear()
        self.policy.reset(
            task_id=task_id,
            robot_kind=str(self.robot_meta["kind"]),
            instruction=instruction,
            joint_names=self.joint_names,
        )

    def step_action(self, obs_dict: dict[str, Any], curr_q_env0: np.ndarray) -> np.ndarray:
        """Return ``(num_envs, dof)`` joint position target for the current control step."""
        if not self._queue:
            tracked = ObservationAccessTracker(obs_dict, self.accessed_modalities)
            t0 = time.perf_counter()
            raw_out = self.policy.act(tracked)
            self.query_times_s.append(time.perf_counter() - t0)
            if isinstance(self.policy, HttpPolicyClient):
                self.accessed_modalities |= self.policy.remote_accessed_modalities
            if hasattr(raw_out, "detach"):
                arr = np.asarray(raw_out.detach().cpu().tolist(), dtype=np.float32)
            else:
                arr = np.asarray(raw_out, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr[None, :]
            if arr.ndim != 2 or arr.shape[1] != self.dof:
                raise ValueError(
                    f"Policy {self.policy.spec.name!r} returned shape {arr.shape}; "
                    f"expected (dof={self.dof},) or (K, {self.dof})"
                )
            horizon = min(int(arr.shape[0]), int(self.policy.spec.action_horizon))
            for row_i in range(horizon):
                self._queue.append(arr[row_i].copy())

        step_vec = self._queue.popleft()
        if self.policy.spec.action_mode == "delta_joint_pos":
            target_q = np.clip(curr_q_env0.astype(np.float32) + step_vec, self.q_low, self.q_high)
        else:
            target_q = np.clip(step_vec, self.q_low, self.q_high)
        return np.broadcast_to(target_q[None, :], (self.num_envs, self.dof)).copy()

    def summary_report(self) -> dict[str, Any]:
        """Return policy metadata, modality transparency tags, and inference latency."""
        mods = sorted(self.accessed_modalities)
        return {
            "policy_name": self.policy.spec.name,
            "policy_source": self.policy_source,
            "action_mode": self.policy.spec.action_mode,
            "chunk_size": self.policy.spec.chunk_size,
            "action_horizon": self.policy.spec.action_horizon,
            "enable_vision": self.policy.spec.enable_vision,
            "accessed_modalities": mods,
            "information_tier": classify_information_tier(mods),
            "query_count": len(self.query_times_s),
            "mean_query_ms": (
                round(1000.0 * float(np.mean(self.query_times_s)), 3)
                if self.query_times_s
                else 0.0
            ),
        }


def create_policy_http_server(
    policy: DexPolicy, host: str = "127.0.0.1", port: int = 0
) -> ThreadingHTTPServer:
    """Create a ``ThreadingHTTPServer`` exposing ``/spec``, ``/reset``, and ``/act`` for ``policy``."""

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(_encode_json_safe(payload)).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/spec":
                s = policy.spec
                self._send_json(
                    200,
                    {
                        "name": s.name,
                        "action_mode": s.action_mode,
                        "chunk_size": s.chunk_size,
                        "action_horizon": s.action_horizon,
                        "enable_vision": s.enable_vision,
                    },
                )
            elif self.path == "/health":
                self._send_json(200, {"status": "ok", "policy": policy.spec.name})
            else:
                self._send_json(404, {"error": f"Unknown path {self.path}"})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            req_data = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            if self.path == "/reset":
                policy.reset(
                    task_id=str(req_data["task_id"]),
                    robot_kind=str(req_data["robot_kind"]),
                    instruction=dict(req_data["instruction"]),
                    joint_names=tuple(req_data["joint_names"]),
                )
                self._send_json(200, {"status": "ok"})
            elif self.path == "/act":
                obs_reconstructed = _decode_json_obs(req_data["obs"])
                accessed: set[str] = set()
                tracker = ObservationAccessTracker(obs_reconstructed, accessed)
                raw_act = policy.act(tracker)
                if hasattr(raw_act, "detach"):
                    act_list = raw_act.detach().cpu().tolist()
                elif isinstance(raw_act, np.ndarray):
                    act_list = raw_act.astype(float).tolist()
                else:
                    act_list = raw_act
                self._send_json(
                    200,
                    {
                        "action": act_list,
                        "accessed_modalities": sorted(accessed),
                    },
                )
            else:
                self._send_json(404, {"error": f"Unknown path {self.path}"})

    return ThreadingHTTPServer((host, int(port)), _Handler)


def main() -> int:
    """CLI entrypoint to serve any ``DexPolicy`` over HTTP for cross-venv multi-engine evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_serve = sub.add_parser("serve", help="Run local HTTP policy server")
    p_serve.add_argument(
        "--policy",
        required=True,
        help="Python policy target, e.g. scripts.dexhand.example_policies:ChunkedStateGraspPolicy",
    )
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    policy = load_python_policy(args.policy)
    srv = create_policy_http_server(policy, host=args.host, port=args.port)
    actual_port = srv.server_address[1]
    print(
        json.dumps(
            {
                "status": "serving",
                "url": f"http://{args.host}:{actual_port}",
                "policy_name": policy.spec.name,
                "action_mode": policy.spec.action_mode,
                "chunk_size": policy.spec.chunk_size,
                "action_horizon": policy.spec.action_horizon,
                "enable_vision": policy.spec.enable_vision,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
