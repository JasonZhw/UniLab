"""Pluggable kinematics and inverse-kinematics (IK) backend interface.

Controllers in ``dexhand_bench`` solve wrist and multi-finger joint targets
through :class:`KinematicsBackend` without coupling to the physics stepping
engine (:class:`unisim.backend.base.SimBackend`). Colleagues can register new
kinematics libraries (e.g. ``pinocchio``, ``mink``, ``pyroki``, ``curobo``) via
:func:`register_kinematics_backend` and switch solvers with ``--kinematics``.

Quaternion convention: ``(w, x, y, z)`` (``wxyz``) throughout.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import mujoco
import numpy as np


@dataclass(frozen=True)
class KinematicsResult:
    """Standardized output of any wrist or multi-finger IK query."""

    joint_positions: np.ndarray
    residuals: dict[str, float]
    converged: bool
    iterations: int
    backend_name: str


@runtime_checkable
class KinematicsBackend(Protocol):
    """Protocol implemented by all pluggable kinematics / IK solvers."""

    @property
    def name(self) -> str: ...

    @property
    def joint_names(self) -> tuple[str, ...]: ...

    @property
    def lower_limits(self) -> np.ndarray: ...

    @property
    def upper_limits(self) -> np.ndarray: ...

    def forward_sites(
        self,
        qpos: np.ndarray,
        site_names: Sequence[str],
    ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Return world ``(pos_xyz, quat_wxyz)`` for each named site at ``qpos``."""
        ...

    def solve_wrist_pose(
        self,
        q_seed: np.ndarray,
        side: str,
        target_pos_w: np.ndarray,
        target_quat_wxyz: np.ndarray,
        *,
        max_iters: int = 200,
        pos_tol_m: float = 5e-4,
        rot_tol_rad: float = 5e-3,
        damping: float = 1e-3,
    ) -> KinematicsResult:
        """Solve the 6-DOF floating wrist joints to place ``{side}_palm_center`` at target SE(3)."""
        ...

    def solve_fingertip_targets(
        self,
        q_seed: np.ndarray,
        side: str,
        finger_targets_w: Mapping[str, np.ndarray],
        *,
        freeze_wrist: bool = True,
        posture_ref: np.ndarray | None = None,
        posture_weight: float = 0.03,
        max_iters: int = 160,
        pos_tol_m: float = 1.5e-3,
        damping: float = 2e-3,
    ) -> KinematicsResult:
        """Solve finger (and optionally wrist) joints so ``{side}_tip_<finger>`` reach 3D targets."""
        ...


KinematicsBuilder = Callable[[Path, Mapping[str, Any], Mapping[str, Any]], KinematicsBackend]
_KINEMATICS_REGISTRY: dict[str, KinematicsBuilder] = {}


def register_kinematics_backend(name: str, builder: KinematicsBuilder) -> None:
    """Register a pluggable kinematics backend constructor."""
    key = name.strip().lower()
    if not key:
        raise ValueError("Kinematics backend name must be non-empty")
    _KINEMATICS_REGISTRY[key] = builder


def available_kinematics_backends() -> tuple[str, ...]:
    """Return registered kinematics backend names."""
    return tuple(sorted(_KINEMATICS_REGISTRY))


def inspect_kinematics_backends() -> dict[str, dict[str, Any]]:
    """Return availability status of built-in and optional kinematics backends."""
    optional_packages = {
        "mujoco_dls": ("mujoco", True),
        "pinocchio": ("pinocchio", find_spec("pinocchio") is not None),
        "mink": ("mink", find_spec("mink") is not None),
        "curobo": ("curobo", find_spec("curobo") is not None),
    }
    report: dict[str, dict[str, Any]] = {}
    for name in sorted(set(_KINEMATICS_REGISTRY) | set(optional_packages)):
        pkg, pkg_ok = optional_packages.get(name, (name, True))
        implemented = name in _KINEMATICS_REGISTRY and name not in ("pinocchio", "mink", "curobo")
        report[name] = {
            "registered": name in _KINEMATICS_REGISTRY,
            "package": pkg,
            "package_installed": pkg_ok,
            "ready": bool(implemented and pkg_ok),
        }
    return report


def create_kinematics_backend(
    name: str,
    scene_xml: Path | str,
    robot_meta: Mapping[str, Any],
    **options: Any,
) -> KinematicsBackend:
    """Instantiate a registered kinematics backend by name."""
    key = name.strip().lower()
    if key not in _KINEMATICS_REGISTRY:
        raise ValueError(
            f"Unknown kinematics backend {name!r}. Registered: {', '.join(available_kinematics_backends())}"
        )
    return _KINEMATICS_REGISTRY[key](Path(scene_xml), robot_meta, options)


class MuJoCoDLSKinematicsBackend:
    """Reference kinematics & damped-least-squares (DLS) IK solver using MuJoCo Jacobians.

    Uses a private kinematic ``MjModel``/``MjData`` strictly for forward kinematics
    and Jacobian queries (``mj_forward`` / ``mj_jacSite``); never steps dynamics.
    """

    def __init__(
        self,
        scene_xml: Path,
        robot_meta: Mapping[str, Any],
        options: Mapping[str, Any] | None = None,
    ) -> None:
        self._name = "mujoco_dls"
        self._scene_xml = Path(scene_xml)
        self._robot = dict(robot_meta)
        self._options = dict(options or {})
        self.model = mujoco.MjModel.from_xml_path(str(self._scene_xml.resolve()))
        self.data = mujoco.MjData(self.model)

        jnames = tuple(str(n) for n in self._robot["joint_names"])
        self._joint_names = jnames
        self._qids = np.array([self.model.joint(n).qposadr[0] for n in jnames], dtype=int)
        self._vids = np.array([self.model.joint(n).dofadr[0] for n in jnames], dtype=int)
        lows, highs = [], []
        for n in jnames:
            j = self.model.joint(n)
            if j.limited:
                lows.append(float(j.range[0]))
                highs.append(float(j.range[1]))
            else:
                lows.append(-np.pi)
                highs.append(np.pi)
        self._lower = np.asarray(lows, dtype=np.float64)
        self._upper = np.asarray(highs, dtype=np.float64)

    @property
    def name(self) -> str:
        return self._name

    @property
    def joint_names(self) -> tuple[str, ...]:
        return self._joint_names

    @property
    def lower_limits(self) -> np.ndarray:
        return self._lower.copy()

    @property
    def upper_limits(self) -> np.ndarray:
        return self._upper.copy()

    def _apply_robot_q(self, q_robot: np.ndarray) -> np.ndarray:
        q = np.clip(np.asarray(q_robot, dtype=np.float64), self._lower, self._upper)
        if q.shape != (len(self._joint_names),):
            raise ValueError(f"Expected robot q shape {(len(self._joint_names),)}, got {q.shape}")
        self.data.qpos[self._qids] = q
        mujoco.mj_forward(self.model, self.data)
        return q

    def forward_sites(
        self,
        qpos: np.ndarray,
        site_names: Sequence[str],
    ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        self._apply_robot_q(qpos)
        out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for sname in site_names:
            site = self.data.site(sname)
            quat = np.zeros(4, dtype=np.float64)
            mujoco.mju_mat2Quat(quat, site.xmat)
            out[sname] = (site.xpos.copy(), quat)
        return out

    def solve_wrist_pose(
        self,
        q_seed: np.ndarray,
        side: str,
        target_pos_w: np.ndarray,
        target_quat_wxyz: np.ndarray,
        *,
        max_iters: int = 200,
        pos_tol_m: float = 5e-4,
        rot_tol_rad: float = 5e-3,
        damping: float = 1e-3,
    ) -> KinematicsResult:
        target_pos = np.asarray(target_pos_w, dtype=np.float64)
        target_quat = np.asarray(target_quat_wxyz, dtype=np.float64)
        if target_pos.shape != (3,) or target_quat.shape != (4,):
            raise ValueError("Expected target_pos (3,) and target_quat_wxyz (4,)")
        norm_q = np.linalg.norm(target_quat)
        if not np.isfinite(norm_q) or norm_q < 1e-8:
            raise ValueError("target_quat_wxyz must be non-zero and finite")
        target_quat = target_quat / norm_q

        wrist_names = self._robot["wrist_joint_names"][side]
        active_idx = np.array([self._joint_names.index(n) for n in wrist_names], dtype=int)
        active_vids = self._vids[active_idx]
        palm_site_name = self._robot["hands"][side]["palm_site"]
        site_id = self.model.site(palm_site_name).id

        q = self._apply_robot_q(q_seed)
        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        rot_weight = 0.25
        reg = (damping**2) * np.eye(6, dtype=np.float64)

        pos_err_norm = float("inf")
        rot_err_norm = float("inf")
        iters = 0
        for iters in range(1, max_iters + 1):
            site = self.data.site(site_id)
            cur_pos = site.xpos.copy()
            cur_mat = site.xmat.reshape(3, 3)
            cur_quat = np.zeros(4, dtype=np.float64)
            mujoco.mju_mat2Quat(cur_quat, site.xmat)
            if np.dot(cur_quat, target_quat) < 0.0:
                cur_quat = -cur_quat

            pos_err = target_pos - cur_pos
            rot_local = np.zeros(3, dtype=np.float64)
            mujoco.mju_subQuat(rot_local, target_quat, cur_quat)
            rot_err_w = cur_mat @ rot_local

            pos_err_norm = float(np.linalg.norm(pos_err))
            rot_err_norm = float(np.linalg.norm(rot_err_w))
            if pos_err_norm <= pos_tol_m and rot_err_norm <= rot_tol_rad:
                return KinematicsResult(
                    joint_positions=q.copy(),
                    residuals={"position_m": pos_err_norm, "rotation_rad": rot_err_norm},
                    converged=True,
                    iterations=iters,
                    backend_name=self._name,
                )

            mujoco.mj_jacSite(self.model, self.data, jacp, jacr, site_id)
            J = np.vstack((jacp[:, active_vids], rot_weight * jacr[:, active_vids]))
            err = np.concatenate((pos_err, rot_weight * rot_err_w))
            dq = J.T @ np.linalg.solve(J @ J.T + reg, err)
            step_norm = float(np.linalg.norm(dq))
            if step_norm > 0.15:
                dq *= 0.15 / step_norm
            q[active_idx] = np.clip(
                q[active_idx] + dq,
                self._lower[active_idx],
                self._upper[active_idx],
            )
            self._apply_robot_q(q)

        return KinematicsResult(
            joint_positions=q.copy(),
            residuals={"position_m": pos_err_norm, "rotation_rad": rot_err_norm},
            converged=bool(pos_err_norm <= pos_tol_m and rot_err_norm <= rot_tol_rad),
            iterations=iters,
            backend_name=self._name,
        )

    def solve_fingertip_targets(
        self,
        q_seed: np.ndarray,
        side: str,
        finger_targets_w: Mapping[str, np.ndarray],
        *,
        freeze_wrist: bool = True,
        posture_ref: np.ndarray | None = None,
        posture_weight: float = 0.03,
        max_iters: int = 160,
        pos_tol_m: float = 1.5e-3,
        damping: float = 2e-3,
    ) -> KinematicsResult:
        if not finger_targets_w:
            raise ValueError("finger_targets_w must contain at least one finger target")
        tip_sites_map = self._robot["hands"][side]["tip_sites"]
        targets: list[tuple[str, int, np.ndarray]] = []
        for finger_label, pos_w in finger_targets_w.items():
            if finger_label not in tip_sites_map:
                raise ValueError(
                    f"Finger {finger_label!r} not available on {self._robot['kind']} ({list(tip_sites_map)})"
                )
            arr = np.asarray(pos_w, dtype=np.float64)
            if arr.shape != (3,) or not np.isfinite(arr).all():
                raise ValueError(f"Invalid 3D target for {finger_label}: {pos_w!r}")
            sname = tip_sites_map[finger_label]
            targets.append((finger_label, self.model.site(sname).id, arr))

        active_names = list(self._robot["hand_joint_names"][side])
        if not freeze_wrist:
            active_names = list(self._robot["wrist_joint_names"][side]) + active_names
        active_idx = np.array([self._joint_names.index(n) for n in active_names], dtype=int)
        active_vids = self._vids[active_idx]

        q = self._apply_robot_q(q_seed)
        q_ref = (
            np.clip(np.asarray(posture_ref, dtype=np.float64), self._lower, self._upper)
            if posture_ref is not None
            else q.copy()
        )
        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        m_dim = 3 * len(targets)
        n_dim = len(active_idx)
        reg = (damping**2) * np.eye(m_dim, dtype=np.float64)
        eye_n = np.eye(n_dim, dtype=np.float64)

        residuals: dict[str, float] = {}
        iters = 0
        max_err = float("inf")
        for iters in range(1, max_iters + 1):
            J_rows = []
            e_rows = []
            residuals = {}
            for label, sid, goal_p in targets:
                cur_p = self.data.site(sid).xpos.copy()
                err_p = goal_p - cur_p
                residuals[f"{label}_m"] = float(np.linalg.norm(err_p))
                mujoco.mj_jacSite(self.model, self.data, jacp, None, sid)
                J_rows.append(jacp[:, active_vids])
                e_rows.append(err_p)
            max_err = max(residuals.values())
            if max_err <= pos_tol_m:
                residuals["max_fingertip_m"] = max_err
                return KinematicsResult(
                    joint_positions=q.copy(),
                    residuals=residuals,
                    converged=True,
                    iterations=iters,
                    backend_name=self._name,
                )

            J = np.vstack(J_rows)
            err = np.concatenate(e_rows)
            J_pinv = J.T @ np.linalg.solve(J @ J.T + reg, np.eye(m_dim))
            dq_task = J_pinv @ err
            dq_null = (eye_n - J_pinv @ J) @ (posture_weight * (q_ref[active_idx] - q[active_idx]))
            dq = dq_task + dq_null
            step_norm = float(np.linalg.norm(dq))
            if step_norm > 0.12:
                dq *= 0.12 / step_norm
            q[active_idx] = np.clip(
                q[active_idx] + dq,
                self._lower[active_idx],
                self._upper[active_idx],
            )
            self._apply_robot_q(q)

        residuals["max_fingertip_m"] = max_err
        return KinematicsResult(
            joint_positions=q.copy(),
            residuals=residuals,
            converged=bool(max_err <= pos_tol_m),
            iterations=iters,
            backend_name=self._name,
        )


def _unimplemented_external_builder(backend_name: str, package_hint: str) -> KinematicsBuilder:
    def _builder(
        scene_xml: Path, robot_meta: Mapping[str, Any], options: Mapping[str, Any]
    ) -> KinematicsBackend:
        del scene_xml, robot_meta, options
        installed = find_spec(package_hint) is not None
        raise NotImplementedError(
            f"Kinematics backend {backend_name!r} interface is reserved for extension "
            f"(package {package_hint!r} installed={installed}). "
            f"Implement KinematicsBackend in dexbench/kinematics.py and register via "
            f"register_kinematics_backend({backend_name!r}, YourSolverClass)."
        )

    return _builder


register_kinematics_backend(
    "mujoco_dls",
    lambda scene_xml, robot_meta, options: MuJoCoDLSKinematicsBackend(
        scene_xml, robot_meta, options
    ),
)
register_kinematics_backend("pinocchio", _unimplemented_external_builder("pinocchio", "pinocchio"))
register_kinematics_backend("mink", _unimplemented_external_builder("mink", "mink"))
register_kinematics_backend("curobo", _unimplemented_external_builder("curobo", "curobo"))


__all__ = [
    "KinematicsBackend",
    "KinematicsResult",
    "MuJoCoDLSKinematicsBackend",
    "available_kinematics_backends",
    "create_kinematics_backend",
    "inspect_kinematics_backends",
    "register_kinematics_backend",
]
