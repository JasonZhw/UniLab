"""Pluggable UniLab / UniSim physics backend adapter and capability inspector (10 backends).

Supports all 10 physics engines integrated in UniLab 1.6+ / UniSim 2.9+
(``mujoco``, ``motrix``, ``mtxwarp``, ``mjwarp``, ``newton``, ``superdex``,
``genesis``, ``drake``, ``isaacsim``, ``isaacgym``).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from importlib.util import find_spec
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import torch
from hydra.utils import instantiate
from unisim.capabilities import get_adapter_capabilities
from unisim.dr.types import FixedVariantPlan, ModelSourceDescriptor
from unisim.support import get_tensor_platform_profiles

from unilab.base.process_device import unisim_adapter_name
from unilab.envs import make_manager_based_rl_env

SUPPORTED_PHYSICS_BACKENDS: tuple[str, ...] = (
    "mujoco",
    "motrix",
    "mtxwarp",
    "mjwarp",
    "newton",
    "superdex",
    "genesis",
    "drake",
    "isaacsim",
    "isaacgym",
)

KEY_DEX_CAPABILITY_FEATURES: tuple[str, ...] = (
    "asset.mjcf",
    "actuator.position",
    "actuator.motor",
    "collision.rigid",
    "collision.self",
    "contact.query",
    "entity.multiple",
    "tensor.selected_reset",
    "tensor.sensor_views",
)


@dataclass(frozen=True)
class PhysicsBackendStatus:
    """Static and runtime readiness report for one UniLab / UniSim physics backend."""

    backend: str
    supported_in_unisim: bool
    execution: str
    data_plane: str
    torch_devices: tuple[str, ...]
    dependencies_ready: bool
    cuda_available: bool
    usable_now: bool
    reason: str
    install_hint: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "supported_in_unisim": self.supported_in_unisim,
            "execution": self.execution,
            "data_plane": self.data_plane,
            "torch_devices": list(self.torch_devices),
            "dependencies_ready": self.dependencies_ready,
            "cuda_available": self.cuda_available,
            "usable_now": self.usable_now,
            "reason": self.reason,
            "install_hint": self.install_hint,
        }


def _check_sdk_dependencies(sim: str) -> tuple[bool, str, str]:
    if sim == "mujoco":
        ok = find_spec("mujoco") is not None and find_spec("mjbatch") is not None
        return ok, "ok" if ok else "missing mujoco or mjbatch-uni", "uv sync --extra mujoco"
    if sim == "motrix":
        ok = find_spec("motrixsim") is not None
        return ok, "ok" if ok else "motrixsim not installed in active venv", "uv sync --extra motrix"
    if sim == "mtxwarp":
        ok = find_spec("motrixsim_warp") is not None or (
            find_spec("motrixsim") is not None and find_spec("warp") is not None
        )
        try:
            from unisim.backend.motrix_gpu.dependencies import motrix_gpu_dependencies_available

            ok = bool(motrix_gpu_dependencies_available())
        except Exception:
            pass
        return (
            ok,
            "ok" if ok else "CUDA MotrixSim (mtxwarp / motrix-gpu) not installed",
            "uv sync --extra mtxwarp",
        )
    if sim == "mjwarp":
        ok = find_spec("mujoco_warp") is not None and find_spec("warp") is not None
        return ok, "ok" if ok else "mujoco_warp / warp-lang not installed", "uv sync --extra mjwarp"
    if sim == "newton":
        ok = find_spec("newton") is not None and find_spec("warp") is not None
        return ok, "ok" if ok else "newton / warp-lang not installed", "uv sync --extra newton"
    if sim == "superdex":
        try:
            from unisim.backend.superdex.dependencies import superdex_dependencies_available

            ok = bool(superdex_dependencies_available())
        except Exception:
            ok = False
        return (
            ok,
            "ok" if ok else "superdex runtime not installed (requires Python >=3.12 Linux x86_64)",
            "uv sync --extra superdex",
        )
    if sim == "genesis":
        try:
            from unisim.backend.genesis.dependencies import genesis_dependencies_available

            ok = bool(genesis_dependencies_available())
        except Exception:
            ok = False
        return ok, "ok" if ok else "genesis-world not installed", "uv sync --extra genesis"
    if sim == "drake":
        ok = find_spec("drake_uni") is not None
        return ok, "ok" if ok else "drake_uni batch extension not installed", "uv sync --extra drake"
    if sim == "isaacsim":
        try:
            from unisim.backend.isaacsim.dependencies import isaacsim_runtime_available

            ok = bool(isaacsim_runtime_available())
        except Exception:
            ok = False
        return (
            ok,
            "ok" if ok else "external Python 3.11 IsaacSim worker not configured",
            "Run scripts/tools/setup_isaacsim_env.sh and set UNISIM_ISAACSIM_HOME",
        )
    if sim == "isaacgym":
        try:
            from unisim.backend.isaacgym.dependencies import isaacgym_runtime_available

            ok = bool(isaacgym_runtime_available())
        except Exception:
            ok = False
        return (
            ok,
            "ok" if ok else "external Python 3.8 IsaacGym worker not configured",
            "Run scripts/tools/setup_isaacgym_env.sh and set UNISIM_ISAACGYM_HOME",
        )
    return False, f"unrecognized backend {sim!r}", "Choose from SUPPORTED_PHYSICS_BACKENDS"


def inspect_physics_backend(sim: str) -> PhysicsBackendStatus:
    """Inspect whether ``sim`` can run in the current Python / hardware process."""
    key = sim.strip().lower()
    adapter_key = unisim_adapter_name(key)
    profiles = get_tensor_platform_profiles()
    profile = profiles.get(key) or profiles.get(adapter_key)
    cuda_ok = bool(torch.cuda.is_available())
    if profile is None:
        return PhysicsBackendStatus(
            backend=key,
            supported_in_unisim=False,
            execution="unknown",
            data_plane="unknown",
            torch_devices=(),
            dependencies_ready=False,
            cuda_available=cuda_ok,
            usable_now=False,
            reason=f"Backend {key!r} ({adapter_key!r}) is not in installed unisim tensor profiles",
            install_hint="Upgrade unisim-core or choose from installed profiles",
        )

    deps_ok, dep_reason, hint = _check_sdk_dependencies(key)
    needs_cuda = profile.torch_devices == ("cuda",)
    if not deps_ok:
        usable = False
        reason = dep_reason
    elif needs_cuda and not cuda_ok:
        usable = False
        reason = (
            f"{key} requires a CUDA-enabled PyTorch runtime, "
            f"but current torch ({torch.__version__}) has cuda_available=False"
        )
    else:
        usable = True
        reason = "ready"

    return PhysicsBackendStatus(
        backend=key,
        supported_in_unisim=True,
        execution=str(profile.execution.value),
        data_plane=str(profile.data_plane.value),
        torch_devices=tuple(profile.torch_devices),
        dependencies_ready=deps_ok,
        cuda_available=cuda_ok,
        usable_now=usable,
        reason=reason,
        install_hint=hint,
    )


def inspect_all_physics_backends() -> dict[str, dict[str, Any]]:
    """Return status dicts + static UniSim capability declarations for all 10 physics backends."""
    out: dict[str, dict[str, Any]] = {}
    for name in SUPPORTED_PHYSICS_BACKENDS:
        row = inspect_physics_backend(name).to_dict()
        try:
            cap_rep = get_adapter_capabilities(unisim_adapter_name(name))
            decl_map = {d.feature: d.support.value for d in cap_rep.declarations}
            row["adapter_capabilities"] = {
                feat: decl_map.get(feat, "unknown") for feat in KEY_DEX_CAPABILITY_FEATURES
            }
        except Exception:
            row["adapter_capabilities"] = {}
        out[name] = row
    return out


def create_benchmark_env(
    env_cfg: Any,
    *,
    num_envs: int,
    sim_backend: str = "mujoco",
) -> tuple[Any, dict[str, Any]]:
    """Validate backend readiness, construct ``ManagerBasedRLEnv``, and query capabilities."""
    status = inspect_physics_backend(sim_backend)
    if not status.usable_now:
        raise RuntimeError(
            f"Physics backend {sim_backend!r} is not ready in this environment: {status.reason}. "
            f"Setup hint: {status.install_hint}"
        )

    instantiated_cfg = instantiate(env_cfg, _convert_="all")
    adapter_notes: list[str] = []
    try:
        env = make_manager_based_rl_env(
            instantiated_cfg,
            num_envs=int(num_envs),
            backend_type=status.backend,
        )
    except NotImplementedError as exc:
        if (
            status.backend == "motrix"
            and "packed_reset" in str(exc)
            and instantiated_cfg.scene is not None
            and not instantiated_cfg.scene.entity_assets
            and instantiated_cfg.scene.fixed_variant_plan is None
            and instantiated_cfg.scene.model_file
        ):
            instantiated_cfg = instantiate(env_cfg, _convert_="all")
            instantiated_cfg.scene = replace(
                instantiated_cfg.scene,
                fixed_variant_plan=FixedVariantPlan(
                    assignment=np.zeros((int(num_envs),), dtype=np.int32),
                    variants=(
                        ModelSourceDescriptor(model_file=str(instantiated_cfg.scene.model_file)),
                    ),
                ),
            )
            env = make_manager_based_rl_env(
                instantiated_cfg,
                num_envs=int(num_envs),
                backend_type=status.backend,
            )
            adapter_notes.append(
                "motrix_whole_model_fixed_variant_plan: bypassed monolithic fixed-base packed_reset gate"
            )
        else:
            raise

    play_caps = env.play_capabilities
    layout = (
        env.get_physics_state_layout() if play_caps.supports_physics_state_playback else None
    )
    capability_report = {
        "backend": status.backend,
        "device": str(env.device),
        "torch_version": torch.__version__,
        "execution": status.execution,
        "data_plane": status.data_plane,
        "play_capabilities": {
            "supports_physics_state_playback": bool(play_caps.supports_physics_state_playback),
            "supports_mocap_playback": bool(play_caps.supports_mocap_playback),
            "supports_native_interactive_renderer": bool(
                play_caps.supports_native_interactive_renderer
            ),
            "supports_native_video_capture": bool(play_caps.supports_native_video_capture),
        },
        "state_layout": (
            {"nq": int(layout.nq), "nv": int(layout.nv), "nmocap": int(layout.nmocap)}
            if layout is not None
            else None
        ),
        "optional_physics_probes": {
            "contact_force_n": "unavailable",
            "penetration_m": "supported" if status.backend == "mujoco" else "unavailable",
            "slip_m_s": "unavailable",
        },
        "adapter_notes": adapter_notes,
    }
    return env, capability_report


def synchronize_backend(env: Any) -> None:
    """Synchronize asynchronous accelerator queues before recording step timing."""
    device = getattr(env, "device", None)
    if device is not None and getattr(device, "type", None) == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


__all__ = [
    "KEY_DEX_CAPABILITY_FEATURES",
    "PhysicsBackendStatus",
    "SUPPORTED_PHYSICS_BACKENDS",
    "create_benchmark_env",
    "inspect_all_physics_backends",
    "inspect_physics_backend",
    "synchronize_backend",
]
