"""Pluggable UniLab / UniSim physics backend adapter and capability inspector (10 backends).

Supports all 10 physics engines integrated in UniLab 1.6+ / UniSim 2.9+
(``mujoco``, ``motrix``, ``mtxwarp``, ``mjwarp``, ``newton``, ``superdex``,
``genesis``, ``drake``, ``isaacsim``, ``isaacgym``).
"""

from __future__ import annotations

import copy
import hashlib
import os
import sys
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, replace
from importlib.util import find_spec
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

if "WARP_CACHE_PATH" not in os.environ:
    _repo_warp_cache = REPO_ROOT / ".warp-cache"
    if (_repo_warp_cache.exists() and os.access(_repo_warp_cache, os.W_OK)) or (
        not _repo_warp_cache.exists() and os.access(REPO_ROOT, os.W_OK)
    ):
        os.environ["WARP_CACHE_PATH"] = str(_repo_warp_cache)
    else:
        os.environ["WARP_CACHE_PATH"] = str(Path(tempfile.gettempdir()) / "dexhand_warp_cache")

import numpy as np
import torch
from hydra.utils import instantiate
from unisim.capabilities import get_adapter_capabilities
from unisim.dr.types import FixedVariantPlan, ModelSourceDescriptor
from unisim.support import get_tensor_platform_profiles

from unilab.base.process_device import (
    apply_backend_env_device_override,
    configure_backend_process_device,
    unisim_adapter_name,
)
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


def resolve_entity_body_names(
    env: Any, entity_name: str, body_names: tuple[str, ...] | list[str]
) -> tuple[str, ...]:
    """Qualify body names with ``<entity_name>/`` when ``env`` runs in composed ``entity_assets`` mode."""
    has_composed = bool(getattr(getattr(env, "cfg", None), "scene", None) and env.cfg.scene.entity_assets)
    if not has_composed:
        return tuple(body_names)
    if entity_name in env.scene.entities:
        return tuple(b if "/" in b else f"{entity_name}/{b}" for b in body_names)
    body_owner: dict[str, str] = {}
    for ent_key, ent_cfg in env.cfg.scene.entities.items():
        for b in ent_cfg.body_names or ():
            raw_b = b.split("/", 1)[-1]
            body_owner[raw_b] = b if "/" in b else f"{ent_key}/{b}"
    return tuple(b if "/" in b else body_owner.get(b, f"{entity_name}/{b}") for b in body_names)


def read_tracked_objects_state(
    env: Any,
    entity_bodies: tuple[str, ...] | list[str],
    entity_joints: tuple[str, ...] | list[str] = (),
) -> dict[str, Any]:
    """Read ``(pos_w, quat_w, lin_vel_w, ang_vel_w, mech_q)`` for ``entity_bodies`` across unified or split entities."""
    if "objects" in env.scene.entities:
        bodies = env.scene.read_plan.body_tensor_view(
            env.scene["objects"],
            resolve_entity_body_names(env, "objects", entity_bodies),
        )
        mech = (
            env.scene.read_plan.joint_tensor_view(env.scene["objects"]).joint_pos.detach().cpu().numpy().copy()
            if entity_joints
            else None
        )
        return {
            "body_pos_w": bodies.pos_w.detach().cpu().numpy().copy(),
            "body_quat_w": bodies.quat_w.detach().cpu().numpy().copy(),
            "body_lin_vel_w": bodies.lin_vel_w.detach().cpu().numpy().copy(),
            "body_ang_vel_w": bodies.ang_vel_w.detach().cpu().numpy().copy(),
            "mech_q": mech,
        }

    qual_names = resolve_entity_body_names(env, "objects", entity_bodies)
    pos_list, quat_list, lin_list, ang_list = [], [], [], []
    for qname in qual_names:
        ent_key = qname.split("/", 1)[0]
        v = env.scene.read_plan.body_tensor_view(env.scene[ent_key], (qname,))
        pos_list.append(v.pos_w.detach().cpu().numpy().copy())
        quat_list.append(v.quat_w.detach().cpu().numpy().copy())
        lin_list.append(v.lin_vel_w.detach().cpu().numpy().copy())
        ang_list.append(v.ang_vel_w.detach().cpu().numpy().copy())

    mech = None
    if entity_joints:
        joint_cols = []
        for j_raw in entity_joints:
            for ent_key, ent_cfg in env.cfg.scene.entities.items():
                if ent_key == "robot":
                    continue
                j_list = list(ent_cfg.joint_names or ())
                for idx, jq in enumerate(j_list):
                    if jq.split("/", 1)[-1] == j_raw:
                        jv = env.scene.read_plan.joint_tensor_view(env.scene[ent_key]).joint_pos
                        joint_cols.append(jv[:, idx : idx + 1].detach().cpu().numpy().copy())
                        break
        if joint_cols:
            mech = np.concatenate(joint_cols, axis=1)

    return {
        "body_pos_w": np.concatenate(pos_list, axis=1),
        "body_quat_w": np.concatenate(quat_list, axis=1),
        "body_lin_vel_w": np.concatenate(lin_list, axis=1),
        "body_ang_vel_w": np.concatenate(ang_list, axis=1),
        "mech_q": mech,
    }


def _absolutize_mjcf_assets(root: ET.Element, base_dir: Path) -> None:
    compiler = root.find("compiler")
    meshdir = Path(compiler.get("meshdir", "")) if compiler is not None and compiler.get("meshdir") else Path()
    texdir = Path(compiler.get("texturedir", "")) if compiler is not None and compiler.get("texturedir") else Path()
    if compiler is not None:
        compiler.attrib.pop("meshdir", None)
        compiler.attrib.pop("texturedir", None)
    asset = root.find("asset")
    if asset is None:
        return
    for el in asset:
        f = el.get("file")
        if not f or Path(f).is_absolute():
            continue
        sub = texdir if el.tag == "texture" else meshdir
        el.set("file", str((base_dir / sub / f).resolve()))


def _mtxwarp_needs_freefirst_reorder(model_file: str) -> bool:
    """Return True if a 1-DoF articulated body appears before a ``<freejoint/>`` body in ``<worldbody>``."""
    wb = ET.parse(model_file).getroot().find("worldbody")
    if wb is None:
        return False
    seen_nonfree_joint_body = False
    for child in wb:
        if child.tag != "body":
            continue
        is_free = child.find("freejoint") is not None or any(
            j.get("type") == "free" for j in child.findall("joint")
        )
        if is_free and seen_nonfree_joint_body:
            return True
        if not is_free and next(child.iter("joint"), None) is not None:
            seen_nonfree_joint_body = True
    return False


def _rewrite_mtxwarp_freefirst_xml(model_file: str) -> str:
    src_path = Path(model_file).resolve()
    raw = src_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()[:16]
    cache_dir = Path(tempfile.gettempdir()) / "dexhand_adapter_cache" / "mtxwarp"
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / f"{src_path.stem}_{digest}_freefirst.xml"
    tree = ET.parse(src_path)
    root = tree.getroot()
    _absolutize_mjcf_assets(root, src_path.parent)
    wb = root.find("worldbody")
    if wb is None:
        raise ValueError(f"MJCF has no <worldbody>: {src_path}")
    children = list(wb)
    free_bodies = [
        c
        for c in children
        if c.tag == "body"
        and (c.find("freejoint") is not None or any(j.get("type") == "free" for j in c.findall("joint")))
    ]
    other_children = [c for c in children if c not in free_bodies]
    wb[:] = free_bodies + other_children
    tree.write(out_path, encoding="unicode")
    return str(out_path)


def _compose_newton_portable_cfg(instantiated_cfg: Any) -> Any:
    """Decompose a monolithic MJCF ``SceneCfg`` into portable ``SceneEntitySpec`` assets for Newton."""
    import mujoco
    from unisim.entities import EntityInitialState, SceneEntitySpec

    from unilab.base.entity import EntityCfg
    from unilab.base.scene import SceneCfg
    from unilab.managers import EventTermCfg
    from unilab.tasks.dexhand.mdp_terms import reset_mapped_entities_to_default

    src_path = Path(str(instantiated_cfg.scene.model_file)).resolve()
    raw = src_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()[:16]
    cache_dir = Path(tempfile.gettempdir()) / "dexhand_adapter_cache" / f"newton_{src_path.stem}_{digest}"
    cache_dir.mkdir(parents=True, exist_ok=True)

    mj_ref = mujoco.MjModel.from_xml_path(str(src_path))

    def _root_init_state(body_name: str) -> EntityInitialState:
        bid = mujoco.mj_name2id(mj_ref, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if bid < 0:
            return EntityInitialState()
        pos = tuple(float(x) for x in mj_ref.body_pos[bid])
        quat = tuple(float(x) for x in mj_ref.body_quat[bid])
        return EntityInitialState(position=pos, quaternion=quat)

    base_tree = ET.parse(src_path)
    _absolutize_mjcf_assets(base_tree.getroot(), src_path.parent)
    wb = base_tree.getroot().find("worldbody")
    if wb is None:
        raise ValueError(f"MJCF has no <worldbody>: {src_path}")

    def _subtree_names(el: ET.Element, tag: str) -> set[str]:
        out: set[str] = set()
        if el.tag == tag and el.get("name"):
            out.add(str(el.get("name")))
        for sub in el.iter(tag):
            if sub.get("name"):
                out.add(str(sub.get("name")))
        return out

    def _has_freejoint(el: ET.Element) -> bool:
        return el.find("freejoint") is not None or any(
            j.get("type") == "free" for j in el.findall("joint")
        )

    rob_cfg = instantiated_cfg.scene.entities.get("robot")
    obj_cfg = instantiated_cfg.scene.entities.get("objects")
    rob_targets = set(rob_cfg.body_names or ()) | (
        {rob_cfg.root_body_name} if rob_cfg and rob_cfg.root_body_name else set()
    )
    rob_joints = set(rob_cfg.joint_names or ()) if rob_cfg else set()
    obj_targets = set(obj_cfg.body_names or ()) | (
        {obj_cfg.root_body_name} if obj_cfg and obj_cfg.root_body_name else set()
    )

    top_bodies = [c for c in list(wb) if c.tag == "body"]
    world_non_bodies = [c for c in list(wb) if c.tag != "body"]

    rob_top: list[ET.Element] = []
    obj_top: list[ET.Element] = []
    static_top: list[ET.Element] = []
    for b in top_bodies:
        b_names = _subtree_names(b, "body")
        j_names = _subtree_names(b, "joint")
        if b_names & rob_targets or j_names & rob_joints:
            rob_top.append(b)
        elif b_names & obj_targets:
            obj_top.append(b)
        else:
            static_top.append(b)

    def _write_part(
        part_name: str,
        chosen_bodies: list[ET.Element],
        *,
        wrap_root_name: str | None = None,
        extra_world_els: list[ET.Element] | None = None,
        keep_actuators_for_joints: set[str] | None = None,
    ) -> tuple[str, str]:
        t = copy.deepcopy(base_tree)
        r = t.getroot()
        w = r.find("worldbody")
        assert w is not None
        w[:] = []
        if wrap_root_name is not None:
            mount = ET.SubElement(w, "body", {"name": wrap_root_name, "pos": "0 0 0"})
            for el in extra_world_els or []:
                mount.append(copy.deepcopy(el))
            for b in chosen_bodies:
                mount.append(copy.deepcopy(b))
            eff_root = wrap_root_name
        else:
            assert len(chosen_bodies) == 1
            w.append(copy.deepcopy(chosen_bodies[0]))
            eff_root = str(chosen_bodies[0].get("name"))
        for b_el in w.iter("body"):
            in_el = b_el.find("inertial")
            if in_el is None and b_el.find("geom") is None:
                ET.SubElement(
                    b_el,
                    "inertial",
                    {"pos": "0 0 0", "mass": "1e-5", "diaginertia": "1e-8 1e-8 1e-8"},
                )
            elif in_el is not None:
                try:
                    m_val = float(in_el.get("mass", "1.0"))
                except ValueError:
                    m_val = 1.0
                if m_val <= 0.0:
                    in_el.set("mass", "0.05")
                    in_el.set("diaginertia", "1e-5 1e-5 1e-5")
                    in_el.attrib.pop("fullinertia", None)
        for sec in ("contact", "tendon", "equality", "keyframe", "sensor"):
            sec_el = r.find(sec)
            if sec_el is not None:
                r.remove(sec_el)
        act_el = r.find("actuator")
        if act_el is not None:
            if not keep_actuators_for_joints:
                r.remove(act_el)
            else:
                for a in list(act_el):
                    if a.get("joint") not in keep_actuators_for_joints:
                        act_el.remove(a)
                if len(list(act_el)) == 0:
                    r.remove(act_el)
        out_f = cache_dir / f"{part_name}.xml"
        t.write(out_f, encoding="unicode")
        return str(out_f), eff_root

    free_specs: list[SceneEntitySpec] = []
    fixed_specs: list[SceneEntitySpec] = []
    new_entities: dict[str, EntityCfg] = {}
    split_obj_body_map: dict[str, str] = {}

    if obj_cfg is not None and obj_top:
        free_obj_count = sum(1 for b in obj_top if _has_freejoint(b))
        if len(obj_top) > 1 and free_obj_count > 0:
            req_bodies = list(obj_cfg.body_names or ())
            req_joints = list(obj_cfg.joint_names or ())
            req_acts = list(obj_cfg.actuator_names or ())
            free_sub_bodies = [b for b in obj_top if _has_freejoint(b)]
            fixed_sub_bodies = [b for b in obj_top if not _has_freejoint(b)]

            for idx, fb in enumerate(free_sub_bodies):
                ent_key = f"objects_{idx}"
                sub_b_set = _subtree_names(fb, "body")
                sub_j_set = _subtree_names(fb, "joint")
                part_xml, part_root = _write_part(
                    ent_key,
                    [fb],
                    wrap_root_name=None,
                    keep_actuators_for_joints=sub_j_set,
                )
                part_init = _root_init_state(part_root)
                free_specs.append(
                    SceneEntitySpec(ent_key, ModelSourceDescriptor(model_file=part_xml), initial_state=part_init)
                )
                matched_bodies = [b for b in req_bodies if b in sub_b_set] or [part_root]
                matched_joints = [j for j in req_joints if j in sub_j_set]
                for b in matched_bodies:
                    split_obj_body_map[b] = f"{ent_key}/{b}"
                new_entities[ent_key] = EntityCfg(
                    physical_entity=ent_key,
                    root_body_name=f"{ent_key}/{part_root}",
                    joint_names=[f"{ent_key}/{j}" for j in matched_joints] if matched_joints else None,
                    actuator_names=[f"{ent_key}/{a}" for a in req_acts if a in sub_j_set],
                    body_names=[f"{ent_key}/{b}" for b in matched_bodies],
                )

            if fixed_sub_bodies:
                ent_key = "objects_static"
                sub_b_set = set()
                sub_j_set = set()
                for stb in fixed_sub_bodies:
                    sub_b_set |= _subtree_names(stb, "body")
                    sub_j_set |= _subtree_names(stb, "joint")
                part_xml, part_root = _write_part(
                    ent_key,
                    fixed_sub_bodies,
                    wrap_root_name="objects_mount",
                    keep_actuators_for_joints=sub_j_set,
                )
                fixed_specs.append(
                    SceneEntitySpec(
                        ent_key,
                        ModelSourceDescriptor(model_file=part_xml),
                        root_mode="fixed",
                        initial_state=EntityInitialState(),
                    )
                )
                matched_bodies = [b for b in req_bodies if b in sub_b_set]
                matched_joints = [j for j in req_joints if j in sub_j_set]
                for b in matched_bodies:
                    split_obj_body_map[b] = f"{ent_key}/{b}"
                new_entities[ent_key] = EntityCfg(
                    physical_entity=ent_key,
                    root_body_name=f"{ent_key}/{part_root}",
                    joint_names=[f"{ent_key}/{j}" for j in matched_joints] if matched_joints else None,
                    actuator_names=[f"{ent_key}/{a}" for a in req_acts if a in sub_j_set],
                    body_names=[f"{ent_key}/{b}" for b in matched_bodies] if matched_bodies else None,
                )
        else:
            obj_all_joints: set[str] = set()
            for b in obj_top:
                obj_all_joints |= _subtree_names(b, "joint")
            obj_is_free = len(obj_top) == 1 and _has_freejoint(obj_top[0])
            wrap_obj = None if obj_is_free else "objects_mount"
            obj_xml, obj_eff_root = _write_part(
                "objects",
                obj_top,
                wrap_root_name=wrap_obj,
                keep_actuators_for_joints=obj_all_joints,
            )
            obj_init = _root_init_state(obj_eff_root) if obj_is_free else EntityInitialState()
            spec_obj = (
                SceneEntitySpec("objects", ModelSourceDescriptor(model_file=obj_xml), initial_state=obj_init)
                if obj_is_free
                else SceneEntitySpec(
                    "objects",
                    ModelSourceDescriptor(model_file=obj_xml),
                    root_mode="fixed",
                    initial_state=obj_init,
                )
            )
            (free_specs if obj_is_free else fixed_specs).append(spec_obj)
            new_entities["objects"] = EntityCfg(
                physical_entity="objects",
                root_body_name=f"objects/{obj_eff_root}",
                joint_names=[f"objects/{j}" for j in (obj_cfg.joint_names or [])] if obj_cfg.joint_names else None,
                actuator_names=[f"objects/{a}" for a in (obj_cfg.actuator_names or [])],
                body_names=[f"objects/{b}" for b in (obj_cfg.body_names or [])] if obj_cfg.body_names else None,
            )

    if rob_cfg is not None and rob_top:
        rob_all_joints: set[str] = set()
        for b in rob_top:
            rob_all_joints |= _subtree_names(b, "joint")
        rob_is_free = len(rob_top) == 1 and _has_freejoint(rob_top[0])
        wrap_rob = None if rob_is_free else "robot_mount"
        rob_xml, rob_eff_root = _write_part(
            "robot",
            rob_top,
            wrap_root_name=wrap_rob,
            keep_actuators_for_joints=rob_all_joints,
        )
        rob_init = _root_init_state(rob_eff_root) if rob_is_free else EntityInitialState()
        spec_rob = (
            SceneEntitySpec("robot", ModelSourceDescriptor(model_file=rob_xml), initial_state=rob_init)
            if rob_is_free
            else SceneEntitySpec(
                "robot",
                ModelSourceDescriptor(model_file=rob_xml),
                root_mode="fixed",
                initial_state=rob_init,
            )
        )
        (free_specs if rob_is_free else fixed_specs).append(spec_rob)
        new_entities["robot"] = EntityCfg(
            physical_entity="robot",
            root_body_name=f"robot/{rob_eff_root}",
            joint_names=[f"robot/{j}" for j in (rob_cfg.joint_names or [])] if rob_cfg.joint_names else None,
            actuator_names=[f"robot/{a}" for a in (rob_cfg.actuator_names or [])]
            if rob_cfg.actuator_names is not None
            else None,
            body_names=[f"robot/{b}" for b in (rob_cfg.body_names or [])] if rob_cfg.body_names else None,
        )

    world_geoms = [c for c in world_non_bodies if c.tag in ("geom", "site", "light")]
    if static_top or world_geoms:
        flr_xml, _ = _write_part(
            "floor",
            static_top,
            wrap_root_name="world_static_root",
            extra_world_els=world_geoms,
        )
        fixed_specs.append(
            SceneEntitySpec("floor", ModelSourceDescriptor(model_file=flr_xml), root_mode="fixed")
        )

    ordered_specs = tuple(free_specs + fixed_specs)
    if not ordered_specs:
        raise ValueError(f"Could not extract any SceneEntitySpec from {src_path}")

    instantiated_cfg.scene = SceneCfg(
        entity_assets=ordered_specs,
        entities=new_entities,
        primary_entity=ordered_specs[0].name,
    )
    instantiated_cfg.events = {
        "restore_scene": EventTermCfg(func=reset_mapped_entities_to_default, mode="reset")
    }

    for grp in instantiated_cfg.observations.values():
        terms = getattr(grp, "terms", None) or {}
        rebuilt_terms: dict[str, Any] = {}
        for t_name, t_cfg in list(terms.items()):
            params = getattr(t_cfg, "params", None)
            if isinstance(params, dict) and "entity_name" in params and "body_names" in params:
                ent = params["entity_name"]
                if ent == "objects" and split_obj_body_map:
                    for b_idx, raw_b in enumerate(params["body_names"]):
                        qname = raw_b if "/" in raw_b else split_obj_body_map[raw_b]
                        ent_key = qname.split("/", 1)[0]
                        sub_cfg = copy.deepcopy(t_cfg)
                        sub_cfg.params["entity_name"] = ent_key
                        sub_cfg.params["body_names"] = [qname]
                        rebuilt_terms[f"{t_name}_{b_idx}"] = sub_cfg
                    continue
                params["body_names"] = [
                    b if "/" in b else f"{ent}/{b}" for b in params["body_names"]
                ]
            rebuilt_terms[t_name] = t_cfg
        grp.terms = rebuilt_terms

    rebuilt_metrics: dict[str, Any] = {}
    for m_name, m_cfg in list(instantiated_cfg.metrics.items()):
        params = getattr(m_cfg, "params", None)
        if isinstance(params, dict) and "entity_name" in params and "body_names" in params:
            ent = params["entity_name"]
            if ent == "objects" and split_obj_body_map:
                for b_idx, raw_b in enumerate(params["body_names"]):
                    qname = raw_b if "/" in raw_b else split_obj_body_map[raw_b]
                    ent_key = qname.split("/", 1)[0]
                    sub_m = copy.deepcopy(m_cfg)
                    sub_m.params["entity_name"] = ent_key
                    sub_m.params["body_names"] = [qname]
                    rebuilt_metrics[m_name if b_idx == 0 else f"{m_name}_{b_idx}"] = sub_m
                continue
            params["body_names"] = [
                b if "/" in b else f"{ent}/{b}" for b in params["body_names"]
            ]
        rebuilt_metrics[m_name] = m_cfg
    instantiated_cfg.metrics = rebuilt_metrics
    return instantiated_cfg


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

    def _prepare_cfg() -> Any:
        icfg = instantiate(env_cfg, _convert_="all")
        if status.torch_devices == ("cuda",):
            cuda_dev = (
                f"cuda:{int(torch.cuda.current_device())}" if torch.cuda.is_available() else "cuda:0"
            )
            if status.backend != "genesis" or not torch.cuda.is_initialized():
                configure_backend_process_device(status.backend, cuda_dev)
            dev_overrides = apply_backend_env_device_override(
                {}, status.backend, learner_device=cuda_dev
            )
            for field_name, field_val in dev_overrides.items():
                if hasattr(icfg, field_name) and getattr(icfg, field_name) is None:
                    setattr(icfg, field_name, field_val)
        return icfg

    instantiated_cfg = _prepare_cfg()
    adapter_notes: list[str] = []
    if (
        status.backend == "mtxwarp"
        and instantiated_cfg.scene is not None
        and instantiated_cfg.scene.model_file
        and _mtxwarp_needs_freefirst_reorder(str(instantiated_cfg.scene.model_file))
    ):
        reordered_xml = _rewrite_mtxwarp_freefirst_xml(str(instantiated_cfg.scene.model_file))
        instantiated_cfg.scene = replace(instantiated_cfg.scene, model_file=reordered_xml)
        adapter_notes.append(
            "mtxwarp_freejoint_first_worldbody_reorder: bypassed unisim/backend/motrix_gpu/backend.py:885 "
            "get_joint_dof_pos_indices negative offset bug when fixed-base robot precedes <freejoint/> object"
        )
    try:
        env = make_manager_based_rl_env(
            instantiated_cfg,
            num_envs=int(num_envs),
            backend_type=status.backend,
        )
    except ValueError as exc:
        if (
            status.backend == "mtxwarp"
            and "joint position index resolver returned negative IDs" in str(exc)
            and instantiated_cfg.scene is not None
            and instantiated_cfg.scene.model_file
        ):
            reordered_xml = _rewrite_mtxwarp_freefirst_xml(str(instantiated_cfg.scene.model_file))
            instantiated_cfg = _prepare_cfg()
            instantiated_cfg.scene = replace(instantiated_cfg.scene, model_file=reordered_xml)
            env = make_manager_based_rl_env(
                instantiated_cfg,
                num_envs=int(num_envs),
                backend_type=status.backend,
            )
            adapter_notes.append(
                "mtxwarp_freejoint_first_worldbody_reorder: bypassed unisim/backend/motrix_gpu/backend.py:885 "
                "get_joint_dof_pos_indices negative offset bug when fixed-base robot precedes <freejoint/> object"
            )
        else:
            raise
    except NotImplementedError as exc:
        if (
            status.backend == "motrix"
            and "packed_reset" in str(exc)
            and instantiated_cfg.scene is not None
            and not instantiated_cfg.scene.entity_assets
            and instantiated_cfg.scene.fixed_variant_plan is None
            and instantiated_cfg.scene.model_file
        ):
            instantiated_cfg = _prepare_cfg()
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
        elif (
            status.backend == "newton"
            and (
                "requires a free root joint" in str(exc)
                or "requires exactly one articulation" in str(exc)
            )
            and instantiated_cfg.scene is not None
            and not instantiated_cfg.scene.entity_assets
            and instantiated_cfg.scene.model_file
        ):
            instantiated_cfg = _compose_newton_portable_cfg(_prepare_cfg())
            env = make_manager_based_rl_env(
                instantiated_cfg,
                num_envs=int(num_envs),
                backend_type=status.backend,
            )
            adapter_notes.append(
                "newton_portable_entity_assets_composition: monolithic NewtonBackend "
                "(unisim/backend/newton/backend.py:316,579) requires 1 free-root articulation; "
                "auto-decomposed into SceneEntitySpec portable layout"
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
    "read_tracked_objects_state",
    "resolve_entity_body_names",
    "synchronize_backend",
]
