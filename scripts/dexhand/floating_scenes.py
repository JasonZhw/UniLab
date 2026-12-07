"""Universal arm-free floating-hand scene builder for all 21+ dexhand_bench tasks.

Composes standalone 6-DOF floating dexterous hands (``wuji``, ``allegro``,
``sharpa``; ``single_right`` or ``bimanual``) with verified source objects and
articulated mechanisms across all 6 task categories, enforcing:

1. Portable relative mesh paths (zero hardcoded ``/home/...`` absolute paths).
2. Zero-step static interpenetration check (``initial_penetration_m <= 1 mm``).
3. Explicit body & joint metadata for UniLab ``ManagerBasedRlEnv`` entities.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts.dexhand.floating_hand import SUPPORTED_HANDS, build_floating_hand
from unilab.tasks.dexhand.asset_hub import get_dexhand_assets_root, resolve_dexhand_asset


def floating_scene_dir(task_id: str, robot_kind: str) -> Path:
    assets_root = get_dexhand_assets_root()
    gen_root = assets_root / "assets/generated/floating_scenes"
    if (gen_root.exists() and os.access(gen_root, os.W_OK)) or (
        not gen_root.exists() and os.access(assets_root, os.W_OK)
    ):
        return gen_root / f"{task_id}_{robot_kind}"
    return Path(tempfile.gettempdir()) / "dexhand_generated_scenes" / f"{task_id}_{robot_kind}"


def _resolve_portable_mesh_path(raw_file: str, source_xml_dir: Path, out_dir: Path) -> str:
    """Resolve an XML mesh ``file`` (even from older workspace paths) into a relative path."""
    candidate = Path(raw_file)
    if candidate.is_absolute() and candidate.is_file():
        abs_path = candidate.resolve()
    elif not candidate.is_absolute() and (source_xml_dir / candidate).is_file():
        abs_path = (source_xml_dir / candidate).resolve()
    elif "/assets/" in raw_file:
        suffix = raw_file.split("/assets/", 1)[1]
        abs_path = resolve_dexhand_asset(f"assets/{suffix}")
    else:
        abs_path = (source_xml_dir / candidate).resolve()
    if not abs_path.is_file():
        raise FileNotFoundError(f"Mesh file missing for scene build: {raw_file} -> {abs_path}")
    return os.path.relpath(abs_path, out_dir.resolve())


def _is_robot_identifier(name: str | None) -> bool:
    return bool(name) and name.startswith(("left_", "right_"))


def _import_non_robot_subtree(
    src_xml_path: Path,
    dst_assets: ET.Element,
    dst_world: ET.Element,
    dst_contact: ET.Element,
    out_dir: Path,
) -> tuple[list[str], list[str]]:
    """Copy all non-robot assets, bodies, table/floor geoms, and contact exclusions."""
    src_root = ET.parse(src_xml_path).getroot()
    src_dir = src_xml_path.parent.resolve()

    used_meshes: set[str] = set()
    used_materials: set[str] = set()
    imported_bodies: list[str] = []
    imported_joints: list[str] = []

    src_world = src_root.find("worldbody")
    if src_world is None:
        raise ValueError(f"No <worldbody> in {src_xml_path}")

    for geom in src_world.findall("geom"):
        gname = geom.get("name", "")
        if not _is_robot_identifier(gname):
            g_copy = copy.deepcopy(geom)
            dst_world.append(g_copy)
            if g_copy.get("mesh"):
                used_meshes.add(g_copy.get("mesh"))
            if g_copy.get("material"):
                used_materials.add(g_copy.get("material"))

    for body in src_world.findall("body"):
        bname = body.get("name", "")
        if _is_robot_identifier(bname):
            continue
        b_copy = copy.deepcopy(body)
        # Convert any <freejoint> with damping or keep clean MJCF
        dst_world.append(b_copy)
        imported_bodies.append(bname)
        for sub_b in b_copy.findall(".//body"):
            if sub_b.get("name"):
                imported_bodies.append(sub_b.get("name"))
        for j in b_copy.iter("joint"):
            jtype = j.get("type", "hinge")
            if j.tag == "freejoint" or jtype == "free":
                continue
            if j.get("name"):
                imported_joints.append(j.get("name"))
        for g in b_copy.iter("geom"):
            if g.get("mesh"):
                used_meshes.add(g.get("mesh"))
            if g.get("material"):
                used_materials.add(g.get("material"))

    src_asset = src_root.find("asset")
    if src_asset is not None:
        existing_mat = {m.get("name") for m in dst_assets.findall("material")}
        for mat in src_asset.findall("material"):
            mname = mat.get("name")
            if mname in used_materials and mname not in existing_mat:
                dst_assets.append(copy.deepcopy(mat))
                existing_mat.add(mname)
        existing_mesh = {m.get("name") for m in dst_assets.findall("mesh")}
        for mesh in src_asset.findall("mesh"):
            mname = mesh.get("name") or Path(mesh.get("file", "")).stem
            if mname in used_meshes and mname not in existing_mesh:
                m_copy = copy.deepcopy(mesh)
                m_copy.set("name", mname)
                m_copy.set("file", _resolve_portable_mesh_path(m_copy.get("file"), src_dir, out_dir))
                dst_assets.append(m_copy)
                existing_mesh.add(mname)

    src_contact = src_root.find("contact")
    if src_contact is not None:
        body_set = set(imported_bodies)
        for excl in src_contact.findall("exclude"):
            if excl.get("body1") in body_set and excl.get("body2") in body_set:
                dst_contact.append(copy.deepcopy(excl))

    return imported_bodies, imported_joints


def build_floating_scene(
    task_id: str,
    spec: dict[str, Any],
    robot_kind: str = "wuji",
    *,
    output_dir: Path | None = None,
    seed: int = 0,
    perturb_xy_m: float = 0.0,
    perturb_yaw_rad: float = 0.0,
) -> tuple[Path, dict[str, Any]]:
    """Build a standalone floating-hand MJCF scene for any registered task."""
    if robot_kind not in SUPPORTED_HANDS:
        raise ValueError(f"Unsupported hand {robot_kind!r}; choose from {SUPPORTED_HANDS}")
    mode = str(spec["hand_mode"])
    has_perturb = abs(float(perturb_xy_m)) > 0.0 or abs(float(perturb_yaw_rad)) > 0.0
    if output_dir is not None:
        out_dir = Path(output_dir)
    elif has_perturb:
        out_dir = floating_scene_dir(task_id, robot_kind) / f"seed_{int(seed)}"
    else:
        out_dir = floating_scene_dir(task_id, robot_kind)
    out_dir.mkdir(parents=True, exist_ok=True)

    wrist_home = spec.get("wrist_home", {})
    if mode == "bimanual":
        base_poses = {
            "left": {
                "pos": wrist_home.get("left_pos_m", [-0.15, 0.24, 1.02]),
                "quat_wxyz": wrist_home.get("left_quat_wxyz", [0.0, 1.0, 0.0, 0.0]),
            },
            "right": {
                "pos": wrist_home.get("right_pos_m", [0.15, -0.28, 1.02]),
                "quat_wxyz": wrist_home.get("right_quat_wxyz", [0.0, 1.0, 0.0, 0.0]),
            },
        }
    else:
        r_pos = wrist_home.get("pos_m", [0.0, 0.0, 0.30])
        if isinstance(r_pos, dict):
            r_pos = r_pos[robot_kind]
        r_quat = wrist_home.get("quat_wxyz", [1.0, 0.0, 0.0, 0.0])
        base_poses = {"right": {"pos": r_pos, "quat_wxyz": r_quat}}

    hand_dir = out_dir / "_robot_template"
    hand_xml_path = build_floating_hand(robot_kind, hand_dir, mode=mode, base_poses=base_poses)
    robot_meta = json.loads((hand_dir / "robot.json").read_text(encoding="utf-8"))

    root = ET.parse(hand_xml_path).getroot()
    root.set("model", f"floating_{task_id}_{robot_kind}")
    option = root.find("option")
    option.set("timestep", str(spec["sim_dt"]))
    world = root.find("worldbody")
    assets = root.find("asset")
    contact = root.find("contact")
    if contact is None:
        contact = ET.SubElement(root, "contact")

    for mesh in assets.findall("mesh"):
        f_attr = mesh.get("file")
        if f_attr:
            abs_f = (hand_dir / f_attr).resolve()
            mesh.set("file", os.path.relpath(abs_f, out_dir.resolve()))

    ET.SubElement(
        world,
        "light",
        {"name": "key_light", "pos": "0.2 -0.3 1.7", "dir": "-0.1 0.2 -1", "directional": "true"},
    )

    builder_kind = spec["scene_builder"]
    scene_extra: dict[str, Any] = {}
    entity_bodies: list[str] = ["object"]
    entity_joints: list[str] = []

    if builder_kind == "bench2dex_grasp":
        top = float(spec["table_top_m"])
        ET.SubElement(
            world,
            "geom",
            {
                "name": "benchmark_table",
                "type": "box",
                "pos": f"0 0 {top - 0.025:.6g}",
                "size": "0.55 0.55 0.025",
                "rgba": "0.78 0.80 0.82 1",
                "friction": "0.9 0.005 0.0001",
            },
        )
        obj_cfg = spec["object"]
        geom_dir = resolve_dexhand_asset(obj_cfg["geometry_dir"])
        geom_meta = json.loads((geom_dir / "geometry.json").read_text(encoding="utf-8"))
        bounds = geom_meta["bounds_m"]
        ox, oy = obj_cfg["xy_m"]
        oz = top + float(obj_cfg["clearance_m"]) - min(0.0, float(bounds[0][2]))
        body_attrs: dict[str, str] = {"name": "object", "pos": f"{ox} {oy} {oz:.6g}"}
        if "quat_wxyz" in obj_cfg:
            body_attrs["quat"] = " ".join(f"{v:.8g}" for v in obj_cfg["quat_wxyz"])
        obj_body = ET.SubElement(world, "body", body_attrs)
        ET.SubElement(obj_body, "freejoint", {"name": "object_free"})

        vis_stl = (geom_dir / "visual.stl").resolve()
        ET.SubElement(
            assets,
            "mesh",
            {"name": "object_visual", "file": os.path.relpath(vis_stl, out_dir.resolve())},
        )
        ET.SubElement(
            obj_body,
            "geom",
            {
                "name": "object_visual",
                "type": "mesh",
                "mesh": "object_visual",
                "contype": "0",
                "conaffinity": "0",
                "mass": "0",
                "group": "1",
                "rgba": " ".join(map(str, obj_cfg["rgba"])),
            },
        )
        vols = [float(p["volume_m3"]) for p in geom_meta["collision_parts"]]
        total_vol = sum(vols)
        mass = float(obj_cfg["mass_kg"])
        for idx, part in enumerate(geom_meta["collision_parts"]):
            c_stl = (geom_dir / part["file"]).resolve()
            cname = f"object_collision_{idx}"
            ET.SubElement(
                assets,
                "mesh",
                {"name": cname, "file": os.path.relpath(c_stl, out_dir.resolve())},
            )
            ET.SubElement(
                obj_body,
                "geom",
                {
                    "name": cname,
                    "type": "mesh",
                    "mesh": cname,
                    "group": "3",
                    "rgba": "0.85 0.35 0.15 0.25",
                    "mass": f"{mass * float(part['volume_m3']) / total_vol:.8g}",
                    "friction": " ".join(map(str, obj_cfg["friction"])),
                },
            )
        scene_extra["object_bounds_m"] = bounds
        scene_extra["object_center_z_local_m"] = 0.5 * (float(bounds[0][2]) + float(bounds[1][2]))
        if obj_cfg.get("grasp_region") is not None:
            scene_extra["grasp_region"] = obj_cfg["grasp_region"]

    elif builder_kind == "apple_stem_grasp":
        top = float(spec["table_top_m"])
        ET.SubElement(
            world,
            "geom",
            {
                "name": "benchmark_table",
                "type": "box",
                "pos": f"0 0 {top - 0.025:.6g}",
                "size": "0.50 0.50 0.025",
                "rgba": "0.78 0.80 0.82 1",
                "friction": "0.9 0.005 0.0001",
            },
        )
        s_cfg = spec["stem_object"]
        r_apple = float(s_cfg["apple_radius_m"])
        oz = top + r_apple + 0.002
        obj_body = ET.SubElement(world, "body", {"name": "object", "pos": f"0 0 {oz:.6g}"})
        ET.SubElement(obj_body, "freejoint", {"name": "object_free"})
        ET.SubElement(
            obj_body,
            "geom",
            {
                "name": "apple_body_geom",
                "type": "sphere",
                "size": str(r_apple),
                "mass": str(s_cfg["apple_mass_kg"]),
                "friction": "0.7 0.005 0.0001",
                "rgba": "0.82 0.16 0.12 1",
            },
        )
        stem_r, stem_hlen = s_cfg["stem_size_m"]
        stem_z = float(s_cfg["stem_pos_z_m"])
        ET.SubElement(
            obj_body,
            "geom",
            {
                "name": "apple_stem_geom",
                "type": "capsule",
                "pos": f"0 0 {stem_z:.6g}",
                "size": f"{stem_r} {stem_hlen}",
                "mass": str(s_cfg["stem_mass_kg"]),
                "condim": "4",
                "friction": "1.2 0.01 0.0005",
                "rgba": "0.28 0.44 0.14 1",
            },
        )
        scene_extra["object_center_z_local_m"] = stem_z
        scene_extra["grasp_region"] = s_cfg["grasp_region"]

    elif builder_kind in ("in_hand_block", "in_hand_pen", "in_hand_egg"):
        ET.SubElement(
            world,
            "geom",
            {
                "name": "safety_floor",
                "type": "plane",
                "pos": "0 0 0",
                "size": "1.0 1.0 0.05",
                "rgba": "0.86 0.88 0.90 1",
            },
        )
        w_pos = np.asarray(base_poses["right"]["pos"], dtype=float)

        if builder_kind == "in_hand_block":
            b_cfg = spec["block"]
            rel_spawn = np.asarray(b_cfg["spawn_in_palm_m"][robot_kind], dtype=float)
            spawn_w = w_pos + rel_spawn
            hx, hy, hz = b_cfg["half_size_m"]
            obj_body = ET.SubElement(
                world, "body", {"name": "object", "pos": " ".join(f"{v:.6g}" for v in spawn_w)}
            )
            ET.SubElement(
                obj_body,
                "joint",
                {"type": "free", "name": "object_free", "damping": str(b_cfg["freejoint_damping"])},
            )
            ET.SubElement(
                obj_body,
                "geom",
                {
                    "name": "block_geom",
                    "type": "box",
                    "size": f"{hx} {hy} {hz}",
                    "mass": str(b_cfg["mass_kg"]),
                    "condim": str(b_cfg["condim"]),
                    "friction": " ".join(map(str, b_cfg["friction"])),
                    "rgba": " ".join(map(str, b_cfg["rgba"])),
                },
            )
            ET.SubElement(
                obj_body,
                "geom",
                {
                    "name": "block_heading_stripe",
                    "type": "box",
                    "pos": f"{0.5 * hx:.6g} 0 {hz + 0.0006:.6g}",
                    "size": f"{0.4 * hx:.6g} {0.18 * hy:.6g} 0.0006",
                    "contype": "0",
                    "conaffinity": "0",
                    "mass": "0",
                    "rgba": "0.98 0.92 0.20 1.0",
                },
            )
            goal_quat = np.zeros(4, dtype=float)
            mujoco.mju_axisAngle2Quat(
                goal_quat, np.array([0.0, 0.0, 1.0]), float(b_cfg["goal_yaw_rad"])
            )
            goal_pos = spawn_w + np.array([0.0, -0.11, 0.03])
            goal_body = ET.SubElement(
                world,
                "body",
                {
                    "name": "orientation_goal_marker",
                    "pos": " ".join(f"{v:.6g}" for v in goal_pos),
                    "quat": " ".join(f"{v:.8g}" for v in goal_quat),
                },
            )
            ET.SubElement(
                goal_body,
                "geom",
                {
                    "name": "goal_box_visual",
                    "type": "box",
                    "size": f"{hx} {hy} {hz}",
                    "contype": "0",
                    "conaffinity": "0",
                    "mass": "0",
                    "rgba": " ".join(map(str, b_cfg["goal_rgba"])),
                },
            )
            scene_extra["goal_quat_wxyz"] = goal_quat.tolist()
            scene_extra["spawn_pos_w"] = spawn_w.tolist()

        elif builder_kind == "in_hand_pen":
            p_cfg = spec["pen"]
            rel_spawn = np.asarray(p_cfg["spawn_in_palm_m"][robot_kind], dtype=float)
            spawn_w = w_pos + rel_spawn
            init_quat = np.asarray(p_cfg["initial_quat_wxyz"], dtype=float)
            init_quat /= np.linalg.norm(init_quat)
            obj_body = ET.SubElement(
                world,
                "body",
                {
                    "name": "object",
                    "pos": " ".join(f"{v:.6g}" for v in spawn_w),
                    "quat": " ".join(f"{v:.8g}" for v in init_quat),
                },
            )
            ET.SubElement(
                obj_body,
                "joint",
                {"type": "free", "name": "object_free", "damping": "0.005"},
            )
            # Pinned Adroit Pen 4-geom composition
            ET.SubElement(
                obj_body,
                "geom",
                {
                    "name": "pen_shaft",
                    "type": "cylinder",
                    "size": "0.015 0.065",
                    "mass": "0.13783738",
                    "condim": "4",
                    "friction": "1.0 0.5 0.01",
                    "rgba": "0.28 0.48 0.80 1",
                },
            )
            ET.SubElement(
                obj_body,
                "geom",
                {
                    "name": "pen_top",
                    "type": "cylinder",
                    "pos": "0 0 -0.0455",
                    "size": "0.017 0.02",
                    "mass": "0.03631681",
                    "contype": "0",
                    "conaffinity": "0",
                    "rgba": "0.10 0.65 0.95 1",
                },
            )
            ET.SubElement(
                obj_body,
                "geom",
                {
                    "name": "pen_bot",
                    "type": "cylinder",
                    "pos": "0 0 0.067",
                    "size": "0.013 0.002",
                    "mass": "0.00212372",
                    "contype": "0",
                    "conaffinity": "0",
                    "rgba": "0.95 0.82 0.15 1",
                },
            )
            ET.SubElement(
                obj_body,
                "geom",
                {
                    "name": "pen_clip",
                    "type": "box",
                    "pos": "-0.015 0 -0.0255",
                    "size": "0.004 0.006 0.03",
                    "mass": "0.00576",
                    "contype": "0",
                    "conaffinity": "0",
                    "rgba": "0.10 0.65 0.95 1",
                },
            )
            # Target pen axis rotated around +Z by goal_yaw_rad from init_quat
            delta_q = np.zeros(4, dtype=float)
            mujoco.mju_axisAngle2Quat(
                delta_q, np.array([0.0, 0.0, 1.0]), float(p_cfg["goal_yaw_rad"])
            )
            goal_quat = np.zeros(4, dtype=float)
            mujoco.mju_mulQuat(goal_quat, delta_q, init_quat)
            rot_m = np.zeros(9, dtype=float)
            mujoco.mju_quat2Mat(rot_m, goal_quat)
            goal_axis_w = rot_m.reshape(3, 3)[:, 2].tolist()
            goal_pos = spawn_w.copy()
            vis_goal_pos = spawn_w + np.array([0.0, -0.14, 0.03])
            goal_body = ET.SubElement(
                world,
                "body",
                {
                    "name": "target_pen_marker",
                    "pos": " ".join(f"{v:.6g}" for v in vis_goal_pos),
                    "quat": " ".join(f"{v:.8g}" for v in goal_quat),
                },
            )
            ET.SubElement(
                goal_body,
                "geom",
                {
                    "name": "target_pen_visual",
                    "type": "cylinder",
                    "size": "0.015 0.065",
                    "contype": "0",
                    "conaffinity": "0",
                    "mass": "0",
                    "rgba": "0.20 0.88 0.35 0.35",
                },
            )
            scene_extra["goal_pos_w"] = goal_pos.tolist()
            scene_extra["goal_quat_wxyz"] = goal_quat.tolist()
            scene_extra["goal_axis_w"] = goal_axis_w

        else:  # in_hand_egg (H03)
            e_cfg = spec["egg"]
            rel_spawn = np.asarray(e_cfg["spawn_in_palm_m"][robot_kind], dtype=float)
            spawn_w = w_pos + rel_spawn
            init_quat = np.asarray(e_cfg["initial_quat_wxyz"], dtype=float)
            init_quat /= np.linalg.norm(init_quat)
            sx, sy, sz = e_cfg["ellipsoid_radii_m"]
            obj_body = ET.SubElement(
                world,
                "body",
                {
                    "name": "object",
                    "pos": " ".join(f"{v:.6g}" for v in spawn_w),
                    "quat": " ".join(f"{v:.8g}" for v in init_quat),
                },
            )
            ET.SubElement(
                obj_body,
                "joint",
                {"type": "free", "name": "object_free", "damping": "0.01"},
            )
            ET.SubElement(
                obj_body,
                "geom",
                {
                    "name": "egg_geom",
                    "type": "ellipsoid",
                    "size": f"{sx} {sy} {sz}",
                    "mass": str(e_cfg["mass_kg"]),
                    "condim": "4",
                    "friction": "1.0 0.005 0.0001",
                    "rgba": "0.82 0.64 0.38 1",
                },
            )
            ET.SubElement(
                obj_body,
                "geom",
                {
                    "name": "egg_Visual_band",
                    "type": "box",
                    "pos": f"0 0 {sz * 0.65:.6g}",
                    "size": "0.006 0.006 0.012",
                    "contype": "0",
                    "conaffinity": "0",
                    "mass": "0",
                    "rgba": "0.95 0.25 0.20 1",
                },
            )
            delta_q = np.zeros(4, dtype=float)
            mujoco.mju_axisAngle2Quat(
                delta_q, np.array([0.0, 0.0, 1.0]), float(e_cfg["goal_yaw_rad"])
            )
            goal_quat = np.zeros(4, dtype=float)
            mujoco.mju_mulQuat(goal_quat, delta_q, init_quat)
            vis_goal_pos = spawn_w + np.array([0.0, -0.12, 0.03])
            goal_body = ET.SubElement(
                world,
                "body",
                {
                    "name": "egg_goal_marker",
                    "pos": " ".join(f"{v:.6g}" for v in vis_goal_pos),
                    "quat": " ".join(f"{v:.8g}" for v in goal_quat),
                },
            )
            ET.SubElement(
                goal_body,
                "geom",
                {
                    "name": "egg_goal_visual",
                    "type": "ellipsoid",
                    "size": f"{sx} {sy} {sz}",
                    "contype": "0",
                    "conaffinity": "0",
                    "mass": "0",
                    "rgba": "0.20 0.88 0.35 0.35",
                },
            )
            scene_extra["goal_quat_wxyz"] = goal_quat.tolist()
            scene_extra["spawn_pos_w"] = spawn_w.tolist()

    elif builder_kind == "fetch_slide":
        # Pinned Farama Fetch Slide parameters (P02)
        s_cfg = spec["slide"]
        top = float(s_cfg["table_top_m"])
        ET.SubElement(
            world,
            "geom",
            {
                "name": "slide_table",
                "type": "box",
                "pos": f"0.05 0 {top - 0.025:.6g}",
                "size": "0.625 0.45 0.025",
                "friction": "0.1 0.005 0.0001",
                "rgba": "0.84 0.86 0.88 1",
            },
        )
        px, py = s_cfg["puck_xy_m"]
        pz = top + float(s_cfg["puck_half_height_m"]) + 0.0005
        obj_body = ET.SubElement(world, "body", {"name": "object", "pos": f"{px} {py} {pz:.6g}"})
        ET.SubElement(
            obj_body,
            "joint",
            {"type": "free", "name": "object_free", "damping": "0.01"},
        )
        ET.SubElement(
            obj_body,
            "geom",
            {
                "name": "puck_geom",
                "type": "cylinder",
                "size": f"{s_cfg['puck_radius_m']} {s_cfg['puck_half_height_m']}",
                "mass": str(s_cfg["puck_mass_kg"]),
                "condim": "3",
                "friction": "0.1 0.005 0.0001",
                "rgba": "0.22 0.28 0.36 1",
            },
        )
        gx, gy = s_cfg["goal_xy_m"]
        goal_pos_w = [float(gx), float(gy), float(pz)]
        goal_body = ET.SubElement(
            world,
            "body",
            {"name": "slide_goal_marker", "pos": f"{gx} {gy} {pz:.6g}"},
        )
        ET.SubElement(
            goal_body,
            "geom",
            {
                "name": "goal_sphere",
                "type": "sphere",
                "size": "0.022",
                "contype": "0",
                "conaffinity": "0",
                "mass": "0",
                "rgba": "0.92 0.18 0.18 0.48",
            },
        )
        scene_extra["goal_pos_w"] = goal_pos_w

    elif builder_kind == "imported_subtree":
        src_xml = resolve_dexhand_asset(spec["source_scene_xml"])
        imported_bodies, imported_joints = _import_non_robot_subtree(
            src_xml, assets, world, contact, out_dir
        )
        entity_bodies = list(spec.get("tracked_bodies", imported_bodies))
        entity_joints = list(spec.get("tracked_joints", imported_joints))
        scene_extra["source_scene_xml"] = spec["source_scene_xml"]
        scene_extra["imported_bodies"] = imported_bodies
        scene_extra["imported_joints"] = imported_joints

    else:
        raise ValueError(f"Unsupported scene_builder {builder_kind!r} for task {task_id}")

    if has_perturb:
        rng = np.random.default_rng(int(seed) * 10007 + sum(ord(c) for c in task_id))
        perturbed_bodies: dict[str, dict[str, float]] = {}
        if not bool(spec["freeze_wrist"]):
            tracked_set = set(entity_bodies)
            for b_el in world.findall("body"):
                bname = b_el.get("name", "")
                is_free = b_el.find("freejoint") is not None or any(
                    j.get("type") == "free" for j in b_el.findall("joint")
                )
                if bname in tracked_set and is_free:
                    dx = float(rng.uniform(-float(perturb_xy_m), float(perturb_xy_m)))
                    dy = float(rng.uniform(-float(perturb_xy_m), float(perturb_xy_m)))
                    dyaw = float(rng.uniform(-float(perturb_yaw_rad), float(perturb_yaw_rad)))
                    raw_pos = [float(v) for v in (b_el.get("pos", "0 0 0")).split()]
                    b_el.set("pos", f"{raw_pos[0] + dx:.6g} {raw_pos[1] + dy:.6g} {raw_pos[2]:.6g}")
                    raw_q = np.asarray(
                        [float(v) for v in (b_el.get("quat", "1 0 0 0")).split()], dtype=float
                    )
                    raw_q /= max(np.linalg.norm(raw_q), 1e-12)
                    dq = np.zeros(4, dtype=float)
                    mujoco.mju_axisAngle2Quat(dq, np.array([0.0, 0.0, 1.0]), dyaw)
                    new_q = np.zeros(4, dtype=float)
                    mujoco.mju_mulQuat(new_q, dq, raw_q)
                    b_el.set("quat", " ".join(f"{v:.8g}" for v in new_q))
                    perturbed_bodies[bname] = {
                        "dx_m": round(dx, 6),
                        "dy_m": round(dy, 6),
                        "dyaw_rad": round(dyaw, 6),
                    }
        else:
            dyaw = float(rng.uniform(-min(float(perturb_yaw_rad), 0.12), min(float(perturb_yaw_rad), 0.12)))
            if "goal_quat_wxyz" in scene_extra:
                gq = np.asarray(scene_extra["goal_quat_wxyz"], dtype=float)
                dq = np.zeros(4, dtype=float)
                mujoco.mju_axisAngle2Quat(dq, np.array([0.0, 0.0, 1.0]), dyaw)
                nq = np.zeros(4, dtype=float)
                mujoco.mju_mulQuat(nq, dq, gq)
                scene_extra["goal_quat_wxyz"] = nq.tolist()
                if "goal_axis_w" in scene_extra:
                    rm = np.zeros(9, dtype=float)
                    mujoco.mju_quat2Mat(rm, nq)
                    scene_extra["goal_axis_w"] = rm.reshape(3, 3)[:, 2].tolist()
                perturbed_bodies["orientation_goal"] = {"dyaw_rad": round(dyaw, 6)}
        scene_extra["perturbation"] = {
            "seed": int(seed),
            "perturb_xy_m": float(perturb_xy_m),
            "perturb_yaw_rad": float(perturb_yaw_rad),
            "bodies": perturbed_bodies,
        }

    scene_xml = out_dir / "scene.xml"
    ET.indent(root)
    ET.ElementTree(root).write(scene_xml, encoding="unicode")

    mj_model = mujoco.MjModel.from_xml_path(str(scene_xml.resolve()))
    mj_data = mujoco.MjData(mj_model)
    mujoco.mj_forward(mj_model, mj_data)

    # Check static penetration involving any floating-hand geom at t=0
    robot_body_ids = {mj_model.body(b).id for b in robot_meta["body_names"]}
    hand_pen_m = 0.0
    any_pen_m = 0.0
    for c_idx in range(mj_data.ncon):
        con = mj_data.contact[c_idx]
        if con.dist < 0.0:
            any_pen_m = max(any_pen_m, float(-con.dist))
            b1 = int(mj_model.geom_bodyid[con.geom1])
            b2 = int(mj_model.geom_bodyid[con.geom2])
            if b1 in robot_body_ids or b2 in robot_body_ids:
                hand_pen_m = max(hand_pen_m, float(-con.dist))
    if hand_pen_m > 1e-3:
        raise ValueError(
            f"{task_id}/{robot_kind}: floating hand has initial static penetration {hand_pen_m:.5f} m > 1 mm"
        )

    primary_body = entity_bodies[0]
    receipt = {
        "task_id": task_id,
        "contract": spec["contract"],
        "robot_kind": robot_kind,
        "hand_mode": mode,
        "freeze_wrist": bool(spec["freeze_wrist"]),
        "tier": spec["tier"],
        "scene_builder": builder_kind,
        "scene_xml": (
            str(scene_xml.resolve().relative_to(get_dexhand_assets_root().resolve()))
            if scene_xml.resolve().is_relative_to(get_dexhand_assets_root().resolve())
            else str(scene_xml.resolve())
        ),
        "scene_sha256": hashlib.sha256(scene_xml.read_bytes()).hexdigest(),
        "nq": int(mj_model.nq),
        "nv": int(mj_model.nv),
        "nu": int(mj_model.nu),
        "initial_hand_penetration_m": hand_pen_m,
        "initial_scene_penetration_m": any_pen_m,
        "entity_bodies": entity_bodies,
        "entity_joints": entity_joints,
        "object_com_offset_m": mj_model.body(primary_body).ipos.tolist(),
        "robot": robot_meta,
        "extra": scene_extra,
    }
    (out_dir / "scene.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return scene_xml, receipt
