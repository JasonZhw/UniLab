"""Build standalone 6-DOF floating dexterous hand templates (without robotic arms).

Each hand (``wuji``, ``allegro``, ``sharpa``) is mounted onto a 6-DOF serial
virtual wrist (``tx, ty, tz`` slide + ``rx, ry, rz`` hinge, gravity-compensated)
aligned to a canonical anatomical wrist frame:

- Origin ``(0, 0, 0)``: inner palm surface center
- ``+X``: finger pointing direction (wrist -> middle fingertip)
- ``+Z``: palm normal (fingers curl toward ``+Z``; ``rx=ry=rz=0`` is palm-up)
- ``-Y`` (right hand) / ``+Y`` (left hand): thumb side

Because every degree of freedom is an explicit 1-DOF joint with a 1-to-1
position actuator (``nu == nq``), the resulting MJCF compiles identically across
CPU and GPU ``unisim`` physics backends (``mujoco``, ``motrix``, ``mjwarp``,
``newton``, ``superdex``, ``genesis``, ``isaacsim``) without relying on
MuJoCo-only ``<mocap>`` weld constraints.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

if not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from unilab.tasks.dexhand.asset_hub import (
    get_dexhand_assets_root,
    resolve_dexhand_asset,
    verify_dexhand_asset,
)
from unilab.tasks.dexhand.registry import profile_path_for_hand as _reg_profile_path

SUPPORTED_HANDS = ("wuji", "allegro", "sharpa")
SUPPORTED_MODES = ("single_right", "single_left", "bimanual")
WRIST_AXES = (
    ("wrist_tx", "slide", "1 0 0"),
    ("wrist_ty", "slide", "0 1 0"),
    ("wrist_tz", "slide", "0 0 1"),
    ("wrist_rx", "hinge", "1 0 0"),
    ("wrist_ry", "hinge", "0 1 0"),
    ("wrist_rz", "hinge", "0 0 1"),
)


def _sides_for_mode(mode: str) -> tuple[str, ...]:
    if mode == "single_right":
        return ("right",)
    if mode == "single_left":
        return ("left",)
    if mode == "bimanual":
        return ("left", "right")
    raise ValueError(f"Unsupported hand mode: {mode!r}; expected one of {SUPPORTED_MODES}")


def profile_path_for_hand(kind: str) -> Path:
    if kind not in SUPPORTED_HANDS:
        raise ValueError(f"Unsupported floating hand {kind!r}; expected one of {SUPPORTED_HANDS}")
    return _reg_profile_path(kind)


def default_output_dir(kind: str, mode: str = "single_right") -> Path:
    return get_dexhand_assets_root() / f"assets/generated/floating_{kind}_{mode}"


def _verify_hand_manifest(cfg: dict) -> str:
    manifest_path = resolve_dexhand_asset(cfg["source_hand_manifest"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for entry in manifest["files"]:
        if verify_dexhand_asset(entry)["status"] != "verified":
            raise ValueError(f"Missing or modified source hand asset: {entry['local_path']}")
    return str(manifest.get("revision", "pinned"))


def _build_wrist_chain(
    world: ET.Element,
    actuator: ET.Element,
    side: str,
    wrist_cfg: dict,
    base_pos: tuple[float, float, float],
    base_quat_wxyz: tuple[float, float, float, float],
    gravcomp: bool,
) -> tuple[ET.Element, list[str]]:
    """Create a 6-DOF serial virtual wrist and return (carrier_body, wrist_joint_names)."""
    gc = "1" if gravcomp else "0"
    base_body = ET.SubElement(
        world,
        "body",
        {
            "name": f"{side}_wrist_base",
            "pos": " ".join(f"{v:.6g}" for v in base_pos),
            "quat": " ".join(f"{v:.8g}" for v in base_quat_wxyz),
            "gravcomp": gc,
        },
    )
    ET.SubElement(
        base_body,
        "inertial",
        {"pos": "0 0 0", "mass": "0.005", "diaginertia": "1e-5 1e-5 1e-5"},
    )
    parent = base_body
    wrist_joints: list[str] = []
    slide_lo, slide_hi = wrist_cfg["slide_range_m"]
    hinge_lo, hinge_hi = wrist_cfg["hinge_range_rad"]
    for idx, (suffix, jtype, axis) in enumerate(WRIST_AXES):
        jname = f"{side}_{suffix}"
        cname = f"{side}_wrist_carrier" if idx == len(WRIST_AXES) - 1 else f"{side}_{suffix}_link"
        link = ET.SubElement(parent, "body", {"name": cname, "pos": "0 0 0", "gravcomp": gc})
        ET.SubElement(
            link,
            "inertial",
            {"pos": "0 0 0", "mass": "0.005", "diaginertia": "1e-5 1e-5 1e-5"},
        )
        lo, hi = (slide_lo, slide_hi) if jtype == "slide" else (hinge_lo, hinge_hi)
        damping = "8.0" if jtype == "slide" else "0.8"
        armature = "0.01" if jtype == "slide" else "0.002"
        ET.SubElement(
            link,
            "joint",
            {
                "name": jname,
                "type": jtype,
                "axis": axis,
                "range": f"{lo} {hi}",
                "damping": damping,
                "armature": armature,
            },
        )
        kp = wrist_cfg["slide_kp"] if jtype == "slide" else wrist_cfg["hinge_kp"]
        kv = wrist_cfg["slide_kv"] if jtype == "slide" else wrist_cfg["hinge_kv"]
        flo, fhi = (
            wrist_cfg["slide_forcerange"] if jtype == "slide" else wrist_cfg["hinge_forcerange"]
        )
        ET.SubElement(
            actuator,
            "position",
            {
                "name": f"{jname}_ctrl",
                "joint": jname,
                "kp": str(kp),
                "kv": str(kv),
                "ctrlrange": f"{lo} {hi}",
                "forcerange": f"{flo} {fhi}",
            },
        )
        wrist_joints.append(jname)
        parent = link

    ET.SubElement(
        parent,
        "site",
        {
            "name": f"{side}_palm_center",
            "pos": "0 0 0",
            "size": "0.004",
            "group": "4",
            "rgba": "0.1 0.8 0.2 0.8",
        },
    )
    return parent, wrist_joints


def build_floating_hand(
    kind: str,
    output: Path | None = None,
    *,
    mode: str = "single_right",
    base_poses: dict[str, dict] | None = None,
) -> Path:
    """Compose a standalone floating hand MJCF and write ``scene.xml`` + ``robot.json``."""
    cfg_path = profile_path_for_hand(kind)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    revision = _verify_hand_manifest(cfg)
    sides = _sides_for_mode(mode)
    out_dir = Path(output) if output is not None else default_output_dir(kind, mode)
    out_dir.mkdir(parents=True, exist_ok=True)
    xml_path = out_dir / "scene.xml"

    root = ET.Element("mujoco", {"model": f"{cfg['id']}_{mode}"})
    ET.SubElement(root, "compiler", {"angle": "radian", "autolimits": "true"})
    ET.SubElement(root, "option", dict(cfg["simulation_options"]))
    defaults = ET.SubElement(root, "default")
    assets = ET.SubElement(root, "asset")
    world = ET.SubElement(root, "worldbody")
    contact = ET.SubElement(root, "contact")
    actuator = ET.SubElement(root, "actuator")
    sensor = ET.SubElement(root, "sensor")

    default_poses = {
        "right": {"pos": (0.0, 0.0, 0.25), "quat_wxyz": (1.0, 0.0, 0.0, 0.0)},
        "left": {"pos": (0.0, 0.28, 0.25), "quat_wxyz": (1.0, 0.0, 0.0, 0.0)},
    }
    if base_poses:
        for side_key, pose_val in base_poses.items():
            default_poses[side_key] = pose_val

    hands_meta: dict[str, dict] = {}
    wrist_joint_names_by_side: dict[str, list[str]] = {}
    finger_joint_names_by_side: dict[str, list[str]] = {}
    grasp_closure_by_side: dict[str, dict[str, float]] = {}
    mesh_dependencies: dict[str, str] = {}

    for side in sides:
        pose_spec = default_poses[side]
        carrier, wrist_joints = _build_wrist_chain(
            world,
            actuator,
            side,
            cfg["wrist_drive"],
            tuple(pose_spec["pos"]),
            tuple(pose_spec["quat_wxyz"]),
            bool(cfg["gravity_compensation"]),
        )
        wrist_joint_names_by_side[side] = wrist_joints

        source_path = resolve_dexhand_asset(cfg["source_models"][side])
        source_mj = mujoco.MjModel.from_xml_path(str(source_path))
        hand_xml = ET.parse(source_path).getroot()
        compiler = hand_xml.find("compiler")
        meshdir = compiler.get("meshdir", "") if compiler is not None else ""
        prefix = f"{side}_{kind}_"

        for mesh in hand_xml.findall("./asset/mesh"):
            raw_file = mesh.get("file")
            if not raw_file:
                continue
            if not mesh.get("name"):
                mesh.set("name", Path(raw_file).stem)
            abs_mesh = (source_path.parent / meshdir / raw_file).resolve()
            rel_to_out = os.path.relpath(abs_mesh, out_dir.resolve())
            mesh.set("file", rel_to_out)
            assets_root = get_dexhand_assets_root().resolve()
            rel_to_root = str(abs_mesh.relative_to(assets_root)) if abs_mesh.is_relative_to(assets_root) else str(abs_mesh)
            mesh_dependencies[rel_to_root] = hashlib.sha256(abs_mesh.read_bytes()).hexdigest()

        # Convert dampratio to explicit kv on standalone model before prefixing
        src_act = hand_xml.find("actuator")
        if src_act is not None:
            for act in src_act:
                if "dampratio" in act.attrib:
                    act_name = act.get("name")
                    kv_val = -float(source_mj.actuator(act_name).biasprm[2])
                    del act.attrib["dampratio"]
                    act.set("kv", f"{kv_val:.8g}")

        # Scope defaults and prefix all identifiers so left/right/hand never collide
        src_default = hand_xml.find("default")
        scoped_default = ET.SubElement(defaults, "default", {"class": prefix + "defaults"})
        if src_default is not None:
            for node in src_default.iter():
                if "class" in node.attrib:
                    node.set("class", prefix + node.get("class"))
                if "mesh" in node.attrib:
                    node.set("mesh", prefix + node.get("mesh"))
                if "material" in node.attrib:
                    node.set("material", prefix + node.get("material"))
            scoped_default.extend(list(src_default))

        for section_name in ("asset", "worldbody", "actuator", "contact", "sensor"):
            sec = hand_xml.find(section_name)
            if sec is None:
                continue
            for node in sec.iter():
                for attr in (
                    "name",
                    "class",
                    "childclass",
                    "mesh",
                    "material",
                    "joint",
                    "body1",
                    "body2",
                    "site",
                    "objname",
                    "refname",
                ):
                    if attr in node.attrib:
                        node.set(attr, prefix + node.get(attr))

        hand_body = hand_xml.find("./worldbody/body")
        if hand_body is None:
            raise ValueError(f"No root body found in {source_path}")
        if "childclass" not in hand_body.attrib:
            hand_body.set("childclass", prefix + "defaults")

        mount_cfg = cfg["canonical_mount"][side]
        hand_body.set("pos", " ".join(f"{v:.6g}" for v in mount_cfg["position_m"]))
        hand_body.set("quat", " ".join(f"{v:.8g}" for v in mount_cfg["quaternion_wxyz"]))

        # Allegro thumb positive abduction rest adjustment (preserves source FK at every q)
        if kind == "allegro" and "thumb_rest_rad" in cfg:
            thumb = hand_body.find(f".//body[@name='{prefix}th_base']")
            if thumb is not None:
                th_joint = thumb.find("joint")
                axis = np.array([-1.0, 0.0, 0.0]) if side == "right" else np.array([1.0, 0.0, 0.0])
                delta, rotated = np.empty(4), np.empty(4)
                mujoco.mju_axisAngle2Quat(delta, axis, float(cfg["thumb_rest_rad"]))
                orig_q = np.array([float(v) for v in thumb.get("quat").split()], dtype=float)
                orig_q /= np.linalg.norm(orig_q)
                mujoco.mju_mulQuat(rotated, orig_q, delta)
                thumb.set("quat", " ".join(f"{v:.8g}" for v in rotated))
                th_joint.set("ref", str(cfg["thumb_rest_rad"]))

        # Hide duplicate collision meshes in visual group 3; apply gravity compensation
        gc = "1" if cfg["gravity_compensation"] else "0"
        for b_node in hand_body.iter("body"):
            b_node.set("gravcomp", gc)
        if kind in ("wuji",):
            for g_node in hand_body.iter("geom"):
                if g_node.get("group") == "2":
                    g_node.set("group", "3")

        mapping = cfg["hands"][side]
        tip_sites: dict[str, str] = {}
        for finger_label, tip_body_raw in mapping["tip_bodies"].items():
            tip_body = hand_body.find(f".//body[@name='{prefix + tip_body_raw}']")
            if tip_body is None:
                raise ValueError(f"Missing tip body {tip_body_raw} in {kind} {side}")
            site_name = f"{side}_tip_{finger_label}"
            offset = mapping["tip_local_offsets_m"][finger_label]
            ET.SubElement(
                tip_body,
                "site",
                {
                    "name": site_name,
                    "pos": " ".join(f"{v:.6g}" for v in offset),
                    "size": "0.004",
                    "group": "4",
                    "rgba": "0.95 0.25 0.2 0.9",
                },
            )
            tip_sites[finger_label] = site_name

        carrier.append(hand_body)
        for sec_name, dst in (
            ("asset", assets),
            ("contact", contact),
            ("actuator", actuator),
            ("sensor", sensor),
        ):
            src_sec = hand_xml.find(sec_name)
            if src_sec is not None:
                dst.extend(list(src_sec))

        finger_joints = [j.get("name") for j in hand_body.iter("joint")]
        finger_joint_names_by_side[side] = finger_joints
        grasp_closure_by_side[side] = {
            prefix + k: float(v) for k, v in mapping["grasp_closure_rad"].items()
        }
        fingers_bodies: dict[str, list[str]] = {}
        for label, froot_raw in mapping["finger_roots"].items():
            f_elem = hand_body.find(f".//body[@name='{prefix + froot_raw}']")
            if f_elem is None:
                raise ValueError(f"Missing finger root {froot_raw} in {kind} {side}")
            fingers_bodies[label] = [b.get("name") for b in f_elem.iter("body")]

        hands_meta[side] = {
            "wrist_base": f"{side}_wrist_base",
            "wrist_carrier": f"{side}_wrist_carrier",
            "palm_site": f"{side}_palm_center",
            "palm": prefix + mapping["palm"],
            "fingers": fingers_bodies,
            "tip_bodies": {k: prefix + v for k, v in mapping["tip_bodies"].items()},
            "tip_sites": tip_sites,
        }

    if len(sensor) == 0:
        root.remove(sensor)

    # Order actuators strictly in kinematic tree joint order (1-to-1 scalar drive)
    joint_names = [j.get("name") for j in world.iter("joint")]
    by_joint = {a.get("joint"): a for a in actuator}
    if len(by_joint) != len(actuator) or set(by_joint) != set(joint_names):
        raise ValueError("Every scalar joint in floating hand must have exactly 1 actuator")
    actuator[:] = [by_joint[name] for name in joint_names]

    ET.indent(root)
    ET.ElementTree(root).write(xml_path, encoding="unicode")

    model = mujoco.MjModel.from_xml_path(str(xml_path.resolve()))
    expected_dofs = len(sides) * (cfg["wrist_dofs"] + cfg["joints_per_hand"])
    if model.nq != expected_dofs or model.nu != expected_dofs:
        raise ValueError(f"Expected nq=nu={expected_dofs}, got nq={model.nq}, nu={model.nu}")
    np.testing.assert_array_equal(model.actuator_trnid[:, 0], np.arange(model.nu))

    designated = "right" if "right" in sides else "left"
    probe_offsets: dict[str, float] = {}
    for side in sides:
        for jn, val in grasp_closure_by_side[side].items():
            probe_offsets[jn] = round(0.35 * val, 4)

    metadata = {
        "id": f"{cfg['id']}_{mode}",
        "kind": kind,
        "mode": mode,
        "sides": list(sides),
        "designated_hand": designated,
        "wrist_dofs_per_hand": cfg["wrist_dofs"],
        "finger_dofs_per_hand": cfg["joints_per_hand"],
        "root_body_name": f"{sides[0]}_wrist_base",
        "root_bodies": [f"{s}_wrist_base" for s in sides],
        "joint_names": joint_names,
        "actuator_names": [a.get("name") for a in actuator],
        "body_names": [b.get("name") for b in world.iter("body")],
        "wrist_joint_names": wrist_joint_names_by_side,
        "hand_joint_names": finger_joint_names_by_side,
        "base_poses": {
            s: {
                "pos": [float(x) for x in default_poses[s]["pos"]],
                "quat_wxyz": [float(x) for x in default_poses[s]["quat_wxyz"]],
            }
            for s in sides
        },
        "canonical_mount": cfg.get("canonical_mount"),
        "grasp_closure_rad": grasp_closure_by_side,
        "probe_joint_offsets": probe_offsets,
        "hands": hands_meta,
        "default_joint_positions": model.qpos0.tolist(),
        "hand_source_revision": revision,
        "profile_path": str(cfg_path.relative_to(REPO_ROOT)),
        "template_path": (
            str(xml_path.resolve().relative_to(get_dexhand_assets_root().resolve()))
            if xml_path.resolve().is_relative_to(get_dexhand_assets_root().resolve())
            else str(xml_path.resolve())
        ),
        "template_sha256": hashlib.sha256(xml_path.read_bytes()).hexdigest(),
        "mesh_dependencies": mesh_dependencies,
        "limitations": cfg["limitations"],
    }
    (out_dir / "robot.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return xml_path


def load_floating_hand(kind: str, mode: str = "single_right", *, auto_build: bool = True) -> dict:
    """Load and verify a built floating hand metadata dict (building on demand if absent)."""
    out_dir = default_output_dir(kind, mode)
    xml_path = out_dir / "scene.xml"
    meta_path = out_dir / "robot.json"
    if not (xml_path.is_file() and meta_path.is_file()):
        if not auto_build:
            raise FileNotFoundError(f"Floating hand template not built: {out_dir}")
        build_floating_hand(kind, out_dir, mode=mode)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    actual_sha = hashlib.sha256(xml_path.read_bytes()).hexdigest()
    if actual_sha != meta["template_sha256"]:
        raise ValueError(f"Floating hand XML changed since build: {xml_path}")
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", choices=[*SUPPORTED_HANDS, "all"], default="all")
    parser.add_argument("--mode", choices=SUPPORTED_MODES, default="single_right")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    kinds = SUPPORTED_HANDS if args.robot == "all" else (args.robot,)
    if args.output is not None and len(kinds) > 1:
        raise ValueError("--output can only be specified for a single --robot")
    for k in kinds:
        built = build_floating_hand(k, args.output, mode=args.mode)
        print(f"Built floating hand [{k} / {args.mode}]: {built}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
