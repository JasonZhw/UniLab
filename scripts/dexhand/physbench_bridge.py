"""Bidirectional interoperability bridge between ``unilab.tasks.dexhand`` and ``UniSim PhysBench``.

Provides three cold-path / evaluation-boundary capabilities without adding any
``numpy`` or script dependency to ``src/unilab/tasks/dexhand/``:

1. **Calibrated Contact Parameter Injection**:
   Parses ``PhysBench`` ``parameters.json`` outputs (flat dicts, dotted stage keys
   such as ``solimp.0``/``solref.0``/``friction.0``, ``motrix`` 4-parameter
   impedance ``k/d/width/margin``, multi-stage CMA-ES JSON exports, or built-in
   ``physbench_calibrated`` profiles) and materializes cold-path MJCF ``<option>``,
   collision ``<geom>``, and ``EnvCfg`` solver overrides.
2. **Standardized ``trace.npz`` + ``metadata.json`` Bundle Export & ``E4a`` Contact Fidelity**:
   Injects per-(finger/palm, tracked_object) contact sensors on supporting
   ``SimBackend`` adapters (``mjwarp`` GPU ``BodyPairContactBatch``, ``mujoco``
   netforce ``SensorView``, and ``motrix``/``mtxwarp`` contact-frame normal+tangent
   ``SensorView``), records world-frame contact forces/positions (leaving
   unsupported backends honestly as ``"unavailable"``), exports ``trace.npz``,
   and computes ``E4a`` contact-fidelity metrics (``contact_slot_iou``,
   ``net_force_rmse_n``, ``coactive_contact_pos_rmse_m``,
   ``coactive_force_dir_cosine``, ``object_pos_rmse_m``, ``object_ori_rmse_rad``).
3. **6-DoF Floating ``Sharpa`` Wrist Kinematic & Timestep Alignment**:
   Maps bidirectionally between ``dexhand``'s gimbal-lock-free canonical palm-up
   floating wrist (``{side}_wrist_tx..rz`` + ``canonical_mount``) and
   ``Uni-CHORD``'s ``{side}_wrist_px..rz`` ``{side}_hand_C_MC`` world-pose
   parameterization using ``unilab.utils.math`` rotation primitives (ADR-0022).
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np

from unilab.tasks.dexhand import DEXHAND_CONF_ROOT
from unilab.utils.math import (
    np_matrix_from_quat,
    np_quat_apply,
    np_quat_canonicalize,
    np_quat_conjugate,
    np_quat_error_magnitude,
    np_quat_from_euler_xyz,
    np_quat_mul,
)

DEFAULT_PHYSBENCH_PROFILES_PATH: Path = DEXHAND_CONF_ROOT / "physbench_profiles.json"
FINGER_SLOT_ORDER: tuple[str, ...] = ("thumb", "index", "middle", "ring", "little", "palm")
UNICHORD_WRIST_SUFFIXES: tuple[str, ...] = (
    "wrist_px",
    "wrist_py",
    "wrist_pz",
    "wrist_rx",
    "wrist_ry",
    "wrist_rz",
)
DEXHAND_WRIST_SUFFIXES: tuple[str, ...] = (
    "wrist_tx",
    "wrist_ty",
    "wrist_tz",
    "wrist_rx",
    "wrist_ry",
    "wrist_rz",
)


@dataclass(frozen=True)
class ContactSensorSlot:
    """Metadata for one ordered (hand link, tracked object) body-pair contact slot."""

    slot_id: str
    side: str
    finger: str
    hand_body: str
    object_body: str
    agg_sensor_name: str
    net_sensor_name: str
    nrm_sensor_name: str


def load_physbench_profiles_catalog(path: Path | None = None) -> dict[str, Any]:
    """Load the built-in ``physbench_profiles.json`` catalog."""
    p = Path(path) if path is not None else DEFAULT_PHYSBENCH_PROFILES_PATH
    return json.loads(p.read_text(encoding="utf-8"))


def resolve_timestep_preset(
    preset_name: str | None,
    *,
    default_sim_dt: float,
    default_ctrl_dt: float,
    sim_dt_override: float | None = None,
    ctrl_dt_override: float | None = None,
) -> tuple[float, float, int]:
    """Resolve ``(sim_dt, ctrl_dt, substeps)`` while enforcing integer substep decimation."""
    sim_dt = float(default_sim_dt)
    ctrl_dt = float(default_ctrl_dt)
    if preset_name and preset_name not in ("default", "dexhand_default", "null", "none"):
        catalog = load_physbench_profiles_catalog()
        presets = catalog.get("timestep_presets", {})
        if preset_name not in presets:
            raise ValueError(
                f"Unknown timestep_preset {preset_name!r}; available: {sorted(presets)}"
            )
        p_cfg = presets[preset_name]
        if p_cfg.get("sim_dt") is not None:
            sim_dt = float(p_cfg["sim_dt"])
        if p_cfg.get("ctrl_dt") is not None:
            ctrl_dt = float(p_cfg["ctrl_dt"])

    if sim_dt_override is not None:
        sim_dt = float(sim_dt_override)
    if ctrl_dt_override is not None:
        ctrl_dt = float(ctrl_dt_override)

    if sim_dt <= 0.0 or ctrl_dt <= 0.0:
        raise ValueError(f"sim_dt ({sim_dt}) and ctrl_dt ({ctrl_dt}) must be positive")
    ratio = ctrl_dt / sim_dt
    rounded = int(round(ratio))
    if rounded < 1 or abs(ratio - rounded) > 1e-5:
        raise ValueError(
            f"Timestep parity requires ctrl_dt ({ctrl_dt}s) to be an integer multiple of sim_dt ({sim_dt}s), "
            f"got ratio={ratio:.6f}"
        )
    return sim_dt, ctrl_dt, rounded


def _flatten_physbench_raw_dict(raw: dict[str, Any], sim_backend: str) -> dict[str, Any]:
    """Extract engine-relevant flat/nested dictionary from any PhysBench JSON export shape."""
    # Case 1: Built-in or multi-engine catalog {"engines": {"mjwarp": {...}}}
    if "engines" in raw and isinstance(raw["engines"], dict):
        eng_map = raw["engines"]
        if sim_backend in eng_map and isinstance(eng_map[sim_backend], dict):
            return dict(eng_map[sim_backend])
        return {"source": "multi_engine_catalog_unmatched", "option": {}, "geom": {}}

    # Case 2: PhysBench 3-stage contact_calibration export {"stages": [{"parameters": [{"key": ..., "best": ...}]}]}
    if "stages" in raw and isinstance(raw["stages"], list):
        flat: dict[str, Any] = {}
        for st in raw["stages"]:
            params = st.get("parameters") or st.get("best_parameters") or []
            if isinstance(params, list):
                for item in params:
                    if isinstance(item, dict) and "key" in item and "best" in item:
                        flat[str(item["key"])] = item["best"]
            elif isinstance(params, dict):
                flat.update(params)
        return {"source": str(raw.get("run_id", "physbench_stages")), "flat": flat}

    # Case 3: Candidate / proposal wrapper {"proposal": {"parameters": {...}}} or {"parameters": {...}}
    if "proposal" in raw and isinstance(raw["proposal"], dict) and "parameters" in raw["proposal"]:
        return {
            "source": f"candidate_{raw.get('candidate', 'proposal')}",
            "flat": dict(raw["proposal"]["parameters"]),
        }
    if "parameters" in raw and isinstance(raw["parameters"], dict):
        return {
            "source": str(raw.get("run_id", "physbench_parameters")),
            "flat": dict(raw["parameters"]),
        }

    # Case 4: Structured {"option": ..., "geom": ..., "pairs": ...} or direct flat parameter dict
    if any(k in raw for k in ("option", "geom", "pairs", "env_cfg", "metadata_only")):
        return dict(raw)
    return {"source": "flat_parameters_json", "flat": dict(raw)}


def normalize_physbench_parameters(raw: dict[str, Any], sim_backend: str) -> dict[str, Any]:
    """Normalize any PhysBench parameter payload into canonical ``{option, geom, pairs, env_cfg}``."""
    extracted = _flatten_physbench_raw_dict(raw, sim_backend)
    option_out: dict[str, Any] = dict(extracted.get("option") or {})
    geom_in: dict[str, Any] = dict(extracted.get("geom") or {})
    pairs_out: list[dict[str, Any]] = list(extracted.get("pairs") or [])
    env_cfg_out: dict[str, Any] = dict(extracted.get("env_cfg") or {})
    metadata_only: dict[str, Any] = dict(extracted.get("metadata_only") or {})

    flat = dict(extracted.get("flat") or {})
    flat.update({k: v for k, v in geom_in.items() if k not in ("solimp", "solref", "friction")})

    # Option-level solver fields
    for opt_key in ("cone", "impratio", "iterations", "ls_iterations", "noslip_iterations"):
        if opt_key in flat and opt_key not in option_out:
            option_out[opt_key] = flat[opt_key]

    geom_out: dict[str, Any] = {}
    if "margin" in flat:
        geom_out["margin"] = float(flat["margin"])
    if "gap" in flat:
        geom_out["gap"] = float(flat["gap"])

    # Solref: explicit list OR dotted solref.0/1 OR direct stiffness/damping (k/d or K/B)
    if "solref" in geom_in and isinstance(geom_in["solref"], (list, tuple)):
        geom_out["solref"] = [float(x) for x in geom_in["solref"]]
    elif "solref.0" in flat or "solref.1" in flat:
        s0 = float(flat.get("solref.0", -30000.0))
        s1 = float(flat.get("solref.1", -50.0))
        geom_out["solref"] = [s0, s1]
    elif ("k" in flat or "K" in flat) and ("d" in flat or "B" in flat):
        k_val = abs(float(flat.get("k", flat.get("K"))))
        d_val = abs(float(flat.get("d", flat.get("B"))))
        geom_out["solref"] = [-k_val, -d_val]

    # Solimp: explicit list OR dotted solimp.0..4 OR Motrix (d0, dmax, width)
    if "solimp" in geom_in and isinstance(geom_in["solimp"], (list, tuple)):
        geom_out["solimp"] = [float(x) for x in geom_in["solimp"]]
    elif any(f"solimp.{i}" in flat for i in range(5)):
        defaults = [0.9, 0.95, 0.001, 0.5, 2.0]
        geom_out["solimp"] = [float(flat.get(f"solimp.{i}", defaults[i])) for i in range(5)]
    elif any(k in flat for k in ("width", "d0", "dmax")):
        d0 = float(flat.get("d0", 0.9))
        dmax = float(flat.get("dmax", 0.99))
        width = float(flat.get("width", 0.001))
        midpoint = float(flat.get("midpoint", 0.5))
        power = float(flat.get("power", 2.0))
        geom_out["solimp"] = [d0, dmax, width, midpoint, power]

    # Friction: explicit [slide, torsion, roll] OR dotted friction.0 / torsion / rolling
    if "friction" in geom_in and isinstance(geom_in["friction"], (list, tuple)):
        fr = [float(x) for x in geom_in["friction"]]
        if len(fr) == 1:
            fr = [fr[0], 0.005, 0.0001]
        elif len(fr) == 2:
            fr = [fr[0], fr[1], 0.0001]
        geom_out["friction"] = fr[:3]
    elif any(k in flat for k in ("friction.0", "torsion", "rolling", "mu", "coulomb_friction_coefficient")):
        slide = float(
            flat.get(
                "friction.0",
                flat.get("mu", flat.get("coulomb_friction_coefficient", 0.85)),
            )
        )
        torsion = float(flat.get("torsion", 0.005))
        rolling = float(flat.get("rolling", 0.0001))
        geom_out["friction"] = [slide, torsion, rolling]

    # Preserve non-MJCF native SDK calibration knobs in metadata_only for transparent reporting
    for sdk_k in (
        "compliantContactDamping",
        "compliantContactStiffness",
        "contactOffset",
        "restOffset",
        "normal_viscous_damping_coefficient",
        "penalty_coefficient",
        "penalty_smoothing_half_distance",
        "penalty_threshold_default",
    ):
        if sdk_k in flat:
            metadata_only[sdk_k] = flat[sdk_k]

    canonical = {
        "backend": sim_backend,
        "source": str(extracted.get("source", "custom")),
        "option": option_out,
        "geom": geom_out,
        "pairs": pairs_out,
        "env_cfg": env_cfg_out,
        "metadata_only": metadata_only,
    }
    payload_bytes = json.dumps(canonical, sort_keys=True).encode("utf-8")
    canonical["profile_sha256"] = hashlib.sha256(payload_bytes).hexdigest()[:16]
    return canonical


def resolve_physbench_contact_profile(
    contact_profile: str | Path | None,
    sim_backend: str,
) -> dict[str, Any] | None:
    """Resolve ``contact_profile`` (``default`` | named catalog profile | JSON path) for ``sim_backend``."""
    if contact_profile is None:
        return None
    raw_str = str(contact_profile).strip()
    if not raw_str or raw_str.lower() in ("default", "none", "null", "baseline"):
        return None
    catalog = load_physbench_profiles_catalog()
    named_profiles = catalog.get("profiles") or {}
    if raw_str in named_profiles:
        norm = normalize_physbench_parameters(named_profiles[raw_str], sim_backend)
        norm["profile_name"] = raw_str
        return norm
    if raw_str == "physbench_calibrated" and "engines" in catalog:
        norm = normalize_physbench_parameters(catalog, sim_backend)
        norm["profile_name"] = "physbench_calibrated"
        return norm

    cand_path = Path(raw_str)
    if not cand_path.is_absolute() and not cand_path.is_file():
        repo_rel = REPO_ROOT / cand_path
        if repo_rel.is_file():
            cand_path = repo_rel
    if not cand_path.is_file():
        raise FileNotFoundError(
            f"PhysBench contact_profile {raw_str!r} is neither 'default', 'physbench_calibrated', "
            f"nor an existing JSON file."
        )
    raw_json = json.loads(cand_path.read_text(encoding="utf-8"))
    norm = normalize_physbench_parameters(raw_json, sim_backend)
    norm["profile_name"] = str(cand_path)
    return norm


def build_contact_sensor_slots(
    robot_meta: dict[str, Any],
    entity_bodies: tuple[str, ...] | list[str],
    existing_body_names: set[str] | None = None,
) -> list[ContactSensorSlot]:
    """Enumerate ordered (fingertip + palm, tracked object) contact sensor slots."""
    slots: list[ContactSensorSlot] = []
    hands_cfg = robot_meta.get("hands", {})
    for side in robot_meta.get("sides", ["right"]):
        h_info = hands_cfg.get(side, {})
        tip_map = dict(h_info.get("tip_bodies", {}))
        palm_body = h_info.get("palm") or h_info.get("root")
        if palm_body:
            tip_map["palm"] = palm_body

        for finger in FINGER_SLOT_ORDER:
            h_body = tip_map.get(finger)
            if not h_body:
                continue
            if existing_body_names is not None and h_body not in existing_body_names:
                continue
            for obj_idx, obj_body in enumerate(entity_bodies):
                if existing_body_names is not None and obj_body not in existing_body_names:
                    continue
                if h_body == obj_body:
                    continue
                short_obj = obj_body if len(entity_bodies) == 1 else f"obj{obj_idx}_{obj_body}"
                slot_id = f"{side}_{finger}__{short_obj}"
                slots.append(
                    ContactSensorSlot(
                        slot_id=slot_id,
                        side=side,
                        finger=finger,
                        hand_body=h_body,
                        object_body=obj_body,
                        agg_sensor_name=f"pb_agg_{slot_id}",
                        net_sensor_name=f"pb_net_{slot_id}",
                        nrm_sensor_name=f"pb_nrm_{slot_id}",
                    )
                )
    return slots


def _is_collision_geom(g_el: ET.Element) -> bool:
    contype = g_el.get("contype")
    conaffinity = g_el.get("conaffinity")
    if contype == "0" and conaffinity == "0":
        return False
    if g_el.get("group") == "1" and contype == "0":
        return False
    return True


def prepare_physbench_scene_xml(
    base_scene_xml: Path,
    scene_receipt: dict[str, Any],
    *,
    sim_backend: str,
    output_dir: Path,
    contact_profile_spec: dict[str, Any] | None = None,
    inject_contact_sensors: bool = False,
) -> tuple[Path, list[ContactSensorSlot], dict[str, Any]]:
    """Materialize a cold-path MJCF variant with PhysBench contact parameters and/or contact sensors."""
    base_scene_xml = Path(base_scene_xml).resolve()
    tree = ET.parse(base_scene_xml)
    root = tree.getroot()

    # Collect all body names in <worldbody>
    wb = root.find("worldbody")
    if wb is None:
        raise ValueError(f"MJCF missing <worldbody>: {base_scene_xml}")
    body_names_in_xml = {str(b.get("name")) for b in wb.iter("body") if b.get("name")}

    # Rewrite relative mesh/texture asset paths so the materialized XML works from output_dir
    base_dir = base_scene_xml.parent
    out_scene_dir = Path(output_dir).resolve() / "_physbench_scene"
    out_scene_dir.mkdir(parents=True, exist_ok=True)

    compiler = root.find("compiler")
    meshdir = Path(compiler.get("meshdir", "")) if compiler is not None and compiler.get("meshdir") else Path()
    texdir = Path(compiler.get("texturedir", "")) if compiler is not None and compiler.get("texturedir") else Path()
    if compiler is not None:
        compiler.attrib.pop("meshdir", None)
        compiler.attrib.pop("texturedir", None)
    asset_el = root.find("asset")
    if asset_el is not None:
        for el in asset_el:
            f_attr = el.get("file")
            if not f_attr or Path(f_attr).is_absolute():
                continue
            sub = texdir if el.tag == "texture" else meshdir
            el.set("file", str((base_dir / sub / f_attr).resolve()))

    applied_summary: dict[str, Any] = {
        "contact_profile_applied": bool(contact_profile_spec is not None),
        "profile_name": contact_profile_spec.get("profile_name", "default")
        if contact_profile_spec
        else "default",
        "profile_sha256": contact_profile_spec.get("profile_sha256") if contact_profile_spec else None,
        "modified_collision_geoms": 0,
        "injected_sensor_slots": 0,
    }

    if contact_profile_spec is not None:
        opt_el = root.find("option")
        if opt_el is None:
            opt_el = ET.SubElement(root, "option")
        for ok, ov in (contact_profile_spec.get("option") or {}).items():
            if ok in ("iterations", "ls_iterations", "noslip_iterations"):
                opt_el.set(ok, str(int(ov)))
            else:
                opt_el.set(ok, str(ov))

        geom_cfg = contact_profile_spec.get("geom") or {}
        if geom_cfg:
            # Update <default><geom .../> if present, plus explicit collision geoms in <worldbody>
            for def_geom in root.findall(".//default//geom"):
                _apply_geom_overrides(def_geom, geom_cfg, preserve_higher_slide_friction=False)
            mod_count = 0
            for g_el in wb.iter("geom"):
                if not _is_collision_geom(g_el):
                    continue
                _apply_geom_overrides(g_el, geom_cfg, preserve_higher_slide_friction=False)
                mod_count += 1
            applied_summary["modified_collision_geoms"] = mod_count

        pairs_cfg = contact_profile_spec.get("pairs") or []
        if pairs_cfg:
            contact_el = root.find("contact")
            if contact_el is None:
                contact_el = ET.SubElement(root, "contact")
            for pair_item in pairs_cfg:
                attrs = {str(k): str(v) for k, v in pair_item.items()}
                ET.SubElement(contact_el, "pair", attrs)

        applied_summary["applied_parameters"] = contact_profile_spec

    slots: list[ContactSensorSlot] = []
    if inject_contact_sensors:
        slots = build_contact_sensor_slots(
            scene_receipt["robot"],
            scene_receipt["entity_bodies"],
            existing_body_names=body_names_in_xml,
        )
        if slots and sim_backend in ("mujoco", "mjwarp", "motrix", "mtxwarp"):
            sensor_el = root.find("sensor")
            if sensor_el is None:
                sensor_el = ET.SubElement(root, "sensor")
            existing_sensors = {str(s.get("name")) for s in sensor_el if s.get("name")}
            for sl in slots:
                if sim_backend in ("mujoco", "mjwarp"):
                    if sl.agg_sensor_name not in existing_sensors:
                        ET.SubElement(
                            sensor_el,
                            "contact",
                            {
                                "name": sl.agg_sensor_name,
                                "body1": sl.hand_body,
                                "body2": sl.object_body,
                                "data": "found force pos",
                                "reduce": "none",
                                "num": "1",
                            },
                        )
                    if sl.net_sensor_name not in existing_sensors:
                        ET.SubElement(
                            sensor_el,
                            "contact",
                            {
                                "name": sl.net_sensor_name,
                                "body1": sl.hand_body,
                                "body2": sl.object_body,
                                "data": "found force pos",
                                "reduce": "netforce",
                                "num": "1",
                            },
                        )
                elif sim_backend in ("motrix", "mtxwarp"):
                    if sl.nrm_sensor_name not in existing_sensors:
                        ET.SubElement(
                            sensor_el,
                            "contact",
                            {
                                "name": sl.nrm_sensor_name,
                                "body1": sl.hand_body,
                                "body2": sl.object_body,
                                "data": "found force pos normal tangent",
                                "reduce": "none",
                                "num": "1",
                            },
                        )
            applied_summary["injected_sensor_slots"] = len(slots)

    ET.indent(root)
    xml_text = ET.tostring(root, encoding="unicode")
    digest = hashlib.sha256(xml_text.encode("utf-8")).hexdigest()[:12]
    out_xml = out_scene_dir / f"scene_{sim_backend}_{digest}.xml"
    out_xml.write_text(xml_text, encoding="unicode" if False else "utf-8")
    applied_summary["scene_xml"] = str(out_xml)
    applied_summary["scene_sha256"] = hashlib.sha256(out_xml.read_bytes()).hexdigest()
    return out_xml, slots, applied_summary


def _apply_geom_overrides(
    g_el: ET.Element,
    geom_cfg: dict[str, Any],
    *,
    preserve_higher_slide_friction: bool = False,
) -> None:
    if "margin" in geom_cfg:
        g_el.set("margin", f"{float(geom_cfg['margin']):.8g}")
    if "gap" in geom_cfg:
        g_el.set("gap", f"{float(geom_cfg['gap']):.8g}")
    if "solref" in geom_cfg:
        g_el.set("solref", " ".join(f"{float(x):.8g}" for x in geom_cfg["solref"]))
    if "solimp" in geom_cfg:
        g_el.set("solimp", " ".join(f"{float(x):.8g}" for x in geom_cfg["solimp"]))
    if "friction" in geom_cfg:
        fr = [float(x) for x in geom_cfg["friction"]]
        if preserve_higher_slide_friction and g_el.get("friction"):
            cur = [float(x) for x in g_el.get("friction", "").split()]
            if cur:
                fr[0] = max(fr[0], cur[0])
        g_el.set("friction", " ".join(f"{x:.8g}" for x in fr))


class PhysBenchContactRecorder:
    """Public ``SimBackend`` contact-probe recorder with honest ``unavailable`` fallback."""

    def __init__(
        self,
        env: Any,
        *,
        sim_backend: str,
        slots: list[ContactSensorSlot],
    ) -> None:
        self.env = env
        self.sim_backend = sim_backend
        self.slots = list(slots)
        self.mode: str = "unavailable"
        self._mjwarp_batch: Any = None
        self._sensor_view: Any = None
        self._sensor_names: tuple[str, ...] = ()
        # Note: When using MjwarpBackend.bind_body_pair_contact_views (or reduce='netforce'),
        # unisim>=2.9 aligns world-frame force direction with MuJoCo (+Z upward normal reaction on b2).
        # Keep an explicit flag if raw unnormalized MJWarp traces are ever imported.
        self.force_sign_multiplier: float = 1.0

        if not self.slots:
            return

        backend = getattr(env, "backend", None)
        if backend is None:
            return
        try:
            avail_sensors = set(backend.get_sensor_names())
        except Exception:
            avail_sensors = set()

        if sim_backend == "mjwarp":
            agg_names = tuple(sl.agg_sensor_name for sl in self.slots)
            if all(n in avail_sensors for n in agg_names):
                try:
                    self._mjwarp_batch = backend.bind_body_pair_contact_views(agg_names)
                    self._sensor_names = agg_names
                    self.mode = "mjwarp_body_pair_batch"
                    return
                except Exception:
                    pass

        net_names = tuple(sl.net_sensor_name for sl in self.slots)
        if sim_backend in ("mujoco", "mjwarp") and all(n in avail_sensors for n in net_names):
            try:
                self._sensor_view = backend.bind_sensor_data(net_names)
                self._sensor_names = net_names
                self.mode = "sensor_view_netforce_7d"
                return
            except Exception:
                pass

        nrm_names = tuple(sl.nrm_sensor_name for sl in self.slots)
        if all(n in avail_sensors for n in nrm_names):
            try:
                self._sensor_view = backend.bind_sensor_data(nrm_names)
                self._sensor_names = nrm_names
                self.mode = "sensor_view_contact_frame_13d"
                return
            except Exception:
                pass

    @property
    def available(self) -> bool:
        return self.mode != "unavailable"

    def read_env0_step(self) -> dict[str, Any]:
        """Read ``env 0`` contact state across all ``S`` slots for the current control step."""
        s_count = len(self.slots)
        if not self.available or s_count == 0:
            return {
                "available": False,
                "active": np.zeros((s_count,), dtype=bool),
                "count": np.zeros((s_count,), dtype=np.int32),
                "force_w": np.full((s_count, 3), np.nan, dtype=np.float32),
                "pos_w": np.full((s_count, 3), np.nan, dtype=np.float32),
                "slot_force_norm_n": np.full((s_count,), np.nan, dtype=np.float32),
                "scalar_force_sum_n": None,
                "net_force_norm_n": None,
            }

        backend = self.env.backend
        if self.mode == "mjwarp_body_pair_batch":
            backend.refresh_body_pair_contact_views(self._sensor_names)
            active = self._mjwarp_batch.active[0].detach().cpu().numpy().astype(bool).copy()
            count = self._mjwarp_batch.count[0].detach().cpu().numpy().astype(np.int32).copy()
            force_w = (
                self._mjwarp_batch.force_w[0].detach().cpu().numpy().astype(np.float32).copy()
                * self.force_sign_multiplier
            )
            pos_w = self._mjwarp_batch.position_w[0].detach().cpu().numpy().astype(np.float32).copy()
        elif self.mode == "sensor_view_netforce_7d":
            backend.refresh_sensors()
            raw = self._sensor_view.read()
            arr = raw.detach().cpu().numpy() if hasattr(raw, "detach") else np.asarray(raw)
            row0 = arr[0].reshape(s_count, 7)
            count = np.rint(np.maximum(row0[:, 0], 0.0)).astype(np.int32)
            active = count > 0
            force_w = np.where(active[:, None], row0[:, 1:4].astype(np.float32), 0.0)
            pos_w = np.where(active[:, None], row0[:, 4:7].astype(np.float32), 0.0)
        elif self.mode == "sensor_view_contact_frame_13d":
            backend.refresh_sensors()
            raw = self._sensor_view.read()
            arr = raw.detach().cpu().numpy() if hasattr(raw, "detach") else np.asarray(raw)
            row0 = arr[0].reshape(s_count, 13)
            count = np.rint(np.maximum(row0[:, 0], 0.0)).astype(np.int32)
            active = count > 0
            f_local = row0[:, 1:4].astype(np.float32)
            pos_w = np.where(active[:, None], row0[:, 4:7].astype(np.float32), 0.0)
            n_vec = row0[:, 7:10].astype(np.float32)
            t1_vec = row0[:, 10:13].astype(np.float32)
            t2_vec = np.cross(n_vec, t1_vec)
            fw = (
                f_local[:, 0:1] * n_vec
                + f_local[:, 1:2] * t1_vec
                + f_local[:, 2:3] * t2_vec
            )
            force_w = np.where(active[:, None], fw.astype(np.float32), 0.0)
        else:
            raise RuntimeError(f"Unexpected contact recorder mode: {self.mode}")

        slot_norms = np.linalg.norm(force_w, axis=-1).astype(np.float32)
        scalar_sum = float(np.sum(slot_norms[active])) if np.any(active) else 0.0
        net_vec = np.sum(force_w[active], axis=0) if np.any(active) else np.zeros((3,), dtype=np.float32)
        net_norm = float(np.linalg.norm(net_vec))
        return {
            "available": True,
            "active": active,
            "count": count,
            "force_w": force_w,
            "pos_w": pos_w,
            "slot_force_norm_n": slot_norms,
            "scalar_force_sum_n": round(scalar_sum, 6),
            "net_force_norm_n": round(net_norm, 6),
        }


def _euler_xyz_from_rotmat(rot: np.ndarray) -> np.ndarray:
    """Extract intrinsic XYZ Euler angles ``(rx, ry, rz)`` matching ``R = Rx(rx) Ry(ry) Rz(rz)``.

    Note: ``np_quat_from_euler_xyz(roll, pitch, yaw)`` in ``unilab.utils.math`` uses the
    extrinsic XYZ / intrinsic ZYX convention ``R = Rz(yaw) Ry(pitch) Rx(roll)``.
    In ``floating_hand.py``, the 3 serial hinge joints are nested ``rx -> ry -> rz``,
    so ``R_serial = Rx(rx) @ Ry(ry) @ Rz(rz)``. We compute both cleanly via ``np_matrix_from_quat``.
    """
    # For R = Rx(rx) @ Ry(ry) @ Rz(rz):
    # R[..., 0, 2] = sin(ry)
    # R[..., 1, 2] = -sin(rx)*cos(ry), R[..., 2, 2] = cos(rx)*cos(ry)
    # R[..., 0, 1] = -cos(ry)*sin(rz), R[..., 0, 0] = cos(ry)*cos(rz)
    sin_ry = np.clip(rot[..., 0, 2], -1.0, 1.0)
    ry = np.arcsin(sin_ry)
    cos_ry = np.cos(ry)
    singular = np.abs(cos_ry) < 1e-6
    rx = np.where(singular, np.arctan2(rot[..., 2, 1], rot[..., 1, 1]), np.arctan2(-rot[..., 1, 2], rot[..., 2, 2]))
    rz = np.where(singular, 0.0, np.arctan2(-rot[..., 0, 1], rot[..., 0, 0]))
    return np.stack((rx, ry, rz), axis=-1)


def _quat_from_serial_hinges_xyz(euler_xyz: np.ndarray) -> np.ndarray:
    """Compose ``q = qx(rx) * qy(ry) * qz(rz)`` for serial ``rx -> ry -> rz`` wrist hinges via ``unilab.utils.math``."""
    e = np.asarray(euler_xyz, dtype=np.float64)
    zeros = np.zeros_like(e[..., 0])
    qx = np_quat_from_euler_xyz(e[..., 0], zeros, zeros)
    qy = np_quat_from_euler_xyz(zeros, e[..., 1], zeros)
    qz = np_quat_from_euler_xyz(zeros, zeros, e[..., 2])
    return np_quat_canonicalize(np_quat_mul(np_quat_mul(qx, qy), qz))


def _resolve_wrist_mount_meta(
    robot_meta: dict[str, Any], side: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(p_base, q_base, p_mount, q_mount)`` for ``side``, with fallback to robot config JSON."""
    base_poses = robot_meta.get("base_poses") or {}
    if side in base_poses:
        p_base = np.asarray(base_poses[side]["pos"], dtype=np.float64)
        q_base = np_quat_canonicalize(np.asarray(base_poses[side]["quat_wxyz"], dtype=np.float64))
    else:
        p_base = np.array([0.0, 0.28 if side == "left" else 0.0, 0.25], dtype=np.float64)
        q_base = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    canonical_mount = robot_meta.get("canonical_mount")
    if canonical_mount is None and robot_meta.get("profile_path"):
        prof_p = REPO_ROOT / str(robot_meta["profile_path"])
        if prof_p.is_file():
            canonical_mount = json.loads(prof_p.read_text(encoding="utf-8")).get("canonical_mount")
    mount_cfg = (canonical_mount or {}).get(side)
    if mount_cfg:
        p_mount = np.asarray(mount_cfg["position_m"], dtype=np.float64)
        q_mount = np_quat_canonicalize(np.asarray(mount_cfg["quaternion_wxyz"], dtype=np.float64))
    else:
        p_mount = np.zeros((3,), dtype=np.float64)
        q_mount = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return p_base, q_base, p_mount, q_mount


def dexhand_to_unichord_qpos(
    dex_qpos: np.ndarray,
    robot_meta: dict[str, Any],
) -> tuple[np.ndarray, list[str]]:
    """Convert ``dexhand`` floating-hand ``qpos`` ``(..., D)`` into ``Uni-CHORD`` world-root ``qpos``.

    In ``dexhand``:
      - Wrist base is at ``p_base``, ``q_base`` (world frame);
      - 6-DoF serial wrist joints ``(tx, ty, tz, rx, ry, rz)`` live in the base frame;
      - ``{side}_hand_C_MC`` is mounted inside the wrist via ``canonical_mount`` ``(p_mount, q_mount)``.
    In ``Uni-CHORD``:
      - ``{side}_wrist_px, py, pz`` is the world position of ``{side}_hand_C_MC``;
      - ``{side}_wrist_rx, ry, rz`` are serial ``rx -> ry -> rz`` Euler angles of ``{side}_hand_C_MC`` in world frame;
      - Finger joints retain identical joint names and radians.
    """
    q_arr = np.asarray(dex_qpos, dtype=np.float64)
    squeeze = q_arr.ndim == 1
    if squeeze:
        q_arr = q_arr[None, :]

    joint_names = list(robot_meta["joint_names"])
    finger_map = robot_meta.get("hand_joint_names") or robot_meta.get("finger_joint_names") or {}
    out_cols: list[np.ndarray] = []
    out_names: list[str] = []

    for side in robot_meta["sides"]:
        p_base, q_base, p_mount, q_mount = _resolve_wrist_mount_meta(robot_meta, side)

        w_names = robot_meta["wrist_joint_names"][side]
        if w_names:
            w_idx = [joint_names.index(n) for n in w_names]
            t_local = q_arr[:, w_idx[:3]]
            r_local = q_arr[:, w_idx[3:6]]
        else:
            t_local = np.zeros((q_arr.shape[0], 3), dtype=np.float64)
            r_local = np.zeros((q_arr.shape[0], 3), dtype=np.float64)

        q_wrist_rel = _quat_from_serial_hinges_xyz(r_local)
        q_wrist_w = np_quat_mul(np.broadcast_to(q_base, q_wrist_rel.shape), q_wrist_rel)
        p_wrist_w = p_base + np_quat_apply(np.broadcast_to(q_base, q_wrist_rel.shape), t_local)

        p_hand_w = p_wrist_w + np_quat_apply(q_wrist_w, np.broadcast_to(p_mount, t_local.shape))
        q_hand_w = np_quat_canonicalize(
            np_quat_mul(q_wrist_w, np.broadcast_to(q_mount, q_wrist_w.shape))
        )
        rot_hand_w = np_matrix_from_quat(q_hand_w)
        r_hand_w = _euler_xyz_from_rotmat(rot_hand_w)

        out_cols.append(p_hand_w)
        out_cols.append(r_hand_w)
        out_names.extend([f"{side}_{suf}" for suf in UNICHORD_WRIST_SUFFIXES])

        f_names = finger_map[side]
        f_idx = [joint_names.index(n) for n in f_names]
        out_cols.append(q_arr[:, f_idx])
        out_names.extend(f_names)

    res = np.concatenate(out_cols, axis=-1).astype(np.float32)
    return (res[0] if squeeze else res), out_names


def unichord_to_dexhand_qpos(
    unichord_qpos: np.ndarray,
    robot_meta: dict[str, Any],
) -> tuple[np.ndarray, list[str]]:
    """Inverse kinematic conversion from ``Uni-CHORD`` world-root ``qpos`` back to ``dexhand`` ``qpos``."""
    u_arr = np.asarray(unichord_qpos, dtype=np.float64)
    squeeze = u_arr.ndim == 1
    if squeeze:
        u_arr = u_arr[None, :]

    joint_names = list(robot_meta["joint_names"])
    finger_map = robot_meta.get("hand_joint_names") or robot_meta.get("finger_joint_names") or {}
    out = np.zeros((u_arr.shape[0], len(joint_names)), dtype=np.float64)
    cursor = 0

    for side in robot_meta["sides"]:
        p_hand_w = u_arr[:, cursor : cursor + 3]
        r_hand_w = u_arr[:, cursor + 3 : cursor + 6]
        cursor += 6

        p_base, q_base, p_mount, q_mount = _resolve_wrist_mount_meta(robot_meta, side)
        q_base_inv = np_quat_conjugate(q_base)
        q_mount_inv = np_quat_conjugate(q_mount)

        q_hand_w = _quat_from_serial_hinges_xyz(r_hand_w)
        q_wrist_w = np_quat_mul(q_hand_w, np.broadcast_to(q_mount_inv, q_hand_w.shape))
        p_wrist_w = p_hand_w - np_quat_apply(q_wrist_w, np.broadcast_to(p_mount, p_hand_w.shape))

        t_local = np_quat_apply(np.broadcast_to(q_base_inv, q_hand_w.shape), p_wrist_w - p_base)
        q_wrist_rel = np_quat_canonicalize(
            np_quat_mul(np.broadcast_to(q_base_inv, q_wrist_w.shape), q_wrist_w)
        )
        r_local = _euler_xyz_from_rotmat(np_matrix_from_quat(q_wrist_rel))

        w_names = robot_meta["wrist_joint_names"][side]
        if w_names:
            w_idx = [joint_names.index(n) for n in w_names]
            out[:, w_idx[:3]] = t_local
            out[:, w_idx[3:6]] = r_local

        f_names = finger_map[side]
        n_f = len(f_names)
        f_idx = [joint_names.index(n) for n in f_names]
        out[:, f_idx] = u_arr[:, cursor : cursor + n_f]
        cursor += n_f

    res = out.astype(np.float32)
    return (res[0] if squeeze else res), joint_names


def export_physbench_bundle(
    bundle_dir: Path,
    *,
    task_id: str,
    sim_backend: str,
    robot_kind: str,
    sim_dt: float,
    ctrl_dt: float,
    robot_meta: dict[str, Any],
    entity_bodies: tuple[str, ...] | list[str],
    slots: list[ContactSensorSlot],
    contact_mode: str,
    step_records: list[dict[str, Any]],
    recorded_actions: list[list[float]],
    contact_profile_summary: dict[str, Any] | None,
    evaluation_env0: dict[str, Any],
) -> dict[str, Any]:
    """Write ``trace.npz`` + ``metadata.json`` compatible with ``UniSim PhysBench`` ``E4a`` & ``Uni-CHORD``."""
    bundle_dir = Path(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    time_s = np.asarray([r["t_s"] for r in step_records], dtype=np.float64)
    robot_q = np.stack([r["robot_q"] for r in step_records], axis=0).astype(np.float32)
    robot_qd = np.stack([r["robot_qd"] for r in step_records], axis=0).astype(np.float32)
    unichord_q, unichord_joint_names = dexhand_to_unichord_qpos(robot_q, robot_meta)

    obj_pos_w = np.stack([r["body_pos_w"] for r in step_records], axis=0).astype(np.float32)
    obj_quat_wxyz = np.stack([r["body_quat_w"] for r in step_records], axis=0).astype(np.float32)
    obj_lin_vel_w = np.stack([r["body_lin_vel_w"] for r in step_records], axis=0).astype(np.float32)
    obj_ang_vel_w = np.stack([r["body_ang_vel_w"] for r in step_records], axis=0).astype(np.float32)

    actions_arr = (
        np.asarray(recorded_actions, dtype=np.float32)
        if recorded_actions
        else np.zeros((0, robot_q.shape[-1]), dtype=np.float32)
    )

    contact_avail = bool(step_records and step_records[0]["contact"]["available"])
    contact_active = np.stack([r["contact"]["active"] for r in step_records], axis=0).astype(bool)
    contact_count = np.stack([r["contact"]["count"] for r in step_records], axis=0).astype(np.int32)
    contact_force_w = np.stack([r["contact"]["force_w"] for r in step_records], axis=0).astype(np.float32)
    contact_pos_w = np.stack([r["contact"]["pos_w"] for r in step_records], axis=0).astype(np.float32)
    contact_force_norm_n = np.stack(
        [r["contact"]["slot_force_norm_n"] for r in step_records], axis=0
    ).astype(np.float32)

    npz_path = bundle_dir / "trace.npz"
    np.savez_compressed(
        npz_path,
        time_s=time_s,
        robot_joint_pos=robot_q,
        robot_joint_vel=robot_qd,
        unichord_qpos=unichord_q,
        actions=actions_arr,
        object_pos_w=obj_pos_w,
        object_quat_wxyz=obj_quat_wxyz,
        object_lin_vel_w=obj_lin_vel_w,
        object_ang_vel_w=obj_ang_vel_w,
        contact_available=np.array(contact_avail, dtype=bool),
        contact_active=contact_active,
        contact_count=contact_count,
        contact_force_w=contact_force_w,
        contact_force_norm_n=contact_force_norm_n,
        contact_pos_w=contact_pos_w,
    )

    slot_dicts = [
        {
            "slot_id": sl.slot_id,
            "side": sl.side,
            "finger": sl.finger,
            "hand_body": sl.hand_body,
            "object_body": sl.object_body,
        }
        for sl in slots
    ]
    meta = {
        "schema": 1,
        "format": "unisim_physbench_trace_bundle",
        "attribution": "simulation_consistency_not_physical_accuracy",
        "task_id": task_id,
        "sim_backend": sim_backend,
        "robot_kind": robot_kind,
        "sim_dt": float(sim_dt),
        "ctrl_dt": float(ctrl_dt),
        "substeps": int(round(ctrl_dt / sim_dt)),
        "num_frames": int(time_s.shape[0]),
        "quaternion_convention": "wxyz",
        "dexhand_joint_names": list(robot_meta["joint_names"]),
        "unichord_joint_names": unichord_joint_names,
        "entity_bodies": list(entity_bodies),
        "contact_probes_status": "supported" if contact_avail else "unavailable",
        "contact_read_mode": contact_mode,
        "contact_slots": slot_dicts,
        "contact_profile": contact_profile_summary or {"profile_name": "default"},
        "task_evaluation": {
            "score_0_100": evaluation_env0.get("score_0_100"),
            "success": evaluation_env0.get("success"),
            "stage_points": evaluation_env0.get("stage_points"),
            "failure_reason": evaluation_env0.get("failure_reason"),
        },
        "trace_sha256": hashlib.sha256(npz_path.read_bytes()).hexdigest(),
    }
    meta_path = bundle_dir / "metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return {
        "bundle_dir": str(bundle_dir),
        "trace_npz": str(npz_path),
        "metadata_json": str(meta_path),
        "num_frames": int(time_s.shape[0]),
        "contact_probes_status": meta["contact_probes_status"],
        "contact_read_mode": contact_mode,
        "num_contact_slots": len(slot_dicts),
    }


def compare_physbench_bundles(
    ref_bundle_dir: Path,
    cand_bundle_dir: Path,
) -> dict[str, Any]:
    """Compute ``PhysBench E4a`` paired contact-fidelity and trajectory consistency metrics."""
    ref_dir = Path(ref_bundle_dir)
    cand_dir = Path(cand_bundle_dir)
    ref_meta = json.loads((ref_dir / "metadata.json").read_text(encoding="utf-8"))
    cand_meta = json.loads((cand_dir / "metadata.json").read_text(encoding="utf-8"))
    ref_tr = np.load(ref_dir / "trace.npz")
    cand_tr = np.load(cand_dir / "trace.npz")

    k_common = int(min(ref_tr["time_s"].shape[0], cand_tr["time_s"].shape[0]))
    if k_common == 0:
        raise ValueError("Cannot compare empty PhysBench trace bundles")

    # 1. Object pose RMSE (position in m, geodesic orientation in rad via unilab.utils.math)
    pos_diff = cand_tr["object_pos_w"][:k_common] - ref_tr["object_pos_w"][:k_common]
    obj_pos_rmse_m = float(np.sqrt(np.mean(np.sum(pos_diff ** 2, axis=-1))))

    q_ref = np_quat_canonicalize(ref_tr["object_quat_wxyz"][:k_common].astype(np.float64))
    q_cand = np_quat_canonicalize(cand_tr["object_quat_wxyz"][:k_common].astype(np.float64))
    ori_err = np_quat_error_magnitude(q_ref, q_cand)
    obj_ori_rmse_rad = float(np.sqrt(np.mean(ori_err ** 2)))

    # 2. Wrist & finger RMSE in shared Uni-CHORD representation
    u_ref = ref_tr["unichord_qpos"][:k_common]
    u_cand = cand_tr["unichord_qpos"][:k_common]
    u_names = list(ref_meta.get("unichord_joint_names") or [])
    wrist_pos_cols = [i for i, n in enumerate(u_names) if n.endswith(("wrist_px", "wrist_py", "wrist_pz"))]
    finger_cols = [i for i, n in enumerate(u_names) if "_wrist_" not in n]

    wrist_pos_rmse_m = (
        float(
            np.sqrt(
                np.mean(
                    np.sum(
                        (u_cand[:, wrist_pos_cols].reshape(k_common, -1, 3) - u_ref[:, wrist_pos_cols].reshape(k_common, -1, 3))
                        ** 2,
                        axis=-1,
                    )
                )
            )
        )
        if wrist_pos_cols
        else None
    )
    finger_pos_rmse_rad = (
        float(np.sqrt(np.mean((u_cand[:, finger_cols] - u_ref[:, finger_cols]) ** 2)))
        if finger_cols
        else None
    )

    result: dict[str, Any] = {
        "status": "ok",
        "attribution": "simulation_consistency_not_physical_accuracy",
        "reference_backend": ref_meta["sim_backend"],
        "candidate_backend": cand_meta["sim_backend"],
        "k_common": k_common,
        "object_pos_rmse_m": round(obj_pos_rmse_m, 6),
        "object_ori_rmse_rad": round(obj_ori_rmse_rad, 6),
        "wrist_pos_rmse_m": round(wrist_pos_rmse_m, 6) if wrist_pos_rmse_m is not None else None,
        "finger_pos_rmse_rad": round(finger_pos_rmse_rad, 6) if finger_pos_rmse_rad is not None else None,
        "contact_fidelity_available": False,
        "contact_slot_iou": None,
        "contact_slot_f1": None,
        "onset_delay_steps": None,
        "net_force_rmse_n": None,
        "windowed_impulse_rmse_ns": None,
        "coactive_contact_pos_rmse_m": None,
        "coactive_force_dir_cosine": None,
    }

    # 3. E4a Contact Fidelity (only when BOTH backends honestly support contact probes!)
    both_contacts = bool(ref_tr["contact_available"]) and bool(cand_tr["contact_available"])
    if both_contacts and ref_tr["contact_active"].shape[1] == cand_tr["contact_active"].shape[1]:
        act_r = ref_tr["contact_active"][:k_common]
        act_c = cand_tr["contact_active"][:k_common]
        inter = int(np.sum(act_r & act_c))
        union = int(np.sum(act_r | act_c))
        sum_rc = int(np.sum(act_r) + np.sum(act_c))
        iou = float(inter / union) if union > 0 else (1.0 if sum_rc == 0 else 0.0)
        f1 = float(2.0 * inter / sum_rc) if sum_rc > 0 else 1.0

        # Per-slot first-contact onset delay (in control steps)
        delays: list[float] = []
        for s_idx in range(act_r.shape[1]):
            r_on = np.flatnonzero(act_r[:, s_idx])
            c_on = np.flatnonzero(act_c[:, s_idx])
            if r_on.size > 0 and c_on.size > 0:
                delays.append(abs(float(c_on[0]) - float(r_on[0])))
        onset_delay = float(np.mean(delays)) if delays else None

        fw_r = np.nan_to_num(ref_tr["contact_force_w"][:k_common], nan=0.0)
        fw_c = np.nan_to_num(cand_tr["contact_force_w"][:k_common], nan=0.0)
        net_r = np.sum(fw_r, axis=1)  # (K, 3)
        net_c = np.sum(fw_c, axis=1)  # (K, 3)
        net_force_rmse = float(np.sqrt(np.mean(np.sum((net_c - net_r) ** 2, axis=-1))))

        dt_ctrl = float(ref_meta.get("ctrl_dt", 0.004))
        win = max(1, int(round(0.05 / max(dt_ctrl, 1e-6))))
        imp_diffs: list[float] = []
        for w0 in range(0, k_common, win):
            ir = np.sum(net_r[w0 : w0 + win], axis=0) * dt_ctrl
            ic = np.sum(net_c[w0 : w0 + win], axis=0) * dt_ctrl
            imp_diffs.append(float(np.sum((ic - ir) ** 2)))
        impulse_rmse = float(math.sqrt(sum(imp_diffs) / len(imp_diffs))) if imp_diffs else 0.0

        coactive = act_r & act_c
        if np.any(coactive):
            pw_r = ref_tr["contact_pos_w"][:k_common][coactive]
            pw_c = cand_tr["contact_pos_w"][:k_common][coactive]
            co_pos_rmse = float(np.sqrt(np.mean(np.sum((pw_c - pw_r) ** 2, axis=-1))))

            fr_co = fw_r[coactive]
            fc_co = fw_c[coactive]
            nr = np.linalg.norm(fr_co, axis=-1)
            nc = np.linalg.norm(fc_co, axis=-1)
            valid_f = (nr > 1e-5) & (nc > 1e-5)
            if np.any(valid_f):
                cos_vals = np.sum(fr_co[valid_f] * fc_co[valid_f], axis=-1) / (nr[valid_f] * nc[valid_f])
                co_cos = float(np.mean(np.clip(cos_vals, -1.0, 1.0)))
            else:
                co_cos = None
        else:
            co_pos_rmse = None
            co_cos = None

        result.update(
            {
                "contact_fidelity_available": True,
                "contact_slot_iou": round(iou, 6),
                "contact_slot_f1": round(f1, 6),
                "onset_delay_steps": round(onset_delay, 4) if onset_delay is not None else None,
                "net_force_rmse_n": round(net_force_rmse, 6),
                "windowed_impulse_rmse_ns": round(impulse_rmse, 6),
                "coactive_contact_pos_rmse_m": round(co_pos_rmse, 6) if co_pos_rmse is not None else None,
                "coactive_force_dir_cosine": round(co_cos, 6) if co_cos is not None else None,
            }
        )

    return result


__all__ = [
    "ContactSensorSlot",
    "DEFAULT_PHYSBENCH_PROFILES_PATH",
    "DEXHAND_WRIST_SUFFIXES",
    "FINGER_SLOT_ORDER",
    "PhysBenchContactRecorder",
    "UNICHORD_WRIST_SUFFIXES",
    "build_contact_sensor_slots",
    "compare_physbench_bundles",
    "dexhand_to_unichord_qpos",
    "export_physbench_bundle",
    "load_physbench_profiles_catalog",
    "normalize_physbench_parameters",
    "prepare_physbench_scene_xml",
    "resolve_physbench_contact_profile",
    "resolve_timestep_preset",
    "unichord_to_dexhand_qpos",
]
