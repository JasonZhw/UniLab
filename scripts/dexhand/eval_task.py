"""Config-driven Policy & Multi-Backend evaluator for ``unilab.tasks.dexhand``.

Loads ``src/unilab/conf/dexhand/task_eval.yaml`` (or ``--config``) with optional
``key=value`` CLI overrides to support:
1. Evaluating any external ``DexPolicy`` (in-process Python plugin or local HTTP
   service with Action Chunking) using ``0 ~ 100`` staged milestone scores,
   success rates, and automatic observation modality transparency tags.
2. Comparing multiple physics backends side-by-side in ``deterministic`` mode
   (canonical ``seed=0`` + open-loop action-tape consistency) or ``standard``
   mode (multi-seed tabletop pose perturbations).
3. Evaluating an entire ``suite_tier`` (``core`` 12 tasks or ``challenge`` 9 tasks).
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from omegaconf import OmegaConf

from scripts.dexhand.eval_suite import parse_python_map, run_isolated_job
from scripts.dexhand.floating_hand import SUPPORTED_HANDS
from scripts.dexhand.kinematics import available_kinematics_backends
from scripts.dexhand.native_playback import SUPPORTED_RENDER_MODES
from scripts.dexhand.physbench_bridge import compare_physbench_bundles
from scripts.dexhand.physics_backend import SUPPORTED_PHYSICS_BACKENDS
from unilab.tasks.dexhand import (
    DEXHAND_CONF_ROOT,
    compare_trajectory_files,
    get_floating_task_spec,
    get_task_instruction,
    list_tasks_by_suite_tier,
    load_floating_registry,
)

DEFAULT_TASK_EVAL_CONFIG: Path = DEXHAND_CONF_ROOT / "task_eval.yaml"
SUPPORTED_EVAL_MODES: tuple[str, ...] = ("deterministic", "standard")


def _resolve_python_map(explicit_map: dict[str, str] | None = None) -> dict[str, str]:
    py_map = dict(explicit_map or {})
    default_newton_py = REPO_ROOT / "dexhand_newton" / "bin" / "python"
    if default_newton_py.is_file():
        for mj311_sim in ("newton", "superdex"):
            py_map.setdefault(mj311_sim, str(default_newton_py))
    return py_map


def _fmt_num(val: Any, scale: float = 1.0, digits: int = 3, unit: str = "") -> str:
    if val is None:
        return "N/A (unavailable)"
    if isinstance(val, bool):
        return str(val)
    if isinstance(val, (int, float)):
        return f"{val * scale:.{digits}f}{unit}"
    return str(val)


def _extract_peak_penetration_m(physics_file: Path) -> float | None:
    if not physics_file.is_file():
        return None
    rows = json.loads(physics_file.read_text(encoding="utf-8"))
    vals = [
        float(row["penetration_m"])
        for row in rows
        if row.get("env_id", 0) == 0 and row.get("penetration_m") is not None
    ]
    return max(vals) if vals else None


def _mean_std(vals: list[float]) -> tuple[float | None, float | None]:
    if not vals:
        return None, None
    mean_v = sum(vals) / len(vals)
    var_v = sum((x - mean_v) ** 2 for x in vals) / len(vals)
    return round(mean_v, 2), round(math.sqrt(var_v), 2)


def _render_comparison_markdown(summary: dict[str, Any], out_dir: Path) -> str:
    task_id = summary["task"]
    task_name = summary["task_name"]
    eval_mode = summary.get("eval_mode", "deterministic")
    seeds = summary.get("seeds", [0])
    inst = summary.get("instruction", {})

    lines = [
        f"# Single-Task Policy & Multi-Backend Evaluation Report — `{task_id}` ({task_name})",
        "",
        f"- **Generated (UTC)**: `{summary['generated_at_utc']}`",
        f"- **Config File**: `{summary['config_path']}`",
        f"- **Task**: `{task_id}` (`{summary['category']}`, tier=`{summary.get('suite_tier', 'core')}`) | **Hand**: `{summary['robot']}` | **Kinematics**: `{summary['kinematics']}`",
        f"- **Policy Config**: `{summary.get('policy', 'builtin')}` | **Eval Mode**: `{eval_mode}` (`{len(seeds)}` episode(s): `seeds={seeds}`)",
        f"- **Contact Profile**: `{summary.get('contact_profile', 'default')}` | **Timestep Preset**: `{summary.get('timestep_preset', 'dexhand_default')}` | **PhysBench Bundle**: `{summary.get('export_physbench_bundle', False)}`",
        f"- **Reference Backend**: `{summary['reference_backend']}` | **Render Mode**: `{summary['render_mode']}` | **Envs**: `{summary['num_envs']}`",
    ]
    if inst.get("en"):
        lines.append(f"- **Instruction**: *\"{inst['en']}\"* / `{inst.get('zh', '')}`")
    lines.extend(
        [
            "",
            "> **Attribution & Transparency Contract**: Closed-loop scores combine `0 ~ 100` milestone stage points with full-contract success rate, and automatically disclose each policy's accessed observation modalities (`sensor_only` vs `privileged_state`). Open-loop replay runs report `simulation_consistency_not_physical_accuracy`.",
            "",
            "## 1. Closed-Loop Policy Score & Execution Across Physics Backends",
            "",
            "| Backend | Status | Score (0-100) | Success Rate | Policy & Info Tier | Stage Points (seed 0) | Mean Step | Peak Pen. | Video / Diagnostic |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
    )

    for sim, rec in summary["closed_loop"].items():
        if rec["status"] != "ok":
            err_line = (rec.get("error") or "failed").strip().splitlines()[-1]
            lines.append(
                f"| `{sim}` | **ERROR** | - | - | - | - | - | - | `{err_line[:120]}` |"
            )
            continue

        r = rec["receipt"]
        ev0 = rec["evaluation_env0"]
        mean_sc = rec.get("mean_score_0_100")
        std_sc = rec.get("std_score_0_100")
        sr = rec.get("success_rate")
        n_ep = int(rec.get("episodes_evaluated", 1))

        if mean_sc is None:
            score_txt = f"`N/A` (`{ev0.get('failure_reason', 'incomplete')}`)"
        elif n_ep > 1 and std_sc is not None:
            score_txt = f"**`{mean_sc:.1f} ± {std_sc:.1f}`**"
        else:
            score_txt = f"**`{mean_sc:.1f} / 100`**"

        if sr is None:
            sr_txt = "-"
        elif n_ep > 1:
            sr_txt = f"**`{sr * 100:.1f}%`** (`{rec.get('success_count', 0)}/{n_ep}`)"
        else:
            ok = bool(sr >= 0.999)
            sr_txt = "**PASS** (`100%`)" if ok else f"**FAIL** (`{ev0.get('failure_reason')}`)"

        pol_info = r.get("policy") or {}
        pol_name = pol_info.get("policy_name", "builtin")
        info_tier = pol_info.get("information_tier", "privileged_state")
        mods = ",".join(pol_info.get("accessed_modalities") or [])
        pol_txt = f"`{pol_name}` (`{info_tier}`: `{mods}`)"

        st_pts = ev0.get("stage_points") or {}
        st_txt = (
            ", ".join(f"{k}:{v:.0f}" for k, v in st_pts.items() if v > 0)
            if any(v > 0 for v in st_pts.values())
            else "0 pts"
        )

        step_ms = _fmt_num(r.get("mean_step_time_ms"), scale=1.0, digits=3, unit=" ms")
        pen = _fmt_num(rec.get("peak_penetration_m"), scale=1000.0, digits=2, unit=" mm")

        vid_rel = (
            Path(r["video_path"]).resolve().relative_to(out_dir.resolve()).as_posix()
            if r.get("video_path") and Path(r["video_path"]).is_file()
            else None
        )
        vid_txt = f"[preview.mp4]({vid_rel})" if vid_rel else "-"
        notes = r.get("physics_backend", {}).get("adapter_notes") or []
        if notes:
            short_note = notes[0].split(":")[0]
            vid_txt = f"{vid_txt} ({short_note})" if vid_txt != "-" else short_note

        lines.append(
            f"| `{sim}` | **OK** | {score_txt} | {sr_txt} | {pol_txt} | `{st_txt}` | `{step_ms}` | `{pen}` | {vid_txt} |"
        )

    if summary["open_loop_consistency"]:
        lines.extend(
            [
                "",
                f"## 2. Open-Loop Trajectory Consistency vs `{summary['reference_backend']}` (`simulation_consistency_not_physical_accuracy`)",
                "",
                "| Candidate Backend | Compared Frames | Pos RMSE (mm) | Max Pos Diff (mm) | Max Rot Diff (rad) | First Divergence Step (>5mm) |",
                "|---|---|---|---|---|---|",
            ]
        )
        for comp in summary["open_loop_consistency"]:
            if comp.get("status") != "ok":
                err_line = (comp.get("error") or "failed").strip().splitlines()[-1]
                lines.append(
                    f"| `{comp['candidate_backend']}` | - | - | - | - | `ERROR: {err_line[:100]}` |"
                )
                continue
            div = (
                f"step {comp['first_divergence_step']} ({comp['first_divergence_time_s']:.3f}s)"
                if comp.get("first_divergence_step") is not None
                else "None (<5mm all steps)"
            )
            lines.append(
                f"| `{comp['candidate_backend']}` | `{comp['compared_frames']}` | "
                f"`{comp['pos_rmse_m']*1000:.3f}` | `{comp['max_pos_diff_m']*1000:.3f}` | "
                f"`{comp['max_rot_diff_rad']:.4f}` | `{div}` |"
            )

    if summary.get("physbench_e4a_fidelity"):
        lines.extend(
            [
                "",
                f"## 3. PhysBench E4a Contact & Trajectory Fidelity vs `{summary['reference_backend']}` (`simulation_consistency_not_physical_accuracy`)",
                "",
                "| Candidate Backend | Frames | Contact IoU | Contact F1 | Net Force RMSE (N) | Co-active Pos RMSE (mm) | Force Dir Cos | Obj Pos RMSE (mm) | Obj Ori RMSE (rad) |",
                "|---|---|---|---|---|---|---|---|---|",
            ]
        )
        for e4 in summary["physbench_e4a_fidelity"]:
            if e4.get("status") != "ok":
                lines.append(
                    f"| `{e4.get('candidate_backend', '?')}` | - | - | - | - | - | - | - | `ERROR` |"
                )
                continue
            iou_s = _fmt_num(e4.get("contact_slot_iou"), digits=3)
            f1_s = _fmt_num(e4.get("contact_slot_f1"), digits=3)
            nf_s = _fmt_num(e4.get("net_force_rmse_n"), digits=3, unit=" N")
            cp_s = _fmt_num(e4.get("coactive_contact_pos_rmse_m"), scale=1000.0, digits=2, unit=" mm")
            cos_s = _fmt_num(e4.get("coactive_force_dir_cosine"), digits=3)
            op_s = _fmt_num(e4.get("object_pos_rmse_m"), scale=1000.0, digits=2, unit=" mm")
            oo_s = _fmt_num(e4.get("object_ori_rmse_rad"), digits=4, unit=" rad")
            lines.append(
                f"| `{e4['candidate_backend']}` | `{e4['k_common']}` | `{iou_s}` | `{f1_s}` | "
                f"`{nf_s}` | `{cp_s}` | `{cos_s}` | `{op_s}` | `{oo_s}` |"
            )

    lines.append("")
    return "\n".join(lines)


def _profile_slug(profile: str) -> str:
    p = Path(profile)
    if p.suffix.lower() == ".json":
        return f"profile_{p.stem}"
    safe = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in profile.strip())
    return f"profile_{safe or 'default'}"


def _render_physbench_ab_markdown(ab_summary: dict[str, Any]) -> str:
    task_id = ab_summary["task"]
    task_name = ab_summary["task_name"]
    profiles = ab_summary["profiles"]
    p_base, p_cand = profiles[0], profiles[-1]
    lines = [
        f"# PhysBench Pre- vs Post-Calibration Task Transfer Report — `{task_id}` ({task_name})",
        "",
        f"- **Generated (UTC)**: `{ab_summary['generated_at_utc']}`",
        f"- **Task**: `{task_id}` (`{ab_summary['category']}`) | **Hand**: `{ab_summary['robot']}` | **Eval Mode**: `{ab_summary['eval_mode']}` (`seeds={ab_summary['seeds']}`)",
        f"- **Compared Contact Profiles**: `{p_base}` (baseline) $\\rightarrow$ `{p_cand}` (calibrated)",
        "",
        "> **Validation Contract**: Evaluates whether bottom-up contact parameter calibration (`PhysBench`) transfers to closed-loop multi-stage manipulation scores (`0 ~ 100`) and full-contract task completion.",
        "",
        "## 1. Closed-Loop Score & Success Transfer (`Pre-Calibration` vs `Post-Calibration`)",
        "",
        f"| Backend | `{p_base}` Score | `{p_cand}` Score | $\\Delta$ Score | `{p_base}` Success | `{p_cand}` Success | `{p_cand}` Contact IoU | `{p_cand}` Net Force RMSE |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in ab_summary["backend_transfer"]:
        b_sc = f"`{row['base_score']:.1f}`" if row["base_score"] is not None else "N/A"
        c_sc = f"**`{row['calibrated_score']:.1f}`**" if row["calibrated_score"] is not None else "N/A"
        if row["delta_score"] is not None:
            sign = "+" if row["delta_score"] >= 0 else ""
            d_sc = f"**`{sign}{row['delta_score']:.1f}`**"
        else:
            d_sc = "-"
        b_sr = f"`{row['base_success_rate']*100:.1f}%`" if row["base_success_rate"] is not None else "-"
        c_sr = f"**`{row['calibrated_success_rate']*100:.1f}%`**" if row["calibrated_success_rate"] is not None else "-"
        if row.get("is_reference_with_contacts"):
            iou_s = "1.000 (ref)"
            nf_s = "0.000 N (ref)"
        else:
            iou_s = _fmt_num(row.get("calibrated_contact_iou"), digits=3)
            nf_s = _fmt_num(row.get("calibrated_net_force_rmse_n"), digits=3, unit=" N")
        lines.append(
            f"| `{row['backend']}` | {b_sc} | {c_sc} | {d_sc} | {b_sr} | {c_sr} | `{iou_s}` | `{nf_s}` |"
        )
    lines.append("")
    return "\n".join(lines)


def _eval_single_task(
    cfg_dict: dict[str, Any],
    *,
    task_id: str,
    config_path: Path,
    py_map: dict[str, str],
    report_only: bool = False,
) -> dict[str, Any]:
    robot = str(cfg_dict.get("robot", "sharpa"))
    kinematics = str(cfg_dict.get("kinematics", "mujoco_dls"))
    render_mode = str(cfg_dict.get("render_mode", "record"))
    policy_uri = str(cfg_dict.get("policy") or "builtin")
    enable_vision = bool(cfg_dict.get("enable_vision", False))
    eval_mode = str(cfg_dict.get("eval_mode", "deterministic"))
    if eval_mode not in SUPPORTED_EVAL_MODES:
        raise ValueError(f"Unsupported eval_mode {eval_mode!r}; expected {SUPPORTED_EVAL_MODES}")

    raw_backends = list(cfg_dict.get("backends") or [])
    target_sims = [str(s) for s in raw_backends] if raw_backends else [str(cfg_dict.get("sim", "mujoco"))]
    for s in target_sims:
        if s not in SUPPORTED_PHYSICS_BACKENDS:
            raise ValueError(f"Unsupported backend {s!r}; expected {SUPPORTED_PHYSICS_BACKENDS}")

    num_envs = max(2, int(cfg_dict.get("num_envs", 2)))
    warmup_steps = int(cfg_dict.get("warmup_steps", 8))
    steps = cfg_dict.get("steps")
    timeout_s = float(cfg_dict.get("job_timeout_s", 240.0))
    contact_profile = str(cfg_dict.get("contact_profile") or "default")
    export_bundle = bool(cfg_dict.get("export_physbench_bundle", False))
    timestep_preset = str(cfg_dict.get("timestep_preset") or "dexhand_default")
    sim_dt_ov = cfg_dict.get("sim_dt")
    ctrl_dt_ov = cfg_dict.get("ctrl_dt")

    compare_profiles = [str(p) for p in (cfg_dict.get("compare_contact_profiles") or []) if str(p).strip()]
    if len(compare_profiles) >= 2:
        base_out_root = Path(str(cfg_dict.get("output_dir", "runs/task_eval")))
        if not base_out_root.is_absolute():
            base_out_root = REPO_ROOT / base_out_root
        ab_out_dir = base_out_root / f"{task_id}_{robot}"
        ab_out_dir.mkdir(parents=True, exist_ok=True)

        per_profile: dict[str, dict[str, Any]] = {}
        for prof in compare_profiles:
            sub_cfg = dict(cfg_dict)
            sub_cfg["compare_contact_profiles"] = []
            sub_cfg["contact_profile"] = prof
            sub_cfg["output_dir"] = str(ab_out_dir / _profile_slug(prof))
            per_profile[prof] = _eval_single_task(
                sub_cfg,
                task_id=task_id,
                config_path=config_path,
                py_map=py_map,
                report_only=report_only,
            )

        p_base, p_cand = compare_profiles[0], compare_profiles[-1]
        base_res = per_profile[p_base]
        cand_res = per_profile[p_cand]
        e4_by_sim = {
            row["candidate_backend"]: row
            for row in (cand_res.get("physbench_e4a_fidelity") or [])
            if row.get("status") == "ok"
        }
        ref_backend_ab = cand_res.get("reference_backend", "mujoco")
        transfer_rows: list[dict[str, Any]] = []
        for sim in base_res.get("backends", []):
            b_rec = base_res["closed_loop"].get(sim, {})
            c_rec = cand_res["closed_loop"].get(sim, {})
            b_sc = b_rec.get("mean_score_0_100")
            c_sc = c_rec.get("mean_score_0_100")
            delta_sc = round(float(c_sc) - float(b_sc), 2) if (b_sc is not None and c_sc is not None) else None
            e4_row = e4_by_sim.get(sim, {})
            c_pb_bundle = (((c_rec.get("receipt") or {}).get("physbench") or {}).get("bundle") or {})
            is_ref_contacts = bool(sim == ref_backend_ab and c_pb_bundle.get("contact_probes_status") == "supported")
            transfer_rows.append(
                {
                    "backend": sim,
                    "base_profile": p_base,
                    "calibrated_profile": p_cand,
                    "base_score": b_sc,
                    "calibrated_score": c_sc,
                    "delta_score": delta_sc,
                    "base_success_rate": b_rec.get("success_rate"),
                    "calibrated_success_rate": c_rec.get("success_rate"),
                    "is_reference_with_contacts": is_ref_contacts,
                    "calibrated_contact_iou": 1.0 if is_ref_contacts else e4_row.get("contact_slot_iou"),
                    "calibrated_net_force_rmse_n": 0.0 if is_ref_contacts else e4_row.get("net_force_rmse_n"),
                }
            )

        ab_summary = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "config_path": str(config_path),
            "task": task_id,
            "task_name": base_res["task_name"],
            "category": base_res["category"],
            "robot": robot,
            "policy": policy_uri,
            "eval_mode": eval_mode,
            "seeds": base_res["seeds"],
            "backends": base_res["backends"],
            "profiles": compare_profiles,
            "backend_transfer": transfer_rows,
            "per_profile": per_profile,
            "output_dir": str(ab_out_dir),
        }
        ab_json = ab_out_dir / "physbench_ab_summary.json"
        ab_md = ab_out_dir / "physbench_ab_report.md"
        ab_json.write_text(json.dumps(ab_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        ab_md.write_text(_render_physbench_ab_markdown(ab_summary), encoding="utf-8")
        ab_summary["summary_json"] = str(ab_json)
        ab_summary["report_markdown"] = str(ab_md)
        return ab_summary

    if eval_mode == "standard":
        active_seeds = [int(x) for x in (cfg_dict.get("seeds") or [0, 1, 2, 3, 4])]
        perturb_xy_m = float(cfg_dict.get("perturb_xy_m", 0.025))
        perturb_yaw_rad = float(cfg_dict.get("perturb_yaw_rad", 0.20))
    else:
        active_seeds = [0]
        perturb_xy_m = 0.0
        perturb_yaw_rad = 0.0

    if render_mode == "interactive" and len(target_sims) == 1 and eval_mode == "deterministic":
        sim = target_sims[0]
        py_exe = py_map.get(sim, sys.executable)
        cmd = [
            py_exe,
            str(REPO_ROOT / "scripts/dexhand/play_task.py"),
            "--task",
            task_id,
            "--robot",
            robot,
            "--sim",
            sim,
            "--kinematics",
            kinematics,
            "--render-mode",
            "interactive",
            "--num-envs",
            str(num_envs),
            "--contact-profile",
            contact_profile,
            "--timestep-preset",
            timestep_preset,
        ]
        if sim_dt_ov is not None:
            cmd.extend(["--sim-dt", str(float(sim_dt_ov))])
        if ctrl_dt_ov is not None:
            cmd.extend(["--ctrl-dt", str(float(ctrl_dt_ov))])
        if steps is not None:
            cmd.extend(["--steps", str(int(steps))])
        ret = subprocess.call(cmd)
        if ret != 0:
            raise SystemExit(ret)
        return {"mode": "interactive", "task": task_id, "sim": sim, "returncode": 0}

    if render_mode == "interactive":
        raise ValueError(
            "render_mode='interactive' supports single-backend deterministic mode; use 'record' or 'none' otherwise."
        )

    base_out = Path(str(cfg_dict.get("output_dir", "runs/task_eval")))
    if not base_out.is_absolute():
        base_out = REPO_ROOT / base_out
    out_dir = base_out / f"{task_id}_{robot}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = out_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    ref_sim = str(cfg_dict.get("reference_backend", "mujoco"))
    ordered_sims = sorted(
        target_sims,
        key=lambda s: (0 if s == ref_sim else 1, SUPPORTED_PHYSICS_BACKENDS.index(s)),
    )

    spec, contract = get_floating_task_spec(task_id)
    bench_spec = contract["benchmark"]

    closed_loop: dict[str, dict[str, Any]] = {}
    for sim in ordered_sims:
        py_exe = py_map.get(sim, sys.executable)
        seed_records: list[dict[str, Any]] = []
        sim_failed: dict[str, Any] | None = None

        for s_idx, seed_val in enumerate(active_seeds):
            if eval_mode == "deterministic" and len(active_seeds) == 1:
                sim_out = out_dir / sim / "closed_loop"
                log_name = f"{sim}_closed_loop.log"
            else:
                sim_out = out_dir / sim / f"seed_{seed_val}"
                log_name = f"{sim}_seed_{seed_val}.log"

            ep_render = render_mode if s_idx == 0 else "none"
            rec_file = sim_out / "receipt.json"
            eval_file = sim_out / "evaluation.json"
            phys_file = sim_out / "physics.json"

            if report_only and rec_file.is_file() and eval_file.is_file():
                job: dict[str, Any] = {"status": "ok", "returncode": 0, "stderr_tail": "", "log_path": ""}
            else:
                cmd = [
                    py_exe,
                    str(REPO_ROOT / "scripts/dexhand/floating_benchmark.py"),
                    "run",
                    "--task",
                    task_id,
                    "--robot",
                    robot,
                    "--sim",
                    sim,
                    "--kinematics",
                    kinematics,
                    "--render-mode",
                    ep_render,
                    "--num-envs",
                    str(num_envs),
                    "--warmup-steps",
                    str(warmup_steps),
                    "--policy",
                    policy_uri,
                    "--seed",
                    str(seed_val),
                    "--perturb-xy-m",
                    str(perturb_xy_m),
                    "--perturb-yaw-rad",
                    str(perturb_yaw_rad),
                    "--contact-profile",
                    contact_profile,
                    "--timestep-preset",
                    timestep_preset,
                    "--output",
                    str(sim_out),
                ]
                if export_bundle:
                    cmd.append("--export-physbench-bundle")
                if sim_dt_ov is not None:
                    cmd.extend(["--sim-dt", str(float(sim_dt_ov))])
                if ctrl_dt_ov is not None:
                    cmd.extend(["--ctrl-dt", str(float(ctrl_dt_ov))])
                if enable_vision:
                    cmd.append("--enable-vision")
                if steps is not None:
                    cmd.extend(["--steps", str(int(steps))])
                job = run_isolated_job(
                    cmd,
                    log_path=log_dir / log_name,
                    timeout_s=timeout_s,
                )

            if job["status"] == "ok" and rec_file.is_file() and eval_file.is_file():
                seed_records.append(
                    {
                        "seed": seed_val,
                        "receipt": json.loads(rec_file.read_text(encoding="utf-8")),
                        "evaluation_env0": json.loads(eval_file.read_text(encoding="utf-8"))[0],
                        "peak_penetration_m": _extract_peak_penetration_m(phys_file),
                    }
                )
            else:
                sim_failed = {
                    "status": job["status"],
                    "returncode": job["returncode"],
                    "error": job["stderr_tail"],
                    "log_path": job["log_path"],
                }
                break

        if sim_failed is not None or not seed_records:
            closed_loop[sim] = sim_failed or {"status": "failed_exit", "error": "no episodes completed"}
            continue

        valid_scores = [
            float(sr["evaluation_env0"]["score_0_100"])
            for sr in seed_records
            if sr["evaluation_env0"].get("score_0_100") is not None
        ]
        valid_succ = [
            bool(sr["evaluation_env0"]["success"])
            for sr in seed_records
            if sr["evaluation_env0"].get("success") is not None
        ]
        mean_sc, std_sc = _mean_std(valid_scores)
        succ_count = sum(1 for x in valid_succ if x)
        succ_rate = round(succ_count / len(valid_succ), 4) if valid_succ else None
        pens = [sr["peak_penetration_m"] for sr in seed_records if sr["peak_penetration_m"] is not None]

        closed_loop[sim] = {
            "status": "ok",
            "episodes_evaluated": len(seed_records),
            "mean_score_0_100": mean_sc,
            "std_score_0_100": std_sc,
            "success_count": succ_count,
            "success_rate": succ_rate,
            "peak_penetration_m": max(pens) if pens else None,
            "receipt": seed_records[0]["receipt"],
            "evaluation_env0": seed_records[0]["evaluation_env0"],
            "per_seed": [
                {
                    "seed": sr["seed"],
                    "score_0_100": sr["evaluation_env0"].get("score_0_100"),
                    "success": sr["evaluation_env0"].get("success"),
                    "failure_reason": sr["evaluation_env0"].get("failure_reason"),
                }
                for sr in seed_records
            ],
        }

    open_loop_consistency: list[dict[str, Any]] = []
    replay_enabled = bool(cfg_dict.get("replay_reference_actions", True)) and eval_mode == "deterministic"
    ref_dir = out_dir / ref_sim / "closed_loop"
    ref_actions = ref_dir / "actions.json"
    ref_traj = ref_dir / "trajectory.json"
    if replay_enabled and len(ordered_sims) > 1 and ref_actions.is_file() and ref_traj.is_file():
        for sim in ordered_sims:
            if sim == ref_sim:
                continue
            py_exe = py_map.get(sim, sys.executable)
            rep_out = out_dir / sim / "open_loop_replay"
            cand_traj = rep_out / "trajectory.json"
            if report_only and cand_traj.is_file():
                rep_job: dict[str, Any] = {"status": "ok", "stderr_tail": ""}
            else:
                rep_cmd = [
                    py_exe,
                    str(REPO_ROOT / "scripts/dexhand/floating_benchmark.py"),
                    "run",
                    "--task",
                    task_id,
                    "--robot",
                    robot,
                    "--sim",
                    sim,
                    "--kinematics",
                    kinematics,
                    "--render-mode",
                    "none",
                    "--num-envs",
                    str(num_envs),
                    "--warmup-steps",
                    str(warmup_steps),
                    "--replay-actions",
                    str(ref_actions),
                    "--contact-profile",
                    contact_profile,
                    "--timestep-preset",
                    timestep_preset,
                    "--output",
                    str(rep_out),
                ]
                if export_bundle:
                    rep_cmd.append("--export-physbench-bundle")
                if sim_dt_ov is not None:
                    rep_cmd.extend(["--sim-dt", str(float(sim_dt_ov))])
                if ctrl_dt_ov is not None:
                    rep_cmd.extend(["--ctrl-dt", str(float(ctrl_dt_ov))])
                if steps is not None:
                    rep_cmd.extend(["--steps", str(int(steps))])
                rep_job = run_isolated_job(
                    rep_cmd,
                    log_path=log_dir / f"{sim}_open_loop_replay.log",
                    timeout_s=timeout_s,
                )
            if rep_job["status"] == "ok" and cand_traj.is_file():
                comp = compare_trajectory_files(ref_traj, cand_traj)
                comp["status"] = "ok"
                open_loop_consistency.append(comp)
            else:
                open_loop_consistency.append(
                    {
                        "candidate_backend": sim,
                        "reference_backend": ref_sim,
                        "status": rep_job["status"],
                        "error": rep_job["stderr_tail"],
                    }
                )

    physbench_e4a_fidelity: list[dict[str, Any]] = []
    if export_bundle and len(ordered_sims) > 1:
        ref_ep_sub = "closed_loop" if (eval_mode == "deterministic" and len(active_seeds) == 1) else f"seed_{active_seeds[0]}"
        ref_bundle = out_dir / ref_sim / ref_ep_sub / "physbench_bundle"
        if (ref_bundle / "trace.npz").is_file():
            for sim in ordered_sims:
                if sim == ref_sim:
                    continue
                ol_bundle = out_dir / sim / "open_loop_replay" / "physbench_bundle"
                cand_bundle = (
                    ol_bundle
                    if (replay_enabled and (ol_bundle / "trace.npz").is_file())
                    else (out_dir / sim / ref_ep_sub / "physbench_bundle")
                )
                if (cand_bundle / "trace.npz").is_file():
                    try:
                        physbench_e4a_fidelity.append(compare_physbench_bundles(ref_bundle, cand_bundle))
                    except Exception as exc:
                        physbench_e4a_fidelity.append(
                            {
                                "candidate_backend": sim,
                                "reference_backend": ref_sim,
                                "status": "error",
                                "error": str(exc),
                            }
                        )

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path),
        "task": task_id,
        "task_name": contract.get("zh_name") or contract.get("name") or bench_spec.get("name", task_id),
        "category": contract.get("category") or bench_spec.get("category", ""),
        "suite_tier": spec.get("suite_tier", "core"),
        "instruction": get_task_instruction(task_id),
        "robot": robot,
        "kinematics": kinematics,
        "policy": policy_uri,
        "contact_profile": contact_profile,
        "timestep_preset": timestep_preset,
        "export_physbench_bundle": export_bundle,
        "eval_mode": eval_mode,
        "seeds": active_seeds,
        "backends": ordered_sims,
        "reference_backend": ref_sim,
        "render_mode": render_mode,
        "num_envs": num_envs,
        "output_dir": str(out_dir),
        "closed_loop": closed_loop,
        "open_loop_consistency": open_loop_consistency,
        "physbench_e4a_fidelity": physbench_e4a_fidelity,
    }
    summary_path = out_dir / "comparison_summary.json"
    md_path = out_dir / "comparison_report.md"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(_render_comparison_markdown(summary, out_dir), encoding="utf-8")
    summary["report_markdown"] = str(md_path)
    summary["summary_json"] = str(summary_path)
    return summary


def run_task_eval_from_config(
    cfg_dict: dict[str, Any],
    *,
    config_path: Path,
    python_map: dict[str, str] | None = None,
    report_only: bool = False,
) -> dict[str, Any]:
    """Execute single-task or suite-tier evaluation across backends and seeds."""
    known_tasks = load_floating_registry()
    robot = str(cfg_dict.get("robot", "sharpa"))
    if robot not in SUPPORTED_HANDS:
        raise ValueError(f"Unknown robot {robot!r}; expected one of {SUPPORTED_HANDS}")
    kinematics = str(cfg_dict.get("kinematics", "mujoco_dls"))
    if kinematics not in available_kinematics_backends():
        raise ValueError(f"Unavailable kinematics {kinematics!r}")
    render_mode = str(cfg_dict.get("render_mode", "record"))
    if render_mode not in SUPPORTED_RENDER_MODES:
        raise ValueError(f"Unsupported render_mode {render_mode!r}; expected {SUPPORTED_RENDER_MODES}")

    py_map = _resolve_python_map(python_map)
    suite_tier = cfg_dict.get("suite_tier")

    if suite_tier:
        task_list = list_tasks_by_suite_tier(str(suite_tier))
        per_task: dict[str, Any] = {}
        for tid in task_list:
            per_task[tid] = _eval_single_task(
                cfg_dict,
                task_id=tid,
                config_path=config_path,
                py_map=py_map,
                report_only=report_only,
            )
        base_out = Path(str(cfg_dict.get("output_dir", "runs/task_eval")))
        if not base_out.is_absolute():
            base_out = REPO_ROOT / base_out
        base_out.mkdir(parents=True, exist_ok=True)
        suite_summary = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "suite_tier": str(suite_tier),
            "task_count": len(task_list),
            "policy": str(cfg_dict.get("policy") or "builtin"),
            "eval_mode": str(cfg_dict.get("eval_mode", "deterministic")),
            "tasks": per_task,
        }
        lb_json = base_out / f"suite_{suite_tier}_summary.json"
        lb_json.write_text(json.dumps(suite_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        suite_summary["summary_json"] = str(lb_json)
        return suite_summary

    task_id = str(cfg_dict["task"])
    if task_id not in known_tasks:
        raise ValueError(f"Unknown task {task_id!r}; expected one of {sorted(known_tasks)}")
    return _eval_single_task(
        cfg_dict,
        task_id=task_id,
        config_path=config_path,
        py_map=py_map,
        report_only=report_only,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_TASK_EVAL_CONFIG,
        help="Path to task evaluation YAML config (default: src/unilab/conf/dexhand/task_eval.yaml)",
    )
    parser.add_argument(
        "--python-map",
        default=None,
        help="Optional per-backend Python interpreter map (auto-discovers dexhand_newton)",
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Regenerate comparison summary and Markdown report from existing run artifacts when present",
    )
    parser.add_argument(
        "overrides",
        nargs="*",
        help="Optional key=value overrides (e.g. policy=module:Class eval_mode=standard backends=[mujoco,mjwarp,newton])",
    )
    args = parser.parse_args()

    cfg_base = OmegaConf.load(args.config)
    if args.overrides:
        cfg_cli = OmegaConf.from_dotlist(list(args.overrides))
        cfg_merged = OmegaConf.merge(cfg_base, cfg_cli)
    else:
        cfg_merged = cfg_base
    resolved = OmegaConf.to_container(cfg_merged, resolve=True)
    assert isinstance(resolved, dict)

    res = run_task_eval_from_config(
        resolved,
        config_path=args.config.resolve(),
        python_map=parse_python_map(args.python_map),
        report_only=bool(args.report_only),
    )
    print(
        json.dumps(
            {
                "task": res.get("task", res.get("suite_tier")),
                "policy": res.get("policy"),
                "eval_mode": res.get("eval_mode"),
                "backends": res.get("backends"),
                "output_dir": res.get("output_dir", res.get("summary_json")),
                "report_markdown": res.get("report_markdown"),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
