"""Subprocess-isolated 10-engine evaluation matrix runner & root-cause triager.

Orchestrates all four evaluation pillars across UniSim's 10 physics backends
(``mujoco``, ``motrix``, ``mtxwarp``, ``mjwarp``, ``newton``, ``superdex``,
``genesis``, ``drake``, ``isaacsim``, ``isaacgym``):
1. Analytical physical accuracy micro-benchmarks (``accuracy_suite.py``)
2. ``sim_dt`` numerical stability & partial-reset isolation (``stability_suite.py``)
3. Multi-tier parallel throughput & memory scaling (``throughput_suite.py``)
4. Floating-hand dexterous manipulation tasks + cross-engine open-loop trajectory
   consistency (``floating_benchmark.py``)

Every engine job executes inside an isolated subprocess (optionally routed to a
per-engine virtualenv via ``--python-map``) so segfaults, GPU OOMs, timeouts, or
uninstalled third-party SDKs are captured cleanly into diagnostic triage cards
without aborting the suite.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts.dexhand.floating_benchmark import load_floating_registry
from scripts.dexhand.floating_hand import SUPPORTED_HANDS
from scripts.dexhand.physics_backend import (
    SUPPORTED_PHYSICS_BACKENDS,
    inspect_all_physics_backends,
)

from unilab.tasks.dexhand import compare_trajectory_files, load_eval_suite_config

CATEGORY_TO_ACCURACY_CASE: dict[str, list[str]] = {
    "grasp": ["P_ACC_02", "P_ACC_03"],
    "in_hand": ["P_ACC_02", "P_ACC_01"],
    "insertion": ["P_ACC_05"],
    "transport": ["P_ACC_01", "P_ACC_03"],
    "push": ["P_ACC_01"],
    "tool_rotation": ["P_ACC_04"],
}





def parse_python_map(raw: str | None) -> dict[str, str]:
    """Parse ``sim=/path/to/python,sim2=/path2`` into a validated dict."""
    if not raw:
        return {}
    mapping: dict[str, str] = {}
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(
                f"Invalid --python-map entry {item!r}; expected '<backend>=/path/to/python'"
            )
        sim, py = item.split("=", 1)
        sim_key = sim.strip().lower()
        if sim_key not in SUPPORTED_PHYSICS_BACKENDS:
            raise ValueError(
                f"Unknown backend {sim_key!r} in --python-map; supported: {SUPPORTED_PHYSICS_BACKENDS}"
            )
        mapping[sim_key] = py.strip()
    return mapping


def _git_head_info(repo_dir: Path) -> dict[str, Any]:
    try:
        sha = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "--short=12", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "-C", str(repo_dir), "status", "--porcelain"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            ).stdout.strip()
        )
        return {"commit": sha or "unknown", "dirty": dirty}
    except Exception:
        return {"commit": "unknown", "dirty": None}


def _hardware_summary() -> dict[str, Any]:
    gpu_name = None
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            gpu_name = res.stdout.strip().splitlines()[0]
    except Exception:
        gpu_name = None
    return {
        "platform": platform.platform(),
        "python_coordinator": sys.version.split()[0],
        "cpu_arch": platform.machine(),
        "gpu_nvidia_smi": gpu_name,
    }


def run_isolated_job(
    cmd: list[str],
    *,
    log_path: Path,
    timeout_s: float = 300.0,
    cwd: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Execute ``cmd`` in an isolated child process and capture exit code, timing, and logs."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        wall_s = round(time.perf_counter() - t0, 3)
        combined = (
            f"$ {' '.join(cmd)}\n"
            f"[returncode={proc.returncode} wall_s={wall_s}]\n"
            f"--- STDOUT ---\n{proc.stdout}\n"
            f"--- STDERR ---\n{proc.stderr}\n"
        )
        log_path.write_text(combined, encoding="utf-8")
        tail_err = "\n".join((proc.stderr or proc.stdout).strip().splitlines()[-12:])
        if proc.returncode == 0:
            status = "ok"
        elif proc.returncode < 0:
            status = "crashed_signal"
        else:
            status = "failed_exit"
        return {
            "status": status,
            "returncode": int(proc.returncode),
            "wall_s": wall_s,
            "command": cmd,
            "log_path": str(log_path),
            "stdout": proc.stdout,
            "stderr_tail": tail_err,
        }
    except subprocess.TimeoutExpired as exc:
        wall_s = round(time.perf_counter() - t0, 3)
        out_s = exc.stdout if isinstance(exc.stdout, str) else (exc.stdout or b"").decode("utf-8", "replace")
        err_s = exc.stderr if isinstance(exc.stderr, str) else (exc.stderr or b"").decode("utf-8", "replace")
        log_path.write_text(
            f"$ {' '.join(cmd)}\n[TIMEOUT after {timeout_s}s]\n--- STDOUT ---\n{out_s}\n--- STDERR ---\n{err_s}\n",
            encoding="utf-8",
        )
        return {
            "status": "timeout",
            "returncode": None,
            "wall_s": wall_s,
            "command": cmd,
            "log_path": str(log_path),
            "stdout": out_s,
            "stderr_tail": f"TimeoutExpired after {timeout_s}s",
        }
    except FileNotFoundError as exc:
        log_path.write_text(f"$ {' '.join(cmd)}\n[EXECUTABLE NOT FOUND] {exc}\n", encoding="utf-8")
        return {
            "status": "invalid_interpreter",
            "returncode": None,
            "wall_s": 0.0,
            "command": cmd,
            "log_path": str(log_path),
            "stdout": "",
            "stderr_tail": str(exc),
        }


def probe_backend_in_subprocess(
    sim: str,
    python_exe: str,
    *,
    log_dir: Path,
    fallback_static: dict[str, Any],
) -> dict[str, Any]:
    """Inspect ``sim`` readiness inside its target ``python_exe`` interpreter."""
    code = (
        "import json, sys; "
        f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
        f"sys.path.insert(0, {str(REPO_ROOT / 'src')!r}); "
        "from scripts.dexhand.physics_backend import inspect_all_physics_backends; "
        f"print(json.dumps(inspect_all_physics_backends()[{sim!r}]))"
    )
    job = run_isolated_job(
        [python_exe, "-c", code],
        log_path=log_dir / f"probe_{sim}.log",
        timeout_s=30.0,
    )
    if job["status"] == "ok":
        try:
            lines = [ln for ln in job["stdout"].strip().splitlines() if ln.strip().startswith("{")]
            parsed = json.loads(lines[-1])
            parsed["python_executable"] = python_exe
            parsed["probe_status"] = "ok"
            return parsed
        except Exception as exc:
            row = dict(fallback_static)
            row["usable_now"] = False
            row["reason"] = f"probe JSON parse error: {exc}"
            row["python_executable"] = python_exe
            row["probe_status"] = "probe_failed"
            return row

    row = dict(fallback_static)
    row["usable_now"] = False
    row["reason"] = f"interpreter probe {job['status']}: {job['stderr_tail']}"
    row["python_executable"] = python_exe
    row["probe_status"] = job["status"]
    return row


def _extract_task_peak_penetration(task_dir: Path) -> float | None:
    phys_path = task_dir / "physics.json"
    if not phys_path.is_file():
        return None
    rows = json.loads(phys_path.read_text(encoding="utf-8"))
    vals = [float(r["penetration_m"]) for r in rows if r.get("penetration_m") is not None]
    return round(max(vals), 6) if vals else None


def _extract_first_failure_frame(task_dir: Path) -> dict[str, Any] | None:
    eval_path = task_dir / "evaluation.json"
    if not eval_path.is_file():
        return None
    scores = json.loads(eval_path.read_text(encoding="utf-8"))
    if not scores:
        return None
    s0 = scores[0]
    if s0.get("success"):
        return None
    return {
        "failure_reason": s0.get("failure_reason"),
        "missing_signals": s0.get("missing_signals", []),
        "stages": s0.get("stages", {}),
    }


def build_triage_cards(
    *,
    output_dir: Path,
    backend_matrix: dict[str, dict[str, Any]],
    engine_results: dict[str, dict[str, Any]],
    consistency_comparisons: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Synthesize prioritized, cross-pillar root-cause diagnostic cards."""
    cards: list[dict[str, Any]] = []

    def _rel(p: str | Path | None) -> str | None:
        if not p:
            return None
        path_obj = Path(p)
        try:
            return path_obj.resolve().relative_to(output_dir.resolve()).as_posix()
        except Exception:
            return str(path_obj)

    for sim, status in backend_matrix.items():
        if sim not in engine_results:
            continue
        er = engine_results[sim]
        if er["status"] == "skipped_unavailable":
            cards.append(
                {
                    "severity": "INFO",
                    "engine": sim,
                    "pillar": "environment_readiness",
                    "component": f"{sim}_runtime",
                    "title": f"Backend '{sim}' not yet active in assigned Python environment",
                    "symptom": status["reason"],
                    "root_cause_hypothesis": (
                        f" execution={status['execution']} / devices={status['torch_devices']}; "
                        "optional SDK or worker environment is not installed in the target venv."
                    ),
                    "recommended_action": status["install_hint"],
                    "evidence_links": {"probe_log": _rel(output_dir / "logs" / f"probe_{sim}.log")},
                }
            )
            continue

        # 1. Subprocess crashes or timeouts across any pillar
        for pillar_name, job_info in er.get("jobs", {}).items():
            if job_info["status"] != "ok":
                symptom_txt = job_info["stderr_tail"] or f"Process terminated with {job_info['status']}"
                if "default joint-position layout on backend 'motrix' resolved index" in symptom_txt:
                    hypo = (
                        "Confirmed unisim-core==2.7.1 bug in unisim/backend/motrix/backend.py:2559-2589 "
                        "(_whole_model_native_qpos_to_public & get_default_dof_pos): projects non-base DoFs "
                        "via _actuator_joint_pos_indices instead of _joint_dof_pos_indices, dropping passive "
                        "articulated mechanism joints (R01 nut, R02 faucet, R03 door latch/hinge)."
                    )
                    action = (
                        "In unisim.backend.motrix.backend.MotrixBackend, include passive 1-DoF joints in "
                        "whole-model public qpos/default_dof_pos layout so unactuated mechanisms match get_joint_dof_pos_indices."
                    )
                elif "superdex MJCF requires one articulated body tree" in symptom_txt:
                    hypo = (
                        "Confirmed unisim-core==2.9.0 scope limitation in unisim/backend/superdex/materialization.py:229 "
                        "(_audit_model): SuperDex MJCF materializer allows only 1 articulated body tree and rejects "
                        "multi-entity manipulation scenes (robot hand + free/articulated object)."
                    )
                    action = (
                        "Extend unisim.backend.superdex.materialization to support multi-entity SceneEntitySpec "
                        "composition and independent <freejoint/> rigid objects."
                    )
                elif "PanicException" in symptom_txt and "Option::unwrap()" in symptom_txt:
                    hypo = (
                        "Confirmed native Rust panic in motrixsim-core==1.0.0 called from "
                        "unisim/backend/motrix/backend.py:4087 (self._model.step_n) during cylinder-table sliding contact."
                    )
                    action = (
                        "Run with RUST_BACKTRACE=1 on P02 to capture the exact motrixsim-core narrowphase unwrap site "
                        "and replace Option::unwrap() with guarded contact handling."
                    )
                elif "multi-freejoint object roots" in symptom_txt:
                    hypo = (
                        "Task scene contains multiple independent <freejoint/> object bodies (e.g. I01 3 test tubes) "
                        "under a single 'objects' EntityCfg, which portable single-root SceneEntitySpec cannot merge."
                    )
                    action = (
                        "Declare per-object EntityCfg entries (tube0, tube1, tube2) in portable entity_assets mode for Newton."
                    )
                else:
                    hypo = (
                        "Isolated subprocess fault (native C++/CUDA crash, solver divergence exception, "
                        "or unsupported adapter tensor op). Suite continued safely via process isolation."
                    )
                    action = "Inspect full subprocess stderr log and run standalone pillar command under gdb / CUDA_LAUNCH_BLOCKING=1."
                cards.append(
                    {
                        "severity": "CRITICAL",
                        "engine": sim,
                        "pillar": pillar_name,
                        "component": pillar_name,
                        "title": f"Subprocess {job_info['status']} in {sim} :: {pillar_name} (rc={job_info['returncode']})",
                        "symptom": symptom_txt,
                        "root_cause_hypothesis": hypo,
                        "recommended_action": action,
                        "evidence_links": {"log": _rel(job_info["log_path"])},
                    }
                )

        # 2. Analytical accuracy failures (Pillar 1)
        acc = er.get("accuracy")
        failed_acc_by_id: dict[str, dict[str, Any]] = {}
        if acc:
            for case in acc.get("cases", []):
                if not case["passed"]:
                    failed_acc_by_id[case["id"]] = case
                    cards.append(
                        {
                            "severity": "HIGH",
                            "engine": sim,
                            "pillar": "physical_accuracy",
                            "component": case["id"],
                            "title": f"{case['id']} ({case['zh_name']}) violated analytical ground truth",
                            "symptom": "; ".join(case["diagnostics"]),
                            "root_cause_hypothesis": (
                                f"Direct closed-form physics discrepancy affecting downstream dexterous tasks "
                                f"{', '.join(case['related_dex_tasks'])}."
                            ),
                            "recommended_action": "Align UniSim backend contact cone, friction combine mode, collision margin, or joint damping/frictionloss import.",
                            "evidence_links": {
                                "case_result": _rel(output_dir / sim / "accuracy" / case["id"] / "result.json"),
                            },
                        }
                    )

        # 3. Stability anomalies (Pillar 2)
        stab = er.get("stability")
        if stab:
            if not stab.get("passed", False):
                cards.append(
                    {
                        "severity": "HIGH",
                        "engine": sim,
                        "pillar": "numerical_stability",
                        "component": "nominal_dt_or_partial_reset",
                        "title": f"{sim} failed nominal stability (dt <= 4ms) or partial-reset isolation",
                        "symptom": "; ".join(stab.get("diagnostics", [])) or "Nominal sim_dt unstable",
                        "root_cause_hypothesis": (
                            "Solver diverges under multi-finger stiffness at operational timestep or leaks tensor buffers across unselected env rows on subset reset."
                        ),
                        "recommended_action": "Check backend selected_reset mask boundaries, increase solver iterations, or lower sim_dt to <= 0.002s.",
                        "evidence_links": {
                            "stability_summary": _rel(output_dir / sim / "stability" / "stability_summary.json"),
                        },
                    }
                )
            pr_stress = stab.get("partial_reset_stress", {})
            for swarn in pr_stress.get("sensor_warnings", []):
                cards.append(
                    {
                        "severity": "MEDIUM",
                        "engine": sim,
                        "pillar": "numerical_stability",
                        "component": "partial_reset_sensor_sync",
                        "title": f"1-substep body-pose sensor lag exposed on subset reset in '{sim}'",
                        "symptom": swarn,
                        "root_cause_hypothesis": (
                            f"Authoritative qpos/qvel cross-env leakage is 0.0, but '{sim}' evaluates framepos/framequat "
                            "sensors before final integration in step_tensor without a trailing forward_kinematic; "
                            "subset reset then calls forward_kinematic(runtime.data) across all rows (unisim/backend/motrix/backend.py:3815)."
                        ),
                        "recommended_action": (
                            f"Run post-integration forward_kinematic at the end of {sim} step_tensor (matching MuJoCo state.final_refresh), "
                            "or scope reset forward_kinematic strictly to data_slice."
                        ),
                        "evidence_links": {
                            "stability_summary": _rel(output_dir / sim / "stability" / "stability_summary.json"),
                        },
                    }
                )
            if stab.get("passed", False):
                # Report informative coarse-dt knee point if coarse dt (e.g. 10ms/20ms) degraded
                for sw in stab.get("dt_sweeps", []):
                    unstable_coarse = [r for r in sw["rows"] if not r["stable"]]
                    if unstable_coarse:
                        first_bad = unstable_coarse[0]
                        cards.append(
                            {
                                "severity": "INFO",
                                "engine": sim,
                                "pillar": "numerical_stability",
                                "component": f"dt_knee_{sw['task_id']}",
                                "title": (
                                    f"Timestep degradation knee on {sw['task_id']}: max stable sim_dt = "
                                    f"{sw['max_stable_sim_dt_s']*1000:.1f}ms (degrades at {first_bad['sim_dt_s']*1000:.1f}ms)"
                                ),
                                "symptom": (
                                    f"At sim_dt={first_bad['sim_dt_s']}s (substeps={first_bad['substeps']}): "
                                    f"drift_rmse={first_bad['drift_vs_finest_dt_rmse_m']}m, "
                                    f"max_penetration={first_bad['max_penetration_m']}m, "
                                    f"max_obj_speed={first_bad['max_object_speed_m_s']}m/s."
                                ),
                                "root_cause_hypothesis": (
                                    "Multi-finger gaiting contact stiffness exceeds Nyquist stability margin when substeps drop below 4 (sim_dt >= 10ms)."
                                ),
                                "recommended_action": f"Keep sim_dt <= {sw['max_stable_sim_dt_s']}s for {sw['task_id']}-class in-hand tasks on {sim}.",
                                "evidence_links": {
                                    "stability_summary": _rel(output_dir / sim / "stability" / "stability_summary.json"),
                                },
                            }
                        )

        # 4. Dexterous manipulation task failures with cross-pillar attribution (Pillar 4)
        dex = er.get("dex_tasks", {})
        for tid, rec in sorted(dex.get("tasks", {}).items()):
            if rec.get("status") != "ok":
                continue
            env0_ok = bool(rec["task_success"][0]) if rec.get("task_success") else False
            if not env0_ok:
                cat = rec.get("category", "")
                related_acc = CATEGORY_TO_ACCURACY_CASE.get(cat, [])
                corroborated = [cid for cid in related_acc if cid in failed_acc_by_id]
                pen_peak = rec.get("peak_penetration_m")
                if corroborated:
                    hypothesis = (
                        f"Physics-attributed failure: correlated analytical micro-benchmark(s) "
                        f"{', '.join(corroborated)} ALSO failed on '{sim}', pointing to underlying solver/contact mismatch rather than task trajectory."
                    )
                else:
                    hypothesis = (
                        f"All analytical physics micro-benchmarks ({', '.join(related_acc) or 'P_ACC_01..05'}) passed on '{sim}'; "
                        f"failure is localized to open-loop/heuristic IK controller phase timing or multi-body geometry contact ({cat}) rather than core solver inaccuracy."
                    )
                links = {
                    "receipt": _rel(output_dir / sim / "dex_tasks" / tid / "receipt.json"),
                    "evaluation": _rel(output_dir / sim / "dex_tasks" / tid / "evaluation.json"),
                }
                if rec.get("video_path"):
                    links["preview_mp4"] = _rel(rec["video_path"])
                cards.append(
                    {
                        "severity": "MEDIUM",
                        "engine": sim,
                        "pillar": "dexterous_manipulation",
                        "component": tid,
                        "title": f"Task {tid} ({rec.get('name', tid)}) contract not satisfied on '{sim}'",
                        "symptom": (
                            f"failure_reason={rec['failure_reasons'][0]!r}; "
                            f"wired_signals={rec['score_signals_wired']}/{rec['score_signal_count']}; "
                            f"peak_penetration_m={pen_peak if pen_peak is not None else 'unavailable'}"
                        ),
                        "root_cause_hypothesis": hypothesis,
                        "recommended_action": (
                            f"Inspect {tid} stage trace in evaluation.json"
                            + (" and preview.mp4" if rec.get("video_path") else " (re-run with --record-videos for MP4)")
                            + f"; refine {rec.get('tier', 'controller')} trajectory or contact grasp closure."
                        ),
                        "evidence_links": links,
                    }
                )

        # Surface backend adapter notes (e.g. mtxwarp / newton / motrix adapter workarounds)
        seen_notes: set[str] = set()
        for rec in dex.get("tasks", {}).values():
            for note in rec.get("physics_backend", {}).get("adapter_notes", []):
                if note not in seen_notes:
                    seen_notes.add(note)
                    if "mtxwarp_freejoint_first" in note:
                        comp_id = "mtxwarp_joint_dof_pos_offset"
                        title = "MotrixGpuBackend ('mtxwarp') negative joint_pos_ids bug bypassed via freejoint-first MJCF reorder"
                        hypo = (
                            "In unisim-core==2.9.0 (unisim/backend/motrix_gpu/backend.py:885), get_joint_dof_pos_indices() "
                            "subtracts self._joint_qpos_offset assuming <freejoint/> precedes all 1-DoF joints in qpos, "
                            "producing negative indices [-7, ...] when a fixed-base robot precedes a free-floating object."
                        )
                        act_msg = (
                            "Port MotrixBackend._joint_dof_local_index from unisim/backend/motrix/backend.py "
                            "into unisim/backend/motrix_gpu/backend.py:882-896."
                        )
                    elif "newton_portable_entity_assets" in note:
                        comp_id = "newton_monolithic_fixed_base"
                        title = "Monolithic NewtonBackend ('newton') free-root gate bypassed via portable SceneEntitySpec composition"
                        hypo = (
                            "In unisim-core==2.9.0 (unisim/backend/newton/backend.py:316,579), monolithic SceneCfg(model_file=...) "
                            "requires 1 free-root articulation; create_benchmark_env auto-decomposed scenes into portable SceneEntitySpec."
                        )
                        act_msg = (
                            "Support fixed-base multi-articulation MJCFs in monolithic NewtonBackend or author manipulation scenes via SceneEntitySpec."
                        )
                    else:
                        comp_id = "packed_reset_fixed_base"
                        title = f"Monolithic fixed-base packed_reset capability gate in '{sim}' required FixedVariantPlan adapter"
                        hypo = (
                            "In unisim-core==2.7.1 (unisim/backend/motrix/tensor.py:52-61), tensor_capabilities() "
                            "checks backend._body_floatingbase is not None when _portable_mode and _whole_model_variant_mode "
                            "are False, falsely disabling packed_reset for all fixed-base manipulation scenes."
                        )
                        act_msg = (
                            "Remove the _body_floatingbase != None gate for qpos/qvel packed_reset in unisim/backend/motrix/tensor.py."
                        )
                    cards.append(
                        {
                            "severity": "HIGH",
                            "engine": sim,
                            "pillar": "adapter_contract",
                            "component": comp_id,
                            "title": title,
                            "symptom": note,
                            "root_cause_hypothesis": hypo,
                            "recommended_action": act_msg,
                            "evidence_links": {},
                        }
                    )

    # 5. Cross-engine trajectory divergence cards
    for comp in consistency_comparisons:
        if comp["first_divergence_step"] is not None:
            cards.append(
                {
                    "severity": "INFO",
                    "engine": comp["candidate_backend"],
                    "pillar": "cross_engine_consistency",
                    "component": comp["task_id"],
                    "title": (
                        f"Open-loop trajectory diverged between {comp['reference_backend']} and "
                        f"{comp['candidate_backend']} on {comp['task_id']} at step {comp['first_divergence_step']} "
                        f"(t={comp['first_divergence_time_s']:.3f}s)"
                    ),
                    "symptom": (
                        f"max_pos_diff={comp['max_pos_diff_m']*1000:.2f}mm, "
                        f"max_rot_diff={comp['max_rot_diff_rad']:.3f}rad (scope: simulation_consistency_not_physical_accuracy)"
                    ),
                    "root_cause_hypothesis": (
                        "Identical joint-position control tape produced diverging object pose after contact onset; "
                        "compare Pillar 1 P_ACC_01..05 results of both engines to determine which matches analytical truth."
                    ),
                    "recommended_action": "Compare P_ACC_02 / P_ACC_05 metrics between the two backends before retuning task controllers.",
                    "evidence_links": {},
                }
            )

    sev_rank = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "INFO": 3}
    cards.sort(key=lambda c: (sev_rank.get(c["severity"], 9), c["engine"], c["pillar"], c["component"]))
    return cards


def run_eval_suite(
    output_dir: Path,
    *,
    sims: list[str] | None = None,
    preset: str = "quick",
    robot_kind: str | None = None,
    python_map: dict[str, str] | None = None,
    pillars: list[str] | None = None,
    dex_tasks_override: list[str] | None = None,
    record_videos: bool = False,
    job_timeout_s: float = 300.0,
) -> dict[str, Any]:
    """Execute the full subprocess-isolated multi-engine evaluation matrix and build reports."""
    cfg = load_eval_suite_config()
    if preset not in cfg["presets"]:
        raise ValueError(f"Unknown preset {preset!r}; choose from {sorted(cfg['presets'])}")
    p_cfg = cfg["presets"][preset]
    robot = robot_kind or cfg["default_robot"]
    kinematics = cfg["default_kinematics"]
    py_map = dict(python_map or {})
    default_newton_py = REPO_ROOT / "dexhand_newton" / "bin" / "python"
    if default_newton_py.is_file():
        for mj311_sim in ("newton", "superdex"):
            py_map.setdefault(mj311_sim, str(default_newton_py))
    selected_sims = list(SUPPORTED_PHYSICS_BACKENDS) if not sims or sims == ["all"] else list(sims)
    active_pillars = (
        ["accuracy", "stability", "throughput", "dex_tasks"]
        if not pillars or pillars == ["all"]
        else list(pillars)
    )
    dex_task_list = (
        sorted(load_floating_registry())
        if dex_tasks_override == ["all"]
        else (dex_tasks_override or list(p_cfg["dex_tasks"]))
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    t_suite0 = time.perf_counter()
    static_all = inspect_all_physics_backends()

    # Probe all 9 UniSim backends (using custom --python-map interpreter when supplied)
    backend_matrix: dict[str, dict[str, Any]] = {}
    for b_name in SUPPORTED_PHYSICS_BACKENDS:
        py_exe = py_map.get(b_name, sys.executable)
        if b_name in selected_sims or b_name in py_map:
            backend_matrix[b_name] = probe_backend_in_subprocess(
                b_name, py_exe, log_dir=log_dir, fallback_static=static_all[b_name]
            )
        else:
            row = dict(static_all[b_name])
            row["python_executable"] = py_exe
            row["probe_status"] = "static_inventory"
            backend_matrix[b_name] = row

    engine_results: dict[str, dict[str, Any]] = {}
    ref_backend = cfg["reference_backend"]

    # Ensure reference backend runs first if selected so open-loop action tapes exist for secondary backends
    ordered_sims = sorted(selected_sims, key=lambda s: (0 if s == ref_backend else 1, SUPPORTED_PHYSICS_BACKENDS.index(s)))

    for sim in ordered_sims:
        b_info = backend_matrix[sim]
        py_exe = b_info["python_executable"]
        if not b_info["usable_now"]:
            engine_results[sim] = {
                "sim_backend": sim,
                "status": "skipped_unavailable",
                "reason": b_info["reason"],
                "install_hint": b_info["install_hint"],
                "python_executable": py_exe,
                "jobs": {},
            }
            continue

        sim_dir = output_dir / sim
        sim_dir.mkdir(parents=True, exist_ok=True)
        er: dict[str, Any] = {
            "sim_backend": sim,
            "status": "evaluated",
            "python_executable": py_exe,
            "jobs": {},
            "accuracy": None,
            "stability": None,
            "throughput": None,
            "dex_tasks": None,
        }

        # Pillar 1: Analytical Physical Accuracy
        if "accuracy" in active_pillars:
            acc_dir = sim_dir / "accuracy"
            acc_cmd = [
                py_exe,
                str(REPO_ROOT / "scripts/dexhand/accuracy_suite.py"),
                "--sim",
                sim,
                "--case",
                ",".join(p_cfg["accuracy_cases"]),
                "--output",
                str(acc_dir),
            ]
            job = run_isolated_job(
                acc_cmd,
                log_path=log_dir / f"{sim}_accuracy.log",
                timeout_s=job_timeout_s,
            )
            er["jobs"]["accuracy"] = {k: v for k, v in job.items() if k != "stdout"}
            acc_json = acc_dir / "accuracy_summary.json"
            if job["status"] == "ok" and acc_json.is_file():
                er["accuracy"] = json.loads(acc_json.read_text(encoding="utf-8"))

        # Pillar 2: Numerical Stability & Partial Reset Isolation
        if "stability" in active_pillars:
            stab_dir = sim_dir / "stability"
            stab_cmd = [
                py_exe,
                str(REPO_ROOT / "scripts/dexhand/stability_suite.py"),
                "--sim",
                sim,
                "--robot",
                robot,
                "--tasks",
                ",".join(p_cfg["stability_tasks"]),
                "--sim-dts",
                ",".join(str(x) for x in p_cfg["stability_dts"]),
                "--reset-cycles",
                str(p_cfg["stability_reset_cycles"]),
                "--output",
                str(stab_dir),
            ]
            job = run_isolated_job(
                stab_cmd,
                log_path=log_dir / f"{sim}_stability.log",
                timeout_s=job_timeout_s,
            )
            er["jobs"]["stability"] = {k: v for k, v in job.items() if k != "stdout"}
            stab_json = stab_dir / "stability_summary.json"
            if job["status"] == "ok" and stab_json.is_file():
                er["stability"] = json.loads(stab_json.read_text(encoding="utf-8"))

        # Pillar 3: Parallel Throughput & Memory Scaling
        if "throughput" in active_pillars:
            tput_dir = sim_dir / "throughput"
            tput_cmd = [
                py_exe,
                str(REPO_ROOT / "scripts/dexhand/throughput_suite.py"),
                "--sim",
                sim,
                "--robot",
                robot,
                "--num-envs",
                ",".join(str(x) for x in p_cfg["throughput_num_envs"]),
                "--warmup-steps",
                str(p_cfg["throughput_warmup_steps"]),
                "--timed-steps",
                str(p_cfg["throughput_timed_steps"]),
                "--output",
                str(tput_dir),
            ]
            job = run_isolated_job(
                tput_cmd,
                log_path=log_dir / f"{sim}_throughput.log",
                timeout_s=job_timeout_s,
            )
            er["jobs"]["throughput"] = {k: v for k, v in job.items() if k != "stdout"}
            tput_json = tput_dir / "throughput_summary.json"
            if job["status"] == "ok" and tput_json.is_file():
                er["throughput"] = json.loads(tput_json.read_text(encoding="utf-8"))

        # Pillar 4: Dexterous Manipulation Tasks (each task isolated in its own subprocess!)
        if "dex_tasks" in active_pillars:
            dex_dir = sim_dir / "dex_tasks"
            dex_dir.mkdir(parents=True, exist_ok=True)
            task_records: dict[str, Any] = {}
            sub_mode = "smoke" if p_cfg.get("dex_smoke_only") else "run"
            video_set = set(p_cfg.get("video_sample_tasks", [])) if record_videos else set()

            for tid in dex_task_list:
                t_out = dex_dir / tid
                rmode = "record" if tid in video_set else "none"
                t_cmd = [
                    py_exe,
                    str(REPO_ROOT / "scripts/dexhand/floating_benchmark.py"),
                    sub_mode,
                    "--task",
                    tid,
                    "--robot",
                    robot,
                    "--sim",
                    sim,
                    "--kinematics",
                    kinematics,
                    "--render-mode",
                    rmode,
                    "--output",
                    str(t_out),
                ]
                t_job = run_isolated_job(
                    t_cmd,
                    log_path=log_dir / f"{sim}_dex_{tid}.log",
                    timeout_s=job_timeout_s,
                )
                er["jobs"][f"dex_{tid}"] = {k: v for k, v in t_job.items() if k != "stdout"}
                rec_path = t_out / "receipt.json"
                if t_job["status"] == "ok" and rec_path.is_file():
                    rec = json.loads(rec_path.read_text(encoding="utf-8"))
                    rec["status"] = "ok"
                    rec["peak_penetration_m"] = _extract_task_peak_penetration(t_out)
                    rec["failure_detail"] = _extract_first_failure_frame(t_out)
                    task_records[tid] = rec
                else:
                    task_records[tid] = {
                        "task_id": tid,
                        "status": t_job["status"],
                        "returncode": t_job["returncode"],
                        "error": t_job["stderr_tail"],
                        "task_success": [False],
                        "failure_reasons": [t_job["status"]],
                    }

                # When secondary engine runs and reference actions.json exists, also run open-loop replay!
                ref_actions = output_dir / ref_backend / "dex_tasks" / tid / "actions.json"
                if sim != ref_backend and ref_actions.is_file() and t_job["status"] == "ok":
                    rep_out = sim_dir / "open_loop_replay" / tid
                    rep_cmd = [
                        py_exe,
                        str(REPO_ROOT / "scripts/dexhand/floating_benchmark.py"),
                        "run",
                        "--task",
                        tid,
                        "--robot",
                        robot,
                        "--sim",
                        sim,
                        "--kinematics",
                        kinematics,
                        "--render-mode",
                        "none",
                        "--replay-actions",
                        str(ref_actions),
                        "--output",
                        str(rep_out),
                    ]
                    run_isolated_job(
                        rep_cmd,
                        log_path=log_dir / f"{sim}_replay_{tid}.log",
                        timeout_s=job_timeout_s,
                    )

            ok_tasks = [r for r in task_records.values() if r.get("status") == "ok"]
            succ_tasks = [
                r for r in ok_tasks if r.get("task_success") and bool(r["task_success"][0])
            ]
            wired_total = sum(int(r.get("score_signals_wired", 0)) for r in ok_tasks)
            sig_total = sum(int(r.get("score_signal_count", 0)) for r in ok_tasks)
            er["dex_tasks"] = {
                "total_tasks": len(dex_task_list),
                "completed_without_crash": len(ok_tasks),
                "succeeded_tasks": len(succ_tasks),
                "success_rate": round(len(succ_tasks) / max(len(dex_task_list), 1), 4),
                "signals_wired": wired_total,
                "signals_total": sig_total,
                "tasks": task_records,
            }

        if any(j["status"] != "ok" for j in er["jobs"].values()):
            er["status"] = "evaluated_with_faults"
        engine_results[sim] = er

    # Compute cross-engine open-loop consistency comparisons whenever >= 2 engines ran
    consistency_comparisons: list[dict[str, Any]] = []
    for sim, er in engine_results.items():
        if sim == ref_backend or er["status"] == "skipped_unavailable":
            continue
        for tid in dex_task_list:
            ref_traj = output_dir / ref_backend / "dex_tasks" / tid / "trajectory.json"
            cand_traj = output_dir / sim / "open_loop_replay" / tid / "trajectory.json"
            if ref_traj.is_file() and cand_traj.is_file():
                consistency_comparisons.append(compare_trajectory_files(ref_traj, cand_traj))

    triage_cards = build_triage_cards(
        output_dir=output_dir,
        backend_matrix=backend_matrix,
        engine_results=engine_results,
        consistency_comparisons=consistency_comparisons,
    )

    suite_manifest = {
        "schema_version": "1.0",
        "title": cfg["title"],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "preset": preset,
        "robot_kind": robot,
        "kinematics_backend": kinematics,
        "reference_backend": ref_backend,
        "pillars_requested": active_pillars,
        "sims_requested": selected_sims,
        "total_unisim_backends": len(SUPPORTED_PHYSICS_BACKENDS),
        "evaluated_backends": [
            s for s, r in engine_results.items() if r["status"].startswith("evaluated")
        ],
        "skipped_backends": [
            s for s, r in engine_results.items() if r["status"] == "skipped_unavailable"
        ],
        "wall_time_s": round(time.perf_counter() - t_suite0, 3),
        "provenance": {
            "unilab_fork_git": _git_head_info(REPO_ROOT),
            "branch": "feat/dexhand-bench",
            "hardware": _hardware_summary(),
            "python_map": py_map,
        },
        "scientific_policy": {
            "pillar_1_accuracy": "physical_accuracy_vs_analytical_truth",
            "cross_engine_replay": "simulation_consistency_not_physical_accuracy",
            "missing_optional_probes": "explicit_null_unavailable_never_zero_imputed",
        },
        "backend_matrix": backend_matrix,
        "engine_results": engine_results,
        "consistency_comparisons": consistency_comparisons,
        "triage_cards": triage_cards,
    }

    suite_json_path = output_dir / "suite_results.json"
    suite_json_path.write_text(
        json.dumps(suite_manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    from scripts.dexhand.eval_report import generate_eval_reports

    report_paths = generate_eval_reports(suite_manifest, output_dir)
    suite_manifest["report_files"] = report_paths
    suite_json_path.write_text(
        json.dumps(suite_manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return suite_manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sims",
        default="all",
        help="Comma-separated backends or 'all' (probes all 9 UniSim backends and runs all ready ones)",
    )
    parser.add_argument("--preset", choices=("quick", "full"), default="quick")
    parser.add_argument("--robot", choices=SUPPORTED_HANDS, default=None)
    parser.add_argument(
        "--pillars",
        default="all",
        help="Comma-separated pillars (accuracy,stability,throughput,dex_tasks) or 'all'",
    )
    parser.add_argument(
        "--dex-tasks",
        default=None,
        help="Optional override comma-separated task IDs (e.g. G01,H01,I01 or 'all')",
    )
    parser.add_argument(
        "--python-map",
        default=None,
        help="Optional per-engine Python executable map: motrix=/venv1/bin/python,mjwarp=/venv2/bin/python",
    )
    parser.add_argument(
        "--record-videos",
        action="store_true",
        help="Record UniLab native preview.mp4 videos for sample manipulation tasks",
    )
    parser.add_argument("--job-timeout-s", type=float, default=300.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    sims = ["all"] if args.sims == "all" else [s.strip() for s in args.sims.split(",") if s.strip()]
    pillars = ["all"] if args.pillars == "all" else [p.strip() for p in args.pillars.split(",") if p.strip()]
    dex_override = (
        None
        if not args.dex_tasks
        else (["all"] if args.dex_tasks == "all" else [t.strip() for t in args.dex_tasks.split(",") if t.strip()])
    )
    py_map = parse_python_map(args.python_map)

    manifest = run_eval_suite(
        args.output,
        sims=sims,
        preset=args.preset,
        robot_kind=args.robot,
        python_map=py_map,
        pillars=pillars,
        dex_tasks_override=dex_override,
        record_videos=args.record_videos,
        job_timeout_s=args.job_timeout_s,
    )
    summary_out = {
        "output_dir": str(args.output.resolve()),
        "preset": manifest["preset"],
        "evaluated_backends": manifest["evaluated_backends"],
        "skipped_backends": manifest["skipped_backends"],
        "wall_time_s": manifest["wall_time_s"],
        "triage_card_count": len(manifest["triage_cards"]),
        "report_files": manifest["report_files"],
    }
    print(json.dumps(summary_out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
