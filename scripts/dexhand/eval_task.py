"""Config-driven single-task launcher and multi-backend head-to-head evaluator.

Loads ``src/unilab/conf/dexhand/task_eval.yaml`` (or a custom ``--config`` YAML)
and accepts optional ``key=value`` overrides on the command line so users can:
1. Launch any single dexterous manipulation task in ``interactive``, ``record``,
   or ``none`` mode on a chosen physics & kinematics backend.
2. Compare multiple physics backends side-by-side on the exact same task (both
   closed-loop controller execution and open-loop reference action-tape replay),
   automatically routing ``newton`` / ``superdex`` to ``dexhand_newton`` when
   present.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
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
from scripts.dexhand.physics_backend import SUPPORTED_PHYSICS_BACKENDS
from unilab.tasks.dexhand import (
    DEXHAND_CONF_ROOT,
    compare_trajectory_files,
    get_floating_task_spec,
    load_floating_registry,
)

DEFAULT_TASK_EVAL_CONFIG: Path = DEXHAND_CONF_ROOT / "task_eval.yaml"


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


def _render_comparison_markdown(summary: dict[str, Any], out_dir: Path) -> str:
    task_id = summary["task"]
    task_name = summary["task_name"]
    lines = [
        f"# Single-Task Multi-Backend Comparison Report — `{task_id}` ({task_name})",
        "",
        f"- **Generated (UTC)**: `{summary['generated_at_utc']}`",
        f"- **Config File**: `{summary['config_path']}`",
        f"- **Task**: `{task_id}` (`{summary['category']}`) | **Hand**: `{summary['robot']}` | **Kinematics**: `{summary['kinematics']}`",
        f"- **Reference Backend**: `{summary['reference_backend']}` | **Render Mode**: `{summary['render_mode']}` | **Envs**: `{summary['num_envs']}`",
        "",
        "> **Attribution Contract**: Closed-loop runs measure end-to-end task execution under the configured IK/phase controller on each backend. Open-loop replay runs feed the exact joint-position control tape recorded on the reference backend and report `simulation_consistency_not_physical_accuracy`.",
        "",
        "## 1. Closed-Loop Task Execution Across Physics Backends",
        "",
        "| Backend | Status | Contract Success | Mean Step (ms) | Peak Penetration | Key Task Metrics | Video / Diagnostic |",
        "|---|---|---|---|---|---|---|",
    ]

    for sim, rec in summary["closed_loop"].items():
        if rec["status"] != "ok":
            err_line = (rec.get("error") or "failed").strip().splitlines()[-1]
            lines.append(f"| `{sim}` | **ERROR** | - | - | - | - | `{err_line[:140]}` |")
            continue
        r = rec["receipt"]
        ev0 = rec["evaluation_env0"]
        ok = bool(r["task_success"][0]) if r.get("task_success") else False
        verdict = "**PASS**" if ok else f"**FAIL** (`{r['failure_reasons'][0]}`)"
        step_ms = _fmt_num(r.get("mean_step_time_ms"), scale=1.0, digits=3, unit=" ms")
        pen = _fmt_num(rec.get("peak_penetration_m"), scale=1000.0, digits=2, unit=" mm")
        m_items = [
            f"{k}={_fmt_num(v, digits=4)}" for k, v in (ev0.get("metrics") or {}).items()
        ]
        metrics_txt = ", ".join(m_items) if m_items else "-"
        vid_rel = (
            Path(r["video_path"]).resolve().relative_to(out_dir.resolve()).as_posix()
            if r.get("video_path") and Path(r["video_path"]).is_file()
            else None
        )
        vid_txt = f"[preview.mp4]({vid_rel})" if vid_rel else "-"
        notes = r.get("physics_backend", {}).get("adapter_notes") or []
        if notes:
            vid_txt = f"{vid_txt} ({notes[0].split(':')[0]})" if vid_txt != "-" else notes[0].split(":")[0]
        lines.append(
            f"| `{sim}` | **OK** | {verdict} | `{step_ms}` | `{pen}` | `{metrics_txt}` | {vid_txt} |"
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

    lines.append("")
    return "\n".join(lines)


def run_task_eval_from_config(
    cfg_dict: dict[str, Any],
    *,
    config_path: Path,
    python_map: dict[str, str] | None = None,
    report_only: bool = False,
) -> dict[str, Any]:
    """Execute single-backend or multi-backend task evaluation from a resolved config dictionary."""
    known_tasks = load_floating_registry()
    task_id = str(cfg_dict["task"])
    if task_id not in known_tasks:
        raise ValueError(f"Unknown task {task_id!r}; expected one of {sorted(known_tasks)}")
    robot = str(cfg_dict.get("robot", "sharpa"))
    if robot not in SUPPORTED_HANDS:
        raise ValueError(f"Unknown robot {robot!r}; expected one of {SUPPORTED_HANDS}")
    kinematics = str(cfg_dict.get("kinematics", "mujoco_dls"))
    if kinematics not in available_kinematics_backends():
        raise ValueError(f"Unavailable kinematics {kinematics!r}")
    render_mode = str(cfg_dict.get("render_mode", "record"))
    if render_mode not in SUPPORTED_RENDER_MODES:
        raise ValueError(f"Unsupported render_mode {render_mode!r}; expected {SUPPORTED_RENDER_MODES}")

    raw_backends = list(cfg_dict.get("backends") or [])
    target_sims = [str(s) for s in raw_backends] if raw_backends else [str(cfg_dict.get("sim", "mujoco"))]
    for s in target_sims:
        if s not in SUPPORTED_PHYSICS_BACKENDS:
            raise ValueError(f"Unsupported backend {s!r}; expected {SUPPORTED_PHYSICS_BACKENDS}")

    py_map = _resolve_python_map(python_map)
    num_envs = max(2, int(cfg_dict.get("num_envs", 2)))
    warmup_steps = int(cfg_dict.get("warmup_steps", 8))
    steps = cfg_dict.get("steps")
    timeout_s = float(cfg_dict.get("job_timeout_s", 240.0))

    # Interactive desktop viewer runs directly on a single backend
    if render_mode == "interactive" and len(target_sims) == 1:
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
        ]
        if steps is not None:
            cmd.extend(["--steps", str(int(steps))])
        ret = subprocess.call(cmd)
        if ret != 0:
            raise SystemExit(ret)
        return {"mode": "interactive", "task": task_id, "sim": sim, "returncode": 0}

    if render_mode == "interactive" and len(target_sims) > 1:
        raise ValueError("render_mode='interactive' supports a single backend; use 'record' or 'none' for multi-backend comparison.")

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
        sim_out = out_dir / sim / "closed_loop"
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
                render_mode,
                "--num-envs",
                str(num_envs),
                "--warmup-steps",
                str(warmup_steps),
                "--output",
                str(sim_out),
            ]
            if steps is not None:
                cmd.extend(["--steps", str(int(steps))])
            job = run_isolated_job(
                cmd,
                log_path=log_dir / f"{sim}_closed_loop.log",
                timeout_s=timeout_s,
            )
        if job["status"] == "ok" and rec_file.is_file() and eval_file.is_file():
            closed_loop[sim] = {
                "status": "ok",
                "receipt": json.loads(rec_file.read_text(encoding="utf-8")),
                "evaluation_env0": json.loads(eval_file.read_text(encoding="utf-8"))[0],
                "peak_penetration_m": _extract_peak_penetration_m(phys_file),
            }
        else:
            closed_loop[sim] = {
                "status": job["status"],
                "returncode": job["returncode"],
                "error": job["stderr_tail"],
                "log_path": job["log_path"],
            }

    open_loop_consistency: list[dict[str, Any]] = []
    replay_enabled = bool(cfg_dict.get("replay_reference_actions", True))
    ref_actions = out_dir / ref_sim / "closed_loop" / "actions.json"
    ref_traj = out_dir / ref_sim / "closed_loop" / "trajectory.json"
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
                    "--output",
                    str(rep_out),
                ]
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

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path),
        "task": task_id,
        "task_name": contract.get("zh_name") or contract.get("name") or bench_spec.get("name", task_id),
        "category": contract.get("category") or bench_spec.get("category", ""),
        "robot": robot,
        "kinematics": kinematics,
        "backends": ordered_sims,
        "reference_backend": ref_sim,
        "render_mode": render_mode,
        "num_envs": num_envs,
        "output_dir": str(out_dir),
        "closed_loop": closed_loop,
        "open_loop_consistency": open_loop_consistency,
    }
    summary_path = out_dir / "comparison_summary.json"
    md_path = out_dir / "comparison_report.md"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(_render_comparison_markdown(summary, out_dir), encoding="utf-8")
    summary["report_markdown"] = str(md_path)
    summary["summary_json"] = str(summary_path)
    return summary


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
        help="Optional key=value overrides (e.g. task=G01 sim=mjwarp backends=[mujoco,motrix,mjwarp])",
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
                "task": res.get("task"),
                "backends": res.get("backends", [res.get("sim")]),
                "output_dir": res.get("output_dir"),
                "report_markdown": res.get("report_markdown"),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
