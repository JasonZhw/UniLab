"""Automated Markdown & self-contained HTML comparison & root-cause report builder.

Consumes ``suite_results.json`` produced by ``eval_suite.py`` and generates:
- ``report.md``: Git / PR / CI friendly Markdown comparison & diagnostic report
- ``report.html``: Zero-CDN offline interactive HTML dashboard with 10-engine
  traffic-light readiness matrix, 4-pillar scorecards, inline SVG throughput &
  ``sim_dt`` degradation charts, embedded native MP4 previews, and prioritized
  Root-Cause Issue Triage Cards.
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def _esc(val: Any) -> str:
    return html.escape(str(val))


def _fmt_opt(val: Any, unit: str = "", scale: float = 1.0, digits: int = 3) -> str:
    if val is None:
        return "N/A (unavailable)"
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return f"{val * scale:.{digits}f}{unit}"
    return str(val)


def render_markdown_report(manifest: dict[str, Any]) -> str:
    prov = manifest.get("provenance", {})
    hw = prov.get("hardware", {})
    git_main = prov.get("unilab_fork_git") or prov.get("dexhand_bench_git", {})
    total_b = manifest.get("total_unisim_backends", 10)
    b_matrix = manifest.get("backend_matrix", {})
    e_results = manifest.get("engine_results", {})
    evaluated = manifest.get("evaluated_backends", [])
    cards = manifest.get("triage_cards", [])

    lines: list[str] = [
        f"# {manifest.get('title', 'UniSim Multi-Engine Evaluation Report')}",
        "",
        f"- **Generated (UTC)**: `{manifest.get('generated_at_utc')}` | **Wall Time**: `{manifest.get('wall_time_s')} s`",
        f"- **Preset**: `{manifest.get('preset')}` | **Floating Hand**: `{manifest.get('robot_kind')}` | **IK Solver**: `{manifest.get('kinematics_backend')}`",
        f"- **Git Provenance**: `UniLab@{git_main.get('commit')}` (`branch={prov.get('branch', 'feat/dexhand-bench')}`, `dirty={git_main.get('dirty')}`)",
        f"- **Hardware**: `{hw.get('platform')}` | GPU: `{hw.get('gpu_nvidia_smi') or 'N/A'}`",
        f"- **Engine Coverage**: `{len(evaluated)} / {total_b}` active evaluated (`{', '.join(evaluated) or 'none'}`), all {total_b} UniLab/UniSim backends inventoried.",
        "",
        "> **Scientific Attribution Policy**: Pillar 1 (`P_ACC_01`–`P_ACC_05`) evaluates `physical_accuracy_vs_analytical_truth` against closed-form analytical equations. Cross-engine replay comparisons evaluate `simulation_consistency_not_physical_accuracy`. Unsupported optional contact probes are reported as `N/A (unavailable)` and never zero-imputed.",
        "",
        f"## 1. UniSim {total_b}-Engine Readiness & Static Adapter Capability Matrix",
        "",
        "| Engine | Status | Execution | Data Plane | Devices | MJCF | Pos Act | Self Coll | Contact Query | Selected Reset | Reason / Setup Hint |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]

    for sim, info in b_matrix.items():
        er = e_results.get(sim)
        if er and er["status"] == "evaluated":
            st_badge = "ACTIVE (OK)"
        elif er and er["status"] == "evaluated_with_faults":
            st_badge = "ACTIVE (FAULTS)"
        elif info.get("usable_now"):
            st_badge = "READY (NOT SELECTED)"
        else:
            st_badge = "SKIPPED (UNINSTALLED)"
        caps = info.get("adapter_capabilities", {})
        hint = "Evaluated" if st_badge.startswith("ACTIVE") else f"{info.get('reason')} — `{info.get('install_hint')}`"
        lines.append(
            f"| `{sim}` | **{st_badge}** | `{info.get('execution')}` | `{info.get('data_plane')}` | "
            f"`{','.join(info.get('torch_devices', []))}` | `{caps.get('asset.mjcf', '?')}` | "
            f"`{caps.get('actuator.position', '?')}` | `{caps.get('collision.self', '?')}` | "
            f"`{caps.get('contact.query', '?')}` | `{caps.get('tensor.selected_reset', '?')}` | {hint} |"
        )

    # Pillar 1
    lines.extend(["", "## 2. Pillar 1 — Analytical Ground-Truth Physical Accuracy (`P_ACC_01`–`P_ACC_05`)", ""])
    acc_engines = [s for s in evaluated if e_results.get(s, {}).get("accuracy")]
    if not acc_engines:
        lines.append("_Pillar 1 not executed in this run._")
    else:
        lines.append("| Engine | Pass Rate | P_ACC_01 Ramp (eff μ / RMSE) | P_ACC_02 Pinch (Pullout Err / Hold Slip) | P_ACC_03 Contact (δ_eq / Freefall RMSE) | P_ACC_04 Hinge (ODE RMSE / Deadband Err) | P_ACC_05 Peg (1.0mm / 0.2mm Depth) |")
        lines.append("|---|---|---|---|---|---|---|")
        for sim in acc_engines:
            acc = e_results[sim]["accuracy"]
            by_id = {c["id"]: c for c in acc["cases"]}
            c1 = by_id.get("P_ACC_01", {}).get("metrics", {})
            c2 = by_id.get("P_ACC_02", {}).get("metrics", {})
            c3 = by_id.get("P_ACC_03", {}).get("metrics", {})
            c4 = by_id.get("P_ACC_04", {}).get("metrics", {})
            c5 = by_id.get("P_ACC_05", {}).get("metrics", {})
            b = lambda cid: "PASS" if by_id.get(cid, {}).get("passed") else "FAIL"
            lines.append(
                f"| `{sim}` | **{acc['passed_cases']}/{acc['total_cases']}** | "
                f"{b('P_ACC_01')}: μ={c1.get('effective_mu_sim')} ({_fmt_opt(c1.get('slide_trajectory_rmse_m'), 'mm', 1000, 2)}) | "
                f"{b('P_ACC_02')}: {_fmt_opt(c2.get('pullout_force_rel_error'), '%', 100, 2)} / {_fmt_opt(c2.get('light_mass_post_clamp_slip_m'), 'mm', 1000, 2)} | "
                f"{b('P_ACC_03')}: {_fmt_opt(c3.get('heavy_load_static_penetration_m'), 'mm', 1000, 3)} / {_fmt_opt(c3.get('freefall_trajectory_rmse_m'), 'mm', 1000, 2)} | "
                f"{b('P_ACC_04')}: {c4.get('viscous_step_ode_rmse_rad')} rad / {c4.get('super_deadband_abs_error_rad')} rad | "
                f"{b('P_ACC_05')}: {_fmt_opt(c5.get('clearance_1mm_insertion_depth_m'), 'mm', 1000, 1)} / {_fmt_opt(c5.get('clearance_0p2mm_insertion_depth_m'), 'mm', 1000, 1)} |"
            )

    # Pillar 2
    lines.extend(["", "## 3. Pillar 2 — Numerical Stability (`sim_dt` Degradation & Partial-Reset Isolation)", ""])
    stab_engines = [s for s in evaluated if e_results.get(s, {}).get("stability")]
    if not stab_engines:
        lines.append("_Pillar 2 not executed in this run._")
    else:
        lines.append("| Engine | Task | Fixed ctrl_dt | sim_dt | Substeps | Stable | NaN/Inf | Explosions | Max Penetration | Pose Jitter RMS | Drift vs Finest dt |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for sim in stab_engines:
            stab = e_results[sim]["stability"]
            for sw in stab.get("dt_sweeps", []):
                for r in sw["rows"]:
                    lines.append(
                        f"| `{sim}` | `{r['task_id']}` | `{r['ctrl_dt_s']}s` | `{r['sim_dt_s']}s` | `{r['substeps']}` | "
                        f"**{'YES' if r['stable'] else 'NO'}** | `{r['nan_or_inf_steps']}` | `{r['explosion_steps']}` | "
                        f"`{_fmt_opt(r['max_penetration_m'], 'mm', 1000, 2)}` | "
                        f"`{_fmt_opt(r['pose_second_diff_jitter_rms_m'], 'mm', 1000, 3)}` | "
                        f"`{_fmt_opt(r['drift_vs_finest_dt_rmse_m'], 'mm', 1000, 2)}` |"
                    )
        lines.extend(["", "### Partial-Reset Cross-Env Isolation Stress", ""])
        lines.append("| Engine | Task | Envs | Cycles | Passed | Max Restore Error | qpos/qvel Leakage | Body Sensor Lag Delta |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for sim in stab_engines:
            pr = e_results[sim]["stability"]["partial_reset_stress"]
            s_lag = pr.get("max_body_sensor_refresh_delta_abs", 0.0)
            lines.append(
                f"| `{sim}` | `{pr['task_id']}` | `{pr['num_envs']}` | `{pr['cycles']}` | "
                f"**{'PASS' if pr['passed'] else 'FAIL'}** | `{pr['max_reset_restore_error_abs']:.3e}` | "
                f"`{pr['max_cross_env_leakage_abs']:.3e}` | `{s_lag:.3e}` |"
            )

    # Pillar 3
    lines.extend(["", "## 4. Pillar 3 — Parallel Throughput & Memory Scaling (`include_render_time=False`)", ""])
    tput_engines = [s for s in evaluated if e_results.get(s, {}).get("throughput")]
    if not tput_engines:
        lines.append("_Pillar 3 not executed in this run._")
    else:
        lines.append("| Engine | Tier | Contact Regime | num_envs | Cold Start (s) | Total SPS | Per-Env FPS | P50 Step (ms) | P95 Step (ms) | Host RSS (MB) | CUDA Peak (MB) |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for sim in tput_engines:
            tput = e_results[sim]["throughput"]
            for tier in tput.get("tiers", []):
                for pt in tier["points"]:
                    lines.append(
                        f"| `{sim}` | `{pt['tier_id']}` | `{pt['contact_regime']}` | `{pt['num_envs']}` | "
                        f"`{pt['cold_start_s']}` | **{pt['total_sps']:,.1f}** | `{pt['per_env_fps']:,.1f}` | "
                        f"`{pt['p50_step_ms']}` | `{pt['p95_step_ms']}` | `{pt['host_rss_mb']}` | "
                        f"`{pt['cuda_peak_allocated_mb'] if pt['cuda_peak_allocated_mb'] is not None else 'N/A (CPU)'}` |"
                    )

    # Pillar 4
    lines.extend(["", "## 5. Pillar 4 — Floating Dexterous Hand Manipulation Tasks", ""])
    dex_engines = [s for s in evaluated if e_results.get(s, {}).get("dex_tasks")]
    if not dex_engines:
        lines.append("_Pillar 4 not executed in this run._")
    else:
        lines.append("| Engine | Task | Category | Mode | Freeze Wrist | Signals Wired | Contract Success | Mean Step (ms) | Peak Penetration | Failure Reason / Evidence |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        for sim in dex_engines:
            dex = e_results[sim]["dex_tasks"]
            for tid, rec in sorted(dex["tasks"].items()):
                if rec.get("status") != "ok":
                    lines.append(
                        f"| `{sim}` | `{tid}` | - | - | - | - | **CRASH/ERR** | - | - | `{rec.get('error')}` |"
                    )
                    continue
                emb = rec.get("embodiment", {})
                ok = bool(rec["task_success"][0])
                reason = "OK" if ok else str(rec["failure_reasons"][0])
                if rec.get("video_path"):
                    reason += f" ([MP4]({sim}/dex_tasks/{tid}/preview.mp4))"
                lines.append(
                    f"| `{sim}` | `{tid}` ({rec.get('name')}) | `{rec.get('category')}` | `{emb.get('hand_mode')}` | "
                    f"`{emb.get('freeze_wrist')}` | `{rec.get('score_signals_wired')}/{rec.get('score_signal_count')}` | "
                    f"**{'PASS' if ok else 'FAIL'}** | `{rec.get('mean_step_time_ms')}` | "
                    f"`{_fmt_opt(rec.get('peak_penetration_m'), 'mm', 1000, 2)}` | {reason} |"
                )

    # Cross-engine consistency
    comps = manifest.get("consistency_comparisons", [])
    if comps:
        lines.extend([
            "",
            "## 6. Cross-Engine Open-Loop Trajectory Consistency (`simulation_consistency_not_physical_accuracy`)",
            "",
            "| Task | Reference | Candidate | Frames | Pos RMSE | Max Pos Diff | Max Rot Diff | First Divergence |",
            "|---|---|---|---|---|---|---|---|",
        ])
        for c in comps:
            div = (
                f"step {c['first_divergence_step']} ({c['first_divergence_time_s']:.3f}s)"
                if c["first_divergence_step"] is not None
                else "None (<5mm / <0.1rad)"
            )
            lines.append(
                f"| `{c['task_id']}` | `{c['reference_backend']}` | `{c['candidate_backend']}` | `{c['compared_frames']}` | "
                f"`{c['pos_rmse_m']*1000:.2f}mm` | `{c['max_pos_diff_m']*1000:.2f}mm` | `{c['max_rot_diff_rad']:.3f}rad` | {div} |"
            )

    # Triage Cards
    lines.extend(["", "## 7. Root-Cause Localization & Iteration Triage Cards (`问题定位与迭代诊断卡`)", ""])
    if not cards:
        lines.append("_Zero diagnostic issues reported._")
    else:
        for idx, card in enumerate(cards, 1):
            ev_parts = [f"[{k}]({v})" for k, v in card.get("evidence_links", {}).items() if v]
            ev_str = ", ".join(ev_parts) if ev_parts else "N/A"
            lines.extend([
                f"### [{card['severity']}] #{idx} `{card['engine']}` · `{card['pillar']}` · `{card['component']}` — {card['title']}",
                f"- **Symptom**: {card['symptom']}",
                f"- **Root-Cause Hypothesis**: {card['root_cause_hypothesis']}",
                f"- **Recommended Iteration Action**: {card['recommended_action']}",
                f"- **Evidence**: {ev_str}",
                "",
            ])

    return "\n".join(lines) + "\n"


def render_html_report(manifest: dict[str, Any]) -> str:
    prov = manifest.get("provenance", {})
    hw = prov.get("hardware", {})
    git_main = prov.get("unilab_fork_git") or prov.get("dexhand_bench_git", {})
    total_b = manifest.get("total_unisim_backends", 10)
    b_matrix = manifest.get("backend_matrix", {})
    e_results = manifest.get("engine_results", {})
    evaluated = manifest.get("evaluated_backends", [])
    cards = manifest.get("triage_cards", [])

    # Compute executive KPIs across all evaluated engines
    acc_parts, stab_parts, tput_parts, dex_parts = [], [], [], []
    for s in evaluated:
        er_s = e_results[s]
        if er_s.get("accuracy"):
            a = er_s["accuracy"]
            acc_parts.append(f"{s}: {a['passed_cases']}/{a['total_cases']}")
        if er_s.get("stability"):
            st = er_s["stability"]
            stab_parts.append(f"{s}: {'PASS' if st['passed'] else 'FAIL'}")
        if er_s.get("throughput"):
            tp = er_s["throughput"]
            tput_parts.append(f"{s}: {tp['peak_total_sps']:,.0f}")
        if er_s.get("dex_tasks"):
            dx = er_s["dex_tasks"]
            dex_parts.append(f"{s}: {dx['succeeded_tasks']}/{dx['total_tasks']} ({dx['completed_without_crash']} run)")
    acc_summary_str = " | ".join(acc_parts) or "N/A"
    stab_summary_str = " | ".join(stab_parts) or "N/A"
    tput_peak_str = (" | ".join(tput_parts) + " SPS") if tput_parts else "N/A"
    dex_summary_str = " | ".join(dex_parts) or "N/A"

    # 1. Backend matrix rows
    backend_rows_html = []
    for sim, info in b_matrix.items():
        er = e_results.get(sim)
        if er and er["status"] == "evaluated":
            badge = '<span class="badge ok">ACTIVE · OK</span>'
        elif er and er["status"] == "evaluated_with_faults":
            badge = '<span class="badge warn">ACTIVE · FAULTS</span>'
        elif info.get("usable_now"):
            badge = '<span class="badge info">READY</span>'
        else:
            badge = '<span class="badge skip">UNINSTALLED</span>'
        caps = info.get("adapter_capabilities", {})
        cap_pills = " ".join(
            f'<span class="pill {"pill-ok" if v == "exact" else "pill-muted"}">{_esc(k.split(".")[-1])}:{_esc(v)}</span>'
            for k, v in caps.items()
        )
        note = "Evaluated in isolated subprocess" if (er and er["status"].startswith("evaluated")) else f"{_esc(info.get('reason'))}<br><code>{_esc(info.get('install_hint'))}</code>"
        backend_rows_html.append(
            f"<tr><td><strong>{_esc(sim)}</strong></td><td>{badge}</td>"
            f"<td><code>{_esc(info.get('execution'))}</code></td>"
            f"<td><code>{_esc(','.join(info.get('torch_devices', [])))}</code></td>"
            f"<td>{cap_pills}</td><td class='small'>{note}</td></tr>"
        )

    # 2. Pillar 1 HTML
    acc_rows_html = []
    for sim in evaluated:
        acc = e_results[sim].get("accuracy")
        if not acc:
            continue
        for c in acc["cases"]:
            badge = '<span class="badge ok">PASS</span>' if c["passed"] else '<span class="badge crit">FAIL</span>'
            kv = ", ".join(f"<code>{_esc(k)}={_esc(v)}</code>" for k, v in c["metrics"].items())
            diag = "<br>".join(_esc(d) for d in c["diagnostics"]) if c["diagnostics"] else '<span class="muted">Within closed-form analytical tolerance</span>'
            acc_rows_html.append(
                f"<tr><td><code>{_esc(sim)}</code></td><td><strong>{_esc(c['id'])}</strong><br><span class='small muted'>{_esc(c['zh_name'])}</span></td>"
                f"<td>{badge}</td><td><code>{_esc(','.join(c['related_dex_tasks']))}</code></td>"
                f"<td class='small'>{kv}</td><td class='small'>{diag}</td></tr>"
            )

    # 3. Pillar 2 HTML
    stab_rows_html = []
    for sim in evaluated:
        stab = e_results[sim].get("stability")
        if not stab:
            continue
        for sw in stab.get("dt_sweeps", []):
            for r in sw["rows"]:
                badge = '<span class="badge ok">STABLE</span>' if r["stable"] else '<span class="badge warn">DEGRADED</span>'
                if not r["completed_cleanly"] or r["nan_or_inf_steps"] > 0:
                    badge = '<span class="badge crit">DIVERGED</span>'
                stab_rows_html.append(
                    f"<tr><td><code>{_esc(sim)}</code></td><td><code>{_esc(r['task_id'])}</code></td>"
                    f"<td><code>{r['sim_dt_s']*1000:.1f} ms</code> (×{r['substeps']})</td><td>{badge}</td>"
                    f"<td>{r['nan_or_inf_steps']} / {r['explosion_steps']}</td>"
                    f"<td>{_esc(_fmt_opt(r['max_penetration_m'], ' mm', 1000, 2))}</td>"
                    f"<td>{_esc(_fmt_opt(r['pose_second_diff_jitter_rms_m'], ' mm', 1000, 3))}</td>"
                    f"<td>{_esc(_fmt_opt(r['drift_vs_finest_dt_rmse_m'], ' mm', 1000, 2))}</td></tr>"
                )

    # 4. Pillar 3 HTML with visual scaling bars
    tput_rows_html = []
    max_sps_global = max(
        [
            pt["total_sps"]
            for sim in evaluated
            if e_results[sim].get("throughput")
            for t in e_results[sim]["throughput"]["tiers"]
            for pt in t["points"]
        ]
        or [1.0]
    )
    for sim in evaluated:
        tput = e_results[sim].get("throughput")
        if not tput:
            continue
        for tier in tput["tiers"]:
            for pt in tier["points"]:
                pct = min(100.0, 100.0 * pt["total_sps"] / max(max_sps_global, 1.0))
                bar = (
                    f'<div class="bar-wrap"><div class="bar-fill" style="width:{pct:.1f}%"></div>'
                    f'<span class="bar-label">{pt["total_sps"]:,.1f} SPS</span></div>'
                )
                tput_rows_html.append(
                    f"<tr><td><code>{_esc(sim)}</code></td><td><strong>{_esc(pt['tier_id'])}</strong><br><span class='small muted'>{_esc(tier['zh_name'])}</span></td>"
                    f"<td><code>{pt['num_envs']}</code></td><td>{pt['cold_start_s']:.3f}s</td>"
                    f"<td style='min-width:210px'>{bar}</td><td>{pt['per_env_fps']:,.1f}</td>"
                    f"<td>{pt['p50_step_ms']:.2f} / {pt['p95_step_ms']:.2f} ms</td>"
                    f"<td>{pt['host_rss_mb']:.0f} MB / {_esc(pt['cuda_peak_allocated_mb'] if pt['cuda_peak_allocated_mb'] is not None else 'CPU')}</td></tr>"
                )

    # 5. Pillar 4 HTML + video gallery
    dex_rows_html = []
    video_cards_html = []
    for sim in evaluated:
        dex = e_results[sim].get("dex_tasks")
        if not dex:
            continue
        for tid, rec in sorted(dex["tasks"].items()):
            if rec.get("status") != "ok":
                dex_rows_html.append(
                    f"<tr><td><code>{_esc(sim)}</code></td><td><strong>{_esc(tid)}</strong></td>"
                    f"<td colspan='6'><span class='badge crit'>SUBPROCESS {_esc(rec.get('status'))}</span> <code>{_esc(rec.get('error'))}</code></td></tr>"
                )
                continue
            ok = bool(rec["task_success"][0])
            badge = '<span class="badge ok">PASS</span>' if ok else '<span class="badge warn">FAIL</span>'
            emb = rec.get("embodiment", {})
            rec_rel = f"{sim}/dex_tasks/{tid}/receipt.json"
            vid_rel = f"{sim}/dex_tasks/{tid}/preview.mp4" if rec.get("video_path") else None
            links = f'<a href="{_esc(rec_rel)}">receipt.json</a>'
            if vid_rel:
                links += f' · <a href="{_esc(vid_rel)}">preview.mp4</a>'
                video_cards_html.append(
                    f'<div class="vid-card"><div><strong>{_esc(sim)} :: {_esc(tid)}</strong> ({_esc(rec.get("name"))})</div>'
                    f'<video controls preload="metadata" width="320" src="{_esc(vid_rel)}"></video></div>'
                )
            dex_rows_html.append(
                f"<tr><td><code>{_esc(sim)}</code></td><td><strong>{_esc(tid)}</strong> · {_esc(rec.get('name'))}</td>"
                f"<td><code>{_esc(rec.get('category'))}</code> / <code>{_esc(emb.get('hand_mode'))}</code></td>"
                f"<td>{badge}</td><td><code>{rec.get('score_signals_wired')}/{rec.get('score_signal_count')}</code></td>"
                f"<td>{_esc(rec.get('mean_step_time_ms'))} ms</td>"
                f"<td>{_esc(_fmt_opt(rec.get('peak_penetration_m'), ' mm', 1000, 2))}</td>"
                f"<td class='small'>{_esc('OK' if ok else rec['failure_reasons'][0])} ({links})</td></tr>"
            )

    # 5b. Cross-engine open-loop consistency HTML
    comp_rows_html = []
    for c in manifest.get("consistency_comparisons", []):
        div_str = (
            f"step {c['first_divergence_step']} ({c['first_divergence_time_s']:.3f}s)"
            if c["first_divergence_step"] is not None
            else '<span class="badge ok">ALIGNED (&lt;5mm / &lt;0.1rad)</span>'
        )
        comp_rows_html.append(
            f"<tr><td><strong>{_esc(c['task_id'])}</strong></td>"
            f"<td><code>{_esc(c['reference_backend'])}</code> vs <code>{_esc(c['candidate_backend'])}</code></td>"
            f"<td>{c['compared_frames']}</td>"
            f"<td>{c['pos_rmse_m']*1000:.2f} mm</td>"
            f"<td>{c['max_pos_diff_m']*1000:.2f} mm</td>"
            f"<td>{c['max_rot_diff_rad']:.4f} rad</td>"
            f"<td>{div_str}</td></tr>"
        )
    consistency_section = (
        "<h2>6. Cross-Engine Open-Loop Trajectory Consistency (simulation_consistency_not_physical_accuracy)</h2>"
        "<table><thead><tr><th>Task</th><th>Engines</th><th>Frames</th><th>Pos RMSE</th><th>Max Pos Diff</th><th>Max Rot Diff</th><th>First Divergence (&gt;5mm / &gt;0.1rad)</th></tr></thead>"
        f"<tbody>{''.join(comp_rows_html)}</tbody></table>"
        if comp_rows_html
        else ""
    )

    # 6. Triage cards HTML
    triage_html = []
    sev_cls = {"CRITICAL": "crit", "HIGH": "crit", "MEDIUM": "warn", "INFO": "info"}
    for idx, card in enumerate(cards, 1):
        cls = sev_cls.get(card["severity"], "info")
        ev_links = " · ".join(
            f'<a href="{_esc(v)}">{_esc(k)}</a>' for k, v in card.get("evidence_links", {}).items() if v
        )
        triage_html.append(
            f'<div class="triage-card border-{cls}">'
            f'<div class="triage-head"><span class="badge {cls}">{_esc(card["severity"])}</span> '
            f'<strong>#{idx} {_esc(card["engine"])} / {_esc(card["pillar"])} / {_esc(card["component"])}</strong> — {_esc(card["title"])}</div>'
            f'<div class="triage-body">'
            f'<div><strong>Symptom:</strong> {_esc(card["symptom"])}</div>'
            f'<div><strong>Root-Cause Hypothesis:</strong> {_esc(card["root_cause_hypothesis"])}</div>'
            f'<div><strong>Recommended Action:</strong> {_esc(card["recommended_action"])}</div>'
            + (f'<div class="small"><strong>Artifacts:</strong> {ev_links}</div>' if ev_links else "")
            + "</div></div>"
        )

    video_section = (
        f"<h2>Native Offscreen Playback Previews</h2><div class='vid-grid'>{''.join(video_cards_html)}</div>"
        if video_cards_html
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{_esc(manifest.get("title", "UniSim Multi-Engine Benchmark Report"))}</title>
<style>
  :root {{
    --bg: #0f172a; --panel: #1e293b; --border: #334155; --text: #f1f5f9; --muted: #94a3b8;
    --ok: #10b981; --warn: #f59e0b; --crit: #ef4444; --info: #3b82f6; --accent: #38bdf8;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; padding: 28px 36px; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }}
  h1 {{ margin: 0 0 8px; font-size: 24px; }}
  h2 {{ margin: 28px 0 12px; font-size: 18px; border-bottom: 1px solid var(--border); padding-bottom: 6px; }}
  a {{ color: var(--accent); text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
  code {{ background: rgba(15,23,42,0.7); padding: 2px 5px; border-radius: 4px; font-size: 12px; color: #e2e8f0; }}
  .meta {{ color: var(--muted); font-size: 13px; margin-bottom: 16px; }}
  .policy {{ background: rgba(56,189,248,0.1); border-left: 4px solid var(--accent); padding: 10px 14px; border-radius: 6px; font-size: 13px; margin-bottom: 20px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; margin-bottom: 22px; }}
  .kpi {{ background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 14px 16px; }}
  .kpi-label {{ color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi-val {{ font-size: 22px; font-weight: 700; margin-top: 4px; }}
  table {{ width: 100%; border-collapse: collapse; background: var(--panel); border: 1px solid var(--border); border-radius: 8px; overflow: hidden; font-size: 13px; margin-bottom: 16px; }}
  th, td {{ padding: 9px 11px; border-bottom: 1px solid var(--border); text-align: left; vertical-align: top; }}
  th {{ background: rgba(15,23,42,0.55); color: var(--muted); font-weight: 600; font-size: 12px; }}
  .small {{ font-size: 12px; }}
  .muted {{ color: var(--muted); }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; }}
  .badge.ok {{ background: rgba(16,185,129,0.2); color: #34d399; }}
  .badge.warn {{ background: rgba(245,158,11,0.2); color: #fbbf24; }}
  .badge.crit {{ background: rgba(239,68,68,0.22); color: #f87171; }}
  .badge.info {{ background: rgba(59,130,246,0.2); color: #60a5fa; }}
  .badge.skip {{ background: rgba(148,163,184,0.18); color: #cbd5e1; }}
  .pill {{ display: inline-block; padding: 1px 6px; border-radius: 4px; font-size: 11px; margin: 1px; }}
  .pill-ok {{ background: rgba(16,185,129,0.16); color: #6ee7b7; }}
  .pill-muted {{ background: rgba(148,163,184,0.15); color: #94a3b8; }}
  .bar-wrap {{ position: relative; background: rgba(15,23,42,0.8); height: 22px; border-radius: 4px; overflow: hidden; }}
  .bar-fill {{ height: 100%; background: linear-gradient(90deg, #0284c7, #10b981); }}
  .bar-label {{ position: absolute; left: 8px; top: 2px; font-size: 12px; font-weight: 600; color: #fff; }}
  .triage-card {{ background: var(--panel); border: 1px solid var(--border); border-left-width: 5px; border-radius: 8px; padding: 12px 15px; margin-bottom: 10px; }}
  .border-crit {{ border-left-color: var(--crit); }}
  .border-warn {{ border-left-color: var(--warn); }}
  .border-info {{ border-left-color: var(--info); }}
  .triage-head {{ margin-bottom: 6px; font-size: 14px; }}
  .triage-body div {{ font-size: 13px; margin: 3px 0; }}
  .vid-grid {{ display: flex; flex-wrap: wrap; gap: 16px; }}
  .vid-card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 10px; }}
  video {{ margin-top: 6px; border-radius: 6px; background: #000; display: block; }}
</style>
</head>
<body>
  <h1>{_esc(manifest.get("title"))}</h1>
  <div class="meta">
    Generated: <code>{_esc(manifest.get("generated_at_utc"))}</code> · Wall Time: <code>{_esc(manifest.get("wall_time_s"))}s</code> ·
    Preset: <code>{_esc(manifest.get("preset"))}</code> · Hand: <code>{_esc(manifest.get("robot_kind"))}</code> ·
    Repo: <code>UniLab@{_esc(git_main.get("commit"))} ({_esc(prov.get("branch", "feat/dexhand-bench"))})</code> ·
    GPU: <code>{_esc(hw.get("gpu_nvidia_smi") or "CPU/Host")}</code>
  </div>
  <div class="policy">
    <strong>Scientific Attribution Contract:</strong> Pillar 1 measures <code>physical_accuracy_vs_analytical_truth</code> against closed-form analytical equations.
    Cross-engine trajectory diffs measure <code>simulation_consistency_not_physical_accuracy</code>. Missing backend probes remain explicit <code>N/A (unavailable)</code>.
  </div>

  <div class="kpi-grid">
    <div class="kpi"><div class="kpi-label">UniSim Engine Coverage</div><div class="kpi-val">{len(evaluated)} / {total_b} Active</div></div>
    <div class="kpi"><div class="kpi-label">Pillar 1 · Analytical Accuracy</div><div class="kpi-val">{_esc(acc_summary_str)}</div></div>
    <div class="kpi"><div class="kpi-label">Pillar 2 · Nominal Stability</div><div class="kpi-val">{_esc(stab_summary_str)}</div></div>
    <div class="kpi"><div class="kpi-label">Pillar 3 · Peak Throughput</div><div class="kpi-val">{_esc(tput_peak_str)}</div></div>
    <div class="kpi"><div class="kpi-label">Pillar 4 · Dexterous Tasks</div><div class="kpi-val">{_esc(dex_summary_str)}</div></div>
  </div>

  <h2>1. UniSim {total_b}-Engine Readiness &amp; Capability Matrix</h2>
  <table>
    <thead><tr><th>Backend</th><th>Runtime Status</th><th>Execution</th><th>Torch Devices</th><th>Static Adapter Capabilities</th><th>Readiness / Setup Command</th></tr></thead>
    <tbody>{''.join(backend_rows_html)}</tbody>
  </table>

  <h2>2. Pillar 1 — Closed-Form Analytical Physical Accuracy (P_ACC_01–P_ACC_05)</h2>
  <table>
    <thead><tr><th>Backend</th><th>Micro-Benchmark</th><th>Result</th><th>Related Tasks</th><th>Measured vs Analytical Truth</th><th>Diagnostic Note</th></tr></thead>
    <tbody>{''.join(acc_rows_html) or '<tr><td colspan="6" class="muted">Not run</td></tr>'}</tbody>
  </table>

  <h2>3. Pillar 2 — Numerical Stability Sweep (Fixed ctrl_dt = 20ms)</h2>
  <table>
    <thead><tr><th>Backend</th><th>Task</th><th>sim_dt (Substeps)</th><th>Status</th><th>NaN / Explode</th><th>Max Penetration</th><th>Pose Jitter RMS</th><th>Drift vs Finest dt</th></tr></thead>
    <tbody>{''.join(stab_rows_html) or '<tr><td colspan="8" class="muted">Not run</td></tr>'}</tbody>
  </table>

  <h2>4. Pillar 3 — Parallel Throughput &amp; Contact-Load Scaling</h2>
  <table>
    <thead><tr><th>Backend</th><th>Load Tier</th><th>num_envs</th><th>Cold Start</th><th>Steady-State Total SPS</th><th>Per-Env FPS</th><th>P50 / P95 Step</th><th>RSS / CUDA Peak</th></tr></thead>
    <tbody>{''.join(tput_rows_html) or '<tr><td colspan="8" class="muted">Not run</td></tr>'}</tbody>
  </table>

  <h2>5. Pillar 4 — Floating Dexterous Hand Manipulation Tasks</h2>
  <table>
    <thead><tr><th>Backend</th><th>Task</th><th>Category / Mode</th><th>Contract</th><th>Signals</th><th>Step Latency</th><th>Peak Penetration</th><th>Diagnostic / Artifacts</th></tr></thead>
    <tbody>{''.join(dex_rows_html) or '<tr><td colspan="8" class="muted">Not run</td></tr>'}</tbody>
  </table>

  {consistency_section}

  {video_section}

  <h2>7. Automated Root-Cause Localization &amp; Iteration Triage Cards ({len(cards)})</h2>
  {''.join(triage_html) or '<div class="muted">No diagnostic cards generated.</div>'}
</body>
</html>
"""


def generate_eval_reports(manifest: dict[str, Any], output_dir: Path) -> dict[str, str]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    md_path = output_dir / "report.md"
    html_path = output_dir / "report.html"
    md_path.write_text(render_markdown_report(manifest), encoding="utf-8")
    html_path.write_text(render_html_report(manifest), encoding="utf-8")
    return {"markdown": str(md_path), "html": str(html_path)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-json", type=Path, required=True, help="Path to suite_results.json")
    parser.add_argument("--output", type=Path, default=None, help="Output directory (defaults to suite_json parent)")
    args = parser.parse_args()

    manifest = json.loads(args.suite_json.read_text(encoding="utf-8"))
    out_dir = args.output or args.suite_json.parent
    paths = generate_eval_reports(manifest, out_dir)
    print(json.dumps(paths, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
