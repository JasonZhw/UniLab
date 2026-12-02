"""Pillar 3: Parallel throughput & scaling benchmark across contact-density tiers.

Measures cold-start compilation/warmup latency, steady-state total SPS
(``num_envs * steps / s``), per-env FPS, step latency percentiles, host RSS,
and CUDA peak memory across three contact-density load tiers:
- ``T0_free_space``: 0 object contacts (floating hand sinusoidal finger wave in air)
- ``T1_in_hand_H01``: Medium contact density (multi-finger in-hand cube manipulation)
- ``T2_bimanual_I01``: Heavy contact density (52-DOF bimanual peg-in-hole manipulation)

Control actions are pre-materialized on ``env.device`` prior to timing so the
timed loop isolates pure ``unisim`` physics + ``unilab`` tensor stepping without
host Python IK overhead or rendering overhead (``include_render_time=False``).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import resource
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import torch

from scripts.dexhand.floating_benchmark import (
    FloatingTaskPlaybackSession,
    build_floating_env_cfg,
    build_floating_task_scene,
)
from scripts.dexhand.floating_hand import SUPPORTED_HANDS
from scripts.dexhand.physics_backend import (
    SUPPORTED_PHYSICS_BACKENDS,
    create_benchmark_env,
    synchronize_backend,
)

DEFAULT_NUM_ENVS_SWEEP: tuple[int, ...] = (1, 4, 16, 64)

THROUGHPUT_TIERS: tuple[dict[str, Any], ...] = (
    {
        "tier_id": "T0_free_space",
        "name": "Zero-Contact Free-Space Finger Articulation",
        "zh_name": "零接触自由空间灵巧手关节波浪",
        "task_id": "G01",
        "contact_regime": "zero_object_contact",
        "free_space_wave": True,
    },
    {
        "tier_id": "T1_in_hand_H01",
        "name": "Medium-Contact In-Hand Cube Manipulation (H01)",
        "zh_name": "中等接触负载手内方块重定向 (H01)",
        "task_id": "H01",
        "contact_regime": "multi_finger_in_hand_contact",
        "free_space_wave": False,
    },
    {
        "tier_id": "T2_bimanual_I01",
        "name": "Heavy-Contact Bimanual Precision Insertion (I01)",
        "zh_name": "高接触负载双手精密插孔装配 (I01)",
        "task_id": "I01",
        "contact_regime": "bimanual_52dof_multi_body_contact",
        "free_space_wave": False,
    },
)


def _current_rss_mb() -> float:
    status_path = Path("/proc/self/status")
    if status_path.is_file():
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                kb = float(line.split()[1])
                return round(kb / 1024.0, 2)
    # Fallback ru_maxrss (KB on Linux)
    return round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0, 2)


def _precompute_action_tape(
    task_id: str,
    robot_kind: str,
    *,
    free_space_wave: bool,
    tape_length: int,
) -> np.ndarray:
    """Pre-record a single-env ``(tape_length, act_dim)`` action tape on CPU."""
    scene_xml, scene_receipt = build_floating_task_scene(task_id, robot_kind)
    env_cfg, spec, _contract, _, _ = build_floating_env_cfg(
        task_id, robot_kind, scene_xml=scene_xml, scene_receipt=scene_receipt
    )
    robot_meta = scene_receipt["robot"]
    act_dim = len(robot_meta["joint_names"])

    if free_space_wave:
        tape = np.zeros((tape_length, act_dim), dtype=np.float32)
        jnames = robot_meta["joint_names"]
        # Lift wrist +6cm in Z so hand stays completely clear of table & object
        for s in robot_meta["sides"]:
            wz = f"{s}_wrist_tz"
            if wz in jnames:
                tape[:, jnames.index(wz)] = 0.06
        for k in range(tape_length):
            phase = 0.5 * (1.0 - math.cos(2.0 * math.pi * k / max(tape_length, 1)))
            for jn, delta in robot_meta["probe_joint_offsets"].items():
                if jn in jnames:
                    tape[k, jnames.index(jn)] = float(delta) * 0.55 * phase
        return tape

    # Record closed-loop IK actions on reference MuJoCo single/dual env if available,
    # otherwise synthesize smooth contact-closing wave so non-MuJoCo-only venvs still work.
    try:
        env, _ = create_benchmark_env(env_cfg, num_envs=1, sim_backend="mujoco")
        try:
            session = FloatingTaskPlaybackSession(
                env,
                task_id=task_id,
                spec=spec,
                scene_xml=scene_xml,
                scene_receipt=scene_receipt,
                max_steps=tape_length,
            )
            session.reset()
            ws = session.read_world_state()
            rows = []
            for k in range(1, tape_length + 1):
                session.step_count = k
                act, _ = session.next_action(ws)
                rows.append(act[0].astype(np.float32).copy())
                env.step(torch.as_tensor(act, device=env.device))
                ws = session.read_world_state()
            return np.stack(rows, axis=0)
        finally:
            env.close()
    except Exception:
        tape = np.zeros((tape_length, act_dim), dtype=np.float32)
        jnames = robot_meta["joint_names"]
        for k in range(tape_length):
            phase = 0.5 * (1.0 - math.cos(2.0 * math.pi * k / max(tape_length, 1)))
            for jn, delta in robot_meta["probe_joint_offsets"].items():
                if jn in jnames:
                    tape[k, jnames.index(jn)] = float(delta) * 0.75 * phase
        return tape


def benchmark_tier_point(
    tier: dict[str, Any],
    *,
    sim_backend: str,
    robot_kind: str,
    num_envs: int,
    warmup_steps: int,
    timed_steps: int,
    action_tape_np: np.ndarray,
) -> dict[str, Any]:
    task_id = tier["task_id"]
    scene_xml, scene_receipt = build_floating_task_scene(task_id, robot_kind)
    env_cfg, _spec, _contract, _, _ = build_floating_env_cfg(
        task_id, robot_kind, scene_xml=scene_xml, scene_receipt=scene_receipt
    )
    env_cfg.auto_reset = True
    env_cfg.max_episode_seconds = 60.0

    rss_before = _current_rss_mb()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t_cold0 = time.perf_counter()
    env, backend_rep = create_benchmark_env(
        env_cfg,
        num_envs=num_envs,
        sim_backend=sim_backend,
    )
    try:
        env.reset()
        tape_len = action_tape_np.shape[0]
        tape_dev = [
            torch.as_tensor(action_tape_np[i], device=env.device, dtype=torch.float32)
            .unsqueeze(0)
            .expand(num_envs, -1)
            .contiguous()
            for i in range(tape_len)
        ]
        for w in range(warmup_steps):
            env.step(tape_dev[w % tape_len])
        synchronize_backend(env)
        cold_start_s = time.perf_counter() - t_cold0

        step_latencies_ms: list[float] = []
        synchronize_backend(env)
        t_loop0 = time.perf_counter()
        for k in range(timed_steps):
            t_s0 = time.perf_counter()
            env.step(tape_dev[k % tape_len])
            synchronize_backend(env)
            step_latencies_ms.append((time.perf_counter() - t_s0) * 1000.0)
        wall_s = max(time.perf_counter() - t_loop0, 1e-9)

        rss_after = _current_rss_mb()
        cuda_peak_mb = (
            round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)
            if getattr(env.device, "type", None) == "cuda" and torch.cuda.is_available()
            else None
        )
        lat_arr = np.asarray(step_latencies_ms, dtype=np.float64)
        total_env_steps = int(num_envs * timed_steps)
        total_sps = float(total_env_steps / wall_s)
        per_env_fps = float(timed_steps / wall_s)

        return {
            "tier_id": tier["tier_id"],
            "task_id": task_id,
            "contact_regime": tier["contact_regime"],
            "sim_backend": sim_backend,
            "device": backend_rep["device"],
            "execution": backend_rep["execution"],
            "num_envs": num_envs,
            "warmup_steps": warmup_steps,
            "timed_steps": timed_steps,
            "include_render_time": False,
            "cold_start_s": round(cold_start_s, 4),
            "steady_wall_s": round(wall_s, 4),
            "total_sps": round(total_sps, 2),
            "per_env_fps": round(per_env_fps, 2),
            "mean_step_ms": round(float(np.mean(lat_arr)), 4),
            "p50_step_ms": round(float(np.percentile(lat_arr, 50)), 4),
            "p95_step_ms": round(float(np.percentile(lat_arr, 95)), 4),
            "p99_step_ms": round(float(np.percentile(lat_arr, 99)), 4),
            "host_rss_mb": rss_after,
            "host_rss_delta_mb": round(max(0.0, rss_after - rss_before), 2),
            "cuda_peak_allocated_mb": cuda_peak_mb,
        }
    finally:
        env.close()


def run_throughput_suite(
    output_dir: Path,
    *,
    sim_backend: str = "mujoco",
    robot_kind: str = "sharpa",
    num_envs_list: list[int] | None = None,
    warmup_steps: int = 10,
    timed_steps: int = 50,
    tier_ids: list[str] | None = None,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    env_counts = sorted(num_envs_list or list(DEFAULT_NUM_ENVS_SWEEP))
    selected_tiers = [
        t for t in THROUGHPUT_TIERS if (not tier_ids or tier_ids == ["all"] or t["tier_id"] in tier_ids)
    ]

    t0 = time.perf_counter()
    tier_reports: list[dict[str, Any]] = []
    skipped_tiers: list[dict[str, str]] = []
    peak_sps_overall = 0.0
    last_exc: Exception | None = None

    for tier in selected_tiers:
        tape = _precompute_action_tape(
            tier["task_id"],
            robot_kind,
            free_space_wave=bool(tier["free_space_wave"]),
            tape_length=max(40, timed_steps),
        )
        points: list[dict[str, Any]] = []
        try:
            for n_env in env_counts:
                pt = benchmark_tier_point(
                    tier,
                    sim_backend=sim_backend,
                    robot_kind=robot_kind,
                    num_envs=n_env,
                    warmup_steps=warmup_steps,
                    timed_steps=timed_steps,
                    action_tape_np=tape,
                )
                peak_sps_overall = max(peak_sps_overall, float(pt["total_sps"]))
                points.append(pt)
        except (NotImplementedError, RuntimeError, ValueError) as exc:
            last_exc = exc
            if not points:
                skipped_tiers.append({"tier_id": tier["tier_id"], "reason": str(exc)})
                continue

        base_sps = points[0]["total_sps"] if points else 1.0
        peak_pt = max(points, key=lambda x: x["total_sps"])
        tier_reports.append(
            {
                "tier_id": tier["tier_id"],
                "name": tier["name"],
                "zh_name": tier["zh_name"],
                "task_id": tier["task_id"],
                "contact_regime": tier["contact_regime"],
                "peak_total_sps": peak_pt["total_sps"],
                "peak_at_num_envs": peak_pt["num_envs"],
                "scaling_speedup_vs_1env": round(peak_pt["total_sps"] / max(base_sps, 1e-6), 2),
                "points": points,
            }
        )

    if not tier_reports and last_exc is not None:
        raise last_exc

    # Quantify heavy-contact penalty ratio (T2 peak SPS / T0 peak SPS)
    by_id = {t["tier_id"]: t for t in tier_reports}
    contact_scaling_retention = (
        round(
            by_id["T2_bimanual_I01"]["peak_total_sps"]
            / max(by_id["T0_free_space"]["peak_total_sps"], 1e-6),
            4,
        )
        if "T0_free_space" in by_id and "T2_bimanual_I01" in by_id
        else None
    )

    summary = {
        "pillar": "throughput_performance",
        "sim_backend": sim_backend,
        "robot_kind": robot_kind,
        "include_render_time": False,
        "num_envs_swept": env_counts,
        "warmup_steps": warmup_steps,
        "timed_steps": timed_steps,
        "peak_total_sps": round(peak_sps_overall, 2),
        "heavy_vs_zero_contact_sps_ratio": contact_scaling_retention,
        "wall_time_s": round(time.perf_counter() - t0, 3),
        "skipped_tiers": skipped_tiers,
        "tiers": tier_reports,
    }
    (output_dir / "throughput_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim", choices=SUPPORTED_PHYSICS_BACKENDS, default="mujoco")
    parser.add_argument("--robot", choices=SUPPORTED_HANDS, default="sharpa")
    parser.add_argument(
        "--num-envs",
        default=",".join(str(x) for x in DEFAULT_NUM_ENVS_SWEEP),
        help="Comma-separated num_envs values (e.g. 1,4,16,64 or 1,32,256,1024,4096)",
    )
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--timed-steps", type=int, default=50)
    parser.add_argument("--tiers", default="all", help="Comma-separated tier IDs or 'all'")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    n_list = [int(x.strip()) for x in args.num_envs.split(",") if x.strip()]
    t_list = ["all"] if args.tiers == "all" else [x.strip() for x in args.tiers.split(",") if x.strip()]
    summary = run_throughput_suite(
        args.output,
        sim_backend=args.sim,
        robot_kind=args.robot,
        num_envs_list=n_list,
        warmup_steps=args.warmup_steps,
        timed_steps=args.timed_steps,
        tier_ids=t_list,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
