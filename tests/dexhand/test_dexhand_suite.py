"""Comprehensive unit & integration tests for unilab.tasks.dexhand and scripts.dexhand."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from unilab.tasks.dexhand import (
    DEXHAND_ASSETS_ROOT,
    DEXHAND_CONF_ROOT,
    SUPPORTED_HANDS,
    compare_trajectory_files,
    evaluate,
    get_floating_task_spec,
    load_accuracy_profiles,
    load_floating_registry,
    register_floating_task,
    resolve_dexhand_asset,
    validate_spec,
)
from scripts.dexhand.accuracy_suite import run_accuracy_suite
from scripts.dexhand.floating_benchmark import (
    audit_floating_benchmark,
    build_floating_task_scene,
    run_floating_benchmark,
)
from scripts.dexhand.floating_hand import build_floating_hand
from scripts.dexhand.floating_signals import TaskSignalEvaluator
from scripts.dexhand.kinematics import create_kinematics_backend
from scripts.dexhand.eval_suite import parse_python_map, run_eval_suite, run_isolated_job
from scripts.dexhand.eval_task import DEFAULT_TASK_EVAL_CONFIG, run_task_eval_from_config
from scripts.dexhand.physics_backend import SUPPORTED_PHYSICS_BACKENDS, inspect_all_physics_backends
from scripts.dexhand.stability_suite import run_stability_suite
from scripts.dexhand.throughput_suite import run_throughput_suite


class TestDexhandNativeIntegration(unittest.TestCase):
    def test_first_class_package_and_asset_hub(self) -> None:
        self.assertTrue(DEXHAND_ASSETS_ROOT.is_dir())
        self.assertTrue(DEXHAND_CONF_ROOT.is_dir())
        tasks = load_floating_registry()
        self.assertEqual(len(tasks), 21)
        for tid in sorted(tasks):
            _spec, contract = get_floating_task_spec(tid)
            self.assertEqual(validate_spec(contract["benchmark"]), [], msg=tid)
        wuji_xml = resolve_dexhand_asset("assets/vendor/wuji/hand2/hand2_2/body/mjcf/right.xml")
        self.assertTrue(wuji_xml.is_file())

    def test_all_three_hands_and_bimanual_build_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            for hk in SUPPORTED_HANDS:
                xml_path = build_floating_hand(hk, tpath / hk, mode="single_right")
                self.assertTrue(xml_path.is_file())
            bi_xml = build_floating_hand("wuji", tpath / "wuji_bi", mode="bimanual")
            self.assertTrue(bi_xml.is_file())

    def test_all_21_tasks_build_and_wire_79_signals_without_nulls(self) -> None:
        import numpy as np

        tasks = load_floating_registry()
        total_signals = 0
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            for tid in sorted(tasks):
                _spec, contract = get_floating_task_spec(tid)
                xml_path, rec = build_floating_task_scene(
                    tid, "sharpa", output_dir=tpath / f"{tid}_sharpa"
                )
                self.assertLessEqual(rec["initial_hand_penetration_m"], 1e-3, msg=tid)
                sig_eval = TaskSignalEvaluator(tid, xml_path, rec, num_envs=1)
                nq_r = len(rec["robot"]["joint_names"])
                nb = len(rec["entity_bodies"])
                nm = len(rec["entity_joints"])
                rq = np.zeros((1, nq_r), dtype=np.float64)
                bp = np.zeros((1, nb, 3), dtype=np.float64)
                bp[:, :, 2] = 0.8
                bq = np.zeros((1, nb, 4), dtype=np.float64)
                bq[:, :, 0] = 1.0
                bv = np.zeros((1, nb, 3), dtype=np.float64)
                bw = np.zeros((1, nb, 3), dtype=np.float64)
                mq = np.zeros((1, nm), dtype=np.float64) if nm else None
                sig_eval.reset_episode(rq, bp, bq, mq)
                sigs, _pen = sig_eval.compute_env_step(
                    0, 0, rq[0], bp[0], bq[0], bv[0], bw[0], mq[0] if mq is not None else None
                )
                expected_keys = set(contract["benchmark"]["signals"])
                self.assertEqual(set(sigs), expected_keys, msg=tid)
                self.assertTrue(all(v is not None for v in sigs.values()), msg=tid)
                total_signals += len(sigs)
        self.assertEqual(total_signals, 79)

    def test_kinematics_and_ten_engine_inspector(self) -> None:
        import numpy as np

        matrix = inspect_all_physics_backends()
        self.assertEqual(tuple(matrix.keys()), SUPPORTED_PHYSICS_BACKENDS)
        self.assertEqual(len(matrix), 10)
        with tempfile.TemporaryDirectory() as tmp:
            xml_path, rec = build_floating_task_scene("G01", "wuji", output_dir=Path(tmp) / "g01")
            kin = create_kinematics_backend("mujoco_dls", xml_path, rec["robot"])
            q0 = np.zeros(len(kin.joint_names), dtype=np.float64)
            ik = kin.solve_wrist_pose(
                q0, "right", np.array([0.02, -0.05, 0.88]), np.array([0.0, 1.0, 0.0, 0.0])
            )
            self.assertTrue(ik.converged)

    def test_extensible_task_registration_and_audit(self) -> None:
        from unilab.tasks.dexhand.registry import unregister_floating_task

        spec_g01, _ = get_floating_task_spec("G01")
        register_floating_task("X99_CUSTOM", dict(spec_g01))
        try:
            audit = audit_floating_benchmark()
            self.assertEqual(audit["task_count"], 22)
        finally:
            unregister_floating_task("X99_CUSTOM")

    def test_four_pillars_and_eval_report_end_to_end(self) -> None:
        py_map = parse_python_map(f"mujoco={sys.executable}")
        self.assertEqual(py_map["mujoco"], sys.executable)

        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            acc = run_accuracy_suite(tpath / "acc", sim_backend="mujoco")
            self.assertEqual(acc["passed_cases"], 5)

            stab = run_stability_suite(
                tpath / "stab",
                sim_backend="mujoco",
                robot_kind="sharpa",
                tasks=["G01"],
                sim_dts=[0.002, 0.004, 0.010],
                reset_cycles=4,
            )
            self.assertTrue(stab["passed"])

            tput = run_throughput_suite(
                tpath / "tput",
                sim_backend="mujoco",
                robot_kind="sharpa",
                num_envs_list=[1, 4],
                warmup_steps=2,
                timed_steps=6,
                tier_ids=["T0_free_space"],
            )
            self.assertGreater(tput["peak_total_sps"], 100.0)

            run_floating_benchmark(
                "G01", tpath / "ref", robot_kind="sharpa", sim_backend="mujoco", steps=4, warmup_steps=0
            )
            run_floating_benchmark(
                "G01",
                tpath / "rep",
                robot_kind="sharpa",
                sim_backend="mujoco",
                replay_actions_path=tpath / "ref" / "actions.json",
                warmup_steps=0,
            )
            comp = compare_trajectory_files(
                tpath / "ref" / "trajectory.json", tpath / "rep" / "trajectory.json"
            )
            self.assertLess(comp["max_pos_diff_m"], 1e-6)

            crash = run_isolated_job(
                [sys.executable, "-c", "import os, signal; os.kill(os.getpid(), signal.SIGABRT)"],
                log_path=tpath / "crash.log",
                timeout_s=10.0,
            )
            self.assertEqual(crash["status"], "crashed_signal")

            manifest = run_eval_suite(
                tpath / "eval_out",
                sims=["mujoco"],
                preset="quick",
                pillars=["dex_tasks"],
                dex_tasks_override=["G01"],
                record_videos=False,
            )
            self.assertIn("mujoco", manifest["evaluated_backends"])
            self.assertEqual(len(manifest["backend_matrix"]), 10)
            self.assertTrue((tpath / "eval_out" / "report.html").is_file())
            self.assertTrue((tpath / "eval_out" / "report.md").is_file())

            task_cmp = run_task_eval_from_config(
                {
                    "task": "G01",
                    "robot": "sharpa",
                    "kinematics": "mujoco_dls",
                    "sim": "mujoco",
                    "backends": ["mujoco", "motrix"],
                    "render_mode": "none",
                    "num_envs": 2,
                    "warmup_steps": 0,
                    "steps": 4,
                    "output_dir": str(tpath / "task_eval"),
                },
                config_path=DEFAULT_TASK_EVAL_CONFIG,
            )
            self.assertEqual(task_cmp["closed_loop"]["mujoco"]["status"], "ok")
            self.assertEqual(task_cmp["closed_loop"]["motrix"]["status"], "ok")
            self.assertEqual(len(task_cmp["open_loop_consistency"]), 1)
            self.assertEqual(task_cmp["open_loop_consistency"][0]["status"], "ok")
            self.assertTrue(bool(task_cmp["category"]))
            self.assertTrue(Path(task_cmp["report_markdown"]).is_file())


if __name__ == "__main__":
    unittest.main()
