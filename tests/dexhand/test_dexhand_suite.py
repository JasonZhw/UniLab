"""Comprehensive unit & integration tests for unilab.tasks.dexhand and scripts.dexhand."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

if not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts.dexhand.accuracy_suite import run_accuracy_suite
from scripts.dexhand.eval_suite import parse_python_map, run_eval_suite, run_isolated_job
from scripts.dexhand.eval_task import DEFAULT_TASK_EVAL_CONFIG, run_task_eval_from_config
from scripts.dexhand.floating_benchmark import (
    audit_floating_benchmark,
    build_floating_task_scene,
    run_floating_benchmark,
)
from scripts.dexhand.floating_hand import build_floating_hand
from scripts.dexhand.floating_signals import TaskSignalEvaluator
from scripts.dexhand.kinematics import create_kinematics_backend
from scripts.dexhand.physics_backend import SUPPORTED_PHYSICS_BACKENDS, inspect_all_physics_backends
from scripts.dexhand.stability_suite import run_stability_suite
from scripts.dexhand.throughput_suite import run_throughput_suite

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

    def test_staged_scoring_policy_protocols_and_multiseed_eval(self) -> None:
        import threading

        from scripts.dexhand.example_policies import AdaptiveChunkedGraspPolicy
        from scripts.dexhand.policy_runtime import create_policy_http_server

        from unilab.tasks.dexhand import get_task_instruction, list_tasks_by_suite_tier

        self.assertEqual(len(list_tasks_by_suite_tier("core")), 12)
        self.assertEqual(len(list_tasks_by_suite_tier("challenge")), 9)
        inst_g01 = get_task_instruction("G01")
        self.assertIn("apple", inst_g01["en"].lower())
        self.assertTrue(bool(inst_g01["zh"]))

        # Verify 0-100 milestone partial scoring differentiation on G01
        _, g01_contract = get_floating_task_spec("G01")
        g01_bench = g01_contract["benchmark"]
        idle_trace = {
            "task_id": "G01",
            "protocol_version": g01_bench["protocol_version"],
            "kind": "recorded",
            "complete": True,
            "frames": [
                {"t_s": 0.0, "signals": {"height_gain_m": 0.0, "speed_m_s": 0.0, "hand_contact": False, "dropped": False}},
                {"t_s": 0.1, "signals": {"height_gain_m": 0.0, "speed_m_s": 0.0, "hand_contact": False, "dropped": False}},
            ],
        }
        self.assertEqual(evaluate("G01", g01_bench, idle_trace)["score_0_100"], 0.0)

        partial_slip_trace = {
            "task_id": "G01",
            "protocol_version": g01_bench["protocol_version"],
            "kind": "recorded",
            "complete": True,
            "frames": [
                {"t_s": 0.0, "signals": {"height_gain_m": 0.0, "speed_m_s": 0.0, "hand_contact": False, "dropped": False}},
                {"t_s": 0.05, "signals": {"height_gain_m": 0.03, "speed_m_s": 0.02, "hand_contact": True, "dropped": False}},
                {"t_s": 0.10, "signals": {"height_gain_m": 0.005, "speed_m_s": 0.01, "hand_contact": False, "dropped": False}},
            ],
        }
        ev_partial = evaluate("G01", g01_bench, partial_slip_trace)
        self.assertFalse(ev_partial["success"])
        self.assertEqual(ev_partial["score_0_100"], 45.0)

        full_pass_trace = {
            "task_id": "G01",
            "protocol_version": g01_bench["protocol_version"],
            "kind": "recorded",
            "complete": True,
            "frames": [
                {
                    "t_s": round(0.05 * k, 4),
                    "signals": {
                        "height_gain_m": 0.0 if k == 0 else 0.08,
                        "speed_m_s": 0.0 if k == 0 else 0.01,
                        "hand_contact": False if k == 0 else True,
                        "dropped": False,
                    },
                }
                for k in range(26)
            ],
        }
        ev_full = evaluate("G01", g01_bench, full_pass_trace)
        self.assertTrue(ev_full["success"])
        self.assertEqual(ev_full["score_0_100"], 100.0)

        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            # 1) Sensor-only Python plugin policy with dual EGL RGB vision
            vis_rec = run_floating_benchmark(
                "G01",
                tpath / "vis_pol",
                robot_kind="sharpa",
                sim_backend="mujoco",
                steps=4,
                warmup_steps=0,
                policy_uri="scripts.dexhand.example_policies:VisionSensorDemoPolicy",
            )
            self.assertEqual(vis_rec["policy"]["information_tier"], "sensor_only")
            self.assertIn("vision", vis_rec["policy"]["accessed_modalities"])
            self.assertNotIn("object_state", vis_rec["policy"]["accessed_modalities"])

            # 2) Local HTTP policy server + multi-seed standard perturbation mode
            srv = create_policy_http_server(AdaptiveChunkedGraspPolicy(), host="127.0.0.1", port=0)
            port = srv.server_address[1]
            thr = threading.Thread(target=srv.serve_forever, daemon=True)
            thr.start()
            try:
                http_cmp = run_task_eval_from_config(
                    {
                        "task": "G01",
                        "robot": "sharpa",
                        "kinematics": "mujoco_dls",
                        "policy": f"http://127.0.0.1:{port}",
                        "backends": ["mujoco", "motrix"],
                        "eval_mode": "standard",
                        "seeds": [0, 1],
                        "perturb_xy_m": 0.02,
                        "perturb_yaw_rad": 0.15,
                        "render_mode": "none",
                        "num_envs": 2,
                        "warmup_steps": 0,
                        "steps": 6,
                        "output_dir": str(tpath / "http_eval"),
                    },
                    config_path=DEFAULT_TASK_EVAL_CONFIG,
                )
                self.assertEqual(http_cmp["closed_loop"]["mujoco"]["status"], "ok")
                self.assertEqual(http_cmp["closed_loop"]["motrix"]["status"], "ok")
                self.assertEqual(http_cmp["closed_loop"]["mujoco"]["episodes_evaluated"], 2)
                pol_meta = http_cmp["closed_loop"]["mujoco"]["receipt"]["policy"]
                self.assertEqual(pol_meta["information_tier"], "privileged_state")
                self.assertGreaterEqual(pol_meta["query_count"], 2)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_physbench_parameter_injection_wrist_mapping_and_e4a_bundle_export(self) -> None:
        """Verify PhysBench parameter parsing, 6-DoF Sharpa wrist roundtrip, trace.npz export, and A/B transfer."""
        import numpy as np
        from scripts.dexhand.eval_task import DEFAULT_TASK_EVAL_CONFIG, run_task_eval_from_config
        from scripts.dexhand.floating_benchmark import build_floating_task_scene
        from scripts.dexhand.physbench_bridge import (
            dexhand_to_unichord_qpos,
            normalize_physbench_parameters,
            resolve_physbench_contact_profile,
            resolve_timestep_preset,
            unichord_to_dexhand_qpos,
        )

        # 1) Timestep parity checks
        s_dt, c_dt, sub = resolve_timestep_preset(
            "unichord_50ms", default_sim_dt=0.004, default_ctrl_dt=0.004
        )
        self.assertAlmostEqual(s_dt, 0.002)
        self.assertAlmostEqual(c_dt, 0.05)
        self.assertEqual(sub, 25)
        with self.assertRaises(ValueError):
            resolve_timestep_preset(
                None,
                default_sim_dt=0.004,
                default_ctrl_dt=0.004,
                sim_dt_override=0.003,
                ctrl_dt_override=0.010,
            )

        # 2) External PhysBench 3-stage CMA-ES & Motrix 4-param JSON normalization
        stages_payload = {
            "run_id": "mjwarp-3stage-test",
            "stages": [
                {
                    "id": "normal_contact",
                    "parameters": [
                        {"key": "gap", "best": 1.6e-6},
                        {"key": "margin", "best": 3.1e-7},
                        {"key": "solref.0", "best": -71910.0},
                        {"key": "solref.1", "best": -88.0},
                        {"key": "solimp.2", "best": 8.85e-5},
                    ],
                },
                {
                    "id": "tangential_friction",
                    "parameters": [{"key": "friction.0", "best": 0.62}],
                },
                {
                    "id": "rotational_friction",
                    "parameters": [
                        {"key": "torsion", "best": 0.0054},
                        {"key": "rolling", "best": 5.6e-5},
                    ],
                },
            ],
        }
        norm_mjw = normalize_physbench_parameters(stages_payload, "mjwarp")
        self.assertEqual(norm_mjw["geom"]["solref"], [-71910.0, -88.0])
        self.assertAlmostEqual(norm_mjw["geom"]["solimp"][2], 8.85e-5)
        self.assertAlmostEqual(norm_mjw["geom"]["friction"][0], 0.62)

        mtx_cand_payload = {
            "candidate": 22,
            "proposal": {
                "parameters": {
                    "k": 18977.4,
                    "d": 498.3,
                    "width": 0.00108,
                    "margin": 0.00016,
                }
            },
        }
        norm_mtx = normalize_physbench_parameters(mtx_cand_payload, "motrix")
        self.assertEqual(norm_mtx["geom"]["solref"], [-18977.4, -498.3])
        self.assertAlmostEqual(norm_mtx["geom"]["solimp"][2], 0.00108)
        self.assertIsNotNone(resolve_physbench_contact_profile("physbench_calibrated", "motrix"))

        # 3) Bidirectional 6-DoF floating Sharpa wrist + 22 finger joint roundtrip (single & bimanual)
        rng = np.random.default_rng(42)
        for tid in ("G01", "I01"):
            _, sc_rec = build_floating_task_scene(tid, "sharpa")
            rmeta = sc_rec["robot"]
            dof = len(rmeta["joint_names"])
            q_batch = rng.uniform(-0.25, 0.25, size=(5, dof)).astype(np.float32)
            u_q, u_names = dexhand_to_unichord_qpos(q_batch, rmeta)
            self.assertEqual(u_q.shape, q_batch.shape)
            self.assertEqual(len(u_names), dof)
            self.assertTrue(any(n.endswith("wrist_px") for n in u_names))
            q_back, d_names = unichord_to_dexhand_qpos(u_q, rmeta)
            self.assertEqual(d_names, rmeta["joint_names"])
            np.testing.assert_allclose(q_back, q_batch, atol=1e-4, rtol=0)

        # 4) End-to-end Pre- vs Post-Calibration A/B run + trace.npz export + E4a contact fidelity
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            ab_res = run_task_eval_from_config(
                {
                    "task": "G01",
                    "robot": "sharpa",
                    "kinematics": "mujoco_dls",
                    "policy": "builtin",
                    "backends": ["mujoco", "motrix"],
                    "compare_contact_profiles": ["default", "physbench_calibrated"],
                    "export_physbench_bundle": True,
                    "eval_mode": "deterministic",
                    "render_mode": "none",
                    "num_envs": 2,
                    "warmup_steps": 0,
                    "steps": 6,
                    "output_dir": str(tpath / "ab_eval"),
                },
                config_path=DEFAULT_TASK_EVAL_CONFIG,
            )
            self.assertEqual(len(ab_res["backend_transfer"]), 2)
            self.assertTrue(Path(ab_res["report_markdown"]).is_file())
            self.assertTrue(Path(ab_res["summary_json"]).is_file())

            cal_res = ab_res["per_profile"]["physbench_calibrated"]
            self.assertEqual(len(cal_res["physbench_e4a_fidelity"]), 1)
            e4 = cal_res["physbench_e4a_fidelity"][0]
            self.assertEqual(e4["status"], "ok")
            self.assertTrue(e4["contact_fidelity_available"])
            self.assertIsNotNone(e4["contact_slot_iou"])
            self.assertIsNotNone(e4["net_force_rmse_n"])

            bundle_dir = (
                Path(cal_res["output_dir"]) / "mujoco" / "closed_loop" / "physbench_bundle"
            )
            self.assertTrue((bundle_dir / "trace.npz").is_file())
            self.assertTrue((bundle_dir / "metadata.json").is_file())
            tr = np.load(bundle_dir / "trace.npz")
            self.assertEqual(tr["object_quat_wxyz"].shape[-1], 4)
            self.assertTrue(bool(tr["contact_available"]))
            self.assertEqual(tr["contact_force_w"].shape[-1], 3)


if __name__ == "__main__":
    unittest.main()
