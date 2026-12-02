"""Contract validator, episode trace evaluator, and cross-engine consistency comparator."""

from __future__ import annotations

import json
import math
import operator
from pathlib import Path
from typing import Any

OPS = {
    "lt": operator.lt,
    "le": operator.le,
    "gt": operator.gt,
    "ge": operator.ge,
    "eq": operator.eq,
}


def finite_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def validate_spec(spec: Any) -> list[str]:
    """Return human-readable validation errors; reject ambiguous or empty criteria."""
    errors: list[str] = []
    if not isinstance(spec, dict):
        return ["benchmark must be an object"]
    signals = spec.get("signals")
    if not isinstance(signals, dict) or not signals:
        return ["signals must be a nonempty object"]
    for name, info in signals.items():
        if not isinstance(info, dict) or info.get("type") not in ("number", "boolean"):
            errors.append(f"{name}: invalid signal type")
            continue
        if any(not isinstance(info.get(k), str) or not info[k].strip() for k in ("unit", "definition")):
            errors.append(f"{name}: unit and definition required")
    if (
        not isinstance(spec.get("protocol_version"), str)
        or not spec["protocol_version"].strip()
        or spec.get("status") != "draft"
    ):
        errors.append("explicit draft protocol version required")

    def rule_check(rule: Any) -> None:
        if not isinstance(rule, dict):
            errors.append("rule must be an object")
            return
        groups = [key for key in ("all", "any") if key in rule]
        if groups:
            if len(rule) != 1 or not isinstance(rule[groups[0]], list) or not rule[groups[0]]:
                errors.append("all/any requires a nonempty rule list")
                return
            for child in rule[groups[0]]:
                rule_check(child)
            return
        if set(rule) != {"signal", "op", "value"}:
            errors.append("leaf requires signal, op, value only")
            return
        if not isinstance(rule["signal"], str) or not isinstance(rule["op"], str):
            errors.append("signal and operator must be strings")
            return
        info = signals.get(rule["signal"], {})
        if not isinstance(info, dict):
            info = {}
        if rule["op"] not in OPS or not info:
            errors.append("unknown signal or operator")
        elif info.get("type") == "boolean":
            if rule["op"] != "eq" or type(rule["value"]) is not bool:
                errors.append("boolean rule requires eq and a boolean value")
        elif not finite_number(rule["value"]):
            errors.append("numeric rule requires a finite numeric threshold")

    success = spec.get("success", {})
    if not isinstance(success, dict):
        return errors + ["success must be an object"]
    mode = success.get("mode")
    if mode not in ("final", "hold", "sequence"):
        errors.append("invalid success mode")
    allowed = {"mode", "rule"}
    if mode == "hold":
        allowed.add("hold_s")
    elif mode == "sequence":
        allowed.add("sequence")
    if set(success) - allowed:
        errors.append("success contains options unrelated to its mode")
    rule_check(success.get("rule"))
    if mode == "hold" and (not finite_number(success.get("hold_s")) or success["hold_s"] <= 0):
        errors.append("hold duration must be positive")
    if mode == "sequence":
        sequence = success.get("sequence")
        if not isinstance(sequence, list) or not sequence:
            errors.append("sequence requires ordered rules")
        else:
            for rule in sequence:
                rule_check(rule)
    if spec.get("initial") is not None:
        rule_check(spec["initial"])
    for section in ("failures", "stages", "metrics"):
        items = spec.get(section)
        if not isinstance(items, list):
            errors.append(f"{section} must be a list")
            continue
        names: set[str] = set()
        stage_weight_sum = 0.0
        for item in items:
            if (
                not isinstance(item, dict)
                or not isinstance(item.get("name"), str)
                or not item["name"].strip()
                or item["name"] in names
            ):
                errors.append(f"{section}: each item needs a unique name")
                continue
            names.add(item["name"])
            if section != "metrics":
                rule_check(item.get("rule"))
                if section == "stages":
                    if "eval_at" in item and item["eval_at"] not in ("final", "ever"):
                        errors.append(f"stages.{item['name']}: eval_at must be 'final' or 'ever'")
                    if "weight" in item:
                        if not finite_number(item["weight"]) or item["weight"] < 0 or item["weight"] > 100:
                            errors.append(f"stages.{item['name']}: weight must be in [0, 100]")
                        else:
                            stage_weight_sum += float(item["weight"])
            elif (
                not isinstance(item.get("signal"), str)
                or item["signal"] not in signals
                or item.get("reduce") not in ("final", "min", "max")
            ):
                errors.append("invalid metric signal or reduction")
        if section == "stages" and stage_weight_sum > 100.0 + 1e-6:
            errors.append("stages total weight cannot exceed 100")
    episode = spec.get("episode", {})
    for key in ("timeout_s", "max_sample_gap_s"):
        if not isinstance(episode, dict) or not finite_number(episode.get(key)) or episode[key] <= 0:
            errors.append(f"{key} must be positive seconds")
    return errors


def rule_signals(rule: dict[str, Any]) -> set[str]:
    if "signal" in rule:
        return {rule["signal"]}
    return set().union(*(rule_signals(child) for children in rule.values() for child in children))


def check_rule(rule: dict[str, Any], values: dict[str, Any]) -> bool | None:
    if "signal" in rule:
        value = values.get(rule["signal"])
        return None if value is None else OPS[rule["op"]](value, rule["value"])
    key = next(iter(rule))
    results = [check_rule(child, values) for child in rule[key]]
    if key == "all" and False in results:
        return False
    if key == "any" and True in results:
        return True
    if None in results:
        return None
    return all(results) if key == "all" else any(results)


def evaluate(task_id: str, spec: dict[str, Any], trace: dict[str, Any]) -> dict[str, Any]:
    errors = validate_spec(spec)
    if errors:
        raise ValueError("; ".join(errors))
    if (
        not isinstance(trace, dict)
        or trace.get("task_id") != task_id
        or trace.get("protocol_version") != spec["protocol_version"]
    ):
        raise ValueError("Trace task_id/protocol_version does not match configuration")
    if trace.get("kind") not in ("synthetic", "recorded") or type(trace.get("complete")) is not bool:
        raise ValueError("Trace requires kind=synthetic/recorded and boolean complete")
    frames = trace.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError("Trace requires nonempty frames")
    previous = None
    for frame in frames:
        if not isinstance(frame, dict) or not finite_number(frame.get("t_s")) or frame["t_s"] < 0:
            raise ValueError("Frame requires finite nonnegative time")
        now = frame["t_s"]
        if previous is None and now != 0:
            raise ValueError("Trace must start at episode time zero")
        if previous is not None and (
            now <= previous or now - previous > spec["episode"]["max_sample_gap_s"] + 1e-9
        ):
            raise ValueError("Times must increase without exceeding max_sample_gap_s")
        previous = now
        if now > spec["episode"]["timeout_s"] + 1e-9:
            raise ValueError("Trace extends past the configured episode deadline")
        values = frame.get("signals")
        if not isinstance(values, dict):
            raise ValueError("Frame signals must be an object")
        for name, value in values.items():
            if name not in spec["signals"]:
                raise ValueError(f"Undeclared signal: {name}")
            if value is None:
                continue
            kind = spec["signals"][name]["type"]
            if (kind == "boolean" and type(value) is not bool) or (
                kind == "number" and not finite_number(value)
            ):
                raise ValueError(f"Invalid value for {name}")

    success_cfg = spec["success"]
    required = rule_signals(success_cfg["rule"])
    for item in spec["failures"]:
        required |= rule_signals(item["rule"])
    for rule in success_cfg.get("sequence", []):
        required |= rule_signals(rule)
    missing = {name for frame in frames for name in required if frame["signals"].get(name) is None}
    initial = check_rule(spec["initial"], frames[0]["signals"]) if spec.get("initial") else True
    if spec.get("initial"):
        missing |= {
            name for name in rule_signals(spec["initial"]) if frames[0]["signals"].get(name) is None
        }
    failure = None
    failure_time = None
    hold_start = None
    sequence_index = 0
    completion = None
    passed = False
    for frame in frames:
        now, values = frame["t_s"], frame["signals"]
        for item in spec["failures"]:
            if failure is None and check_rule(item["rule"], values) is True:
                failure, failure_time = item["name"], now
        condition = check_rule(success_cfg["rule"], values)
        mode = success_cfg["mode"]
        if mode == "hold":
            hold_start = (now if hold_start is None else hold_start) if condition is True else None
            passed = hold_start is not None and now - hold_start + 1e-9 >= success_cfg["hold_s"]
        elif mode == "sequence":
            sequence = success_cfg["sequence"]
            if sequence_index < len(sequence) and check_rule(sequence[sequence_index], values) is True:
                sequence_index += 1
            passed = sequence_index == len(sequence) and condition is True
        else:
            passed = condition is True
        if passed and completion is None:
            completion = now
        if not passed:
            completion = None

    success: bool | None = passed
    reason = None
    if initial is not True:
        success, reason = None, "invalid_initial_state" if initial is False else "missing_initial_state"
    elif failure:
        success, reason = False, failure
    elif missing or not trace["complete"]:
        success, reason = None, "missing_observation" if missing else "incomplete_trace"
    elif not success:
        reason = "timeout" if frames[-1]["t_s"] >= spec["episode"]["timeout_s"] else "criteria_not_met"

    metrics: dict[str, Any] = {}
    for metric in spec["metrics"]:
        values_list = [frame["signals"].get(metric["signal"]) for frame in frames]
        if metric["reduce"] == "final":
            value = values_list[-1]
        elif any(v is None for v in values_list):
            value = None
        else:
            value = (min if metric["reduce"] == "min" else max)(values_list)
        metrics[metric["name"]] = value
    stages: dict[str, bool | None] = {}
    for stage in spec["stages"]:
        eval_at = stage.get("eval_at", "final")
        if eval_at == "ever":
            frame_checks = [check_rule(stage["rule"], f["signals"]) for f in frames]
            if True in frame_checks:
                stages[stage["name"]] = True
            elif None in frame_checks:
                stages[stage["name"]] = None
            else:
                stages[stage["name"]] = False
        else:
            stages[stage["name"]] = check_rule(stage["rule"], frames[-1]["signals"])

    stage_fraction = (
        sum(v is True for v in stages.values()) / len(stages)
        if stages and all(v is not None for v in stages.values())
        else None
    )

    score_0_100: float | None = None
    stage_points: dict[str, float] = {}
    if success is not None and (not stages or stage_fraction is not None):
        has_weights = any("weight" in s for s in spec["stages"])
        if has_weights:
            total_stage_w = sum(float(s.get("weight", 0.0)) for s in spec["stages"])
            bonus = max(0.0, 100.0 - total_stage_w)
            earned = 0.0
            for s in spec["stages"]:
                w = float(s.get("weight", 0.0))
                pts = w if stages[s["name"]] is True else 0.0
                stage_points[s["name"]] = round(pts, 2)
                earned += pts
            if success is True:
                stage_points["full_contract_bonus"] = round(bonus, 2)
                earned += bonus
            else:
                stage_points["full_contract_bonus"] = 0.0
            score_0_100 = round(min(100.0, max(0.0, earned)), 2)
        else:
            if stages and stage_fraction is not None:
                per_w = 70.0 / len(stages)
                for s in spec["stages"]:
                    stage_points[s["name"]] = round(per_w if stages[s["name"]] is True else 0.0, 2)
                stage_points["full_contract_bonus"] = 30.0 if success is True else 0.0
                score_0_100 = round(70.0 * stage_fraction + (30.0 if success is True else 0.0), 2)
            else:
                score_0_100 = 100.0 if success is True else 0.0

    return {
        "task_id": task_id,
        "protocol_version": spec["protocol_version"],
        "input_kind": trace["kind"],
        "evaluation_scope": "declared_observations_only",
        "success": success,
        "score_0_100": score_0_100,
        "stage_points": stage_points,
        "completion_time_s": completion if success is True else None,
        "failure_reason": reason,
        "first_failure_time_s": failure_time,
        "missing_signals": sorted(missing),
        "metrics": metrics,
        "terminal_stages": stages,
        "terminal_stage_fraction": stage_fraction,
        "official_source_score": None,
        "note": "Draft protocol result; synthetic input is not a robot result. Stage fraction is not a source benchmark score.",
    }


def compare_trajectory_files(
    ref_traj_path: Path,
    cand_traj_path: Path,
    *,
    pos_diverge_thresh_m: float = 0.005,
    rot_diverge_thresh_rad: float = 0.10,
) -> dict[str, Any]:
    """Compare two open-loop replay trajectories (consistency, NOT physical accuracy)."""
    ref = json.loads(Path(ref_traj_path).read_text(encoding="utf-8"))
    cand = json.loads(Path(cand_traj_path).read_text(encoding="utf-8"))
    ref_frames = ref["frames"]
    cand_frames = cand["frames"]
    n = min(len(ref_frames), len(cand_frames))
    body_names = ref["entity_bodies"]

    max_pos_diff = 0.0
    max_rot_diff = 0.0
    pos_sum_sq = 0.0
    sample_count = 0
    first_div_step: int | None = None
    first_div_time_s: float | None = None

    for k in range(n):
        rf = ref_frames[k]
        cf = cand_frames[k]
        for b_idx in range(len(body_names)):
            pa = rf["body_pos_w"][b_idx]
            pb = cf["body_pos_w"][b_idx]
            qa = rf["body_quat_w"][b_idx]
            qb = cf["body_quat_w"][b_idx]
            dist = math.sqrt(sum((u - v) ** 2 for u, v in zip(pa, pb)))
            norm = math.sqrt(sum(u * u for u in qa) * sum(v * v for v in qb))
            dot = abs(sum(u * v for u, v in zip(qa, qb)) / max(norm, 1e-12))
            ang = 2.0 * math.acos(min(1.0, dot))
            max_pos_diff = max(max_pos_diff, dist)
            max_rot_diff = max(max_rot_diff, ang)
            pos_sum_sq += dist * dist
            sample_count += 1
            if first_div_step is None and (
                dist > pos_diverge_thresh_m or ang > rot_diverge_thresh_rad
            ):
                first_div_step = int(rf["step"])
                first_div_time_s = float(rf["t_s"])

    return {
        "task_id": ref["task_id"],
        "reference_backend": ref["sim_backend"],
        "candidate_backend": cand["sim_backend"],
        "control_mode": cand.get("control_mode", "open_loop_replay"),
        "interpretation": "simulation_consistency_not_physical_accuracy",
        "compared_frames": n,
        "pos_rmse_m": round(math.sqrt(pos_sum_sq / max(sample_count, 1)), 6),
        "max_pos_diff_m": round(max_pos_diff, 6),
        "max_rot_diff_rad": round(max_rot_diff, 6),
        "first_divergence_step": first_div_step,
        "first_divergence_time_s": first_div_time_s,
    }


__all__ = [
    "compare_trajectory_files",
    "evaluate",
    "validate_spec",
]
