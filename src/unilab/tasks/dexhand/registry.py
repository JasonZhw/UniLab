"""Task and robot profile registry for the 21+ floating dexterous hand tasks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from unilab.tasks.dexhand.asset_hub import DEXHAND_CONF_ROOT
from unilab.tasks.dexhand.contracts import validate_spec

SUPPORTED_HANDS: tuple[str, ...] = ("wuji", "allegro", "sharpa")
SUPPORTED_MODES: tuple[str, ...] = ("single_right", "single_left", "bimanual")

FLOATING_REGISTRY_PATH: Path = DEXHAND_CONF_ROOT / "floating_tasks.json"
ACCURACY_PROFILE_PATH: Path = DEXHAND_CONF_ROOT / "accuracy_microbenchmarks.json"
EVAL_SUITE_CONFIG_PATH: Path = DEXHAND_CONF_ROOT / "eval_suite.json"

_CUSTOM_FLOATING_TASKS: dict[str, dict[str, Any]] = {}


def resolve_contract_path(contract_rel: str | Path) -> Path:
    p = Path(contract_rel)
    if p.is_absolute() and p.is_file():
        return p
    cand = DEXHAND_CONF_ROOT / p
    if cand.is_file():
        return cand
    raise FileNotFoundError(f"Task contract file not found under {DEXHAND_CONF_ROOT}: {contract_rel}")


def profile_path_for_hand(kind: str) -> Path:
    if kind not in SUPPORTED_HANDS:
        raise ValueError(f"Unsupported floating hand {kind!r}; expected one of {SUPPORTED_HANDS}")
    return DEXHAND_CONF_ROOT / "robots" / f"floating_{kind}.json"


def register_floating_task(task_id: str, spec: dict[str, Any]) -> None:
    """Programmatically register a new floating-hand manipulation task (#22+) at runtime."""
    contract_rel = spec.get("contract")
    if not contract_rel:
        raise ValueError(f"Task {task_id} must declare a 'contract' JSON path")
    contract_path = resolve_contract_path(contract_rel)
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    errs = validate_spec(contract.get("benchmark"))
    if errs:
        raise ValueError(f"Invalid benchmark contract for {task_id}: {'; '.join(errs)}")
    _CUSTOM_FLOATING_TASKS[task_id] = dict(spec)


def unregister_floating_task(task_id: str) -> None:
    """Remove a dynamically registered custom task."""
    _CUSTOM_FLOATING_TASKS.pop(task_id, None)


def load_floating_registry() -> dict[str, dict[str, Any]]:
    raw = json.loads(FLOATING_REGISTRY_PATH.read_text(encoding="utf-8"))
    merged = dict(raw["tasks"])
    merged.update(_CUSTOM_FLOATING_TASKS)
    return merged


def get_floating_task_spec(task_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    tasks = load_floating_registry()
    if task_id not in tasks:
        raise ValueError(f"Unknown floating task {task_id!r}; known: {sorted(tasks)}")
    spec = tasks[task_id]
    contract_path = resolve_contract_path(spec["contract"])
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    errs = validate_spec(contract.get("benchmark"))
    if errs:
        raise ValueError(f"{task_id}: invalid contract: {'; '.join(errs)}")
    return spec, contract


def load_accuracy_profiles() -> dict[str, dict[str, Any]]:
    raw = json.loads(ACCURACY_PROFILE_PATH.read_text(encoding="utf-8"))
    return dict(raw["benchmarks"])


def load_eval_suite_config(path: Path | None = None) -> dict[str, Any]:
    """Load the multi-engine evaluation suite configuration."""
    cfg_path = Path(path) if path is not None else EVAL_SUITE_CONFIG_PATH
    return json.loads(cfg_path.read_text(encoding="utf-8"))


__all__ = [
    "ACCURACY_PROFILE_PATH",
    "EVAL_SUITE_CONFIG_PATH",
    "FLOATING_REGISTRY_PATH",
    "SUPPORTED_HANDS",
    "SUPPORTED_MODES",
    "get_floating_task_spec",
    "load_accuracy_profiles",
    "load_eval_suite_config",
    "load_floating_registry",
    "profile_path_for_hand",
    "register_floating_task",
    "resolve_contract_path",
    "unregister_floating_task",
]
