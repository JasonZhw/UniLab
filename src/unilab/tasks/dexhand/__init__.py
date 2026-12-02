"""Arm-free floating dexterous hand manipulation task domain for UniLab."""

from __future__ import annotations

from unilab.tasks.dexhand.asset_hub import (
    DEXHAND_ASSETS_ROOT,
    DEXHAND_CONF_ROOT,
    get_dexhand_assets_root,
    resolve_dexhand_asset,
    verify_dexhand_asset,
)
from unilab.tasks.dexhand.contracts import compare_trajectory_files, evaluate, validate_spec
from unilab.tasks.dexhand.mdp_terms import DexMeanHeight, DexObjectState, ObjectPose
from unilab.tasks.dexhand.registry import (
    SUPPORTED_HANDS,
    SUPPORTED_MODES,
    get_floating_task_spec,
    load_accuracy_profiles,
    load_eval_suite_config,
    load_floating_registry,
    profile_path_for_hand,
    register_floating_task,
    unregister_floating_task,
)

__all__ = [
    "DEXHAND_ASSETS_ROOT",
    "DEXHAND_CONF_ROOT",
    "DexMeanHeight",
    "DexObjectState",
    "ObjectPose",
    "SUPPORTED_HANDS",
    "SUPPORTED_MODES",
    "compare_trajectory_files",
    "evaluate",
    "get_dexhand_assets_root",
    "get_floating_task_spec",
    "load_accuracy_profiles",
    "load_eval_suite_config",
    "load_floating_registry",
    "profile_path_for_hand",
    "register_floating_task",
    "resolve_dexhand_asset",
    "validate_spec",
    "verify_dexhand_asset",
]
