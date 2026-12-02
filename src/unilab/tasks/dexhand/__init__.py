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
from unilab.tasks.dexhand.policy_protocol import (
    OBSERVATION_MODALITIES,
    SUPPORTED_ACTION_MODES,
    DexPolicy,
    ObservationAccessTracker,
    PolicySpec,
    classify_information_tier,
)
from unilab.tasks.dexhand.registry import (
    SUPPORTED_HANDS,
    SUPPORTED_MODES,
    SUPPORTED_SUITE_TIERS,
    get_floating_task_spec,
    get_task_instruction,
    list_tasks_by_suite_tier,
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
    "DexPolicy",
    "OBSERVATION_MODALITIES",
    "ObjectPose",
    "ObservationAccessTracker",
    "PolicySpec",
    "SUPPORTED_ACTION_MODES",
    "SUPPORTED_HANDS",
    "SUPPORTED_MODES",
    "SUPPORTED_SUITE_TIERS",
    "classify_information_tier",
    "compare_trajectory_files",
    "evaluate",
    "get_dexhand_assets_root",
    "get_floating_task_spec",
    "get_task_instruction",
    "list_tasks_by_suite_tier",
    "load_accuracy_profiles",
    "load_eval_suite_config",
    "load_floating_registry",
    "profile_path_for_hand",
    "register_floating_task",
    "resolve_dexhand_asset",
    "unregister_floating_task",
    "validate_spec",
    "verify_dexhand_asset",
]
