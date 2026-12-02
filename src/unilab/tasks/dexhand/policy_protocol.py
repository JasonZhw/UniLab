"""Standardized Policy interface and modality-access tracking for dexhand evaluation."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

SUPPORTED_ACTION_MODES: tuple[str, ...] = ("joint_pos", "delta_joint_pos")
OBSERVATION_MODALITIES: tuple[str, ...] = (
    "proprio",
    "vision",
    "contact",
    "language",
    "object_state",
)


@dataclass(frozen=True)
class PolicySpec:
    """Declarative metadata for a benchmarked dexterous manipulation policy."""

    name: str
    action_mode: str = "joint_pos"
    chunk_size: int = 1
    action_horizon: int = 1
    enable_vision: bool = False

    def __post_init__(self) -> None:
        """Validate action mode and action-chunking parameters."""
        if not self.name or not self.name.strip():
            raise ValueError("PolicySpec.name must be a non-empty string")
        if self.action_mode not in SUPPORTED_ACTION_MODES:
            raise ValueError(
                f"Unsupported action_mode {self.action_mode!r}; expected {SUPPORTED_ACTION_MODES}"
            )
        if self.chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {self.chunk_size}")
        if self.action_horizon < 1 or self.action_horizon > self.chunk_size:
            raise ValueError(
                f"action_horizon must be in [1, chunk_size={self.chunk_size}], got {self.action_horizon}"
            )


class DexPolicy:
    """Base interface for policies evaluated in ``unilab.tasks.dexhand``."""

    spec: PolicySpec = PolicySpec(name="base_policy")

    def reset(
        self,
        *,
        task_id: str,
        robot_kind: str,
        instruction: Mapping[str, str],
        joint_names: tuple[str, ...],
    ) -> None:
        """Reset internal policy state at the start of an episode."""

    def act(self, obs: Mapping[str, Any]) -> Any:
        """Compute a single joint command ``(dof,)`` or an action chunk ``(K, dof)``."""
        raise NotImplementedError("Subclasses of DexPolicy must implement act(obs)")


def classify_information_tier(accessed_modalities: Iterable[str]) -> str:
    """Classify policy observation usage into a transparent leaderboard tier."""
    mods = set(accessed_modalities)
    if "object_state" in mods:
        return "privileged_state"
    if "vision" in mods or "contact" in mods:
        return "sensor_only"
    return "proprio_only"


class ObservationAccessTracker(Mapping[str, Any]):
    """Read-only mapping wrapper that records which observation modalities a policy inspects."""

    def __init__(self, payload: Mapping[str, Any], recorded_set: set[str]) -> None:
        """Initialize wrapper around a single-step ``obs_dict`` and shared ``recorded_set``."""
        self._payload = payload
        self._recorded = recorded_set

    def __getitem__(self, key: str) -> Any:
        val = self._payload[key]
        if key in OBSERVATION_MODALITIES and val is not None:
            self._recorded.add(key)
        return val

    def get(self, key: str, default: Any = None) -> Any:
        if key in self._payload:
            val = self._payload[key]
            if key in OBSERVATION_MODALITIES and val is not None:
                self._recorded.add(key)
            return val
        return default

    def __iter__(self) -> Iterator[str]:
        return iter(self._payload)

    def __len__(self) -> int:
        return len(self._payload)


__all__ = [
    "DexPolicy",
    "OBSERVATION_MODALITIES",
    "ObservationAccessTracker",
    "PolicySpec",
    "SUPPORTED_ACTION_MODES",
    "classify_information_tier",
]
