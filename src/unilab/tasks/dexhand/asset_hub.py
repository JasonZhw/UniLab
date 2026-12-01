"""Hybrid local + Hugging Face Asset Hub resolver for the dexhand task domain.

Essential floating-hand (``wuji``, ``allegro``, ``sharpa``) and 21-task object
assets ship under ``src/unilab/assets/dexhand/`` for offline out-of-the-box
execution. Additional or future heavy task assets fall back to ``DEXHAND_ASSETS_PATH``
or on-demand download from Hugging Face Hub (``DEXHAND_HF_REPO_ID``, defaulting to
``unilabsim/unilab-dexhand``), matching ``unilab.assets.hub`` cold-path semantics.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

from unilab.assets import ASSETS_ROOT_PATH

DEXHAND_ASSETS_ROOT: Path = ASSETS_ROOT_PATH / "dexhand"
DEXHAND_CONF_ROOT: Path = Path(__file__).resolve().parents[2] / "conf" / "dexhand"
DEFAULT_DEXHAND_HF_REPO_ID = "unilabsim/unilab-dexhand"


def get_dexhand_assets_root() -> Path:
    """Return the active dexhand asset root (respecting ``DEXHAND_ASSETS_PATH``)."""
    override = os.environ.get("DEXHAND_ASSETS_PATH", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return DEXHAND_ASSETS_ROOT


def resolve_dexhand_asset(rel_path: str | Path, *, allow_hf_download: bool = True) -> Path:
    """Resolve a dexhand-relative path locally, falling back to Hugging Face Hub if absent."""
    p = Path(rel_path)
    if p.is_absolute() and p.exists():
        return p.resolve()

    rel_posix = p.as_posix().lstrip("/")
    for candidate_root in (get_dexhand_assets_root(), DEXHAND_ASSETS_ROOT):
        cand = candidate_root / rel_posix
        if cand.exists():
            return cand.resolve()

    if not allow_hf_download:
        raise FileNotFoundError(
            f"Dexhand asset not found locally under {get_dexhand_assets_root()}: {rel_posix}"
        )

    repo_id = os.environ.get("DEXHAND_HF_REPO_ID", DEFAULT_DEXHAND_HF_REPO_ID).strip()
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise FileNotFoundError(
            f"Dexhand asset '{rel_posix}' missing locally and huggingface_hub is unavailable"
        ) from exc

    downloaded = hf_hub_download(
        repo_id=repo_id,
        filename=rel_posix,
        repo_type="dataset",
        local_dir=str(get_dexhand_assets_root()),
    )
    return Path(downloaded).resolve()


def verify_dexhand_asset(entry: dict[str, Any], *, allow_hf_download: bool = True) -> dict[str, Any]:
    """Verify SHA-256 and byte size of a manifest asset entry."""
    rel = str(entry["local_path"])
    try:
        path = resolve_dexhand_asset(rel, allow_hf_download=allow_hf_download)
    except Exception:
        return {"local_path": rel, "status": "missing"}
    if not path.is_file():
        return {"local_path": rel, "status": "missing"}
    raw = path.read_bytes()
    if "size_bytes" in entry and len(raw) != int(entry["size_bytes"]):
        return {"local_path": rel, "status": "size_mismatch"}
    if "sha256" in entry and hashlib.sha256(raw).hexdigest() != str(entry["sha256"]):
        return {"local_path": rel, "status": "checksum_mismatch"}
    return {"local_path": rel, "status": "verified", "resolved_path": str(path)}


__all__ = [
    "DEFAULT_DEXHAND_HF_REPO_ID",
    "DEXHAND_ASSETS_ROOT",
    "DEXHAND_CONF_ROOT",
    "get_dexhand_assets_root",
    "resolve_dexhand_asset",
    "verify_dexhand_asset",
]
