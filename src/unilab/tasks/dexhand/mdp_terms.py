"""Pure-PyTorch Manager observation and metric terms for dexhand manipulation tasks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from unilab.tasks.dexhand.asset_hub import resolve_dexhand_asset
from unilab.tasks.dexhand.insert_geometry import geometry_checks


def source_boxes(device: torch.device | str) -> tuple[torch.Tensor, torch.Tensor]:
    """Load pinned RoboDojo I01 oriented bounding boxes with SHA-256 verification."""
    manifest_path = resolve_dexhand_asset("asset_manifests/I01-robodojo.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    boxes: dict[str, torch.Tensor] = {}
    for entry in manifest["files"]:
        if Path(entry["local_path"]).name != "metadata.json":
            continue
        path = resolve_dexhand_asset(entry["local_path"])
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
            raise ValueError(f"Source metadata checksum mismatch: {path}")
        boxes[path.parent.parent.name] = torch.tensor(
            json.loads(raw)["geometry"]["oriented_bbox"]["vertices"],
            dtype=torch.float64,
            device=device,
        )
    return boxes["test_tube"], boxes["test_tube_slot"]


class ObjectPose:
    """Device-resident body pose observation term (supports unified or split multi-root entities)."""

    def __init__(self, cfg: Any, env: Any) -> None:
        self.entity_name = cfg.params["entity_name"]
        self.tensor_body_names = tuple(cfg.params["body_names"])
        if not self.tensor_body_names or len(set(self.tensor_body_names)) != len(
            self.tensor_body_names
        ):
            raise ValueError("Declare nonempty, unique body names")

    def read_states(
        self, env: Any
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(pos_w, quat_w, lin_vel_w, ang_vel_w)`` across tracked bodies."""
        if self.entity_name in env.scene.entities:
            v = env.scene.read_plan.body_tensor_view(
                env.scene[self.entity_name], self.tensor_body_names
            )
            return v.pos_w, v.quat_w, v.lin_vel_w, v.ang_vel_w
        pos_list, quat_list, lin_list, ang_list = [], [], [], []
        for qual_name in self.tensor_body_names:
            ent_key = qual_name.split("/", 1)[0]
            v = env.scene.read_plan.body_tensor_view(env.scene[ent_key], (qual_name,))
            pos_list.append(v.pos_w)
            quat_list.append(v.quat_w)
            lin_list.append(v.lin_vel_w)
            ang_list.append(v.ang_vel_w)
        return (
            torch.cat(pos_list, dim=1),
            torch.cat(quat_list, dim=1),
            torch.cat(lin_list, dim=1),
            torch.cat(ang_list, dim=1),
        )

    def __call__(self, env: Any, entity_name: str, body_names: Any) -> torch.Tensor:
        if env.scene.read_plan is None:
            return torch.zeros((env.num_envs, len(self.tensor_body_names) * 7), device=env.device)
        pos_w, quat_w, _lin, _ang = self.read_states(env)
        return torch.cat((pos_w, quat_w), dim=-1).flatten(start_dim=1)


class DexObjectState(ObjectPose):
    """Full 13-D ``(pos_w, quat_w, lin_vel_w, ang_vel_w)`` per tracked rigid body."""

    def __call__(self, env: Any, entity_name: str, body_names: Any) -> torch.Tensor:
        if env.scene.read_plan is None:
            return torch.zeros((env.num_envs, len(self.tensor_body_names) * 13), device=env.device)
        pos_w, quat_w, lin_vel_w, ang_vel_w = self.read_states(env)
        return torch.cat(
            (pos_w, quat_w, lin_vel_w, ang_vel_w), dim=-1
        ).flatten(start_dim=1)


class DexMeanHeight(ObjectPose):
    """Mean world-Z height metric across tracked object bodies."""

    def __call__(self, env: Any, entity_name: str, body_names: Any) -> torch.Tensor:
        pos_w, _q, _lv, _av = self.read_states(env)
        return pos_w[..., 2].mean(dim=1)


class SourceGeometry(ObjectPose):
    """I01 tube-in-rack tensor geometry observation."""

    def __init__(self, cfg: Any, env: Any) -> None:
        super().__init__(cfg, env)
        unprefixed = tuple(b.split("/", 1)[-1] for b in self.tensor_body_names)
        if unprefixed != ("tube0", "tube1", "tube2", "slot"):
            raise ValueError("Source geometry requires tube0, tube1, tube2, slot in order")
        self.tube_bbox, self.rack_bbox = source_boxes(env.device)

    def checks(self, env: Any) -> torch.Tensor:
        pos_w, quat_w, _lv, _av = self.read_states(env)
        return geometry_checks(pos_w, quat_w, self.tube_bbox, self.rack_bbox)

    def __call__(self, env: Any, entity_name: str, body_names: Any) -> torch.Tensor:
        if env.scene.read_plan is None:
            return torch.zeros((env.num_envs, 9), device=env.device)
        return self.checks(env).float().flatten(start_dim=1)


class SourceGeometryCount(SourceGeometry):
    def __call__(self, env: Any, entity_name: str, body_names: Any) -> torch.Tensor:
        return self.checks(env).all(dim=-1).sum(dim=-1).float()


def reset_mapped_entities_to_default(env: Any, env_ids: torch.Tensor) -> None:
    """Restore default root and joint states per entity for composed ``entity_assets`` scenes."""
    dev = torch.device(env.device)
    reset_mask = env.event_term_mask_buffer.scatter(env_ids)
    origins = env.scene.env_origins(dev)
    for ent_name in env.scene.entities:
        asset = env.scene[ent_name]
        try:
            root_states = asset.data.default_root_state(dev).clone()
            root_states[:, 0:3] = root_states[:, 0:3] + origins.to(dtype=root_states.dtype)
            asset.write_root_state_tensor_to_sim(root_states, reset_mask)
        except (NotImplementedError, ValueError):
            pass
        try:
            if asset.joint_names:
                qpos = asset.data.default_joint_pos(dev).clone()
                qvel = asset.data.default_joint_vel(dev).clone()
                asset.write_joint_state_to_sim_mask(qpos, qvel, reset_mask)
        except (NotImplementedError, ValueError):
            pass


__all__ = [
    "DexMeanHeight",
    "DexObjectState",
    "ObjectPose",
    "SourceGeometry",
    "SourceGeometryCount",
    "reset_mapped_entities_to_default",
    "source_boxes",
]
