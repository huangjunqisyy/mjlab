from __future__ import annotations

from dataclasses import dataclass

import torch

from mjlab.entity import Entity
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import quat_apply

from .compat_spec import (
  MimicKitSmpRawFrameContract,
  SyntheticKeyBodySpec,
  build_unitree_g1_raw_frame_contract,
)
from .types import PriorRawFrame


@dataclass(frozen=True, slots=True)
class _ResolvedKeyBodyRef:
  name: str
  body_id: int
  synthetic_spec: SyntheticKeyBodySpec | None = None


class PriorRawFrameExporter:
  """Exports a cloned pre-reset kinematic snapshot for MimicKit-style SMP."""

  def __init__(self, robot: Entity, contract: MimicKitSmpRawFrameContract):
    self._robot = robot
    self.contract = contract

    joint_ids, resolved_joint_names = robot.find_joints(
      contract.joint_names, preserve_order=True
    )
    if tuple(resolved_joint_names) != contract.joint_names:
      raise ValueError(
        "PriorRawFrameExporter joint mismatch: "
        f"expected={contract.joint_names}, resolved={tuple(resolved_joint_names)}"
      )

    self._joint_ids = joint_ids
    body_name_to_id = {name: idx for idx, name in enumerate(robot.body_names)}
    synthetic_spec_by_name = {
      spec.name: spec for spec in contract.synthetic_body_specs
    }
    self._key_body_refs: tuple[_ResolvedKeyBodyRef, ...] = tuple(
      self._resolve_key_body_ref(
        body_name=body_name,
        body_name_to_id=body_name_to_id,
        synthetic_spec_by_name=synthetic_spec_by_name,
      )
      for body_name in contract.body_names
    )

  def _resolve_key_body_ref(
    self,
    body_name: str,
    body_name_to_id: dict[str, int],
    synthetic_spec_by_name: dict[str, SyntheticKeyBodySpec],
  ) -> _ResolvedKeyBodyRef:
    if body_name in body_name_to_id:
      return _ResolvedKeyBodyRef(name=body_name, body_id=body_name_to_id[body_name])

    synthetic_spec = synthetic_spec_by_name.get(body_name)
    if synthetic_spec is None:
      raise ValueError(
        "PriorRawFrameExporter body mismatch: "
        f"missing body '{body_name}' with no synthetic fallback"
      )

    anchor_body_id = body_name_to_id.get(synthetic_spec.anchor_body_name)
    if anchor_body_id is None:
      raise ValueError(
        "PriorRawFrameExporter synthetic body mismatch: "
        f"missing anchor '{synthetic_spec.anchor_body_name}' for '{body_name}'"
      )
    return _ResolvedKeyBodyRef(
      name=body_name,
      body_id=anchor_body_id,
      synthetic_spec=synthetic_spec,
    )

  @classmethod
  def for_unitree_g1(
    cls,
    env: ManagerBasedRlEnv,
    robot_entity_name: str = "robot",
  ) -> "PriorRawFrameExporter":
    robot = env.scene[robot_entity_name]
    contract = build_unitree_g1_raw_frame_contract(
      robot=robot,
      control_dt=env.step_dt,
      robot_entity_name=robot_entity_name,
    )
    return cls(robot=robot, contract=contract)

  def capture(self, _env: ManagerBasedRlEnv | None = None) -> PriorRawFrame:
    """Capture a cloned raw frame before done envs are reset."""
    data = self._robot.data
    body_pos_parts = []
    body_quat_parts = []
    for body_ref in self._key_body_refs:
      body_pos = data.body_link_pos_w[:, body_ref.body_id]
      body_quat = data.body_link_quat_w[:, body_ref.body_id]
      if body_ref.synthetic_spec is not None:
        local_offset = torch.tensor(
          body_ref.synthetic_spec.local_offset,
          dtype=body_pos.dtype,
          device=body_pos.device,
        ).unsqueeze(0).expand(body_pos.shape[0], -1)
        body_pos = body_pos + quat_apply(body_quat, local_offset)

      body_pos_parts.append(body_pos.unsqueeze(1).clone())
      body_quat_parts.append(body_quat.unsqueeze(1).clone())

    return {
      "root_pos_w": data.root_link_pos_w.clone(),
      "root_quat_w": data.root_link_quat_w.clone(),
      "root_lin_vel_w": data.root_link_lin_vel_w.clone(),
      "root_ang_vel_w": data.root_link_ang_vel_w.clone(),
      "joint_pos": data.joint_pos[:, self._joint_ids].clone(),
      "joint_vel": data.joint_vel[:, self._joint_ids].clone(),
      "body_pos_w": torch.cat(body_pos_parts, dim=1),
      "body_quat_w": torch.cat(body_quat_parts, dim=1),
    }
