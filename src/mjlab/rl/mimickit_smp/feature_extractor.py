from __future__ import annotations

import torch

from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  quat_apply,
  quat_from_angle_axis,
  quat_inv,
  quat_mul,
  yaw_quat,
)

from .compat_spec import MimicKitSmpRawFrameContract
from .types import PriorRawWindow


class MimicKitPriorFeatureExtractor:
  """Convert raw-frame windows into MimicKit-compatible discriminator features."""

  def __init__(self, contract: MimicKitSmpRawFrameContract):
    self.contract = contract
    if len(contract.joint_axes) != len(contract.joint_names):
      raise ValueError(
        "joint_axes must align 1:1 with joint_names: "
        f"{len(contract.joint_axes)} != {len(contract.joint_names)}"
      )

  def extract_window_steps(self, raw_window: PriorRawWindow) -> torch.Tensor:
    root_pos = raw_window["root_pos_w"]
    root_quat = raw_window["root_quat_w"]
    root_vel = raw_window["root_lin_vel_w"]
    root_ang_vel = raw_window["root_ang_vel_w"]
    joint_pos = raw_window["joint_pos"]
    joint_vel = raw_window["joint_vel"]
    body_pos = raw_window["body_pos_w"]

    ref_root_pos = root_pos[:, -1]
    ref_root_quat = root_quat[:, -1]

    root_pos_obs = root_pos - ref_root_pos.unsqueeze(1)
    key_pos = body_pos - root_pos.unsqueeze(-2)

    if self.contract.global_obs:
      root_rot_obs_quat = root_quat
      root_vel_obs = root_vel
      root_ang_vel_obs = root_ang_vel
    else:
      heading_inv_quat = self._heading_inv_quat(ref_root_quat)
      heading_inv_expand = heading_inv_quat.unsqueeze(1).expand(
        -1, root_pos.shape[1], -1
      )

      root_pos_obs = self._rotate_time_series(heading_inv_expand, root_pos_obs)
      root_rot_obs_quat = quat_mul(
        heading_inv_expand.reshape(-1, 4), root_quat.reshape(-1, 4)
      ).reshape(root_quat.shape)
      key_pos = self._rotate_time_body_series(heading_inv_expand, key_pos)
      root_vel_obs = self._rotate_time_series(heading_inv_expand, root_vel)
      root_ang_vel_obs = self._rotate_time_series(heading_inv_expand, root_ang_vel)

    if self.contract.root_height_obs:
      root_pos_obs = root_pos_obs.clone()
      root_pos_obs[..., 2] = root_pos[..., 2]
    else:
      root_pos_obs = root_pos_obs[..., :2]

    root_rot_obs = self._quat_to_tan_norm(root_rot_obs_quat)

    joint_rot_obs = self._joint_rot_to_tan_norm(joint_pos)

    pos_obs_parts = [root_pos_obs, root_rot_obs, joint_rot_obs]
    if key_pos.shape[-2] > 0:
      pos_obs_parts.append(key_pos.reshape(key_pos.shape[0], key_pos.shape[1], -1))
    pos_obs = torch.cat(pos_obs_parts, dim=-1)

    vel_obs_parts = [root_vel_obs, root_ang_vel_obs]
    if self.contract.dof_vel_obs:
      vel_obs_parts.append(joint_vel)
    vel_obs = torch.cat(vel_obs_parts, dim=-1)

    return torch.cat([pos_obs, vel_obs], dim=-1)

  def extract_window(self, raw_window: PriorRawWindow) -> torch.Tensor:
    step_features = self.extract_window_steps(raw_window)
    return step_features.reshape(step_features.shape[0], -1)

  def _joint_rot_to_tan_norm(self, joint_pos: torch.Tensor) -> torch.Tensor:
    batch_size, num_steps, num_joints = joint_pos.shape
    num_identity_slots = len(self.contract.joint_identity_insert_indices)
    if num_joints == 0 and num_identity_slots == 0:
      return torch.empty(
        (batch_size, num_steps, 0), dtype=joint_pos.dtype, device=joint_pos.device
      )

    if num_joints > 0:
      joint_axes = torch.tensor(
        self.contract.joint_axes,
        dtype=joint_pos.dtype,
        device=joint_pos.device,
      )
      joint_axes = joint_axes.view(1, 1, num_joints, 3).expand(
        batch_size, num_steps, -1, -1
      )
      joint_quat = quat_from_angle_axis(
        joint_pos.reshape(-1),
        joint_axes.reshape(-1, 3),
      ).reshape(batch_size, num_steps, num_joints, 4)

      joint_rot_obs = self._quat_to_tan_norm(joint_quat.reshape(-1, 4)).reshape(
        batch_size, num_steps, num_joints, 6
      )
    else:
      joint_rot_obs = torch.empty(
        (batch_size, num_steps, 0, 6),
        dtype=joint_pos.dtype,
        device=joint_pos.device,
      )

    if num_identity_slots == 0:
      return joint_rot_obs.reshape(batch_size, num_steps, num_joints * 6)

    # mjlab quaternion math uses (w, x, y, z), so the identity quaternion is [1, 0, 0, 0].
    identity_quat = torch.zeros((1, 4), dtype=joint_pos.dtype, device=joint_pos.device)
    identity_quat[..., 0] = 1.0
    identity_obs = self._quat_to_tan_norm(identity_quat).view(1, 1, 1, 6).expand(
      batch_size, num_steps, -1, -1
    )

    total_slots = num_joints + num_identity_slots
    insert_indices = set(self.contract.joint_identity_insert_indices)
    expanded_slots = []
    joint_idx = 0
    for slot_idx in range(total_slots):
      if slot_idx in insert_indices:
        expanded_slots.append(identity_obs)
      else:
        expanded_slots.append(joint_rot_obs[:, :, joint_idx : joint_idx + 1, :])
        joint_idx += 1

    if joint_idx != num_joints:
      raise ValueError(
        "joint_identity_insert_indices do not align with joint rotation slots: "
        f"consumed={joint_idx}, expected={num_joints}, "
        f"indices={self.contract.joint_identity_insert_indices}"
      )

    expanded_joint_rot_obs = torch.cat(expanded_slots, dim=2)
    return expanded_joint_rot_obs.reshape(batch_size, num_steps, total_slots * 6)

  def _quat_to_tan_norm(self, quat: torch.Tensor) -> torch.Tensor:
    rot_mats = matrix_from_quat(quat.reshape(-1, 4))
    tan = rot_mats[..., :, 0]
    norm = rot_mats[..., :, 2]
    return torch.cat([tan, norm], dim=-1).reshape(*quat.shape[:-1], 6)

  def _heading_inv_quat(self, quat: torch.Tensor) -> torch.Tensor:
    return quat_inv(yaw_quat(quat))

  def _rotate_time_series(self, quat_bt4: torch.Tensor, vec_bt3: torch.Tensor) -> torch.Tensor:
    return quat_apply(quat_bt4.reshape(-1, 4), vec_bt3.reshape(-1, 3)).reshape(
      vec_bt3.shape
    )

  def _rotate_time_body_series(
    self,
    quat_bt4: torch.Tensor,
    vec_btk3: torch.Tensor,
  ) -> torch.Tensor:
    if vec_btk3.shape[-2] == 0:
      return vec_btk3

    quat_btk4 = quat_bt4.unsqueeze(-2).expand(-1, -1, vec_btk3.shape[-2], -1)
    return quat_apply(
      quat_btk4.reshape(-1, 4),
      vec_btk3.reshape(-1, 3),
    ).reshape(vec_btk3.shape)
