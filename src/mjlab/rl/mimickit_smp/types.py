from __future__ import annotations

from typing import TypedDict

import torch


class PriorRawFrame(TypedDict):
  """Pre-reset kinematic snapshot for a single environment step."""

  root_pos_w: torch.Tensor
  root_quat_w: torch.Tensor
  root_lin_vel_w: torch.Tensor
  root_ang_vel_w: torch.Tensor
  joint_pos: torch.Tensor
  joint_vel: torch.Tensor
  body_pos_w: torch.Tensor
  body_quat_w: torch.Tensor


class PriorRawWindow(TypedDict):
  """Chronological raw-frame window with shape [batch, time, ...] per field."""

  root_pos_w: torch.Tensor
  root_quat_w: torch.Tensor
  root_lin_vel_w: torch.Tensor
  root_ang_vel_w: torch.Tensor
  joint_pos: torch.Tensor
  joint_vel: torch.Tensor
  body_pos_w: torch.Tensor
  body_quat_w: torch.Tensor
