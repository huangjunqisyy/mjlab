from __future__ import annotations

from dataclasses import dataclass

import mujoco

from mjlab.entity import Entity

# Match the MimicKit G1 locomotion SMP training spec exactly for key-body order.
G1_MIMICKIT_KEY_BODY_NAMES: tuple[str, ...] = (
  "left_ankle_roll_link",
  "right_ankle_roll_link",
  "head_link",
  "left_wrist_yaw_link",
  "right_wrist_yaw_link",
)


@dataclass(frozen=True, slots=True)
class SyntheticKeyBodySpec:
  """Describe a MimicKit key body synthesized from an existing mjlab body."""

  name: str
  anchor_body_name: str
  local_offset: tuple[float, float, float]
  joint_identity_insert_index: int | None = None


G1_SYNTHETIC_KEY_BODY_SPECS: tuple[SyntheticKeyBodySpec, ...] = (
  SyntheticKeyBodySpec(
    name="head_link",
    anchor_body_name="torso_link",
    # Match MimicKit's fixed head body offset under torso_link.
    local_offset=(0.015, 0.0, 0.43),
    joint_identity_insert_index=15,
  ),
)
G1_SYNTHETIC_KEY_BODY_SPEC_BY_NAME: dict[str, SyntheticKeyBodySpec] = {
  spec.name: spec for spec in G1_SYNTHETIC_KEY_BODY_SPECS
}
# MimicKit's G1 kinematic chain keeps fixed bodies in the joint-rotation layout
# as identity slots. head_link sits at slot 15 (0-based among non-root joints).
G1_FIXED_BODY_IDENTITY_JOINT_SLOT_BY_NAME: dict[str, int] = {"head_link": 15}

# Keep the old export name as an alias so existing imports do not break.
G1_DEFAULT_BODY_NAMES: tuple[str, ...] = G1_MIMICKIT_KEY_BODY_NAMES


@dataclass(frozen=True, slots=True)
class MimicKitSmpRawFrameContract:
  """Static contract for pre-reset raw frames exported toward MimicKit SMP.

  This first-stage contract intentionally exports clean kinematic state rather than
  the final MimicKit feature vector. The final feature extractor in stage 2 must
  preserve the same joint/body ordering defined here.
  """

  robot_entity_name: str
  root_body_name: str
  joint_names: tuple[str, ...]
  joint_axes: tuple[tuple[float, float, float], ...]
  body_names: tuple[str, ...]
  control_dt: float
  synthetic_body_specs: tuple[SyntheticKeyBodySpec, ...] = ()
  joint_identity_insert_indices: tuple[int, ...] = ()
  global_obs: bool = False
  root_height_obs: bool = False
  dof_vel_obs: bool = True
  window_order: str = "oldest_to_newest"
  reference_frame: str = "window_last_root_yaw"

  @property
  def control_hz(self) -> int:
    return int(round(1.0 / self.control_dt))

  def to_metadata(self) -> dict[str, object]:
    return {
      "robot_entity_name": self.robot_entity_name,
      "root_body_name": self.root_body_name,
      "joint_names": self.joint_names,
      "joint_axes": self.joint_axes,
      "body_names": self.body_names,
      "synthetic_body_specs": tuple(
        {
          "name": spec.name,
          "anchor_body_name": spec.anchor_body_name,
          "local_offset": spec.local_offset,
          "joint_identity_insert_index": spec.joint_identity_insert_index,
        }
        for spec in self.synthetic_body_specs
      ),
      "joint_identity_insert_indices": self.joint_identity_insert_indices,
      "control_dt": self.control_dt,
      "control_hz": self.control_hz,
      "global_obs": self.global_obs,
      "root_height_obs": self.root_height_obs,
      "dof_vel_obs": self.dof_vel_obs,
      "window_order": self.window_order,
      "reference_frame": self.reference_frame,
    }


def build_unitree_g1_raw_frame_contract(
  robot: Entity,
  control_dt: float,
  robot_entity_name: str = "robot",
  body_names: tuple[str, ...] = G1_MIMICKIT_KEY_BODY_NAMES,
  global_obs: bool = False,
  root_height_obs: bool = True,
  dof_vel_obs: bool = False,
) -> MimicKitSmpRawFrameContract:
  """Build the stage-1 G1 raw-frame contract from the live robot entity."""
  available_body_names = set(getattr(robot, "body_names", ()))

  def _has_body(body_name: str) -> bool:
    if body_name in available_body_names:
      return True
    try:
      _, resolved = robot.find_bodies((body_name,), preserve_order=True)
    except (KeyError, ValueError):
      return False
    return tuple(resolved) == (body_name,)

  synthetic_specs: list[SyntheticKeyBodySpec] = []
  missing_body_names: list[str] = []
  for body_name in body_names:
    if _has_body(body_name):
      continue

    synthetic_spec = G1_SYNTHETIC_KEY_BODY_SPEC_BY_NAME.get(body_name)
    if (
      synthetic_spec is not None
      and _has_body(synthetic_spec.anchor_body_name)
    ):
      synthetic_specs.append(synthetic_spec)
      continue

    missing_body_names.append(body_name)

  if missing_body_names:
    raise ValueError(
      "Unitree G1 raw-frame contract body mismatch: "
      f"missing={tuple(missing_body_names)}, available={robot.body_names}"
    )

  synthetic_body_names = {spec.name for spec in synthetic_specs}
  joint_identity_insert_indices = tuple(
    sorted(
      slot_idx
      for body_name, slot_idx in G1_FIXED_BODY_IDENTITY_JOINT_SLOT_BY_NAME.items()
      if body_name in body_names
      and (_has_body(body_name) or body_name in synthetic_body_names)
    )
  )

  joint_specs = [
    joint
    for joint in robot.spec.joints
    if joint.type != mujoco.mjtJoint.mjJNT_FREE
  ]
  resolved_joint_names = tuple(joint.name.split("/")[-1] for joint in joint_specs)
  if resolved_joint_names != robot.joint_names:
    raise ValueError(
      "Unitree G1 raw-frame contract joint mismatch: "
      f"expected={robot.joint_names}, resolved={resolved_joint_names}"
    )
  joint_axes = tuple(tuple(float(v) for v in joint.axis) for joint in joint_specs)

  total_joint_slots = len(robot.joint_names) + len(joint_identity_insert_indices)
  invalid_insert_indices = tuple(
    idx
    for idx in joint_identity_insert_indices
    if idx < 0 or idx >= total_joint_slots
  )
  if invalid_insert_indices:
    raise ValueError(
      "Unitree G1 raw-frame contract joint identity slots out of range: "
      f"indices={invalid_insert_indices}, total_slots={total_joint_slots}"
    )

  return MimicKitSmpRawFrameContract(
    robot_entity_name=robot_entity_name,
    root_body_name=robot.root_body.name.split("/")[-1],
    joint_names=robot.joint_names,
    joint_axes=joint_axes,
    body_names=body_names,
    synthetic_body_specs=tuple(synthetic_specs),
    joint_identity_insert_indices=joint_identity_insert_indices,
    control_dt=control_dt,
    global_obs=global_obs,
    root_height_obs=root_height_obs,
    dof_vel_obs=dof_vel_obs,
  )
