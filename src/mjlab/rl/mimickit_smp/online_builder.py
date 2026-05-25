from __future__ import annotations

from dataclasses import dataclass

import torch

from .compat_spec import MimicKitSmpRawFrameContract
from .feature_extractor import MimicKitPriorFeatureExtractor
from .history_buffer import PriorRawFrameHistoryBuffer
from .types import PriorRawFrame, PriorRawWindow


@dataclass(frozen=True, slots=True)
class MimicKitPriorStepBatch:
  """Per-step MimicKit-compatible prior inputs derived from raw frames."""

  raw_window: PriorRawWindow
  disc_obs_steps: torch.Tensor
  disc_obs: torch.Tensor
  warmup_mask: torch.Tensor

  def to_extras(self) -> dict[str, object]:
    return {
      "prior_raw_window": self.raw_window,
      "prior_disc_obs_steps": self.disc_obs_steps,
      "prior_disc_obs": self.disc_obs,
      "prior_warmup_mask": self.warmup_mask,
    }


@dataclass(frozen=True, slots=True)
class MimicKitPriorRolloutBatch:
  """Rollout-time flat prior inputs needed for later reward rewriting."""

  disc_obs: torch.Tensor
  warmup_mask: torch.Tensor


class MimicKitPriorOnlineBuilder:
  """Build MimicKit-style online prior inputs from pre-reset raw frames.

  The current step is always appended and emitted before done environments are
  reset. This preserves the terminal pre-reset frame in the emitted window,
  matching the intended MimicKit rollout semantics.
  """

  def __init__(
    self,
    contract: MimicKitSmpRawFrameContract,
    window_length: int,
    batch_size: int,
    device: str,
  ) -> None:
    self.contract = contract
    self.window_length = window_length
    self.batch_size = batch_size
    self.device = device

    self._history = PriorRawFrameHistoryBuffer(
      window_length=window_length,
      batch_size=batch_size,
      device=device,
    )
    self._extractor = MimicKitPriorFeatureExtractor(contract)
    self.begin_rollout()

  def begin_rollout(self) -> None:
    self._rollout_disc_obs: list[torch.Tensor] = []
    self._rollout_warmup_mask: list[torch.Tensor] = []

  def process_step(
    self,
    raw_frame: PriorRawFrame,
    dones: torch.Tensor | None = None,
    *,
    record_rollout: bool = True,
  ) -> MimicKitPriorStepBatch:
    frame = self._frame_to_device(raw_frame)
    self._history.append(frame)

    raw_window = self._history.window()
    disc_obs_steps = self._extractor.extract_window_steps(raw_window)
    disc_obs = disc_obs_steps.reshape(disc_obs_steps.shape[0], -1)
    warmup_mask = self._history.warmup_mask().clone()

    step_batch = MimicKitPriorStepBatch(
      raw_window=raw_window,
      disc_obs_steps=disc_obs_steps,
      disc_obs=disc_obs,
      warmup_mask=warmup_mask,
    )

    if record_rollout:
      self._rollout_disc_obs.append(disc_obs.clone())
      self._rollout_warmup_mask.append(warmup_mask.clone())

    self.reset_done_envs(dones)
    return step_batch

  def get_rollout(self) -> MimicKitPriorRolloutBatch:
    if not self._rollout_disc_obs:
      raise RuntimeError("Rollout cache is empty. Call process_step() first.")

    return MimicKitPriorRolloutBatch(
      disc_obs=torch.stack(self._rollout_disc_obs, dim=0),
      warmup_mask=torch.stack(self._rollout_warmup_mask, dim=0),
    )

  def reset_done_envs(self, dones: torch.Tensor | None) -> None:
    if dones is None:
      return

    done_mask = dones.to(device=self.device)
    if done_mask.ndim > 1:
      done_mask = done_mask.reshape(done_mask.shape[0], -1).any(dim=-1)
    else:
      done_mask = done_mask.to(dtype=torch.bool)

    done_env_ids = done_mask.nonzero(as_tuple=False).squeeze(-1)
    if done_env_ids.numel() > 0:
      self._history.reset(done_env_ids)

  def _frame_to_device(self, raw_frame: PriorRawFrame) -> PriorRawFrame:
    return {
      key: value.to(self.device)
      for key, value in raw_frame.items()
    }
