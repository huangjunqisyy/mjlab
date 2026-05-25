from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from .compat_spec import MimicKitSmpRawFrameContract
from .online_builder import MimicKitPriorRolloutBatch
from .prior_runtime import (
  LazyMimicKitPriorRewardRuntime,
  MimicKitPriorRewardBatch,
  MimicKitPriorRewardConfig,
  MimicKitPriorRewardRuntime,
)


@dataclass(frozen=True, slots=True)
class PriorRewardRewriteResult:
  """Reward rewrite output for a collected rollout."""

  rewritten_rewards: torch.Tensor
  info: dict[str, float]


class MimicKitPriorRewardRewriter:
  """Optionally rewrites rollout rewards using MimicKit prior scores."""

  def __init__(
    self,
    config: MimicKitPriorRewardConfig,
    window_length: int,
    device: str,
    contract: MimicKitSmpRawFrameContract | None = None,
    runtime_factory: Callable[[], MimicKitPriorRewardRuntime] | None = None,
  ) -> None:
    self.config = config
    self.window_length = window_length
    self.device = device
    self._runtime_factory = runtime_factory
    self._runtime: MimicKitPriorRewardRuntime | None = None

    if runtime_factory is None and config.enabled:
      if contract is None:
        raise ValueError("contract is required for the default lazy prior runtime.")
      self._runtime_factory = lambda: LazyMimicKitPriorRewardRuntime(
        config=config,
        contract=contract,
        window_length=window_length,
        device=device,
      )

  @classmethod
  def from_runner_cfg(
    cls,
    cfg: dict,
    contract: MimicKitSmpRawFrameContract,
    device: str,
  ) -> "MimicKitPriorRewardRewriter":
    reward_config = MimicKitPriorRewardConfig.from_runner_cfg(cfg)
    window_length = int(cfg.get("mimickit_smp_window_length", 10))
    return cls(
      config=reward_config,
      window_length=window_length,
      device=device,
      contract=contract,
    )

  @property
  def is_enabled(self) -> bool:
    return self.config.enabled

  def rewrite_rewards(
    self,
    stored_rewards: torch.Tensor,
    stored_values: torch.Tensor,
    raw_task_rewards: torch.Tensor,
    time_outs: torch.Tensor,
    prior_rollout: MimicKitPriorRolloutBatch,
    gamma: float,
    track_linear_velocity_reward: torch.Tensor | None = None,
  ) -> PriorRewardRewriteResult | None:
    if not self.config.enabled:
      return None

    self._validate_rollout_shapes(
      stored_rewards=stored_rewards,
      stored_values=stored_values,
      raw_task_rewards=raw_task_rewards,
      time_outs=time_outs,
      prior_rollout=prior_rollout,
    )

    rewards_2d = stored_rewards.squeeze(-1)
    values_2d = stored_values.squeeze(-1)
    raw_task_rewards = raw_task_rewards.to(self.device)
    timeout_mask = time_outs.to(device=self.device, dtype=values_2d.dtype)

    timeout_bonus = gamma * values_2d * timeout_mask
    preserved_delta = rewards_2d - raw_task_rewards - timeout_bonus

    flat_raw_task_rewards = raw_task_rewards.reshape(-1)
    flat_disc_obs = prior_rollout.disc_obs.to(self.device).reshape(
      raw_task_rewards.numel(), -1
    )
    flat_warmup_mask = prior_rollout.warmup_mask.to(self.device).reshape(-1)
    flat_new_raw_rewards = flat_raw_task_rewards.clone()
    num_warmup_rows = float(flat_warmup_mask.sum().item())
    flat_track_linear_velocity_reward = None
    if track_linear_velocity_reward is not None:
      if track_linear_velocity_reward.shape != raw_task_rewards.shape:
        raise ValueError(
          "track_linear_velocity_reward shape mismatch: "
          f"expected={raw_task_rewards.shape}, actual={track_linear_velocity_reward.shape}"
        )
      flat_track_linear_velocity_reward = track_linear_velocity_reward.to(
        self.device
      ).reshape(-1)

    if torch.any(~flat_warmup_mask):
      valid_rows = ~flat_warmup_mask
      prior_batch = self._get_runtime().compute_prior_rewards(
        disc_obs_flat=flat_disc_obs[valid_rows],
        window_length=self.window_length,
      )
      smp_reward = prior_batch.smp_reward
      gated_smp_reward = smp_reward
      prior_gate = torch.ones_like(smp_reward)
      if (
        self.config.prior_gate_track_lin_enabled
        and flat_track_linear_velocity_reward is not None
      ):
        gate_low = self.config.prior_gate_track_lin_low
        gate_high = self.config.prior_gate_track_lin_high
        if gate_high <= gate_low:
          raise ValueError(
            "prior gate thresholds must satisfy high > low: "
            f"{gate_high} <= {gate_low}"
          )
        prior_gate = (
          (flat_track_linear_velocity_reward[valid_rows] - gate_low)
          / (gate_high - gate_low)
        ).clamp_(0.0, 1.0)
        gated_smp_reward = smp_reward * prior_gate
      reward_floor = 1.0e-12
      nonzero_mask = smp_reward > 1.0e-8
      nonzero_reward = smp_reward[nonzero_mask]
      flat_new_raw_rewards[valid_rows] = (
        self.config.task_reward_weight * flat_raw_task_rewards[valid_rows]
        + self.config.prior_reward_weight * gated_smp_reward
      )
      mean_sds_loss = prior_batch.mean_sds_loss
      mean_sds_loss_norm = prior_batch.mean_sds_loss_norm
      info = {
        "num_prior_rows": float(smp_reward.shape[0]),
        "num_warmup_rows": num_warmup_rows,
        "smp_reward_min": float(smp_reward.min().item()),
        "smp_reward_max": float(smp_reward.max().item()),
        "smp_reward_mean": float(smp_reward.mean().item()),
        "smp_reward_std": float(smp_reward.std(unbiased=False).item()),
        "smp_reward_log10_mean": float(
          torch.log10(smp_reward.mean().clamp_min(reward_floor)).item()
        ),
        "smp_reward_log10_max": float(
          torch.log10(smp_reward.max().clamp_min(reward_floor)).item()
        ),
        "smp_reward_nonzero_frac": float(nonzero_mask.to(torch.float32).mean().item()),
        "smp_reward_nonzero_mean": (
          float(nonzero_reward.mean().item()) if nonzero_reward.numel() > 0 else 0.0
        ),
        "sds_loss_mean": (
          float(mean_sds_loss.mean().item()) if mean_sds_loss is not None else 0.0
        ),
        "sds_loss_std": (
          float(mean_sds_loss.std(unbiased=False).item())
          if mean_sds_loss is not None
          else 0.0
        ),
        "sds_loss_norm_mean": (
          float(mean_sds_loss_norm.mean().item())
          if mean_sds_loss_norm is not None
          else 0.0
        ),
        "sds_loss_norm_std": (
          float(mean_sds_loss_norm.std(unbiased=False).item())
          if mean_sds_loss_norm is not None
          else 0.0
        ),
        "smp_reward_zero_frac": float(
          (smp_reward <= 1.0e-8).to(torch.float32).mean().item()
        ),
        "prior_gate_mean": float(prior_gate.mean().item()),
        "prior_gate_min": float(prior_gate.min().item()),
        "prior_gate_max": float(prior_gate.max().item()),
        "gated_smp_reward_mean": float(gated_smp_reward.mean().item()),
      }
    else:
      info = {
        "num_prior_rows": 0.0,
        "num_warmup_rows": num_warmup_rows,
        "smp_reward_min": 0.0,
        "smp_reward_max": 0.0,
        "smp_reward_mean": 0.0,
        "smp_reward_std": 0.0,
        "smp_reward_log10_mean": -12.0,
        "smp_reward_log10_max": -12.0,
        "smp_reward_nonzero_frac": 0.0,
        "smp_reward_nonzero_mean": 0.0,
        "sds_loss_mean": 0.0,
        "sds_loss_std": 0.0,
        "sds_loss_norm_mean": 0.0,
        "sds_loss_norm_std": 0.0,
        "smp_reward_zero_frac": 0.0,
        "prior_gate_mean": 0.0,
        "prior_gate_min": 0.0,
        "prior_gate_max": 0.0,
        "gated_smp_reward_mean": 0.0,
      }

    new_raw_rewards = flat_new_raw_rewards.reshape_as(raw_task_rewards)
    rewritten_rewards = new_raw_rewards + preserved_delta + timeout_bonus

    return PriorRewardRewriteResult(
      rewritten_rewards=rewritten_rewards.unsqueeze(-1),
      info=info,
    )

  def _get_runtime(self) -> MimicKitPriorRewardRuntime:
    if self._runtime is None:
      if self._runtime_factory is None:
        raise RuntimeError("No runtime factory configured for enabled prior reward.")
      self._runtime = self._runtime_factory()
    return self._runtime

  def _validate_rollout_shapes(
    self,
    stored_rewards: torch.Tensor,
    stored_values: torch.Tensor,
    raw_task_rewards: torch.Tensor,
    time_outs: torch.Tensor,
    prior_rollout: MimicKitPriorRolloutBatch,
  ) -> None:
    if stored_rewards.shape != stored_values.shape:
      raise ValueError(
        f"stored_rewards and stored_values shape mismatch: "
        f"{stored_rewards.shape} != {stored_values.shape}"
      )
    expected_time_batch = stored_rewards.shape[:2]
    if raw_task_rewards.shape != expected_time_batch:
      raise ValueError(
        f"raw_task_rewards shape mismatch: "
        f"expected={expected_time_batch}, actual={raw_task_rewards.shape}"
      )
    if time_outs.shape != expected_time_batch:
      raise ValueError(
        f"time_outs shape mismatch: expected={expected_time_batch}, actual={time_outs.shape}"
      )
    if prior_rollout.disc_obs.shape[:2] != expected_time_batch:
      raise ValueError(
        "prior_rollout.disc_obs shape mismatch: "
        f"expected={expected_time_batch}, actual={prior_rollout.disc_obs.shape[:2]}"
      )
    if prior_rollout.warmup_mask.shape != expected_time_batch:
      raise ValueError(
        "prior_rollout.warmup_mask shape mismatch: "
        f"expected={expected_time_batch}, actual={prior_rollout.warmup_mask.shape}"
      )


__all__ = [
  "MimicKitPriorRewardBatch",
  "MimicKitPriorRewardConfig",
  "MimicKitPriorRewardRewriter",
  "PriorRewardRewriteResult",
]
