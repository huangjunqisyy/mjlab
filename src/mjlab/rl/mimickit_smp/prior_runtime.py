from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import torch
import yaml

from .compat_spec import MimicKitSmpRawFrameContract


@dataclass(frozen=True, slots=True)
class MimicKitPriorRewardConfig:
  """Config for optional MimicKit prior-based reward rewriting."""

  enabled: bool = False
  runtime_root: str | None = None
  prior_cfg_path: str | None = None
  prior_model_path: str | None = None
  diffusion_steps: tuple[int, ...] = ()
  sds_loss_scale: float = 1.0
  smp_reward_scale: float = 1.0
  task_reward_weight: float = 1.0
  prior_reward_weight: float = 0.0
  prior_gate_track_lin_enabled: bool = False
  prior_gate_track_lin_low: float = 0.0
  prior_gate_track_lin_high: float = 1.0
  eval_batch_size: int = 256
  sds_normalizer_samples: float = math.inf

  @classmethod
  def from_runner_cfg(cls, cfg: dict) -> "MimicKitPriorRewardConfig":
    steps = cfg.get("mimickit_smp_diffusion_steps", ())
    if isinstance(steps, Sequence) and not isinstance(steps, str):
      diffusion_steps = tuple(int(step) for step in steps)
    else:
      diffusion_steps = ()

    return cls(
      enabled=bool(cfg.get("mimickit_smp_enabled", False)),
      runtime_root=cfg.get("mimickit_smp_runtime_root"),
      prior_cfg_path=cfg.get("mimickit_smp_prior_cfg"),
      prior_model_path=cfg.get("mimickit_smp_prior_model"),
      diffusion_steps=diffusion_steps,
      sds_loss_scale=float(cfg.get("mimickit_smp_sds_loss_scale", 1.0)),
      smp_reward_scale=float(cfg.get("mimickit_smp_reward_scale", 1.0)),
      task_reward_weight=float(cfg.get("mimickit_smp_task_reward_weight", 1.0)),
      prior_reward_weight=float(cfg.get("mimickit_smp_prior_reward_weight", 0.0)),
      prior_gate_track_lin_enabled=bool(
        cfg.get("mimickit_smp_prior_gate_track_lin_enabled", False)
      ),
      prior_gate_track_lin_low=float(
        cfg.get("mimickit_smp_prior_gate_track_lin_low", 0.0)
      ),
      prior_gate_track_lin_high=float(
        cfg.get("mimickit_smp_prior_gate_track_lin_high", 1.0)
      ),
      eval_batch_size=int(cfg.get("mimickit_smp_eval_batch_size", 256)),
      sds_normalizer_samples=float(
        cfg.get("mimickit_smp_sds_normalizer_samples", math.inf)
      ),
    )


@dataclass(frozen=True, slots=True)
class MimicKitPriorRewardBatch:
  """Prior reward outputs for a flat batch of rollout windows."""

  smp_reward: torch.Tensor
  mean_sds_loss: torch.Tensor | None = None
  mean_sds_loss_norm: torch.Tensor | None = None


class MimicKitPriorRewardRuntime(Protocol):
  def compute_prior_rewards(
    self,
    disc_obs_flat: torch.Tensor,
    window_length: int,
  ) -> MimicKitPriorRewardBatch: ...


class LazyMimicKitPriorRewardRuntime:
  """Lazily imports MimicKit prior runtime only when prior reward is enabled."""

  def __init__(
    self,
    config: MimicKitPriorRewardConfig,
    contract: MimicKitSmpRawFrameContract,
    window_length: int,
    device: str,
  ) -> None:
    self.config = config
    self.contract = contract
    self.window_length = window_length
    self.device = device

    self._prior_model = None
    self._sds_normalizer = None
    self._sds_samples_seen = 0

  def compute_prior_rewards(
    self,
    disc_obs_flat: torch.Tensor,
    window_length: int,
  ) -> MimicKitPriorRewardBatch:
    if disc_obs_flat.ndim != 2:
      raise ValueError(
        f"Expected disc_obs_flat shape [batch, flat_dim], got {disc_obs_flat.shape}"
      )
    if window_length != self.window_length:
      raise ValueError(
        "Window length mismatch between reward runtime and rollout: "
        f"{self.window_length} != {window_length}"
      )
    if disc_obs_flat.shape[0] == 0:
      return MimicKitPriorRewardBatch(
        smp_reward=torch.empty(0, dtype=torch.float32, device=self.device),
        mean_sds_loss=torch.empty(0, dtype=torch.float32, device=self.device),
      )

    prior_model, sds_normalizer = self._ensure_runtime(
      input_dim=disc_obs_flat.shape[-1],
    )

    batch_size = disc_obs_flat.shape[0]
    disc_obs = disc_obs_flat.reshape(batch_size, self.window_length, -1)
    norm_disc_obs = prior_model.normalize(disc_obs)
    norm_disc_obs_flat = norm_disc_obs.reshape(batch_size, -1)

    # --- DEBUG: one-time diagnostic of disc_obs value ranges ---
    if self._sds_samples_seen == 0:
      raw_mean = disc_obs.mean().item()
      raw_std = disc_obs.std().item()
      raw_min = disc_obs.min().item()
      raw_max = disc_obs.max().item()
      norm_mean = norm_disc_obs.mean().item()
      norm_std = norm_disc_obs.std().item()
      norm_min = norm_disc_obs.min().item()
      norm_max = norm_disc_obs.max().item()
      prior_mean = prior_model.obs_normalizer.get_mean()
      prior_std = prior_model.obs_normalizer.get_std()
      print(
        "\n[SMP DEBUG] disc_obs stats (first batch):\n"
        f"  raw  — mean={raw_mean:.4f}, std={raw_std:.4f}, min={raw_min:.4f}, max={raw_max:.4f}\n"
        f"  norm — mean={norm_mean:.4f}, std={norm_std:.4f}, min={norm_min:.4f}, max={norm_max:.4f}\n"
        f"  prior normalizer — per-channel mean range=[{prior_mean.min().item():.4f}, {prior_mean.max().item():.4f}], "
        f"per-channel std range=[{prior_std.min().item():.4f}, {prior_std.max().item():.4f}]\n"
        f"  (norm values far from ~0 mean / ~1 std → data out of prior distribution)\n"
      )
    # --- END DEBUG ---

    should_record = self._sds_samples_seen < self.config.sds_normalizer_samples
    smp_rewards = []
    mean_sds_losses = []
    mean_sds_losses_norm = []

    with torch.no_grad():
      for start in range(0, batch_size, self.config.eval_batch_size):
        stop = start + self.config.eval_batch_size
        norm_chunk = norm_disc_obs_flat[start:stop]
        sds_losses = prior_model.ESM_SDS_loss(
          norm_x_obs=norm_chunk,
          t_lst=self.config.diffusion_steps,
        )
        if should_record:
          sds_normalizer.record(sds_losses)

        sds_losses_norm = sds_normalizer.normalize(sds_losses)
        mean_sds_loss_norm = torch.mean(sds_losses_norm, dim=-1)
        smp_reward = torch.exp(-mean_sds_loss_norm * self.config.sds_loss_scale)
        smp_reward = smp_reward * self.config.smp_reward_scale

        smp_rewards.append(smp_reward)
        mean_sds_losses.append(torch.mean(sds_losses, dim=-1))
        mean_sds_losses_norm.append(mean_sds_loss_norm)

      if should_record:
        sds_normalizer.update()
        self._sds_samples_seen += batch_size

    return MimicKitPriorRewardBatch(
      smp_reward=torch.cat(smp_rewards, dim=0),
      mean_sds_loss=torch.cat(mean_sds_losses, dim=0),
      mean_sds_loss_norm=torch.cat(mean_sds_losses_norm, dim=0),
    )

  def _ensure_runtime(self, input_dim: int):
    if self._prior_model is not None and self._sds_normalizer is not None:
      return self._prior_model, self._sds_normalizer

    TinyMDMModel, DiffNormalizer = self._load_mimickit_runtime_modules()

    prior_cfg_path = self._resolve_required_path(
      self.config.prior_cfg_path,
      "mimickit_smp_prior_cfg",
    )
    prior_model_path = self._resolve_required_path(
      self.config.prior_model_path,
      "mimickit_smp_prior_model",
    )

    with prior_cfg_path.open("r", encoding="utf-8") as stream:
      prior_cfg = yaml.safe_load(stream)
    prior_cfg = self._normalize_prior_config_paths(prior_cfg, prior_cfg_path)

    self._validate_prior_env_config(prior_cfg)

    prior_cfg = dict(prior_cfg)
    prior_cfg["input_dim"] = input_dim
    prior_cfg["device"] = self.device

    prior_model = TinyMDMModel(prior_cfg)
    prior_state_dict = torch.load(
      prior_model_path,
      map_location=self.device,
      weights_only=False,
    )
    incompatible_keys = prior_model.load_state_dict(prior_state_dict)
    if incompatible_keys[0] or incompatible_keys[1]:
      raise RuntimeError(
        "Failed to load MimicKit prior checkpoint cleanly: "
        f"missing={incompatible_keys[0]}, unexpected={incompatible_keys[1]}"
      )

    prior_model.eval()
    prior_model.to(self.device)
    for parameter in prior_model.parameters():
      parameter.requires_grad = False

    sds_normalizer = DiffNormalizer(
      [len(self.config.diffusion_steps)],
      device=self.device,
      dtype=torch.float32,
    )

    self._prior_model = prior_model
    self._sds_normalizer = sds_normalizer
    return prior_model, sds_normalizer

  def state_dict(self) -> dict[str, object]:
    state: dict[str, object] = {
      "sds_samples_seen": int(self._sds_samples_seen),
    }
    if self._sds_normalizer is not None:
      state["sds_normalizer_count"] = self._sds_normalizer._count.detach().cpu().clone()
      state["sds_normalizer_mean_abs"] = (
        self._sds_normalizer._mean_abs.detach().cpu().clone()
      )
    return state

  def load_state_dict(self, state_dict: dict[str, object] | None) -> None:
    if not state_dict:
      return

    self._sds_samples_seen = int(state_dict.get("sds_samples_seen", 0))
    count = state_dict.get("sds_normalizer_count")
    mean_abs = state_dict.get("sds_normalizer_mean_abs")
    if count is None or mean_abs is None:
      return

    mean_abs_tensor = torch.as_tensor(
      mean_abs,
      device=self.device,
      dtype=torch.float32,
    )
    count_tensor = torch.as_tensor(
      count,
      device=self.device,
      dtype=torch.long,
    )

    class _RestoredDiffNormalizer:
      def __init__(self, mean_abs_tensor: torch.Tensor, count_tensor: torch.Tensor):
        self._count = count_tensor.clone()
        self._mean_abs = mean_abs_tensor.clone()

      def normalize(self, x: torch.Tensor) -> torch.Tensor:
        diff = torch.clamp_min(self._mean_abs, 1.0e-4)
        return x / diff

      def record(self, x: torch.Tensor) -> None:
        del x
        raise RuntimeError(
          "Restored placeholder DiffNormalizer cannot record before runtime init."
        )

      def update(self) -> None:
        return None

    normalizer = _RestoredDiffNormalizer(mean_abs_tensor, count_tensor)
    self._sds_normalizer = normalizer

  def _normalize_prior_config_paths(
    self,
    prior_cfg: dict,
    prior_cfg_path: Path,
  ) -> dict:
    normalized_cfg = dict(prior_cfg)
    for key in ("env_config", "motion_file"):
      value = normalized_cfg.get(key)
      if isinstance(value, str) and value:
        normalized_cfg[key] = str(
          self._resolve_prior_config_path(
            value=value,
            prior_cfg_path=prior_cfg_path,
          )
        )
    return normalized_cfg

  def _load_mimickit_runtime_modules(self):
    runtime_root = self._resolve_runtime_root()
    mimickit_module_root = runtime_root / "mimickit"
    if not mimickit_module_root.is_dir():
      raise RuntimeError(
        "Invalid MimicKit runtime root for SMP prior: "
        f"{mimickit_module_root} does not exist"
      )

    module_root_str = str(mimickit_module_root)
    if module_root_str not in sys.path:
      sys.path.insert(0, module_root_str)

    try:
      from learning.diff_normalizer import DiffNormalizer
      from learning.tinymdm.tinymdm_model import TinyMDMModel
    except ModuleNotFoundError as exc:
      raise RuntimeError(
        "Failed to import optional MimicKit SMP prior runtime. "
        "Enable this feature only after installing its dependencies "
        f"(missing module: {exc.name})."
      ) from exc

    return TinyMDMModel, DiffNormalizer

  def _validate_prior_env_config(self, prior_cfg: dict) -> None:
    if not self.config.diffusion_steps:
      raise RuntimeError(
        "mimickit_smp_diffusion_steps must be configured when prior reward is enabled."
      )

    prior_env_cfg_path = self._resolve_required_path(
      prior_cfg.get("env_config"),
      "prior env_config",
    )
    with prior_env_cfg_path.open("r", encoding="utf-8") as stream:
      prior_env_cfg = yaml.safe_load(stream)

    env_checks = {
      "global_obs": self.contract.global_obs,
      "root_height_obs": self.contract.root_height_obs,
      "num_disc_obs_steps": self.window_length,
      "disc_dof_vel_obs": self.contract.dof_vel_obs,
      "enable_tar_obs": False,
    }
    for key, expected in env_checks.items():
      actual = prior_env_cfg.get(key)
      if actual != expected:
        raise RuntimeError(
          "MimicKit prior env mismatch for "
          f"{key}: expected={expected}, actual={actual}"
        )

    prior_key_bodies = tuple(prior_env_cfg.get("key_bodies", ()))
    if len(prior_key_bodies) != len(self.contract.body_names):
      raise RuntimeError(
        "MimicKit prior env mismatch for key_bodies: "
        f"expected={len(self.contract.body_names)}, actual={len(prior_key_bodies)}"
      )

    prior_control_freq = int(prior_cfg.get("control_freq", -1))
    if prior_control_freq != self.contract.control_hz:
      raise RuntimeError(
        "MimicKit prior control frequency mismatch: "
        f"expected={self.contract.control_hz}, actual={prior_control_freq}"
      )

  def _resolve_runtime_root(self) -> Path:
    runtime_root = self.config.runtime_root
    if runtime_root is None:
      raise RuntimeError(
        "mimickit_smp_runtime_root must be configured when prior reward is enabled."
      )

    path = Path(runtime_root).expanduser()
    if not path.exists():
      raise RuntimeError(f"MimicKit runtime root does not exist: {path}")
    return path

  def _resolve_required_path(self, value: str | None, name: str) -> Path:
    if not value:
      raise RuntimeError(f"Missing required SMP prior setting: {name}")

    path = Path(value).expanduser()
    if path.is_absolute() and path.exists():
      return path
    if path.exists():
      return path.resolve()

    runtime_candidate = self._resolve_runtime_root() / path
    if runtime_candidate.exists():
      return runtime_candidate.resolve()

    raise RuntimeError(f"Unable to resolve {name}: {value}")

  def _resolve_prior_config_path(self, value: str, prior_cfg_path: Path) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
      return path.resolve()

    prior_dir_candidate = (prior_cfg_path.parent / path).expanduser()
    if prior_dir_candidate.exists():
      return prior_dir_candidate.resolve()

    runtime_candidate = self._resolve_runtime_root() / path
    if runtime_candidate.exists():
      return runtime_candidate.resolve()

    return path.resolve()
