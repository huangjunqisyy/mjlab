import os
import time

import torch
import wandb
from rsl_rl.utils import check_nan

from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.exporter_utils import (
  attach_metadata_to_onnx,
  get_base_metadata,
)
from mjlab.rl.mimickit_smp import (
  MimicKitPriorOnlineBuilder,
  MimicKitPriorRolloutBatch,
  MimicKitPriorRewardRewriter,
  PriorRawFrameExporter,
)
from mjlab.rl.runner import MjlabOnPolicyRunner


class VelocityOnPolicyRunner(MjlabOnPolicyRunner):
  env: RslRlVecEnvWrapper

  def save(self, path: str, infos=None):
    super().save(path, infos)
    policy_path = path.split("model")[0]
    filename = os.path.basename(os.path.dirname(policy_path)) + ".onnx"
    try:
      self.export_policy_to_onnx(policy_path, filename)
      run_name: str = (
        wandb.run.name if self.logger.logger_type == "wandb" and wandb.run else "local"
      )  # type: ignore[assignment]
      onnx_path = os.path.join(policy_path, filename)
      metadata = get_base_metadata(self.env.unwrapped, run_name)
      attach_metadata_to_onnx(onnx_path, metadata)
      if self.logger.logger_type in ["wandb"] and self.cfg["upload_model"]:
        wandb.save(policy_path + filename, base_path=os.path.dirname(policy_path))
    except Exception as e:
      print(f"[WARN] ONNX export failed (training continues): {e}")


class G1MimicKitSmpVelocityOnPolicyRunner(VelocityOnPolicyRunner):
  """Velocity runner that exports pre-reset G1 raw frames for MimicKit SMP."""

  DEFAULT_MIMICKIT_SMP_WINDOW_LENGTH = 10

  def __init__(self, env, train_cfg, log_dir=None, device="cpu"):
    super().__init__(env, train_cfg, log_dir, device)
    self.prior_raw_frame_exporter = PriorRawFrameExporter.for_unitree_g1(
      self.env.unwrapped
    )
    self.env.unwrapped.register_pre_reset_step_extra_provider(
      "prior_raw_frame",
      self.prior_raw_frame_exporter.capture,
    )
    self.prior_online_builder = MimicKitPriorOnlineBuilder(
      contract=self.prior_raw_frame_exporter.contract,
      window_length=int(
        self.cfg.get(
          "mimickit_smp_window_length",
          self.DEFAULT_MIMICKIT_SMP_WINDOW_LENGTH,
        )
      ),
      batch_size=self.env.num_envs,
      device=self.device,
    )
    self.prior_reward_rewriter = MimicKitPriorRewardRewriter.from_runner_cfg(
      self.cfg,
      contract=self.prior_raw_frame_exporter.contract,
      device=self.device,
    )
    self._last_prior_rollout: MimicKitPriorRolloutBatch | None = None
    self._last_prior_reward_info: dict[str, float] = {}
    self._rollout_task_rewards: list[torch.Tensor] = []
    self._rollout_time_outs: list[torch.Tensor] = []
    self._rollout_track_linear_velocity_rewards: list[torch.Tensor] = []

  @property
  def last_prior_rollout(self) -> MimicKitPriorRolloutBatch | None:
    return self._last_prior_rollout

  def _update_prior_extras(
    self,
    extras: dict,
    dones: torch.Tensor,
  ) -> dict:
    raw_frame = extras.get("prior_raw_frame")
    if raw_frame is None:
      raise KeyError(
        "Expected extras['prior_raw_frame'] from the pre-reset SMP exporter."
      )

    prior_step = self.prior_online_builder.process_step(
      raw_frame=raw_frame,
      dones=dones,
    )
    extras.update(prior_step.to_extras())
    return extras

  def _begin_prior_rollout(self) -> None:
    self.prior_online_builder.begin_rollout()
    self._rollout_task_rewards = []
    self._rollout_time_outs = []
    self._rollout_track_linear_velocity_rewards = []
    self._last_prior_reward_info = {}

  def _record_reward_inputs(self, rewards: torch.Tensor, extras: dict) -> None:
    self._rollout_task_rewards.append(rewards.to(self.device).clone())
    time_outs = extras.get("time_outs")
    if time_outs is None:
      time_outs = torch.zeros_like(rewards, dtype=torch.bool)
    self._rollout_time_outs.append(time_outs.to(self.device).clone())
    track_linear_velocity_reward = None
    reward_terms = self.env.unwrapped.reward_manager.active_terms
    if "track_linear_velocity" in reward_terms:
      term_idx = reward_terms.index("track_linear_velocity")
      track_linear_velocity_reward = self.env.unwrapped.reward_manager._step_reward[
        :, term_idx
      ]
      term_weight = self.env.unwrapped.reward_manager.get_term_cfg(
        "track_linear_velocity"
      ).weight
      if term_weight != 0.0:
        track_linear_velocity_reward = track_linear_velocity_reward / term_weight
    if track_linear_velocity_reward is None:
      track_linear_velocity_reward = torch.zeros_like(rewards)
    self._rollout_track_linear_velocity_rewards.append(
      track_linear_velocity_reward.to(self.device).clone()
    )

  def _rewrite_rollout_rewards_if_enabled(self) -> None:
    self._last_prior_rollout = self.prior_online_builder.get_rollout()
    if not self.prior_reward_rewriter.is_enabled:
      return

    rewrite_result = self.prior_reward_rewriter.rewrite_rewards(
      stored_rewards=self.alg.storage.rewards,
      stored_values=self.alg.storage.values,
      raw_task_rewards=torch.stack(self._rollout_task_rewards, dim=0),
      time_outs=torch.stack(self._rollout_time_outs, dim=0),
      prior_rollout=self._last_prior_rollout,
      gamma=self.alg.gamma,
      track_linear_velocity_reward=torch.stack(
        self._rollout_track_linear_velocity_rewards,
        dim=0,
      ),
    )
    if rewrite_result is None:
      return

    self.alg.storage.rewards.copy_(rewrite_result.rewritten_rewards)
    self._last_prior_reward_info = rewrite_result.info

  def save(self, path: str, infos=None):
    prior_runtime_state = None
    if self.prior_reward_rewriter.is_enabled:
      prior_runtime_state = self.prior_reward_rewriter._get_runtime().state_dict()
    infos = {**(infos or {}), "prior_runtime_state": prior_runtime_state}
    super().save(path, infos=infos)

  def load(
    self,
    path: str,
    load_cfg: dict | None = None,
    strict: bool = True,
    map_location: str | None = None,
  ) -> dict:
    infos = super().load(path, load_cfg=load_cfg, strict=strict, map_location=map_location)
    prior_runtime_state = infos.get("prior_runtime_state") if infos is not None else None
    if self.prior_reward_rewriter.is_enabled and prior_runtime_state is not None:
      self.prior_reward_rewriter._get_runtime().load_state_dict(prior_runtime_state)
    return infos

  def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
    if init_at_random_ep_len:
      self.env.episode_length_buf = torch.randint_like(
        self.env.episode_length_buf, high=int(self.env.max_episode_length)
      )

    obs = self.env.get_observations().to(self.device)
    self.alg.train_mode()

    if self.is_distributed:
      print(f"Synchronizing parameters for rank {self.gpu_global_rank}...")
      self.alg.broadcast_parameters()

    self.logger.init_logging_writer()

    start_it = self.current_learning_iteration
    total_it = start_it + num_learning_iterations
    for it in range(start_it, total_it):
      start = time.time()
      self._begin_prior_rollout()

      with torch.inference_mode():
        for _ in range(self.cfg["num_steps_per_env"]):
          actions = self.alg.act(obs)
          obs, rewards, dones, extras = self.env.step(actions.to(self.env.device))

          if self.cfg.get("check_for_nan", True):
            check_nan(obs, rewards, dones)

          self._record_reward_inputs(rewards, extras)
          extras = self._update_prior_extras(extras, dones)
          obs, rewards, dones = (
            obs.to(self.device),
            rewards.to(self.device),
            dones.to(self.device),
          )
          self.alg.process_env_step(obs, rewards, dones, extras)
          intrinsic_rewards = (
            self.alg.intrinsic_rewards
            if self.cfg["algorithm"].get("rnd_cfg")
            else None
          )
          self.logger.process_env_step(rewards, dones, extras, intrinsic_rewards)

        self._rewrite_rollout_rewards_if_enabled()

        stop = time.time()
        collect_time = stop - start
        start = stop

        self.alg.compute_returns(obs)

      loss_dict = self.alg.update()
      loss_dict = {**loss_dict, **self._last_prior_reward_info}

      stop = time.time()
      learn_time = stop - start
      self.current_learning_iteration = it

      self.logger.log(
        it=it,
        start_it=start_it,
        total_it=total_it,
        collect_time=collect_time,
        learn_time=learn_time,
        loss_dict=loss_dict,
        learning_rate=self.alg.learning_rate,
        action_std=self.alg.get_policy().output_std,
        rnd_weight=self.alg.rnd.weight if self.cfg["algorithm"].get("rnd_cfg") else None,
      )

      if self.logger.writer is not None and it % self.cfg["save_interval"] == 0:
        self.save(os.path.join(self.logger.log_dir, f"model_{it}.pt"))  # type: ignore

    if self.logger.writer is not None:
      self.save(
        os.path.join(
          self.logger.log_dir,
          f"model_{self.current_learning_iteration}.pt",
        )
      )  # type: ignore
      self.logger.stop_logging_writer()
