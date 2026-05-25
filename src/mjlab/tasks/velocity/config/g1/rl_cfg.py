"""RL configuration for Unitree G1 velocity task."""

from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)


def _base_unitree_g1_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Create the shared PPO runner baseline for Unitree G1 velocity tasks."""
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.01,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    experiment_name="g1_velocity",
    save_interval=50,
    num_steps_per_env=24,
    max_iterations=30_000,
  )


def unitree_g1_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Create the default RL runner configuration for Unitree G1 velocity."""
  return _base_unitree_g1_ppo_runner_cfg()


def unitree_g1_smp_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Create a dedicated MimicKit-SMP runner configuration for Unitree G1 velocity."""
  cfg = _base_unitree_g1_ppo_runner_cfg()
  cfg.experiment_name = "g1_velocity_smp"
  cfg.mimickit_smp_enabled = True
  cfg.mimickit_smp_window_length = 10
  cfg.mimickit_smp_diffusion_steps = (22, 15, 8)
  cfg.mimickit_smp_sds_loss_scale = 6.0
  cfg.mimickit_smp_reward_scale = 1.0
  cfg.mimickit_smp_task_reward_weight = 0.6
  cfg.mimickit_smp_prior_reward_weight = 0.4
  cfg.mimickit_smp_eval_batch_size = 4096
  cfg.mimickit_smp_sds_normalizer_samples = 100_000_000
  return cfg


def unitree_g1_smp_stage1_flat_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Create a flatter, stage1-like SMP runner configuration for Unitree G1."""
  cfg = unitree_g1_smp_ppo_runner_cfg()
  cfg.experiment_name = "g1_velocity_smp_stage1_flat"
  cfg.mimickit_smp_sds_loss_scale = 5.0
  cfg.mimickit_smp_task_reward_weight = 0.75
  cfg.mimickit_smp_prior_reward_weight = 0.25
  cfg.mimickit_smp_prior_gate_track_lin_enabled = True
  cfg.mimickit_smp_prior_gate_track_lin_low = 0.35
  cfg.mimickit_smp_prior_gate_track_lin_high = 0.75
  cfg.max_iterations = 15_000
  cfg.save_interval = 100
  # cfg.algorithm.entropy_coef = 0.005
  # cfg.actor.distribution_cfg["init_std"] = 0.2
  return cfg
