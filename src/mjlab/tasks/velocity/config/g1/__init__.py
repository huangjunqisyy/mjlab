from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import (
  G1MimicKitSmpVelocityOnPolicyRunner,
  VelocityOnPolicyRunner,
)

from .env_cfgs import (
  unitree_g1_flat_env_cfg,
  unitree_g1_flat_smp_stage1_env_cfg,
  unitree_g1_flat_smp_stage1_priv_critic_env_cfg,
  unitree_g1_rough_env_cfg,
)
from .rl_cfg import (
  unitree_g1_ppo_runner_cfg,
  unitree_g1_smp_ppo_runner_cfg,
  unitree_g1_smp_stage1_flat_ppo_runner_cfg,
)

register_mjlab_task(
  task_id="Mjlab-Velocity-Rough-Unitree-G1",
  env_cfg=unitree_g1_rough_env_cfg(),
  play_env_cfg=unitree_g1_rough_env_cfg(play=True),
  rl_cfg=unitree_g1_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Velocity-Rough-Unitree-G1-SMP",
  env_cfg=unitree_g1_rough_env_cfg(),
  play_env_cfg=unitree_g1_rough_env_cfg(play=True),
  rl_cfg=unitree_g1_smp_ppo_runner_cfg(),
  runner_cls=G1MimicKitSmpVelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Velocity-Flat-Unitree-G1",
  env_cfg=unitree_g1_flat_env_cfg(),
  play_env_cfg=unitree_g1_flat_env_cfg(play=True),
  rl_cfg=unitree_g1_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Velocity-Flat-Unitree-G1-SMP",
  env_cfg=unitree_g1_flat_env_cfg(),
  play_env_cfg=unitree_g1_flat_env_cfg(play=True),
  rl_cfg=unitree_g1_smp_ppo_runner_cfg(),
  runner_cls=G1MimicKitSmpVelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Velocity-Flat-Unitree-G1-SMP-Stage1",
  env_cfg=unitree_g1_flat_smp_stage1_env_cfg(),
  play_env_cfg=unitree_g1_flat_smp_stage1_env_cfg(play=True),
  rl_cfg=unitree_g1_smp_stage1_flat_ppo_runner_cfg(),
  runner_cls=G1MimicKitSmpVelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Velocity-Flat-Unitree-G1-SMP-Stage1-PrivCritic",
  env_cfg=unitree_g1_flat_smp_stage1_priv_critic_env_cfg(),
  play_env_cfg=unitree_g1_flat_smp_stage1_priv_critic_env_cfg(play=True),
  rl_cfg=unitree_g1_smp_stage1_flat_ppo_runner_cfg(),
  runner_cls=G1MimicKitSmpVelocityOnPolicyRunner,
)
