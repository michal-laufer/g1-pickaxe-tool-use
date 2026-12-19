"""Unitree G1 + Dex3 swinging a free-body pickaxe (mjlab task plugin).

Importing this package registers the task with mjlab. mjlab imports it on its own
through the ``mjlab.tasks`` entry point declared in pyproject.toml, so ``train`` and
``play`` list it like a built-in task.
"""

from mjlab.tasks.registry import register_mjlab_task

from .env_cfg import pickaxe_env_cfg
from .rl import ActorResumeRunner, pickaxe_ppo_runner_cfg

TASK_ID = "G1-Dex3-Pickaxe"

register_mjlab_task(
  task_id=TASK_ID,
  env_cfg=pickaxe_env_cfg(),
  play_env_cfg=pickaxe_env_cfg(play=True),
  rl_cfg=pickaxe_ppo_runner_cfg(),
  runner_cls=ActorResumeRunner,
)
