"""Termination terms of the pickaxe task."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

from .command import PickaxeMotionCommand, _grip_dists, _loop_done


def pickaxe_lost(
  env: ManagerBasedRlEnv, command_name: str, threshold: float, max_steps: int
) -> torch.Tensor:
  """Termination: a grip center has been farther than `threshold` from the handle
  axis for more than `max_steps` consecutive steps (the pickaxe left the hand).
  Consecutive-step rule as ResMimic's contact-loss termination (> 10 frames)."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  off = _grip_dists(cmd).max(-1).values > threshold
  cmd.off_steps = torch.where(off, cmd.off_steps + 1, 0.0)
  return cmd.off_steps > max_steps


def loop_done(
  env: ManagerBasedRlEnv, command_name: str, frame: int, loops: int = 1
) -> torch.Tensor:
  """Termination (time-out): the reference is back at `frame` after `loops` loops (the
  loop rewards fire at every pass)."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  # The first pass is at episode step T; pass k at k * T. (">= (loops - 1) * T" would
  # already be true at the first pass and end every episode after one loop.)
  T = cmd.motion.time_step_total
  extra = (loops - 1) * T + T // 2
  return _loop_done(env, cmd, frame) & (env.episode_length_buf >= extra)
