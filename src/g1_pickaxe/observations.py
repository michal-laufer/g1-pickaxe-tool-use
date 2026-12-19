"""Privileged critic observation: the pickaxe state in the robot frame."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.utils.lab_api.math import (
  quat_apply,
  quat_apply_inverse,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

from .command import PickaxeMotionCommand


def pickaxe_state_b(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """(N, 15) pickaxe state in the robot anchor frame: position (3), orientation as
  the first two rotation-matrix columns (6), linear (3) and angular (3) velocity.
  Privileged critic input (Pro-HOI Table VII gives the critic the relative object
  pose; ResMimic's object state adds the velocities)."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  q_a = cmd.robot_anchor_quat_w
  p = cmd.pickaxe.data
  pos = quat_apply_inverse(q_a, p.root_link_pos_w - cmd.robot_anchor_pos_w)
  n = cmd.num_envs
  cols = [
    quat_apply_inverse(
      q_a,
      quat_apply(p.root_link_quat_w, torch.tensor(e, device=cmd.device).expand(n, 3)),
    )
    for e in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
  ]
  lin = quat_apply_inverse(q_a, p.root_link_lin_vel_w)
  ang = quat_apply_inverse(q_a, p.root_link_ang_vel_w)
  return torch.cat([pos, *cols, lin, ang], dim=-1)
