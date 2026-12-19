"""Joint position action with an exponential low-pass filter on the targets.

Added to damp a fast tremble of the pelvis and torso. Each policy step: target = alpha * previous target +
(1 - alpha) * new target (alpha: config). After a reset the first target is taken
unfiltered. The policy still sees its raw actions (last_action) and the action rate
penalties still use them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.envs.mdp.actions.actions import JointPositionAction, JointPositionActionCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


@dataclass(kw_only=True)
class FilteredJointPositionActionCfg(JointPositionActionCfg):
  alpha: float = 0.6

  def build(self, env: ManagerBasedRlEnv) -> FilteredJointPositionAction:
    return FilteredJointPositionAction(self, env)


class FilteredJointPositionAction(JointPositionAction):
  cfg: FilteredJointPositionActionCfg

  def __init__(self, cfg: FilteredJointPositionActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)
    self._filtered = torch.zeros_like(self._raw_actions)
    self._fresh = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)

  def process_actions(self, actions: torch.Tensor):
    super().process_actions(actions)
    a = self.cfg.alpha
    new = self._processed_actions
    filt = a * self._filtered + (1.0 - a) * new
    self._filtered = torch.where(self._fresh[:, None], new, filt)
    self._fresh[:] = False
    self._processed_actions = self._filtered.clone()

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    self._fresh[slice(None) if env_ids is None else env_ids] = True
