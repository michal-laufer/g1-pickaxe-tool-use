"""PPO config and a runner that can resume an actor under a new critic."""

from __future__ import annotations

import torch
from mjlab.tasks.tracking.config.g1.rl_cfg import unitree_g1_tracking_ppo_runner_cfg
from mjlab.tasks.tracking.rl import MotionTrackingOnPolicyRunner


def pickaxe_ppo_runner_cfg():
  """mjlab's G1 tracking PPO settings (MLP 512-256-128, lr 1e-3 adaptive, 24 steps
  per env, 5 epochs, 4 mini-batches), in its own experiment folder."""
  cfg = unitree_g1_tracking_ppo_runner_cfg()
  cfg.experiment_name = "g1_pickaxe"
  cfg.save_interval = 100
  return cfg


class ActorResumeRunner(MotionTrackingOnPolicyRunner):
  """Resume a pretrained actor when the critic's input has changed.

  The critic got a new input midway through the project (the pickaxe state), so an
  older checkpoint's critic no longer fits. ``load`` without ``load_cfg`` (what
  ``train --agent.resume`` does) then loads the actor, its observation normalizer and
  the iteration count, and continues the actor's own Adam state. A checkpoint whose
  critic already matches is resumed in full.

  Two things were needed to keep the pretrained actor intact:

  - Critic warm-up: the first ``critic_warmup_iters`` updates train only the fresh
    critic (actor weights, action std and actor normalizer frozen). Without it, PPO
    moved the actor along advantages from an untrained value function and the
    training episode length fell from 464 to about 25 steps.
  - The actor's optimizer state and last adaptive learning rate are restored. A fresh
    Adam at lr 1e-3 broke the actor in the first update after the warm-up.
  """

  critic_warmup_iters = 100

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self._warmup_left = self.critic_warmup_iters
    update, actor = self.alg.update, self.alg.actor
    actor_norm = actor.update_normalization

    def warmup_update():
      if self._warmup_left <= 0:
        return update()
      self._warmup_left -= 1
      for p in actor.parameters():
        p.requires_grad_(False)
      actor.update_normalization = lambda obs: None
      # KL is ~0 with a frozen actor, and the adaptive schedule would then raise the
      # lr x1.5 per mini-batch up to 1e-2. Keep the lr fixed during the warm-up.
      desired_kl, self.alg.desired_kl = self.alg.desired_kl, None
      try:
        return update()
      finally:
        for p in actor.parameters():
          p.requires_grad_(True)
        actor.update_normalization = actor_norm
        self.alg.desired_kl = desired_kl

    self.alg.update = warmup_update

  def load(self, path, load_cfg=None, strict=True, map_location=None):
    if load_cfg is not None:
      return super().load(path, load_cfg, strict, map_location)
    saved = torch.load(path, weights_only=False, map_location=map_location)
    own = self.alg._raw_critic.state_dict()
    ck = saved["critic_state_dict"]
    if own.keys() == ck.keys() and all(own[k].shape == ck[k].shape for k in own):
      self._warmup_left = 0
      print("[resume] critic matches: full resume, no warm-up")
      return super().load(path, None, strict, map_location)
    infos = super().load(path, {"actor": True, "iteration": True}, strict, map_location)
    # Actor parameters come first in PPO's optimizer (chain(actor, critic)).
    saved = saved["optimizer_state_dict"]
    opt = self.alg.optimizer
    actor_params = list(self.alg.actor.parameters())
    for i, p in enumerate(actor_params):
      st = saved["state"][saved["param_groups"][0]["params"][i]]
      assert st["exp_avg"].shape == p.shape, (i, st["exp_avg"].shape, p.shape)
      # Non-capturable Adam keeps "step" on the CPU.
      opt.state[p] = {
        "step": st["step"].cpu(),
        "exp_avg": st["exp_avg"].to(p.device),
        "exp_avg_sq": st["exp_avg_sq"].to(p.device),
      }
    lr = saved["param_groups"][0]["lr"]
    self.alg.learning_rate = lr
    for g in opt.param_groups:
      g["lr"] = lr
    print(
      f"[resume] actor Adam state restored ({len(actor_params)} tensors), lr {lr:.3g}"
    )
    return infos
