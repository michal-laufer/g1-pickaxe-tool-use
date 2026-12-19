"""Success-rate evaluation of a pickaxe policy.

Protocol: N parallel environments, one 10 s episode each (500 policy steps),
deterministic policy (action mean), every episode starting at the training start
frame. Only each environment's first episode counts. A main strike is a pick-first
ground contact after >= 10 steps off the ground inside reference frames 100..10.

  success      = no termination before 10 s and the pickaxe never lost (both hands
                 without pickaxe contact for more than 10 consecutive steps)
  success_geom = same, but "lost" = a grip more than 5 cm off the handle axis for
                 more than 10 consecutive steps

--mode nominal: play config (no pushes, no observation noise, no reset noise); the
  startup randomization of CoM, encoder bias, foot and pickaxe friction stays, so the
  N episodes still differ.
--mode train: training config (pushes, observation noise, reset noise), without the
  two-loop time-out used in training.

Usage:
  uv run python scripts/evaluate.py CHECKPOINT --motion-file REF.npz [--n 1000]
      [--mode nominal|train] [--seed 0]
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.sensor import ContactMatch, ContactSensorCfg

from g1_pickaxe import TASK_ID
from g1_pickaxe.command import _grip_dists
from g1_pickaxe.env_cfg import pickaxe_env_cfg
from g1_pickaxe.rl import pickaxe_ppo_runner_cfg

STRIKE_WINDOW = (100, 10)  # reference frames of the main strike (cyclic, inclusive)


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("checkpoint")
  p.add_argument("--motion-file", required=True)
  p.add_argument("--n", type=int, default=1000)
  p.add_argument("--mode", choices=("nominal", "train"), default="nominal")
  p.add_argument("--seed", type=int, default=0)
  a = p.parse_args()
  assert torch.cuda.is_available(), "CUDA torch required (uv sync --extra cu130)"

  cfg = pickaxe_env_cfg(play=a.mode == "nominal", motion_file=a.motion_file)
  cfg.scene.num_envs = a.n
  cfg.seed = a.seed
  cfg.episode_length_s = 10.0
  cfg.terminations.pop("loop_done", None)
  cfg.scene.sensors = cfg.scene.sensors + (
    ContactSensorCfg(
      name="eval_nonfoot_floor",
      primary=ContactMatch(
        mode="body",
        pattern=".*",
        entity="robot",
        exclude=(r".*_ankle_(roll|pitch)_link",),
      ),
      secondary=ContactMatch(mode="body", pattern="terrain"),
      fields=("found",),
      reduce="maxforce",
      num_slots=1,
    ),
  )
  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  agent = pickaxe_ppo_runner_cfg()
  venv = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
  runner = MjlabOnPolicyRunner(venv, asdict(agent), device="cuda:0")
  runner.load(
    a.checkpoint, load_cfg={"actor": True}, strict=True, map_location="cuda:0"
  )
  policy = runner.get_inference_policy(device="cuda:0")

  cmd = env.command_manager.get_term("motion")
  tm = env.termination_manager
  fall_sensor = env.scene["eval_nonfoot_floor"]
  other_sensor = env.scene["pickaxe_other_ground_contact"]
  term_names = [t for t in tm.active_terms if t != "time_out"]
  steps = int(round(cfg.episode_length_s / env.step_dt))
  cycle = cmd.motion.time_step_total

  n, dev = a.n, "cuda:0"
  z = lambda *s: torch.zeros(n, *s, device=dev)  # noqa: E731
  b = lambda: torch.zeros(n, dtype=torch.bool, device=dev)  # noqa: E731
  active = torch.ones(n, dtype=torch.bool, device=dev)
  alive, held, other, strikes = z(), z(), z(), z()
  sagittal, head_down, side_deg, head_deg, az_max = z(), z(), z(), z(), z()
  lost, lost_geom, fell, timed_out = b(), b(), b(), b()
  reason = torch.full((n,), -1, dtype=torch.long, device=dev)
  off_axis = z()
  err = {k: z() for k in ("body_pos", "joint_pos", "anchor_pos")}

  obs, _ = venv.reset()
  with torch.inference_mode():
    for _ in range(steps + 1):
      if not active.any():
        break
      f = cmd.time_steps.clone()
      obs, _, dones, _ = venv.step(policy(obs))
      done = dones.bool()
      # Strike flags are set during the reward pass (before any reset), for frame f.
      in_win = (f >= STRIKE_WINDOW[0]) | (f <= STRIKE_WINDOW[1])
      main = active & in_win & cmd.strike
      strikes += main.float()
      side_deg += torch.where(main, cmd.strike_side_deg, 0.0)
      head_deg += torch.where(main, cmd.strike_head_deg, 0.0)
      sagittal += torch.where(main, cmd.strike_handle_sagittal, 0.0)
      head_down += torch.where(main, cmd.strike_head_down, 0.0)
      terminated = tm.terminated & active & done
      for i, t in enumerate(term_names):
        reason = torch.where(terminated & tm.get_term(t) & (reason < 0), i, reason)
      timed_out |= tm.time_outs & active & done & ~tm.terminated
      ok = active & ~done  # post-step state is only valid if not reset this step
      alive += active.float()
      in_hand = _grip_dists(cmd).max(-1).values < 0.05
      held += (ok & in_hand).float()
      off_axis = torch.where(in_hand, 0.0, off_axis + 1)
      lost_geom |= ok & (off_axis > 10)
      lost |= ok & (cmd.no_contact_steps > 10)
      other += (ok & (other_sensor.data.found > 0).flatten(1).any(-1)).float()
      az = torch.nan_to_num(cmd.head_az.abs(), nan=1e30, posinf=1e30)
      az_max = torch.maximum(az_max, torch.where(active, az, 0.0))
      fell |= ok & (fall_sensor.data.found > 0).flatten(1).any(-1)
      for k in err:
        err[k] += torch.where(ok, cmd.metrics[f"error_{k}"], 0.0)
      active &= ~done

  c = {
    k: v.cpu().numpy()
    for k, v in dict(
      alive=alive,
      held=held,
      other=other,
      strikes=strikes,
      lost=lost,
      lost_geom=lost_geom,
      fell=fell,
      timed_out=timed_out,
      reason=reason,
    ).items()
  }
  survived = c["timed_out"] & (c["reason"] < 0)
  n_strikes = max(float(c["strikes"].sum()), 1.0)
  out = {
    "checkpoint": a.checkpoint,
    "task": TASK_ID,
    "mode": a.mode,
    "n": n,
    "seed": a.seed,
    "steps_per_episode": steps,
    "success_rate": float((survived & ~c["lost"]).mean()),
    "success_rate_geom": float((survived & ~c["lost_geom"]).mean()),
    "survived_rate": float(survived.mean()),
    "tool_lost_rate": float(c["lost"].mean()),
    "tool_lost_geom_rate": float(c["lost_geom"].mean()),
    "fall_rate": float(c["fell"].mean()),
    "terminations": {
      t: int((c["reason"] == i).sum()) for i, t in enumerate(term_names)
    },
    "tool_held_frac_of_10s": float((c["held"] / steps).mean()),
    "main_strikes_per_cycle": float(
      c["strikes"].sum() / max((c["alive"] / cycle).sum(), 1e-9)
    ),
    # Per main strike: 1 - |lateral handle component|, cos(head velocity, down),
    # handle angle to the sagittal plane, head angle to vertical.
    "strike_handle_sagittal": float(sagittal.sum().item() / n_strikes),
    "strike_head_down": float(head_down.sum().item() / n_strikes),
    "strike_side_deg": float(side_deg.sum().item() / n_strikes),
    "strike_head_deg": float(head_deg.sum().item() / n_strikes),
    "handle_on_ground_frac": float((c["other"] / np.maximum(c["alive"], 1)).mean()),
    "mean_episode_steps": float(c["alive"].mean()),
    **{
      f"error_{k}": float((v.cpu().numpy() / np.maximum(c["alive"], 1)).mean())
      for k, v in err.items()
    },
  }
  # Physics blow-up check: a pickaxe held in the hands cannot reach 1e3 m/s^2.
  out["head_az_max"] = float(az_max.max().item())
  out["explode_1e3"] = int((az_max > 1e3).sum().item())
  print(json.dumps(out, indent=2))


if __name__ == "__main__":
  main()
