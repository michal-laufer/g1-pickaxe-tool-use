"""Success-rate evaluation of a pickaxe policy.

Protocol: N parallel environments, one 10 s episode each (500 policy steps),
deterministic policy (action mean), every episode starting at the training start
frame. Only each environment's first episode counts. A main strike is a contact of
the pick with the ground after >= 10 steps with the pick off the ground (strike
detection of the task, PickaxeMotionCommand.update_strike), while the reference is in
frames 100..10 (the strike window, once per 106-frame cycle). Whether it was
pick-first is strike_clean_frac below.

  success      = no termination before 10 s, no fall (non-foot floor contact) before
                 10 s, and the pickaxe never lost (it does not touch both hands, i.e.
                 at least one hand has no contact with it, for more than 10
                 consecutive steps)
  success_geom = same, but "lost" = a grip more than 5 cm off the handle axis for
                 more than 10 consecutive steps

Terminations are recorded, not executed: every termination term is evaluated each
step as in training, the first one to fire ends the episode for every metric above,
but the simulation of that environment goes on to 10 s. That shows what a
termination was: fall_rate_10s counts any non-foot body touching the floor within
10 s, including after a termination, and the terminated_* counts split the
terminations by when the robot fell (before, within 1 s after, later, never).
Until the first termination the rollout is the same as with resets.
The mjlab terminations are height checks: anchor_pos = torso height (the torso is
mjlab's tracking anchor for the G1) more than 25 cm off the reference, ee_body_pos = height of a wrist or an ankle more than 25 cm
off, anchor_ori = torso tilt; pickaxe_lost = a grip more than 5 cm off the handle
axis for more than 10 steps.

--mode nominal: play config (no pushes, no observation noise, no root pose/velocity
  noise at reset); the +-0.1 rad joint noise at reset and the startup randomization
  of CoM, encoder bias, foot and pickaxe friction stay, so the N episodes still differ.
--mode train: training config (pushes, observation noise, root pose/velocity noise
  at reset), without the two-loop time-out used in training.

Robustness options, all off by default. The final training stage had pushes at 1x
and a fixed 2.0 kg tool (earlier stages trained lighter tools and mass
randomization, decision log sections 4 and 11); action delay and changed PD gains
were never trained.
  --delay-ms D     every actuator command arrives D ms late (constant, multiple of the
                   5 ms physics step)
  --pd-scale S     every joint's PD stiffness and damping multiplied by S
  --tool-mass M    pickaxe mass in kg (every geom scaled alike, so the centre of mass
                   stays put); trained at 2.0
  --push-scale K   pushes at K times the training velocity range (in nominal mode
                   this adds them)

Foot drift: horizontal world-frame distance of each ankle from the reference ankle
(the quantity of the left/right_foot_world rewards), mean over the episode and at
10 s over the surviving episodes. foot_drift_profile adds, over the surviving
episodes, that distance and each ankle's own horizontal move since 0.2 s, at
several times (the reference ankles move at most 1.6 mm in the whole cycle, see
scripts/reference_feasibility.py), and
foot_lift_first_0.5s = each ankle's highest point in the first 0.5 s above its
height at the first step.

Tracking error per body: distance of each tracked body from the reference body
(mjlab's error_body_pos, which is the mean of these), cm, mean over valid steps. mjlab
first moves the reference to the robot torso's x, y and heading, so these errors are
relative to the torso; error_anchor_pos is the torso's world-frame distance (m) and
error_joint_pos the L2 norm of the joint error over the 29 joints (rad).

success_rate_ci95: Wilson 95% interval of the success rate (binomial, n episodes);
it covers sampling of the episodes, not the GPU non-determinism between runs.

Strikes: main_strikes_per_window = main strikes / strike windows entered while the
episode was running (a 10 s episode from frame 40 enters 5 windows in 4.7 cycles, so
one strike per swing is 1.0 here and 1.06 per cycle). Downward pick speed at each
main strike (m/s) and strike_clean_frac, the fraction of main strikes with no ground
contact of any other pickaxe part in the 10 steps before and at the strike.

Provenance: git commit of this repository (and whether the working tree had
changes), SHA-256 of the checkpoint, package versions, GPU and wall time.

Usage:
  uv run python scripts/evaluate.py CHECKPOINT --motion-file REF.npz [--n 1000]
      [--mode nominal|train] [--seed 0] [--delay-ms 0] [--pd-scale 1]
      [--tool-mass 2.0] [--push-scale 0]
"""

from __future__ import annotations

import argparse
import copy
import functools
import hashlib
import importlib.metadata
import json
import math
import subprocess
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.sensor import ContactMatch, ContactSensorCfg

from g1_pickaxe import TASK_ID
from g1_pickaxe.command import _grip_dists
from g1_pickaxe.env_cfg import PICKAXE_MASS_KG, PICKAXE_NOMINAL_MASS_KG, pickaxe_env_cfg
from g1_pickaxe.pickaxe_asset import get_pickaxe_cfg
from g1_pickaxe.rewards import _cmd_body
from g1_pickaxe.rl import pickaxe_ppo_runner_cfg

STRIKE_WINDOW = (100, 10)  # reference frames of the main strike (cyclic, inclusive)
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")


def apply_perturbations(cfg, a) -> None:
  """Robustness options on top of the nominal or training config."""
  if a.delay_ms:
    lag = round(a.delay_ms / 1000 / cfg.sim.mujoco.timestep)
    assert abs(lag * cfg.sim.mujoco.timestep * 1000 - a.delay_ms) < 1e-6, (
      "--delay-ms must be a multiple of the physics step"
    )
    robot = cfg.scene.entities["robot"]
    robot.articulation = replace(
      robot.articulation,
      actuators=tuple(
        replace(act, delay_min_lag=lag, delay_max_lag=lag)
        for act in robot.articulation.actuators
      ),
    )
  if a.pd_scale != 1.0:
    cfg.events["eval_pd_gains"] = EventTermCfg(
      func=dr.pd_gains,
      mode="startup",
      params={
        "asset_cfg": SceneEntityCfg("robot"),
        "kp_range": (a.pd_scale, a.pd_scale),
        "kd_range": (a.pd_scale, a.pd_scale),
        "operation": "scale",
      },
    )
  if a.tool_mass != PICKAXE_MASS_KG:
    cfg.scene.entities["pickaxe"] = get_pickaxe_cfg(
      mass_scale=a.tool_mass / PICKAXE_NOMINAL_MASS_KG
    )
  if a.push_scale:
    push = copy.deepcopy(pickaxe_env_cfg(play=False).events["push_robot"])
    push.params["velocity_range"] = {
      k: (lo * a.push_scale, hi * a.push_scale)
      for k, (lo, hi) in push.params["velocity_range"].items()
    }
    cfg.events["push_robot"] = push


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("checkpoint")
  p.add_argument("--motion-file", required=True)
  p.add_argument("--n", type=int, default=1000)
  p.add_argument("--mode", choices=("nominal", "train"), default="nominal")
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--delay-ms", type=float, default=0.0)
  p.add_argument("--pd-scale", type=float, default=1.0)
  p.add_argument("--tool-mass", type=float, default=PICKAXE_MASS_KG)
  p.add_argument("--push-scale", type=float, default=0.0)
  a = p.parse_args()
  assert torch.cuda.is_available(), "CUDA torch required (uv sync --extra cu130)"
  t_start = time.time()

  cfg = pickaxe_env_cfg(play=a.mode == "nominal", motion_file=a.motion_file)
  cfg.scene.num_envs = a.n
  cfg.seed = a.seed
  cfg.episode_length_s = 10.0
  cfg.terminations.pop("loop_done", None)
  apply_perturbations(cfg, a)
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
  # Record terminations instead of resetting on them (see the module docstring).
  fired: dict[str, torch.Tensor] = {}
  term_names = [t for t, tc in cfg.terminations.items() if not tc.time_out]
  for t in term_names:
    cfg.terminations[t].func = _recorded(t, cfg.terminations[t].func, fired)

  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  agent = pickaxe_ppo_runner_cfg()
  venv = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
  runner = MjlabOnPolicyRunner(venv, asdict(agent), device="cuda:0")
  runner.load(
    a.checkpoint, load_cfg={"actor": True}, strict=True, map_location="cuda:0"
  )
  policy = runner.get_inference_policy(device="cuda:0")

  cmd = env.command_manager.get_term("motion")
  fall_sensor = env.scene["eval_nonfoot_floor"]
  other_sensor = env.scene["pickaxe_other_ground_contact"]
  steps = int(round(cfg.episode_length_s / env.step_dt))
  body_names = list(cmd.cfg.body_names)

  n, dev = a.n, "cuda:0"
  z = lambda *s: torch.zeros(n, *s, device=dev)  # noqa: E731
  b = lambda: torch.zeros(n, dtype=torch.bool, device=dev)  # noqa: E731
  never = lambda: torch.full((n,), -1, dtype=torch.long, device=dev)  # noqa: E731
  active = torch.ones(n, dtype=torch.bool, device=dev)  # episode not ended yet
  running = torch.ones(n, dtype=torch.bool, device=dev)  # simulated, up to 10 s
  alive, held, other, strikes, windows = z(), z(), z(), z(), z()
  sagittal, head_down, side_deg, head_deg, az_max = z(), z(), z(), z(), z()
  lost, lost_geom, fell, timed_out = b(), b(), b(), b()
  reason, term_step, fall_step = never(), never(), never()
  off_axis, other_free = z(), torch.full((n,), 1e9, device=dev)
  err = {k: z() for k in ("body_pos", "joint_pos", "anchor_pos")}
  err_body = z(len(body_names))
  speeds, clean = [], []
  feet = [_cmd_body(cmd, f) for f in FEET]
  foot_sum, foot_last = z(len(FEET)), z(len(FEET))
  snap_steps = (1, 10, 50, 100, 250, steps - 1)  # last valid step before time-out
  to_ref, moved, foot_p10 = {}, {}, z(len(FEET), 2)
  foot_z0, foot_zmax = z(len(FEET)), z(len(FEET))

  obs, _ = venv.reset()
  with torch.inference_mode():
    for step_i in range(1, steps + 2):
      if not running.any():
        break
      f = cmd.time_steps.clone()
      obs, _, dones, _ = venv.step(policy(obs))
      done = dones.bool()  # only the 10 s time-out resets now
      fire = torch.stack([fired[t].bool() for t in term_names], -1)
      ended = active & fire.any(-1)  # first termination: the episode ends here
      first = torch.argmax(fire.int(), -1)
      reason = torch.where(ended, first, reason)
      term_step = torch.where(ended, step_i, term_step)
      # Strike flags are set during the reward pass (before any reset), for frame f.
      other_now = (other_sensor.data.found > 0).flatten(1).any(-1)
      in_win = in_strike_window(f)
      windows += (active & (f == STRIKE_WINDOW[0])).float()
      main = active & in_win & cmd.strike
      strikes += main.float()
      side_deg += torch.where(main, cmd.strike_side_deg, 0.0)
      head_deg += torch.where(main, cmd.strike_head_deg, 0.0)
      sagittal += torch.where(main, cmd.strike_handle_sagittal, 0.0)
      head_down += torch.where(main, cmd.strike_head_down, 0.0)
      speeds.append(cmd.strike_speed[main])
      clean.append((other_free >= 10)[main] & ~other_now[main])
      other_free = torch.where(other_now, 0.0, other_free + 1)
      timed_out |= active & done & ~ended
      ok = active & ~ended & ~done  # post-step state belongs to the episode
      alive += active.float()
      in_hand = _grip_dists(cmd).max(-1).values < 0.05
      held += (ok & in_hand).float()
      off_axis = torch.where(in_hand, 0.0, off_axis + 1)
      lost_geom |= ok & (off_axis > 10)
      lost |= ok & (cmd.no_contact_steps > 10)
      other += (ok & other_now).float()
      az = torch.nan_to_num(cmd.head_az.abs(), nan=1e30, posinf=1e30)
      az_max = torch.maximum(az_max, torch.where(active, az, 0.0))
      floor = (fall_sensor.data.found > 0).flatten(1).any(-1)
      fell |= ok & floor
      fall_step = torch.where(
        running & ~done & floor & (fall_step < 0), step_i, fall_step
      )
      for k in err:
        err[k] += torch.where(ok, cmd.metrics[f"error_{k}"], 0.0)
      eb = (cmd.body_pos_relative_w - cmd.robot_body_pos_w).norm(dim=-1)
      err_body += torch.where(ok[:, None], eb, 0.0)
      d = cmd.robot_body_pos_w[:, feet, :2] - cmd.body_pos_w[:, feet, :2]
      d = d.norm(dim=-1)
      foot_sum += torch.where(ok[:, None], d, 0.0)
      foot_last = torch.where(ok[:, None], d, foot_last)
      fp = cmd.robot_body_pos_w[:, feet, :2]
      fz = cmd.robot_body_pos_w[:, feet, 2]
      if step_i == 1:
        foot_z0 = fz.clone()
      if step_i <= 25:
        foot_zmax = torch.maximum(foot_zmax, torch.where(ok[:, None], fz, foot_zmax))
      if step_i == 10:
        foot_p10 = fp.clone()
      if step_i in snap_steps:
        to_ref[step_i] = d.clone()
        moved[step_i] = (fp - foot_p10).norm(dim=-1)
      active &= ~(ended | done)
      running &= ~done

  c = {
    k: v.cpu().numpy()
    for k, v in dict(
      alive=alive,
      held=held,
      other=other,
      strikes=strikes,
      windows=windows,
      lost=lost,
      lost_geom=lost_geom,
      fell=fell,
      timed_out=timed_out,
      reason=reason,
      term_step=term_step,
      fall_step=fall_step,
    ).items()
  }
  survived = c["timed_out"] & (c["reason"] < 0)
  success = survived & ~c["fell"] & ~c["lost"]
  split = split_terminations(
    c["reason"], c["term_step"], c["fall_step"], round(1 / env.step_dt)
  )
  valid = np.maximum(c["alive"], 1)
  foot_mean = (foot_sum.cpu().numpy() / valid[:, None]).mean(0)
  foot_end = foot_last.cpu().numpy()[survived]
  foot_end = foot_end.mean(0) if len(foot_end) else np.full(len(FEET), np.nan)
  sv = torch.as_tensor(survived, device=dev)
  profile = {"t_s": [round(k * env.step_dt, 2) for k in sorted(to_ref)]}
  lift = (foot_zmax - foot_z0).cpu().numpy()
  for j, f in enumerate(FEET):
    side = f.split("_")[0]
    profile[f"to_reference_{side}"] = [
      float(to_ref[k][sv, j].mean()) for k in sorted(to_ref)
    ]
    profile[f"moved_since_0.2s_{side}"] = [
      float(moved[k][sv, j].mean()) if k >= 10 else 0.0 for k in sorted(moved)
    ]
  sp = torch.cat(speeds).cpu().numpy() if speeds else np.zeros(0)
  cl = torch.cat(clean).cpu().numpy() if clean else np.zeros(0, dtype=bool)
  n_strikes = max(float(c["strikes"].sum()), 1.0)
  out = {
    "checkpoint": a.checkpoint,
    "task": TASK_ID,
    "mode": a.mode,
    "n": n,
    "seed": a.seed,
    "delay_ms": a.delay_ms,
    "pd_scale": a.pd_scale,
    "tool_mass_kg": a.tool_mass,
    "push_scale": a.push_scale,
    "steps_per_episode": steps,
    "success_rate": float(success.mean()),
    # Wilson 95% interval of the success rate over the n episodes.
    "success_rate_ci95": wilson_ci95(int(success.sum()), n),
    "success_rate_geom": float((survived & ~c["fell"] & ~c["lost_geom"]).mean()),
    "survived_rate": float(survived.mean()),
    "survived_but_fell": int((survived & c["fell"]).sum()),
    "tool_lost_rate": float(c["lost"].mean()),
    "tool_lost_geom_rate": float(c["lost_geom"].mean()),
    # Non-foot floor contact while the episode was running (before any termination).
    "fall_rate": float(c["fell"].mean()),
    # Non-foot floor contact at any time in 10 s, also after a termination.
    "fall_rate_10s": float((c["fall_step"] >= 0).mean()),
    "terminations": {
      t: int((c["reason"] == i).sum()) for i, t in enumerate(term_names)
    },
    # Every terminated episode is in exactly one of these four.
    **split,
    "tool_held_frac_of_10s": float((c["held"] / steps).mean()),
    "main_strikes": int(len(sp)),
    "strike_windows": int(c["windows"].sum()),
    "main_strikes_per_window": float(c["strikes"].sum() / max(c["windows"].sum(), 1.0)),
    # Per main strike: 1 - |lateral handle component|, cos(head velocity, down),
    # handle angle to the sagittal plane, head angle to vertical.
    "strike_handle_sagittal": float(sagittal.sum().item() / n_strikes),
    "strike_head_down": float(head_down.sum().item() / n_strikes),
    "strike_side_deg": float(side_deg.sum().item() / n_strikes),
    "strike_head_deg": float(head_deg.sum().item() / n_strikes),
    "strike_clean_frac": float(cl.mean()) if len(cl) else None,
    "strike_down_speed": _stats(sp),
    "handle_on_ground_frac": float((c["other"] / valid).mean()),
    "mean_episode_steps": float(c["alive"].mean()),
    **{f"error_{k}": float((v.cpu().numpy() / valid).mean()) for k, v in err.items()},
    "error_body_pos_cm": {
      name: float(v)
      for name, v in zip(
        body_names,
        (err_body.cpu().numpy() / valid[:, None]).mean(0) * 100,
        strict=True,
      )
    },
    # Ankle distance from the reference ankle, horizontal, world frame (m).
    **{
      f"foot_drift_mean_{f.split('_')[0]}": float(v)
      for f, v in zip(FEET, foot_mean, strict=True)
    },
    **{
      f"foot_drift_10s_{f.split('_')[0]}": float(v)
      for f, v in zip(FEET, foot_end, strict=True)
    },
    "foot_drift_profile": profile,
    **{
      f"foot_lift_first_0.5s_{f.split('_')[0]}": _stats(lift[:, j])
      for j, f in enumerate(FEET)
    },
  }
  # Physics blow-up check: a pickaxe held in the hands cannot reach 1e3 m/s^2.
  out["head_az_max"] = float(az_max.max().item())
  out["explode_1e3"] = int((az_max > 1e3).sum().item())
  out["provenance"] = provenance(a.checkpoint, time.time() - t_start)
  print(json.dumps(_finite(out), indent=2))


def in_strike_window(frame, window=STRIKE_WINDOW):
  """Reference frames of the main strike: window = (first, last), cyclic, inclusive."""
  return (frame >= window[0]) | (frame <= window[1])


def split_terminations(reason, term_step, fall_step, steps_1s: int) -> dict:
  """Terminated episodes (reason >= 0) split by when the robot first touched the floor
  with a non-foot body (fall_step, -1 = never) relative to the termination step."""
  terminated = reason >= 0
  fs, ts = fall_step, term_step
  return {
    "terminated_fell_before": int((terminated & (fs >= 0) & (fs < ts)).sum()),
    "terminated_then_fell_within_1s": int(
      (terminated & (fs >= ts) & (fs - ts <= steps_1s)).sum()
    ),
    "terminated_then_fell_later": int((terminated & (fs - ts > steps_1s)).sum()),
    "terminated_no_fall_in_10s": int((terminated & (fs < 0)).sum()),
  }


def provenance(checkpoint: str, wall_s: float) -> dict:
  repo = Path(__file__).resolve().parent.parent

  def git(*args: str) -> str:
    try:
      return subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True, check=True
      ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
      return ""

  versions = {}
  for dist in ("mjlab", "mujoco", "mujoco-warp", "warp-lang", "torch", "rsl-rl-lib"):
    try:
      versions[dist] = importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
      versions[dist] = None
  return {
    "git_commit": git("rev-parse", "HEAD") or None,
    "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
    "checkpoint_sha256": hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
    "versions": versions,
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "wall_time_s": round(wall_s, 1),
  }


def _recorded(name, func, fired):
  """Termination term that stores its value in fired[name] and never ends."""

  @functools.wraps(func)
  def term(env, **kwargs):
    value = func(env, **kwargs)
    fired[name] = value
    return torch.zeros_like(value, dtype=torch.bool)

  return term


def wilson_ci95(k: int, n: int) -> list[float]:
  """Wilson score interval (95%) for k successes out of n."""
  z = 1.959964
  p = k / n
  centre = (p + z * z / (2 * n)) / (1 + z * z / n)
  half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
  return [centre - half, centre + half]


def _stats(x: np.ndarray) -> dict | None:
  if not len(x):
    return None
  q = np.percentile(x, [5, 50, 95])
  return {
    "mean": float(x.mean()),
    "min": float(x.min()),
    "p5": float(q[0]),
    "median": float(q[1]),
    "p95": float(q[2]),
    "max": float(x.max()),
  }


def _finite(x):
  """NaN/inf -> null, so the output is strict JSON."""
  if isinstance(x, dict):
    return {k: _finite(v) for k, v in x.items()}
  if isinstance(x, list):
    return [_finite(v) for v in x]
  if isinstance(x, float) and not math.isfinite(x):
    return None
  return x


if __name__ == "__main__":
  main()
