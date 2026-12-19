"""Run a policy in the play config (one env) and save the full qpos trajectory.

Output: OUT_DIR/traj.npz with qpos [T, nq] (robot + pickaxe free joint), done [T]
(True = reset inside that step) and dt, plus OUT_DIR/model.mjb, the compiled MuJoCo
model. Both are enough to render or replay the motion with plain `mujoco`.

Usage:
  uv run python scripts/record.py CHECKPOINT OUT_DIR --motion-file REF.npz [--steps 1000]
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper

from g1_pickaxe.env_cfg import pickaxe_env_cfg
from g1_pickaxe.rl import ActorResumeRunner, pickaxe_ppo_runner_cfg


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("checkpoint", type=Path)
  p.add_argument("out", type=Path)
  p.add_argument("--motion-file", required=True)
  p.add_argument("--steps", type=int, default=1000)
  p.add_argument("--seed", type=int, default=None)
  a = p.parse_args()
  assert torch.cuda.is_available(), "CUDA torch required (uv sync --extra cu130)"
  a.out.mkdir(parents=True, exist_ok=True)

  cfg = pickaxe_env_cfg(play=True, motion_file=a.motion_file)
  cfg.scene.num_envs = 1
  cfg.seed = a.seed
  agent = pickaxe_ppo_runner_cfg()
  env = RslRlVecEnvWrapper(
    ManagerBasedRlEnv(cfg=cfg, device="cuda:0"), clip_actions=agent.clip_actions
  )
  runner = ActorResumeRunner(env, asdict(agent), device="cuda:0")
  runner.load(
    str(a.checkpoint), load_cfg={"actor": True}, strict=True, map_location="cuda:0"
  )
  policy = runner.get_inference_policy(device="cuda:0")

  sim = env.unwrapped.sim
  mujoco.mj_saveModel(sim.mj_model, str(a.out / "model.mjb"))
  qpos, done = [], []
  obs = env.get_observations()
  with torch.inference_mode():
    for _ in range(a.steps):
      obs, _, dones, _ = env.step(policy(obs))
      qpos.append(sim.data.qpos[0].detach().cpu().numpy().copy())
      done.append(bool(dones[0].item()))
  np.savez(
    a.out / "traj.npz",
    qpos=np.stack(qpos),
    done=np.array(done),
    dt=env.unwrapped.step_dt,
    checkpoint=str(a.checkpoint),
  )
  print(f"saved {len(qpos)} steps, resets at {np.flatnonzero(done).tolist()}")
  env.close()


if __name__ == "__main__":
  main()
