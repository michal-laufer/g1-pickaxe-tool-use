# G1 pickaxe: contact-rich tool use with a free-body tool

[![CI](https://github.com/michal-laufer/g1-pickaxe-tool-use/actions/workflows/ci.yml/badge.svg)](https://github.com/michal-laufer/g1-pickaxe-tool-use/actions/workflows/ci.yml)

A Unitree G1 humanoid with Dex3 hands swings a **2 kg free-body pickaxe** in a looped strike cycle. Only finger contacts hold the tool; nothing attaches it to the hands. The policy is trained with PPO in [mjlab](https://github.com/mujocolab/mjlab) (MuJoCo Warp), on one 8 GB laptop GPU.

<p align="center"><img src="docs/media/g1_pickaxe_22472.gif" width="720" alt="Unitree G1 with Dex3 hands swinging a 2 kg pickaxe in simulation"></p>

<p align="center"><sub>Checkpoint 22472, 2 kg pickaxe, two loops of the cycle (real time). Diagnostic overlay: foot lines, aim lines for pelvis, head, forearms and right knee, a red marker at each strike, and the step / reference-frame counter.</sub></p>

**Video, interactive 3D replay and write-up:** https://michal-laufer.github.io/pickaxe/

This repository holds the task: environment, rewards, robot and tool assets, evaluation, and the decision log. It is packaged as an mjlab task plugin, so `train`, `play` and `list-envs` see it as a built-in task.

## Results

Checkpoint 22472, 1,000 deterministic episodes of 10 s, pickaxe 2.0 kg ([`scripts/evaluate.py`](scripts/evaluate.py)):

| | Nominal | With training perturbations¹ |
|---|---|---|
| **Success** (10 s, tool kept in hand) | **99.5%** | **98.5%** |
| Falls | 0 | 0 |
| Tool lost | 0 | 1 |
| Strike side angle (handle vs. sagittal plane) | 1.8° | 2.3° |

¹ Pushes ±0.25 m/s, observation noise, reset noise. Both modes keep the startup randomization (centre of mass, encoder bias, foot friction 0.3–1.2, pickaxe friction 0.3–1.6).

Re-run through this package (same checkpoint, same seed): 99.7% nominal, 98.6% with perturbations. Repeated runs move by a few episodes because GPU contact simulation is not bitwise deterministic: a second run of the original code with the same seed gave 99.3%. Two runs of the same code drift apart as fast as the original and this package do.

From one 20 s rollout: 9/9 strikes land pick-first, with no handle contact before them, at 9.7–10.3 m/s.

Training: 22,472 PPO iterations, ~2.6B environment steps, ~88 h on an RTX 4060 Laptop (8 GB), 4,800 parallel environments. The pickaxe mass went from 0.715 kg to 2.0 kg over the project.

## What makes it hard

- **The tool is a free body.** Every ground impact is an impulse that can knock the pickaxe out of the hands or rotate it in the grip.
- **The reference cannot be tracked as is.** The source animation is ideal human motion: the hands are 0.20–0.49 m apart and the two grips are not coaxial, so no rigid handle fits it. The policy has to find a physically feasible version. Task rewards shape the tool's behaviour: pick-first strike, swing height, a grip that does not slip, loop closure.
- **The actor is blind to the tool.** Only the critic sees the pickaxe state (asymmetric actor-critic), so the deployed policy needs no object sensing.

## How it works

| | |
|---|---|
| Robot | G1, 29 actuated joints; Dex3 fingers welded in a grip pose found by optimization (every finger segment touches a 35 mm handle without penetrating it) |
| Tool | Free joint, 5 geoms: oval handle (35 × 26 mm, so it does not roll in a fixed grip), knob, eye, pick, chisel; 2.0 kg |
| Observations | Actor 160-D (standard motion tracking, no tool); critic 301-D (+ 15-D pickaxe pose and velocity) |
| Actions | 29 joint-position targets through a low-pass filter (α 0.75) |
| Reward | 99 terms: motion tracking, strike events, swing height, grip, loop closure, anti-tremor ([`rewards.py`](src/g1_pickaxe/rewards.py), list in [`env_cfg.py`](src/g1_pickaxe/env_cfg.py)) |
| Episode | Starts at reference frame 40, cyclic; in training it runs two loops, and each loop end is compared with the start frame |
| Terminations | Anchor position/orientation, end-effector position, tool lost (grip > 5 cm off the handle axis for > 10 steps) |
| Solver | CG (Newton produced NaNs on palm–handle contacts); contact buffers sized so 4,800 environments fit in 8 GB |
| Resume | [`ActorResumeRunner`](src/g1_pickaxe/rl.py): 100-iteration critic warm-up and restored actor optimizer state when the observation or reward set changes |

How the task got here, including failed attempts and reverts: [`docs/decisions.md`](docs/decisions.md).

## Known issue: feet drift (next step)

The feet are the first thing I would fix. Over a 20 s rollout the ankles drift 21–23 cm from the reference, and the right foot's yaw is off by 11–30°. The loop-closure rewards bring the body and the tool back to the start pose each cycle, but not the feet. Planned fix: foot slip / contact-consistency terms, or a stance-phase foot lock, evaluated with the same 1,000-episode protocol.

Other open points are listed at the end of [`docs/decisions.md`](docs/decisions.md).

## Limitations

- Simulation only; not run on hardware.
- The fingers do not move, so the grip is passive, not dexterous manipulation.
- Flat rigid ground: a "strike" is a pick-first ground contact, not material moved.
- The evaluation starts every episode at the training start frame (40); it does not test recovery from arbitrary phases of the cycle.
- 99 reward terms is a lot. They were added one at a time after inspecting rollouts, and each was evaluated before it was kept or reverted. That history is in the decision log.

## How this was built (AI-assisted)

I built this with an AI coding assistant (Claude Code). It wrote most of the code and ran the measurements I asked for. The decisions were mine:

- the task design, what each reward should express and how strongly;
- the motion judgment (my background is motion capture and animation editing);
- the stop criteria of the mass ladder;
- the accept-or-revert call on every run.

The working method was to let the assistant move fast and never trust a result without a measurement:

- **Every change is evaluated before it is kept.** Ten "posture" rewards that made the motion look right also nearly doubled the body tracking error (4.5 → 8.6 cm) without making the grip safer. Measurement caught that, not the eye (decision log, section 3).
- **Check that a new term fires.** Four terms in the log turned out to be dead on arrival; checking this is now routine.
- **Reverts are recorded, not hidden.** The log keeps failed runs on purpose.
- **This repository was extracted from my working fork with the assistant and then verified against it.** The normalized environment config matches the trained one term by term; the only differences are removed fields of switched-off experiments and the asset loader function. The compiled robot and tool models match array by array. The tests in [`tests/`](tests) pin the reward count and the tool mass.

## What is not included

- **The reference motion.** It comes from an animation project made for a client and is not mine to publish, so no FBX, BVH, retarget or `.npz` of it is here. To train or evaluate you need your own reference: a cyclic motion at 50 Hz for this robot (29 joints, 30 bodies) in the `.npz` format written by mjlab's `csv_to_npz.py` (`fps`, `joint_pos`, `joint_vel`, `body_pos_w`, `body_quat_w`, `body_lin_vel_w`, `body_ang_vel_w`). The rewards assume a pickaxe swing with the strike near reference frames 100–10; another motion needs those frame windows changed.
- **The trained policy.** Checkpoint 22472 was trained on that reference motion, so its weights are not published either. The results above come from it; the video and the 3D replay on the project page show it running.
- **The exact training history.** The final policy is the end of 150 resumed runs. Rewards were added and the tool mass raised along the way (decision log). This repository contains the final task; training it from scratch with one command is a new experiment, not a replay of that history.

## Quick start

Requires an NVIDIA GPU with CUDA 13 drivers and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra cu130          # CUDA torch; plain `uv sync` installs CPU torch
uv run pytest                  # config + asset checks, no GPU needed
uv run list-envs               # shows G1-Dex3-Pickaxe

# Training (with your own reference motion)
uv run train G1-Dex3-Pickaxe --env.commands.motion.motion-file path/to/motion.npz \
    --agent.logger tensorboard

# Viewer
uv run play G1-Dex3-Pickaxe --checkpoint-file path/to/model.pt --motion-file path/to/motion.npz

# Evaluation (1,000 episodes x 10 s)
uv run python scripts/evaluate.py path/to/model.pt --motion-file path/to/motion.npz --mode nominal
uv run python scripts/evaluate.py path/to/model.pt --motion-file path/to/motion.npz --mode train

# Record a trajectory (qpos + compiled model) for rendering
uv run python scripts/record.py path/to/model.pt out/ --motion-file path/to/motion.npz
```

Dependency versions are pinned to the ones used in training: mjlab at commit `033ae22`, torch 2.14.0, mujoco / mujoco-warp 3.11.0, warp 1.14.0, rsl-rl 5.5.1 ([`pyproject.toml`](pyproject.toml)).

## Layout

```
src/g1_pickaxe/
  __init__.py        task registration (G1-Dex3-Pickaxe)
  env_cfg.py         environment config, the 99 reward terms in order
  command.py         cyclic motion command, pickaxe placement, strike detection
  rewards.py         task reward functions
  observations.py    critic-only pickaxe state
  terminations.py    tool lost, loop done
  actions.py         low-pass filtered joint-position action
  pickaxe_asset.py   pickaxe model (MJCF) and mass scaling
  robot.py           G1 + Dex3 grip model
  rl.py              PPO config and the resume runner
  assets/            G1 + Dex3 MJCF, Dex3 meshes
scripts/             evaluate.py, record.py
docs/decisions.md    decision log, 5 Oct – 19 Dec 2026
tests/
```

The order of the reward terms matters: some reward functions also update strike and swing state that later terms read. The `reward_terms()` docstring explains this.

## License

Code: [Apache License 2.0](LICENSE). Parts of `command.py` are adapted from mjlab (Apache-2.0); see [NOTICE](NOTICE).
Robot assets in `src/g1_pickaxe/assets/`: Unitree Robotics, [BSD 3-Clause](src/g1_pickaxe/assets/LICENSE).

Built on [mjlab](https://github.com/mujocolab/mjlab), MuJoCo / MuJoCo Warp and [rsl_rl](https://github.com/leggedrobotics/rsl_rl).
