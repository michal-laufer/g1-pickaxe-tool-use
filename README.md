# G1 pickaxe: contact-rich tool use with a free-body tool

[![CI](https://github.com/michal-laufer/g1-pickaxe-tool-use/actions/workflows/ci.yml/badge.svg)](https://github.com/michal-laufer/g1-pickaxe-tool-use/actions/workflows/ci.yml)

A Unitree G1 humanoid with Dex3 hands swings a **2 kg free-body pickaxe** in a looped strike cycle. Only finger contacts hold the tool; nothing attaches it to the hands. The policy is trained with PPO in [mjlab](https://github.com/mujocolab/mjlab) (MuJoCo Warp), on one 8 GB laptop GPU.

<p align="center"><img src="docs/media/g1_pickaxe_22472.gif" width="720" alt="Unitree G1 with Dex3 hands swinging a 2 kg pickaxe in simulation"></p>

<p align="center"><sub>Checkpoint 22472, 2 kg pickaxe, two loops of the cycle (real time). Diagnostic overlay: foot lines, aim lines for pelvis, head, forearms and right knee, a red marker at each strike, and the step / reference-frame counter.</sub></p>

**Video, interactive 3D replay and write-up:** https://michal-laufer.github.io/pickaxe/

This repository holds the task: environment, rewards, robot and tool assets, evaluation, and the decision log. It is packaged as an mjlab task plugin, so `train`, `play` and `list-envs` see it as a built-in task.

Each of my robot projects starts from a different source of motion. Here it is a keyframe animation reused from one of my earlier animation projects, a fragment of the *Terror: Endless Night* trailer.

## Results

Checkpoint 22472 is where I stopped training: the swing looked right in the render. Every training stage before it was kept or reverted after watching its rollout (decision log). The numbers below were measured afterwards, to back that judgment and to show where it ends.


Checkpoint 22472, 1,000 episodes of 10 s with the deterministic policy (action mean), pickaxe 2.0 kg ([`scripts/evaluate.py`](scripts/evaluate.py), raw outputs in [`docs/eval/`](docs/eval)). Terminations are recorded but not executed: the first one ends the episode for every metric, and the simulation goes on to 10 s, so a fall is counted even after a termination.

| | Nominal | With training perturbations¹ |
|---|---|---|
| **Success** (10 s without termination or fall, pickaxe touching both hands) | **99.7%** | **98.8%** |
| Terminations (a wrist or an ankle more than 25 cm off the reference height) | 3 | 12 |
| Falls in 10 s (any non-foot body on the floor) | 0 | 3 |
| Tool lost (a hand without pickaxe contact for more than 10 steps) | 0 | 0 |
| Main strikes per strike window (reference frames 100–10, entered 5 times in 10 s) | 1.00 | 1.00 |
| Pick-first strikes (no other pickaxe part on the ground in the 10 steps before or at the strike) | 99.8% | 99.7% |
| Downward pick speed at the strike, median (5th–95th percentile) | 9.9 (9.1–10.8) m/s | 9.9 (9.0–10.8) m/s |
| Strike side angle (handle vs. sagittal plane) | 1.8° | 2.3° |
| Body tracking error, mean of 14 bodies | 11.4 cm | 11.5 cm |

¹ Pushes ±0.25 m/s, observation noise, root pose and velocity noise at reset. Both modes keep the ±0.1 rad joint noise at reset and the startup randomization (torso centre of mass, encoder bias, foot friction 0.3–1.2, pickaxe friction sampled 0.3–1.6; effectively 1.0–1.6, because MuJoCo uses the higher friction of the two contacting geoms and the hand's is 1.0).

**Seeds.** Success over evaluation seeds 0 / 1 / 2, with 95% Wilson intervals (sampling error of 1,000 episodes):

| Seed | Nominal | With training perturbations |
|---|---|---|
| 0 (table above) | 99.7% (99.12–99.90) | 98.8% (97.91–99.31) |
| 1 | 99.7% (99.12–99.90) | 98.2% (97.17–98.86) |
| 2 | 99.2% (98.43–99.59) | 98.8% (97.91–99.31) |
| All 3,000 episodes | 99.5% (99.22–99.72) | 98.6% (98.11–98.96) |

GPU contact simulation is not bitwise deterministic, so a repeat with the same seed gives slightly different numbers. The previous run of these six evaluations (same checkpoint and seeds, in the history of `docs/eval/`) differed by up to 0.6 points (seed 1 with training perturbations: 98.8% → 98.2%). The original evaluation in my working fork (an earlier version of the script) gave 99.5% / 98.5%, and a same-seed repeat of it 99.3% nominal. The intervals cover the sampling of episodes, not that run-to-run spread.

**Tracking error per body** (nominal, cm): pelvis 4.7, torso 4.0, hips 8.0 / 9.7, knees 14.8 / 11.6, ankles 19.6 / 9.2, shoulders 7.9 / 10.2, elbows 12.2 / 12.7, wrists 17.3 / 17.2 (left / right). This is mjlab's `error_body_pos` convention: the reference is moved to the robot torso's position and heading before comparing, so these are errors relative to the torso, and the torso's own value is its height error only. In the world frame the torso is 12.7 cm from the reference (15.2 cm with training perturbations); this includes the slow drift of the whole robot described under Known issue: feet. The joint error is 2.58 rad (L2 norm over the 29 joints, about 27° RMS per joint).

Where the error is, from a 10 s recorded rollout with seed 0 ([`scripts/reference_feasibility.py`](scripts/reference_feasibility.py), [`docs/eval/reference_feasibility.json`](docs/eval/reference_feasibility.json)):

- **Wrists, mostly horizontal.** The left wrist is worst at frames 65–67 (39 cm): on the backswing the reference left hand slides about 25 cm along the handle toward the head, and the robot keeps it near the knob (an open problem in the decision log). The right wrist is 17.2 cm above the reference on average in frames 60–89, the top of the swing, where the swing-height rewards (decision log, section 6) ask for a higher swing than the animation.
- **Left leg.** Left ankle and knee are worst at frames 19–22 (40 and 30 cm). The reference left foot is on its toes; the robot steps (Known issue: feet).
- **Joints.** The largest joint errors are the left shoulder (yaw 51°, pitch 45° RMS), the left elbow (37°), the left hip (yaw 37°, roll 35°, both offset by +25° on average) and the right knee (34°, −21° on average).
- **The reference itself is consistent:** forward kinematics of its joint angles reproduces its body positions to within 0.001 mm.

Training: 22,472 PPO iterations, ~2.6B environment steps, ~88 h on an RTX 4060 Laptop (8 GB), 4,800 parallel environments. The pickaxe mass went from 0.715 kg to 2.0 kg over the project.

### Robustness (measured, not trained for)

The same protocol in the nominal mode, one change at a time (options of [`scripts/evaluate.py`](scripts/evaluate.py)). The final training stage had pushes at 1× and a fixed 2.0 kg tool; earlier stages trained lighter tools with mass randomization (decision log, sections 4 and 11). Action delay and changed PD gains were never trained.

| Change | Success | Falls in 10 s |
|---|---|---|
| None | 99.7% | 0 |
| Action delay 10 / 20 / 40 ms | 98.2% / 50.5% / 0% | 5 / 281 / 999 |
| PD stiffness and damping ×0.8 / ×1.2 | 45.5% / 51.1% | 0 / 16 |
| Pickaxe 1.4 / 2.6 kg | 99.6% / 77.7% | 2 / 2 |
| Pushes ×1 / ×2 / ×3 the training range | 99.3% / 96.4% / 75.0% | 0 / 17 / 189 |

There are two kinds of failure:

- **Changed PD gains or a heavier tool: the swing loses its shape, the robot stays up.** Of the 1,256 terminated episodes in those three rows, 18 fell within 10 s. 1,248 of the terminations are a wrist or an ankle 25 cm off the reference height.
- **20 ms of delay or more, and 3× pushes: the robot falls.** Most terminated episodes fall (281 of 493 at 20 ms, 186 of 243 at 3× pushes). At 40 ms 999 of 1,000 fall, 954 within 1 s of the termination.

The policy is tuned to the exact motor model: ±20% gains or 20 ms of delay, both ordinary differences between simulation and hardware, halve the success rate. Randomizing them in training is the next step after the feet.

## What makes it hard

- **The tool is a free body.** Every ground impact is an impulse that can knock the pickaxe out of the hands or rotate it in the grip.
- **The reference is human animation, not robot motion.** I kept it as the ideal (decision log, section 1), so the policy has to find a physically feasible version. Measured on the reference and on a recorded rollout with the same script ([`scripts/reference_feasibility.py`](scripts/reference_feasibility.py), [`docs/eval/reference_feasibility.json`](docs/eval/reference_feasibility.json)):
  - *Grips.* For each wrist the best constant handle axis is fitted, separately for the reference and for the rollout. A rigid handle in a rigid grip would stay on it. Most of the time the reference is as close to that as the robot holding a real handle: median tilt 8.8° vs 11.3° in the right hand. Around the strike (frames 101–10, and 23–31 for the right hand) it is not: 95th percentile 43° vs 27° in the right hand, 26° vs 20° in the left.
  - *The left hand slides* about 25 cm along the handle on the backswing.
  - *The left foot stands on its toes* (toe-down 18–24°) for the whole cycle, still to within 1.6 mm.

  Task rewards shape the tool's behaviour: pick-first strike, swing height, a grip that does not slip, loop closure.
- **The actor is blind to the tool.** Only the critic sees the pickaxe state (asymmetric actor-critic), so the deployed policy needs no object sensing. It does use the robot's own global position and velocity, like the mjlab tracking policies it builds on, so real hardware would need a state estimate for them.

## How it works

| | |
|---|---|
| Robot | G1, 29 actuated joints; Dex3 fingers welded in a grip pose found by optimization against a 35 mm round handle (every finger segment touching, gaps under 4 mm); the final handle is a 35 × 26 mm oval, so the gap is larger across its flat side |
| Tool | Free joint, 5 geoms: oval handle (35 × 26 mm, with torsional and rolling friction, chosen after a round handle rolled in the grip; it still turns: 58° / 84° range in the left / right hand over a 10 s rollout), knob, eye, pick, chisel; 2.0 kg |
| Observations | Actor 160-D (standard motion tracking, no tool); critic 301-D (+ 15-D pickaxe pose and velocity) |
| Actions | 29 joint-position targets through a low-pass filter (α 0.75) |
| Reward | 99 terms: motion tracking, strike events, swing height, grip, loop closure, anti-tremor ([`rewards.py`](src/g1_pickaxe/rewards.py), list in [`env_cfg.py`](src/g1_pickaxe/env_cfg.py)) |
| Episode | Starts at reference frame 40, cyclic; in training it runs two loops, and each loop end is compared with the start frame |
| Terminations | mjlab height checks: torso (the tracking anchor), or a wrist or an ankle, more than 25 cm off the reference height; torso tilt; tool lost (grip > 5 cm off the handle axis for > 10 steps) |
| Solver | CG (Newton produced NaNs on palm–handle contacts); contact buffers sized so 4,800 environments fit in 8 GB |
| Resume | [`ActorResumeRunner`](src/g1_pickaxe/rl.py): 100-iteration critic warm-up and restored actor optimizer state when the critic's inputs change (resume into a new critic network) |

How the task got here, including failed attempts and reverts: [`docs/decisions.md`](docs/decisions.md).

## Known issue: feet (next step)

The feet are the first thing I would fix. Horizontal distance of each ankle from the reference ankle, mean over the 997 evaluation episodes that reach 10 s (the reference ankles move at most 1.6 mm in the whole cycle):

| | 0.02 s | 0.2 s | 1 s | 2 s | 5 s | 10 s |
|---|---|---|---|---|---|---|
| Left ankle | 3.7 cm | 30.3 cm | 25.9 cm | 16.9 cm | 20.0 cm | 17.1 cm |
| Right ankle | 4.2 cm | 4.8 cm | 4.0 cm | 8.8 cm | 13.0 cm | 19.7 cm |

These are two different problems:

- **Left foot: a step at the start.** In the reference the left foot stands on its toes for the whole cycle (heel raised, foot pitched 18–24°). The robot steps instead: in the first 0.5 s the left ankle rises 6.3 cm on average (5th–95th percentile 3.8–9.1 cm; the right ankle 0.7 cm). At 0.2 s it is 30 cm from the reference, then it comes partly back.
- **Right foot: a slow slide.** It is flat in the reference and slides away steadily, from 4 to 20 cm over 10 s.

The task already pulls on the feet, and none of it is enough. The world-frame foot position terms (3 cm Gaussian kernel) and the loop-closure term on all tracked bodies, ankles included (5 cm), give practically no gradient at 15–30 cm. The leg tracking term is linear, so it pulls at any distance, but it is measured relative to the torso and weighted lightly (−3). There is also a foot-speed penalty. Planned fix: first decide whether the robot should keep the animation's toe stance or plant the left foot flat (a change to the reference), then a stance-phase foot lock or a contact-consistency term that still pulls at that distance, measured with this table.

Other open points are listed at the end of [`docs/decisions.md`](docs/decisions.md).

## Limitations

- Simulation only; not run on hardware.
- One training seed: a full training takes ~88 h on the laptop GPU. The evaluation is repeated over three seeds instead (Results).
- The fingers are welded in place, so the grip is passive and rigid: no finger force limits, not dexterous manipulation. They close around the handle (gaps under 4 mm), so the tool can turn and slide in the grip but hardly leave it; the near-zero tool-lost rates reflect that closed grip as much as the policy.
- No actuator or latency modelling in training: no action delay, no randomized PD gains or link masses. The robustness table shows the policy is sensitive to both.
- The tool mass is fixed at 2.0 kg in the final stage (mass randomization was switched off, decision log, section 11). A lighter tool is fine; at 2.6 kg success drops to 78%.
- Flat rigid ground: a "strike" is a pick-first ground contact, not material moved.
- The evaluation starts every episode at the training start frame (40); it does not test recovery from arbitrary phases of the cycle.
- 99 reward terms is a lot. They were added after inspecting rollouts, mostly one at a time, and kept or reverted after watching the result; the measurements at each step are in the decision log. Nothing here shows which of them still matter in the final policy.

## How this was built (AI-assisted)

I built this with an AI coding assistant (Claude Code). It wrote most of the code and ran the measurements I asked for. The decisions were mine:

- the task design, what each reward should express and how strongly;
- the motion judgment (my background is motion capture and animation editing);
- the stop criteria of the mass ladder;
- the accept-or-revert call on every run.

The working method was to let the assistant move fast and never trust a result without a measurement:

- **The numbers are weighed against the motion.** A set of "posture" rewards made the swing look right but nearly doubled the body tracking error (4.5 → 8.6 cm, measured with the evaluation of that time) without making the grip safer (decision log, section 3). I kept them: a worse number is acceptable when the robot works around it and the result is more correct, both visually and as a task, here a pickaxe swing. Since then, changes are measured before I decide.
- **Check that a new term fires.** Four terms in the log turned out to be dead on arrival; checking this is now routine.
- **Reverts are recorded, not hidden.** The project is also a way to learn, so the log keeps mistakes and failed runs on purpose.
- **This repository was extracted from my working fork with the assistant and then verified against it** (commit `d129a33`). The normalized environment config matched the trained one term by term; the only differences were removed fields of switched-off experiments and the asset loader function. Later cleanups removed unused options and were checked to leave the config unchanged. The compiled robot and tool models match array by array. The tests in [`tests/`](tests) pin the reward count and the tool mass, check that the evaluation's defaults leave the task config unchanged and that each robustness option sets what it names, and unit-test the grip, tool-loss and reward-kernel logic, the evaluation helpers and the reference checks on hand-made data, and check that the numbers in this README are the ones in `docs/eval/`.

## What is not included

- **The reference motion.** A keyframe animation from one of my earlier animation projects (a fragment of the *Terror: Endless Night* trailer). A render of it is on the project page; the animation file itself is not published, so no FBX, BVH, retarget or `.npz` of it is here. To train or evaluate you need your own reference: a cyclic motion at 50 Hz for this robot (29 joints, 30 bodies) in the `.npz` format written by mjlab's `csv_to_npz.py` (`fps`, `joint_pos`, `joint_vel`, `body_pos_w`, `body_quat_w`, `body_lin_vel_w`, `body_ang_vel_w`). The task is tuned to this one reference: many rewards act in frame windows (the strike near frames 100–10), a few constants in [`command.py`](src/g1_pickaxe/command.py) were measured from it (`XLINE_ORIGIN`, `HEAD_X_IN_LEFT_WRIST`, `HEAD_ROLL_DEG`), and several targets and limits in [`env_cfg.py`](src/g1_pickaxe/env_cfg.py) are heights and distances of this swing. Another motion needs all of these redone.
- **The trained policy.** Checkpoint 22472 was trained on that reference motion, so its weights are not published either. The results above come from it; the video and the 3D replay on the project page show it running.
- **The exact training history.** The final policy is the end of 150 resumed runs. Rewards were added and the tool mass raised along the way (decision log). This repository contains the final task; training it from scratch with one command is a new experiment, not a replay of that history.

## Quick start

Requires an NVIDIA GPU with CUDA 13 drivers and [uv](https://docs.astral.sh/uv/).

On Linux, the mujoco 3.11.0 wheel's bundled plugins do not find `libmujoco.so` on their own; add the package directory to the library path (the CI does the same):

```bash
export LD_LIBRARY_PATH="$(uv run --no-sync python -c 'import importlib.util, os; print(os.path.dirname(importlib.util.find_spec("mujoco").origin))')"
```

```bash
uv sync --extra cu130          # CUDA torch; plain `uv sync` installs CPU torch
uv run pytest                  # config, asset, logic and README-vs-JSON checks, no GPU needed
uv run list-envs               # shows G1-Dex3-Pickaxe

# Training (with your own reference motion)
uv run train G1-Dex3-Pickaxe --env.commands.motion.motion-file path/to/motion.npz \
    --agent.logger tensorboard

# Viewer
uv run play G1-Dex3-Pickaxe --checkpoint-file path/to/model.pt --motion-file path/to/motion.npz

# Evaluation (1,000 episodes x 10 s)
uv run python scripts/evaluate.py path/to/model.pt --motion-file path/to/motion.npz --mode nominal
uv run python scripts/evaluate.py path/to/model.pt --motion-file path/to/motion.npz --mode train
# Robustness: --delay-ms 20, --pd-scale 0.8, --tool-mass 2.6, --push-scale 2 (one at a time)

# Record a trajectory (qpos + compiled model) for rendering
uv run python scripts/record.py path/to/model.pt out/ --motion-file path/to/motion.npz

# Reference checks (grip, feet, consistency), optionally against a recorded rollout
uv run python scripts/reference_feasibility.py --motion-file path/to/motion.npz \
    --traj out/traj.npz --model out/model.mjb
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
scripts/             evaluate.py, record.py, reference_feasibility.py
docs/decisions.md    decision log, 5 Oct – 20 Dec 2026
tests/
```

The order of the reward terms matters: some reward functions also update strike and swing state that later terms read. The `reward_terms()` docstring explains this.

## License

Code: [Apache License 2.0](LICENSE). Parts of `command.py` are adapted from mjlab (Apache-2.0); see [NOTICE](NOTICE).
Robot assets in `src/g1_pickaxe/assets/`: Unitree Robotics, [BSD 3-Clause](src/g1_pickaxe/assets/LICENSE).

Built on [mjlab](https://github.com/mujocolab/mjlab), MuJoCo / MuJoCo Warp and [rsl_rl](https://github.com/leggedrobotics/rsl_rl).
