# PICKAXE — decision log

A Unitree G1 with Dex3 hands swings a free-body pickaxe in a cyclic digging motion (mjlab / MuJoCo Warp, PPO, 4,800 parallel environments). This file records what was tried, what broke, why, and what changed, in order. Failed attempts and reverts are kept on purpose.

Most of the code was written with an AI coding assistant, which also ran the measurements I asked for. The decisions are mine: the task design, the rewards, and the accept-or-revert call on every run.

**How runs are scored (from 30 Nov on).** Deterministic policy, 1,000 episodes of 10 s, start frame drawn uniformly from the cycle. Two success rules are reported side by side (section 4):
- *Success:* the episode reaches 10 s and neither hand loses contact with the handle for more than 10 steps in a row.
- *Geometric success:* the episode reaches 10 s with each grip staying within 5 cm of the handle axis.

In the final evaluation the two differ by at most one episode in 1,000 (`docs/eval/`).

Checkpoints from before 30 Nov were scored later with the evaluation script of that time (random start frames, mass randomization). The final checkpoint (section 12) is scored from the fixed training start frame instead, so its numbers are not directly comparable with the ones above.

---

## 1. Setup (5–8 Oct)

- **Hands.** Dex3 three-finger hands. The 14 finger joints are held at a fixed grip pose and are not policy actions.
- **Grip pose.** Solved by optimization: every finger segment touches a 35 mm cylinder without penetrating it. Remaining gaps: palm 2.3 mm, index 3.9 mm, the rest under 1 mm. The 35 mm is the minor axis of a real pick handle (42 × 35 mm oval).
- **Model bug.** The Dex3 geometry in the robot file was offset 4–13 cm from the URDF. It was rebuilt from URDF forward kinematics and checked to 0.0 mm.
- **Reference motion.** A digging cycle, keyframe animation from one of my earlier animation projects, a fragment of the *Terror: Endless Night* trailer (106 frames, 50 Hz). It is kept as the *ideal* human motion, even though it is not consistent with a rigid handle around the strike (measured in section 13). The policy has to find the physically feasible version. I chose not to "fix" the reference.
- **Pickaxe.** A free body, placed in the hands at every reset. The policy does not observe it (blind actor).

## 2. Making it hold the tool (8–10 Oct) → checkpoint 12000

- First run, up to iteration 5500: 0% success. The tool stays in the hands for 29% of the episode, and the robot manages 0.25 strikes per cycle.
- **NaN failures** of the Newton solver on palm–handle contacts → switched to the CG solver.
- **Head mass** reduced in steps, from 1 kg to 0.52 kg.
- **Pickaxe rolled inside the fixed grip** → oval handle (semi-axes 17.5 × 13 mm, like an axe handle) and torsional/rolling friction on the handle (condim 6).
- **Handle slid out of the right hand** → a 2.5 cm knob at the right-hand end, with total mass unchanged.
- Result at 12000: **89.5% success** (geometric 98.4%), 0.98 strikes per cycle (random start frames, so not comparable with the per-window count of section 13), body position error 4.5 cm.

## 3. Posture patches (2–3 Nov) → checkpoint 16192

- Reward patches added one by one to make the swing look like the reference: wrist spacing, wrist pitch, right wrist roll, left wrist yaw, right arm, left hand back, pelvis position, handle over the head, strike window.
- 16192 is the checkpoint shown in the first portfolio video.
- **Measured afterwards:**
  - holding barely changed: success 89.5% → 91.7%, geometric 98.4% → 95.6%;
  - tracking got clearly worse: body position error 4.5 → 8.6 cm.

  The patches pulled the body away from the reference without making the tool any safer in the hands. They stayed in the task anyway: the swing looked right, and a worse number is acceptable when the robot works around it and the result is more correct visually and as a task. What changed is that every change is now measured before the decision, so the cost is known.

## 4. Audit against the literature (30 Nov)

Principle for this round: fix the training method, not the visual defects.

- **Blind actor.** Checked against published humanoid–object work. OmniRetarget also trains an object-blind policy, so the actor stays blind. The critic now receives the pickaxe pose and velocity (asymmetric actor-critic, as in Pro-HOI).
- **Evaluation script added** (an earlier version of `scripts/evaluate.py`).
  - A contact-based "tool lost" metric gave false losses: 10.4% against 1.4% for a geometric check.
  - The termination switched to the geometric criterion (it is still the task's `pickaxe_lost`), and from then on the evaluation reports both rules.
- **New environment (V2):**
  - pickaxe mass ×0.5–2, centre of mass ±8 cm, friction 0.3–1.6 (ranges from Pro-HOI);
  - termination when the grip is more than 5 cm off the handle for more than 10 steps.
- **Fine-tune instead of retrain.** Training continues from 16192 instead of a new ~20 h run.
- **16192 in V2 survived only 56.8%.** Ablation (removing one randomization at a time) showed friction randomization combined with a high contact priority on the pickaxe was the main cause: up to 1.9·10⁴ m/s² tool accelerations and a NaN critic loss. Without the priority, survival rose to 81.8%; without friction randomization, to 94.1%. The priority was removed. The 74.6% for 16192 further down is its success rate in V2 without the priority, from a separate evaluation of the same setting (survival 82.1% there). Flagged: as a result, effective friction is 1.0–1.6, narrower than the published 0.3–1.6.
- **The fine-tune broke at first:** value loss reached 3183 and episodes were ~25 steps long, because the critic was new. Added a 100-iteration critic warm-up. The actor then broke under a fresh optimizer at lr 1e-3, so the optimizer state and learning rate are now restored from the checkpoint.

## 5. Strike quality (30 Nov – 3 Dec)

- **The pickaxe hit the ground at an angle, from the side.**
  - Reward for keeping handle and head in the robot's front–back vertical plane, plus a penalty for the angle.
  - Side angle 28° → 2–3°, head angle 27° → 4°.
- **Left hand back along the body at reference frame 60.**
  - Weight 15 → 75, then a penalty on the distance to the back plane.
  - In V2, success went from 74.6% (16192) to 80.5–83.5% (17400–17800).
- **2 Dec: right elbow out, right hand near the end of the handle, pickaxe +15% (0.822 kg).**
  - Success fell 81.2% → 55.5%, and contact loss rose to 42% while the grip stayed geometrically near the handle.
  - Likely exploit: the grip reward checked distance, not contact, so the hand could hover. Not verified per hand.
  - The elbow penalty never fired: by its definition the elbow was never behind the shoulder, so it was a dead term.
- **3 Dec: stronger leg tracking, plus apex height thresholds** (penalty below 1.635 m, reward above 1.8 m; in the final task the reward starts at 1.5 m) → 19000, 81.9%. The next step (19400, more hand and height reward) looked wrong in the video (pickaxe, hands and grip), so I **reverted to 19000**.

## 6. Higher, straighter swing (6–7 Dec)

- **Extra reward for apex height** → 85.1% success, but the apex barely moved.
- **Measured why:** at the apex the torso leaned ~40° forward against 20–24° in the reference.
- **Torso-straight term** fixed the lean (18–19°), but the apex dropped and success fell to 80.7%.
- **Two rules turned out dead, both reverted:**
  - "handle closer to the left shoulder" never triggered;
  - an "over the head" gate paid ~0, because the handle was ~20 cm from the head.
- **Restarted from 18800 with a simpler target:** as high and as vertical as possible, with no reference to head or shoulders → 87.5% success, handle side angle 10–11° → 5–6°.
- **Root of the sideways strike found:** waist yaw −50…−58° against −20° in the reference; the strike lands ~25 cm right of the pelvis line.

## 7. Left hand sliding along the handle (7–9 Dec)

Goal: the left hand slides toward the head on the backswing and back to the end before impact, as a person does. The right hand stays at the end.

- At 19000 the left grip barely moved (−3 to +5 cm). Ramp-shaped rewards along the handle made it slide.
- **Mistakes, then fixes:**
  - Widening the right-grip tolerance to 10 cm rewarded a position the hand had drifted to → reverted to 5 cm.
  - A ramp 0.4 m wide gave no gradient from where the hand was → widened to 0.6 m.
  - One run started from a checkpoint that predated five later changes, so they all landed at once → 43.4% success, recovered to 60.8% with more training. Since then: one change at a time, from the latest checkpoint.
- **Cost:** every stronger-weight run lowered success, from 82.5% (20000) to 51.9% (20800). The tool's roll inside the hands grew from 48°/80° to 90°/108° (right/left).
- **Right wrist too fast:** 1.28 m/s against 1.04 m/s in the reference → slowed to 1.08 m/s. The apex reached 1.82 m, the highest so far.
- **Smoothness and legs pass:** success back to 83.7%, action rate 13.4 → 10.5, jerk 7514 → 6285. But the left-foot position error doubled (7 → 14.6 cm).

## 8. Strike between the feet (10 Dec)

- Goal: at impact the whole pickaxe (tip, chisel, knob) and both wrists stay between the feet.
- **First axis definition was wrong** for a lunge stance (right foot ~60 cm ahead): the bisector between the ankles gave ~70 cm "offsets", the reward was ≈0 and nothing was learned. Replaced by one floor line per foot, also drawn in the evaluation video.
- **Pickaxe inside the band:** tip outside the band 23.8 → 3.6 cm, success 80.2%.
- **Right knee ahead of both wrists, without bending the knee much** (current checkpoint, 21200):
  - success 81.0% (geometric 86.0%);
  - only 8.7% of strikes have both wrists fully behind the knee;
  - tip outside the band 11.3 cm.

---

## 9. Strike along a fixed world axis: RotY (15–16 Dec)

- **Restarted from 19000.** The wrist/knee/pelvis geometry experiments after it (section 8, plus a contact "wall" for the wrists) mostly did not survive evaluation and were reverted. The wall code is not in this repository.
- **Reference rotated** so the strike goes along world +Y. With a fixed axis, "handle along the axis" and "wrists closer to the axis than the right knee" become simple, measurable terms.
- **Right foot moved +6 cm in the reference itself**, not through a reward. Then the pelvis was tilted toward the torso and its twist removed, also in the reference. Each of these edits is a script on the reference file, so it can be redone.
- **Termination penalty −200 per episode**, so the policy cannot escape a hard phase by resetting.

## 10. A clean loop instead of a one-off swing (16–17 Dec)

- **Every episode starts at reference frame 40 and runs two loops.** At the end of each loop the robot and the pickaxe are compared with the start frame: six loop-closure rewards (body positions, orientations, joints, pickaxe position, pickaxe orientation, grips). The final task also has two wider kernels for the pickaxe position and orientation (eight in total).
- **World-frame tracking** for feet, pelvis, torso and pickaxe orientation, on top of the usual anchor-relative tracking.
- **Tremor.** The loop exposed high-frequency shaking that the single swing had hidden:
  - penalties on changes of pelvis, torso and wrist angular velocity;
  - action low-pass filter α 0.6 → 0.75;
  - a penalty only for back-and-forth (sign-reversing) left-arm joint velocity, so the swing itself is not damped;
  - a reward for no left-arm joint motion beyond the reference.
- **Strike speed:** reward for pick speed just before contact, capped at 8 m/s.
- **Top of the swing:** both ends of the head behind the robot's head, pick higher than the chisel.

## 11. Mass ladder to 2 kg (17 Dec)

- **+10% first** (after checkpoint 21189): 0.822 → 0.904 kg, every geom alike, with the ×0.5–2 mass randomization still on top.
- **Then the ladder:** the pickaxe gets heavier every round, from the latest checkpoint (round 1 of v1 = 0.904 × 1.03 = 0.93 kg). Each round stops on its own when the robot degrades: a reset in the render, pelvis or torso tremor above 2× the baseline, or episodes shorter than 85% of full length.
- **Mass randomization switched off** after v1 stopped (checkpoint 21783); v2, v3 and the final polish train one fixed mass per round.

| Series | Step | Range | Outcome |
|---|---|---|---|
| v1 | +3% / round | 0.93 → 1.02 kg | stopped at 1.049 kg: resets, tremor 2.7× |
| v2 | +3%, new rewards | up to 1.22 kg | aborted: from ~1.18 kg the pickaxe rotated in the hands and hit the ground with the handle |
| v3 | +10%, handle-contact penalty, overhead-position reward | 1.26 → 1.85 kg | stopped at 2.03 kg: one reset |

- **Diagnosis from measurement:** the handle strikes coincided with the pickaxe slipping in the right hand, with its angle drifting from loop to loop. Fix:
  - a reward for a constant grip (pickaxe angle in the right hand as at the start);
  - a penalty for the handle touching the ground;
  - no strike reward for a strike preceded by handle contact.
- **Final polish at exactly 2.0 kg, 200 iterations → checkpoint 22472.** I stopped here because the render looked right: grip, swing height, strike line and loop. The evaluations in sections 12 and 13 came after this decision.

## 12. Final evaluation (19 Dec)

The evaluation script of my working fork (raw outputs: `docs/eval/original_*.json`), 1,000 deterministic 10 s episodes, all starting at the training start frame (40), pickaxe 2.0 kg.

| | Nominal (no pushes, no observation noise) | Training perturbations (pushes ±0.25 m/s, observation noise, root pose and velocity noise at reset) |
|---|---|---|
| Success | 99.5% | 98.5% |
| Falls (floor contact before any termination) | 0 | 0 |
| Tool lost | 0 | 1 (contact rule) |
| Terminations (`ee_body_pos`: a wrist or an ankle 25 cm off the reference height) | 5 | 14 |
| Strike side angle | 1.8° | 2.3° |

In both modes, the ±0.1 rad joint noise at reset and the startup randomization stay on (torso centre of mass, encoder bias, foot friction 0.3–1.2, pickaxe friction sampled 0.3–1.6, effectively 1.0–1.6, see section 4), so the 1,000 episodes differ.

A single 20 s rollout was also checked for strikes; section 13 replaced it with statistics over all 1,000 episodes.

## 13. Robustness and a stricter evaluation (20 Dec)

Two independent reviews of this repository found gaps in the evaluation:

- Nothing tested the policy outside its training conditions.
- Falls were counted only before a termination, and the mjlab terminations fire on height first, so "0 falls" was close to true by construction.
- The terminations were described wrongly ("end-effector off reference"; they are height checks).
- Tracking error was not reported.
- Strike numbers came from one rollout.

Changes to `scripts/evaluate.py`, no retraining:

- four robustness options (action delay, PD gains, tool mass, push strength), one at a time in the nominal mode;
- terminations recorded instead of executed: the first one ends the episode for every metric, the simulation goes on to 10 s, and a fall is any non-foot body touching the floor within 10 s;
- tracking error per body, strike statistics over all episodes, foot drift over time and the foot lift at the start.

Raw outputs: `docs/eval/nominal.json`, `train.json`, `robustness/*.json`, `seeds/*.json`.

| | Nominal | Training perturbations |
|---|---|---|
| Success (seed 0) | 99.7% | 98.8% |
| Success over seeds 0–2, 3,000 episodes (95% Wilson interval) | 99.5% (99.22–99.72) | 98.6% (98.11–98.96) |
| Falls in 10 s | 0 | 3 |
| Pick-first strikes | 99.8% of 4,998 | 99.7% |
| Downward pick speed at the strike, median (5th–95th percentile) | 9.9 (9.1–10.8) m/s | 9.9 (9.0–10.8) m/s |
| Body tracking error, mean of 14 bodies | 11.4 cm | 11.5 cm |

| Change | Success | Falls in 10 s |
|---|---|---|
| None | 99.7% | 0 |
| Action delay 10 / 20 / 40 ms (constant, on every actuator command) | 98.2% / 50.5% / 0% | 5 / 281 / 999 |
| PD stiffness and damping ×0.8 / ×1.2 | 45.5% / 51.1% | 0 / 16 |
| Pickaxe 1.4 / 2.6 kg (geoms scaled alike, centre of mass unchanged) | 99.6% / 77.7% | 2 / 2 |
| Pushes ×1 / ×2 / ×3 the training range | 99.3% / 96.4% / 75.0% | 0 / 17 / 189 |

The falls column counts every episode with a non-foot floor contact in 10 s, so it includes a few that fell without a termination (3 in the ×3 row).

- **A first robustness run** the same morning, with the older fall count, gave success rates within a few episodes of these. It reported 9 or fewer falls in every row, and I wrote "the failures are not falls". The stricter count shows that was true only for some rows.
- **Changed PD gains or a heavier tool:** the swing loses its shape, the robot stays up. 18 of 1,256 terminated episodes fell.
- **20 ms of delay or more, and 3× pushes:** the robot falls. Most terminated episodes fall (281 of 493 at 20 ms, 186 of 243 at 3× pushes). At 40 ms 999 of 1,000 fall, 954 within 1 s of the termination.
- **The exact motor model is the gap.** ±20% PD gains or 20 ms of delay halve the success rate; these are ordinary differences between simulation and hardware.
- **Tracking error is largest at the wrists (17 cm) and the left ankle (20 cm).** These are mjlab's torso-relative errors; the torso itself is 12.7 cm from the reference in the world frame. Where they come from is in the third review round below.
- **Decision:** publish the tables as they are and keep retraining for later, after the feet. A fine-tune with randomized gains, delay and tool mass is the planned fix, measured with the same tables before and after.

**Third review round (20 Dec, evening).** Three more independent reviews, one per role (RL, simulation and evaluation, motion data), checked the numbers against the JSON. About 150 matched; these did not, or were not backed, and are fixed:

- **Wrong frame of reference.** mjlab's tracking anchor is the torso, not the pelvis (`anchor_body_name = "torso_link"` in mjlab's G1 tracking config), and the per-body errors are relative to it. "Pelvis and torso within 4–5 cm" was true by construction. The README now says so and adds the world-frame torso error and the joint error.
- **A circular feasibility check.** The first version of `scripts/reference_feasibility.py` fitted the grip axes on the robot's own rollout and then compared the reference with it, which favoured the robot, and I reported only the favourable direction. Now each data set gets its own best-fit axis. Result: in most frames the reference grips are as close to a rigid handle as the robot's real grip (median tilt 8.8° vs 11.3° in the right hand); around the strike they are not (95th percentile 43° vs 27°). The old claim "no rigid handle fits the animated hands" was too strong.
- **What the wrist error is.** Mostly horizontal. The left wrist is worst at frames 65–67 (39 cm), where the reference left hand slides about 25 cm along the handle and the robot does not ("Where it stands", item 3). The right wrist is 17.2 cm above the reference on average in frames 60–89, where the swing-height rewards of section 6 ask for a higher swing. The joint errors are largest at the left shoulder, the left hip and the right knee. The reference is internally consistent: forward kinematics of its joint angles reproduces its body positions.
- **The tool turns in the grip.** The oval handle was chosen after the round one rolled (section 2), but over a 10 s rollout it still turns through 58° in the left hand and 84° in the right. The pickaxe pose the task derives from the reference wrists, which the orientation rewards target, turns through 101° in the right hand. An option to remove that turn existed in the task code and was not used; it was deleted with the other unused options.
- **Claims about the reference feet** (toe stance 18–24°, ankles static) are now computed by the script, not stated.
- **Smaller fixes:** 168 (not 171) terminated episodes fell at 3× pushes in that run; two foot numbers were mis-rounded; the success rules of section 4 were described inconsistently; README claimed that every reward term was evaluated before it was kept, which is not what this log shows.

**Final re-run (20 Dec, night).** After the fixes above were committed (`226a9a1`), all 16 evaluations were run again on that clean commit; each JSON now records the commit, the checkpoint hash, the package versions and the GPU. Two definitions changed with it: success also requires no fall in 10 s (it made a difference only at 3× pushes, 3 episodes), and strikes are counted per strike window instead of per cycle (1.00, where the old 1.06 per cycle came from 10 s holding 4.7 cycles but 5 strike windows). The rest moved by run-to-run GPU non-determinism: nominal success 99.8% → 99.7%, the largest change 0.6 points (seed 1 with training perturbations). The feasibility numbers now come from a 10 s rollout with seed 0, the evaluation horizon, instead of an unseeded 20 s one; the grip and tracking figures moved by a few degrees or centimetres, the conclusions did not.

---

## Where it stands

| | 16192 (first video) | 21200 | 22472 (final) |
|---|---|---|---|
| Pickaxe mass | 0.715 kg | 0.822 kg | 2.0 kg |
| Success | 74.6%¹ | 81.0%¹ | 99.5% / 98.5%² |
| Strike side angle | 28° | 2.0° | 1.8°² |

¹ V2 environment: random start frame, mass ×0.5–2. ² Fixed start frame 40, no mass randomization; nominal / training perturbations; the fork evaluation of section 12 (the current script gives 99.7% / 98.8%, section 13). The two protocols are not directly comparable.

**Open problems, in the order I would work on them:**
1. **Feet** (measured 20 Dec over the 997 evaluation episodes that reach 10 s, `docs/eval/nominal.json`). Two problems:
   - The reference left foot stands on its toes for the whole cycle (heel raised, 18–24°). The robot steps at the start instead: it lifts the foot (6.3 cm on average in the first 0.5 s) and is 30 cm from the reference at 0.2 s and 17 cm at 10 s.
   - The right foot, flat in the reference, slides from 4 to 20 cm over 10 s.

   An earlier rollout reported "21–23 cm drift"; it measured each ankle's move since 0.2 s, so it missed the step at the start. The world-frame foot terms and the foot-speed penalty are already in the task, but their kernels (3 cm, and 5 cm for loop closure) give practically no gradient at 15–30 cm, and the linear leg tracking term is torso-relative and weighted lightly. First decision: keep the toe stance or plant the left foot flat in the reference; then a stance-phase foot lock or a contact-consistency term that still pulls at that distance.
2. **Sensitivity to the motor model** (section 13): randomize PD gains, action delay and tool mass in training.
3. The left hand does not slide along the handle as in the reference (s ≈ 0 instead of −0.25 m at frame 60).
4. The pickaxe centre at the top of the swing reaches 1.29–1.31 m against a 1.40 m target.
5. "Strike" means pick-first ground contact, not material moved: there is no soil.

## What this taught me

1. A reward that makes the motion look right can quietly pull it away from the reference. Measure before and after every change.
2. Check that a new term actually fires. Four terms in this log were dead on arrival.
3. Gate grip rewards on contact, not on distance, or the hand learns to hover.
4. One change at a time, from the latest checkpoint.
5. A loop shows problems a single swing hides: tremor and drift only appear when the motion has to come back to where it started.
