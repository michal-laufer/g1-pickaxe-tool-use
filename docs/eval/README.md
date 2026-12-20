# Raw evaluation results

All files: checkpoint 22472, 1,000 episodes of 10 s, deterministic policy, seed 0 (except `seeds/`), pickaxe 2.0 kg unless stated. The checkpoint path is shortened to `model_22472.pt`.

| File | What it is | Numbers it backs |
|---|---|---|
| `nominal.json`, `train.json` | [`scripts/evaluate.py`](../../scripts/evaluate.py) as it is in this repository, `--mode nominal` and `--mode train`. | README: Results table, tracking error per body, Known issue: feet. Decision log, section 13. |
| `robustness/*.json` | The same script, `--mode nominal` with one robustness option each (`delay_ms`, `pd_scale`, `tool_mass_kg` and `push_scale` are recorded in each file). Same script version as `nominal.json`, which is the unperturbed row. | README: Robustness table. Decision log, section 13. |
| `seeds/*.json` | The same script, `--mode nominal` and `--mode train` with `--seed 1` and `--seed 2`. | README: Seeds table. Decision log, section 13. |
| `reference_feasibility.json` | [`scripts/reference_feasibility.py`](../../scripts/reference_feasibility.py) on the reference (summary statistics only, no motion data) and on one 10 s rollout of checkpoint 22472 recorded with `scripts/record.py` (nominal play config, seed 0, 500 steps; the first 0.2 s left out). | README: "What makes it hard" (grips, left hand, toe stance), "Where the error is", the tool row of "How it works", the reference feet under Known issue: feet. Decision log, section 13 (third review round). |
| `original_nominal.json`, `original_train.json` | The evaluation script of my working fork, run on 19 Dec before this package was extracted. Older field names (`ckpt`, `pickaxe_lost_rate`, `error_body_pos_m`) and an older fall count (floor contact only before a termination); same protocol otherwise. | Decision log, section 12 and "Where it stands" (99.5% / 98.5%). |

Field meanings are in the docstring of `scripts/evaluate.py`. The ones that matter most:

- Terminations are recorded, not executed: the first termination ends the episode for every metric, but the simulation goes on to 10 s, so `fall_rate_10s` and the `terminated_*` counts show whether a terminated episode actually fell.
- `ee_body_pos` and `anchor_pos` are mjlab's height checks: a wrist or an ankle (`ee_body_pos`), or the torso, which is mjlab's tracking anchor for the G1 (`anchor_pos`), more than 25 cm above or below the reference height.
- `success_rate` requires no termination and no fall before 10 s and the pickaxe never lost; `survived_but_fell` counts episodes that reached 10 s without a termination but fell.
- `main_strikes_per_window` is main strikes divided by `strike_windows`, the number of times an episode entered the reference strike window (frames 100–10): 5 in a 10 s episode.
- `provenance` records the git commit and whether the tree was clean, the SHA-256 of the checkpoint, the package versions, the GPU and the wall time.
- `error_body_pos_cm` is relative to the torso (mjlab moves the reference to the robot torso's x, y and heading), so the torso's value is its height error; `error_anchor_pos` is the torso's world-frame distance (m) and `error_joint_pos` the L2 norm of the joint error over 29 joints (rad).

GPU contact simulation is not bitwise deterministic: a same-seed repeat of the fork evaluation moved from 99.5% to 99.3% (commit message of `d129a33`), and the previous run of the files here (commit `226a9a1`) differs from the current one by up to 0.6 points. The Wilson intervals cover only the sampling of episodes.
