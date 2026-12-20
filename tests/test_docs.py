"""The numbers in README.md are the ones in docs/eval/*.json."""

import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "docs" / "eval"
README = (ROOT / "README.md").read_text(encoding="utf-8")
ROBUST = (
  ("Action delay 10 / 20 / 40 ms", ("delay_10ms", "delay_20ms", "delay_40ms")),
  ("PD stiffness and damping ×0.8 / ×1.2", ("pd_x0.8", "pd_x1.2")),
  ("Pickaxe 1.4 / 2.6 kg", ("tool_1.4kg", "tool_2.6kg")),
  ("Pushes ×1 / ×2 / ×3 the training range", ("push_x1", "push_x2", "push_x3")),
)


def load(name: str) -> dict:
  return json.loads((EVAL / f"{name}.json").read_text(encoding="utf-8"))


def pct(x: float) -> str:
  return "0%" if x == 0 else f"{100 * x:.1f}%"


def count(x: float, n: int = 1000) -> str:
  return f"{round(x * n):,}"


def ci(d: dict) -> str:
  lo, hi = d["success_rate_ci95"]
  return f"{pct(d['success_rate'])} ({100 * lo:.2f}–{100 * hi:.2f})"


def row(cells: list[str]) -> str:
  return "| " + " | ".join(cells) + " |"


def assert_in_readme(text: str) -> None:
  assert text in README, f"README does not contain: {text}"


@pytest.mark.parametrize("key", ["success_rate"])
def test_results_table(key):
  nom, tr = load("nominal"), load("train")
  assert_in_readme(f"**{pct(nom[key])}** | **{pct(tr[key])}** |")
  terms = [sum(d["terminations"].values()) for d in (nom, tr)]
  assert_in_readme(f"reference height) | {terms[0]} | {terms[1]} |")
  falls = [count(d["fall_rate_10s"]) for d in (nom, tr)]
  assert_in_readme(f"(any non-foot body on the floor) | {falls[0]} | {falls[1]} |")
  lost = [count(d["tool_lost_rate"]) for d in (nom, tr)]
  assert_in_readme(f"for more than 10 steps) | {lost[0]} | {lost[1]} |")
  win = [f"{d['main_strikes_per_window']:.2f}" for d in (nom, tr)]
  assert_in_readme(f"entered 5 times in 10 s) | {win[0]} | {win[1]} |")
  clean = [pct(d["strike_clean_frac"]) for d in (nom, tr)]
  assert_in_readme(f"before or at the strike) | {clean[0]} | {clean[1]} |")
  mean = [sum(d["error_body_pos_cm"].values()) / 14 for d in (nom, tr)]
  assert_in_readme(f"mean of 14 bodies | {mean[0]:.1f} cm | {mean[1]:.1f} cm |")


def test_seeds_table():
  for seed, (a, b) in enumerate(
    [("nominal", "train"), ("seeds/nominal_seed1", "seeds/train_seed1")]
    + [("seeds/nominal_seed2", "seeds/train_seed2")]
  ):
    label = "0 (table above)" if seed == 0 else str(seed)
    assert_in_readme(row([label, ci(load(a)), ci(load(b))]))


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
  p, d = k / n, 1 + z * z / n
  c, h = (
    (p + z * z / (2 * n)) / d,
    z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d,
  )
  return c - h, c + h


def test_pooled_seeds_row():
  cells = []
  for mode in ("nominal", "train"):
    names = (mode, f"seeds/{mode}_seed1", f"seeds/{mode}_seed2")
    k = sum(round(load(n)["success_rate"] * 1000) for n in names)
    lo, hi = wilson(k, 3000)
    cells.append(f"{100 * k / 3000:.1f}% ({100 * lo:.2f}–{100 * hi:.2f})")
  assert_in_readme(row(["All 3,000 episodes", *cells]))


def test_per_body_error():
  e = load("nominal")["error_body_pos_cm"]
  pairs = [
    ("left_hip_roll_link", "right_hip_roll_link"),
    ("left_knee_link", "right_knee_link"),
  ]
  pairs += [("left_ankle_roll_link", "right_ankle_roll_link")]
  pairs += [("left_shoulder_roll_link", "right_shoulder_roll_link")]
  pairs += [("left_elbow_link", "right_elbow_link")]
  pairs += [("left_wrist_yaw_link", "right_wrist_yaw_link")]
  assert_in_readme(f"pelvis {e['pelvis']:.1f}, torso {e['torso_link']:.1f}")
  for left, right in pairs:
    assert_in_readme(f"{e[left]:.1f} / {e[right]:.1f}")


def test_robustness_table():
  nom = load("nominal")
  assert_in_readme(row(["None", pct(nom["success_rate"]), count(nom["fall_rate_10s"])]))
  for label, names in ROBUST:
    ds = [load(f"robustness/{n}") for n in names]
    succ = " / ".join(pct(d["success_rate"]) for d in ds)
    falls = " / ".join(count(d["fall_rate_10s"]) for d in ds)
    assert_in_readme(row([label, succ, falls]))


def fell_after_termination(d: dict) -> int:
  return sum(
    d[f"terminated_{k}"]
    for k in ("fell_before", "then_fell_within_1s", "then_fell_later")
  )


def test_failure_counts():
  rows = [load(f"robustness/{n}") for n in ("pd_x0.8", "pd_x1.2", "tool_2.6kg")]
  terms = sum(sum(d["terminations"].values()) for d in rows)
  fell = sum(fell_after_termination(d) for d in rows)
  height = sum(d["terminations"]["ee_body_pos"] for d in rows)
  assert_in_readme(
    f"Of the {terms:,} terminated episodes in those three rows, {fell} fell"
  )
  assert_in_readme(f"{height:,} of the terminations")
  d20, p3, d40 = (
    load(f"robustness/{n}") for n in ("delay_20ms", "push_x3", "delay_40ms")
  )
  t20, t3 = (sum(d["terminations"].values()) for d in (d20, p3))
  assert_in_readme(f"({fell_after_termination(d20)} of {t20} at 20 ms,")
  assert_in_readme(f"{fell_after_termination(p3)} of {t3} at 3× pushes)")
  assert_in_readme(f"At 40 ms {count(d40['fall_rate_10s'])} of 1,000 fall,")
  assert_in_readme(f"{d40['terminated_then_fell_within_1s']} within 1 s")


def test_feet_table():
  nom = load("nominal")
  assert_in_readme(f"mean over the {count(nom['survived_rate'])} evaluation episodes")
  p = nom["foot_drift_profile"]
  for side in ("left", "right"):
    cells = [f"{100 * v:.1f} cm" for v in p[f"to_reference_{side}"]]
    assert_in_readme(row([f"{side.capitalize()} ankle", *cells]))


def test_reference_feasibility_numbers():
  f = load("reference_feasibility")
  ref, rob = f["reference"]["grip"], f["robot_rollout"]["grip"]
  r, o = ref["handle_angle_to_right_axis_deg"], rob["handle_angle_to_right_axis_deg"]
  assert_in_readme(f"median tilt {r['median']:.1f}° vs {o['median']:.1f}°")
  assert_in_readme(
    f"95th percentile {r['p95']:.0f}° vs {o['p95']:.0f}° in the right hand"
  )
  r, o = ref["handle_angle_to_left_axis_deg"], rob["handle_angle_to_left_axis_deg"]
  assert_in_readme(f"{r['p95']:.0f}° vs {o['p95']:.0f}° in the left")
  roll = f["robot_rollout"]["tool_roll"]
  left, right = roll["in_left_wrist_deg"]["range"], roll["in_right_wrist_deg"]["range"]
  assert_in_readme(f"{left:.0f}° / {right:.0f}° range")
  tr = f["robot_rollout"]["tracking"]
  assert_in_readme(f"({tr['left_wrist_yaw_link']['worst_frames_cm'][0][1]:.0f} cm)")
  v = tr["right_wrist_yaw_link"]["mean_vertical_cm_by_frames"]["60-89"]
  assert_in_readme(f"{v:.1f} cm above the reference on average in frames 60–89")
  feet = f["reference"]["feet"]
  assert_in_readme(f"at most {feet['left']['horizontal_move_max_mm']:.1f} mm")
