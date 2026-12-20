"""Unit tests of the reward, termination and evaluation logic on hand-made tensors:
no simulation, no GPU. They pin what each quantity means, as the README states it."""

import hashlib
import importlib.util
import inspect
import math
from pathlib import Path
from types import SimpleNamespace as NS

import mujoco
import numpy as np
import pytest
import torch

from g1_pickaxe import rewards, terminations
from g1_pickaxe.command import _grip_dists
from g1_pickaxe.pickaxe_asset import PICKAXE_HANDLE_HALF_LEN

ROOT = Path(__file__).parents[1]


def _load(name):
  spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return mod


evaluate = _load("evaluate")
feas = _load("reference_feasibility")

IDENTITY = torch.tensor([1.0, 0.0, 0.0, 0.0])


def _env(cmd, **scene):
  return NS(command_manager=NS(get_term=lambda name: cmd), scene=scene)


def _grip_cmd(left, right):
  """Wrists at `left`/`right` (grip offsets 0), pickaxe at the origin along +z."""
  n = len(left)
  pos = torch.stack([torch.tensor(left), torch.tensor(right)], 1).float()
  return NS(
    num_envs=n,
    robot=NS(data=NS(body_link_pos_w=pos, body_link_quat_w=IDENTITY.repeat(n, 2, 1))),
    _lid=0,
    _rid=1,
    _grip_l=torch.zeros(3),
    _grip_r=torch.zeros(3),
    pickaxe=NS(
      data=NS(root_link_pos_w=torch.zeros(n, 3), root_link_quat_w=IDENTITY.repeat(n, 1))
    ),
  )


# --- grip and tool-loss rules ------------------------------------------------------


def test_grip_distance_is_distance_to_the_handle_segment():
  h = PICKAXE_HANDLE_HALF_LEN
  cmd = _grip_cmd(
    left=[[0.0, 0.0, 0.1], [0.03, 0.0, 0.0], [0.0, 0.0, h + 0.05]],
    right=[[0.0, 0.0, -0.2], [0.0, -0.04, 0.3], [0.0, 0.0, 0.0]],
  )
  d = _grip_dists(cmd)
  # On the axis: 0; sliding along it is free. Off it: the perpendicular distance.
  # Past the end of the handle: the distance to the end.
  expected = np.array([[0.0, 0.0], [0.03, 0.04], [0.05, 0.0]])
  assert d.numpy() == pytest.approx(expected, abs=1e-6)


def test_pickaxe_lost_after_more_than_max_steps_off_the_axis():
  cmd = _grip_cmd(left=[[0.06, 0.0, 0.0]], right=[[0.0, 0.0, 0.0]])
  cmd.off_steps = torch.zeros(1)
  env = _env(cmd)
  fired = [
    bool(terminations.pickaxe_lost(env, "motion", threshold=0.05, max_steps=10))
    for _ in range(11)
  ]
  assert fired == [False] * 10 + [True]  # the 11th consecutive step
  cmd.robot.data.body_link_pos_w[:, 0] = 0.0  # back on the axis: the count resets
  assert not terminations.pickaxe_lost(env, "motion", threshold=0.05, max_steps=10)
  assert cmd.off_steps.item() == 0


@pytest.mark.parametrize(
  "left, right, lost",
  [(1, 1, False), (0, 1, True), (1, 0, True), (0, 0, True)],
)
def test_tool_lost_when_either_hand_has_no_contact(left, right, lost):
  """The README's 'tool lost': at least one hand without pickaxe contact > 10 steps."""
  cmd = NS(no_contact_steps=torch.zeros(1))
  sensor = lambda found: NS(data=NS(found=torch.tensor([[found]])))  # noqa: E731
  env = _env(cmd, l=sensor(left), r=sensor(right))
  for _ in range(11):
    out = rewards.pickaxe_hands_lost(env, "motion", "l", "r", max_steps=10)
  assert bool(out) is lost


# --- reward kernels ----------------------------------------------------------------


def test_body_world_pos_exp_kernel():
  cmd = NS(
    cfg=NS(body_names=("a", "b")),
    robot_body_pos_w=torch.tensor([[[0.0, 0.0, 0.0], [0.03, 0.0, 0.0]]]),
    body_pos_w=torch.zeros(1, 2, 3),
  )
  r = rewards.body_world_pos_exp(_env(cmd), "motion", ("a", "b"), std=0.03)
  assert r.item() == pytest.approx(math.exp(-(0.0 + 0.03**2) / 2 / 0.03**2))
  # The README's point about the feet: at 20 cm the 3 cm kernel is practically 0.
  cmd.robot_body_pos_w[:, 1, 0] = 0.20
  r = rewards.body_world_pos_exp(_env(cmd), "motion", ("b",), std=0.03)
  assert r.item() < 1e-19


def test_feet_speed_is_horizontal_only():
  vel = torch.zeros(1, 3, 3)
  vel[0, 0] = torch.tensor([0.3, 0.4, 5.0])  # left ankle; z must not count
  vel[0, 2] = torch.tensor([0.0, 1.0, -5.0])  # right ankle
  cmd = NS(robot=NS(data=NS(body_link_lin_vel_w=vel)), _lankle=0, _rankle=2)
  assert rewards.feet_speed_l2(_env(cmd), "motion").item() == pytest.approx(1.25)


def test_loop_done_after_the_requested_loops():
  T = 106
  cmd = NS(motion=NS(time_step_total=T), time_steps=torch.tensor([40, 40, 40]))
  env = NS(
    command_manager=NS(get_term=lambda n: cmd),
    episode_length_buf=torch.tensor([T, 2 * T, 2 * T - 60]),
  )
  done = terminations.loop_done(env, "motion", frame=40, loops=2)
  assert done.tolist() == [False, True, False]


# --- evaluation helpers ------------------------------------------------------------


def test_recorded_termination_stores_and_never_ends():
  def term(env, threshold: float):
    return torch.tensor([True, False])

  fired = {}
  wrapped = evaluate._recorded("t", term, fired)
  out = wrapped(None, threshold=0.1)
  assert out.tolist() == [False, False]
  assert fired["t"].tolist() == [True, False]
  # mjlab checks a term's parameters against its signature: keep it.
  assert inspect.signature(wrapped) == inspect.signature(term)


def test_stats_and_strict_json():
  s = evaluate._stats(np.arange(101.0))
  assert (s["min"], s["median"], s["max"], s["p5"], s["p95"]) == (0, 50, 100, 5, 95)
  assert evaluate._stats(np.zeros(0)) is None
  assert evaluate._finite({"a": [1.0, float("nan")], "b": float("inf")}) == {
    "a": [1.0, None],
    "b": None,
  }


def test_wilson_interval():
  lo, hi = evaluate.wilson_ci95(999, 1000)
  assert lo == pytest.approx(0.99438, abs=1e-4) and hi == pytest.approx(
    0.99982, abs=1e-4
  )
  lo, hi = evaluate.wilson_ci95(500, 1000)
  assert (lo, hi) == pytest.approx((0.46907, 0.53093), abs=1e-4)


# --- reference feasibility ---------------------------------------------------------


def test_quat_to_mat_matches_mujoco():
  rng = np.random.default_rng(0)
  q = rng.normal(size=(20, 4))
  q /= np.linalg.norm(q, axis=1, keepdims=True)
  for qi, mi in zip(q, feas.quat_to_mat(q), strict=True):
    ref = np.zeros(9)
    mujoco.mju_quat2Mat(ref, qi)
    assert mi == pytest.approx(ref.reshape(3, 3), abs=1e-12)


def _random_rotations(n, seed):
  rng = np.random.default_rng(seed)
  q = rng.normal(size=(n, 4))
  return feas.quat_to_mat(q / np.linalg.norm(q, axis=1, keepdims=True))


def test_fit_axis_recovers_a_noisy_axis():
  rng = np.random.default_rng(1)
  a = np.array([0.2, -0.1, -0.97])
  a /= np.linalg.norm(a)
  w = rng.uniform(0.2, 0.5, (200, 1)) * a + rng.normal(scale=1e-3, size=(200, 3))
  assert feas.fit_axis(w) == pytest.approx(a, abs=1e-2)
  assert feas.fit_axis(-w) == pytest.approx(-a, abs=1e-2)  # oriented along the mean


def test_grip_fit_of_one_rigid_handle_is_zero():
  """Two wrists fixed on one straight handle, the whole assembly turning in the world
  and the right grip sliding along the handle: no offset, no tilt."""
  from g1_pickaxe.command import GRIP_L, GRIP_R

  n = 50
  rot = _random_rotations(n, 2)  # assembly orientation per frame
  l0, r0 = _random_rotations(2, 3)  # wrist orientations in the assembly
  h0 = np.array([0.3, 0.5, -0.8])
  h0 /= np.linalg.norm(h0)
  c = np.random.default_rng(4).normal(size=(n, 3))  # left grip centre
  s = np.linspace(0.2, 0.5, n)[:, None]  # grip distance
  lmat, rmat, h = rot @ l0, rot @ r0, rot @ h0
  lpos = c - lmat @ np.array(GRIP_L)
  rpos = c + s * h - rmat @ np.array(GRIP_R)
  out = feas.grip_fit(lpos, lmat, rpos, rmat)
  for side in ("left", "right"):
    assert out[f"other_grip_off_{side}_axis_cm"]["max"] == pytest.approx(0, abs=1e-8)
    assert out[f"handle_angle_to_{side}_axis_deg"]["max"] == pytest.approx(0, abs=1e-6)
  assert out["grip_distance_m"]["max"] == pytest.approx(0.5)
  # A tool rigid in both hands does not roll in either.
  x0 = np.cross(h0, [1.0, 0.0, 0.0])
  roll = feas.tool_roll(lmat, rmat, h, rot @ (x0 / np.linalg.norm(x0)))
  assert roll["in_left_wrist_deg"]["range"] == pytest.approx(0, abs=1e-6)
  assert roll["in_right_wrist_deg"]["range"] == pytest.approx(0, abs=1e-6)


def test_relative_reference_follows_mjlab_convention():
  """The reference anchor lands on the robot anchor's x, y at the reference height,
  and the other bodies keep their offsets, turned by the heading difference."""
  yaw = lambda a: np.array(  # noqa: E731
    [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]
  )
  ref_anchor, ref_rot = np.array([1.0, 2.0, 1.0]), yaw(0.3)
  rob_anchor, rob_rot = np.array([-4.0, 0.5, 0.8]), yaw(0.3 + np.pi / 2)
  ref = np.array([ref_anchor, ref_anchor + [0.1, 0.0, -0.5]])
  rel = feas.relative_reference(ref, ref_anchor, ref_rot, rob_anchor, rob_rot)
  assert rel[0] == pytest.approx([-4.0, 0.5, 1.0])
  assert rel[1] == pytest.approx([-4.0, 0.6, 0.5])


def test_strike_window_and_windows_per_episode():
  ev = evaluate
  frames = torch.arange(106)
  win = ev.in_strike_window(frames)
  assert win.sum() == 6 + 11  # frames 100..105 and 0..10
  # A 500-step episode from frame 40 enters the window 5 times in 4.72 cycles.
  seq = (40 + torch.arange(500)) % 106
  assert int((seq == ev.STRIKE_WINDOW[0]).sum()) == 5


def test_terminations_split_into_four_disjoint_groups():
  ev = evaluate
  reason = np.array([-1, 0, 0, 0, 0, 1])
  term = np.array([-1, 100, 100, 100, 100, 200])
  fall = np.array(
    [-1, 90, 120, 200, -1, 250]
  )  # before, within 1 s, later, never, within
  out = ev.split_terminations(reason, term, fall, steps_1s=50)
  assert out == {
    "terminated_fell_before": 1,
    "terminated_then_fell_within_1s": 2,
    "terminated_then_fell_later": 1,
    "terminated_no_fall_in_10s": 1,
  }
  assert sum(out.values()) == (reason >= 0).sum()


def test_provenance_hashes_the_checkpoint(tmp_path):
  ev = evaluate
  ck = tmp_path / "model.pt"
  ck.write_bytes(b"weights")
  out = ev.provenance(str(ck), 1.234)
  assert out["checkpoint_sha256"] == hashlib.sha256(b"weights").hexdigest()
  assert out["wall_time_s"] == 1.2
  assert set(out["versions"]) >= {"mjlab", "mujoco", "torch"}
