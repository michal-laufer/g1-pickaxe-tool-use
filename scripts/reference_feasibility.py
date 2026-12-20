"""What the reference motion asks of the robot, and how a rollout compares with it.

Reads a reference .npz (only summary statistics are printed, no motion data) and,
optionally, a rollout recorded with scripts/record.py (--traj/--model).

Reference only:
  consistency      forward kinematics of joint_pos from the reference root pose
                   against body_pos_w (largest distance, cm); 0 means the joint and
                   body channels agree
  feet             per ankle: largest horizontal move over the cycle (mm), height range
                   (cm) and toe-down pitch of the ankle_roll_link x axis (deg)

Reference and rollout, the same metrics on both:
  grip             can one rigid handle sit in both grips? For each wrist, the handle
                   vector (this grip centre to the other one) is expressed in the
                   wrist's frame and the best constant axis is fitted to it (least
                   squares, closed form). A rigid handle in a rigid grip keeps the
                   vector on that axis. Reported: distance of the other grip centre
                   from the fitted axis (cm) and the angle between the handle vector
                   and the axis (deg). Each data set gets its own fit, so neither is
                   measured against the other's. Sliding along the handle is allowed,
                   so the grip distance is reported but is not a feasibility measure.
  tool_roll        roll of the tool about the handle axis in each wrist's frame (deg):
                   range, and the median and 95th percentile of |deviation from the
                   median|. Reference: the pickaxe pose the task derives from the
                   reference wrists, which is the target of the pickaxe orientation
                   rewards; rollout: the simulated pickaxe body.

Rollout only:
  tracking         per-body distance from the reference in mjlab's convention for
                   error_body_pos: the reference is moved to the robot torso's x, y and
                   heading, keeping the reference torso height (cm). Mean, vertical and
                   horizontal parts, the vertical part in four frame ranges, and the three
                   worst reference frames.
  joints           per-joint RMS and mean error against the reference joint_pos (deg),
                   and the mean L2 norm over the 29 joints (rad, mjlab's
                   error_joint_pos).

The first SKIP_STEPS policy steps of the rollout (the reset transient) are left out.
The reference frame after policy step i is (START_FRAME + i + 1) mod T.

Usage:
  uv run python scripts/reference_feasibility.py --motion-file REF.npz
      [--traj out/traj.npz --model out/model.mjb]
"""

from __future__ import annotations

import argparse
import json
import os

import mujoco
import numpy as np

from g1_pickaxe.command import GRIP_L, GRIP_R, HEAD_ROLL_DEG, HEAD_X_IN_LEFT_WRIST
from g1_pickaxe.env_cfg import START_FRAME
from g1_pickaxe.robot import _g1_dex3_grip_spec

WRISTS = ("left_wrist_yaw_link", "right_wrist_yaw_link")
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
TRACKED = (
  "pelvis",
  "torso_link",
  "left_wrist_yaw_link",
  "right_wrist_yaw_link",
  "left_elbow_link",
  "right_elbow_link",
  "left_knee_link",
  "right_knee_link",
  "left_ankle_roll_link",
  "right_ankle_roll_link",
)
SKIP_STEPS = 10  # 0.2 s
PHASES = ((0, 29), (30, 59), (60, 89), (90, 105))  # reference frame ranges


def quat_to_mat(q: np.ndarray) -> np.ndarray:
  """(..., 4) wxyz -> (..., 3, 3)."""
  w, x, y, z = np.moveaxis(q / np.linalg.norm(q, axis=-1, keepdims=True), -1, 0)
  return np.stack(
    [
      np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
      np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
      np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ],
    -2,
  )


def _summary(v: np.ndarray) -> dict:
  q = np.percentile(v, [5, 50, 95])
  return {
    "p5": float(q[0]),
    "median": float(q[1]),
    "p95": float(q[2]),
    "max": float(v.max()),
    "index_of_max": int(v.argmax()),
  }


def to_frame(rot: np.ndarray, v: np.ndarray) -> np.ndarray:
  """World vectors (T, 3) into the frames rot (T, 3, 3)."""
  return np.einsum("tji,tj->ti", rot, v)


def fit_axis(w: np.ndarray) -> np.ndarray:
  """Unit axis a minimising sum_t |w_t - (w_t . a) a|^2 (top eigenvector of
  sum_t w_t w_t^T), oriented along the mean of w."""
  _, vecs = np.linalg.eigh(w.T @ w)
  a = vecs[:, -1]
  return a if a @ w.mean(0) >= 0 else -a


def grip_fit(lpos, lmat, rpos, rmat) -> dict:
  """(T, 3) positions and (T, 3, 3) rotations of the two wrists -> grip summary."""
  pl = lpos + lmat @ np.array(GRIP_L)
  pr = rpos + rmat @ np.array(GRIP_R)
  out = {"grip_distance_m": _summary(np.linalg.norm(pr - pl, axis=-1))}
  for side, rot, v in (("left", lmat, pr - pl), ("right", rmat, pl - pr)):
    w = to_frame(rot, v)
    a = fit_axis(w)
    along = w @ a
    off = np.linalg.norm(w - along[:, None] * a, axis=-1)
    out[f"{side}_axis_in_wrist_frame"] = [round(float(c), 3) for c in a]
    out[f"other_grip_off_{side}_axis_cm"] = _summary(100 * off)
    out[f"handle_angle_to_{side}_axis_deg"] = _summary(
      np.degrees(np.arctan2(off, along))
    )
  return out


def roll_in_wrist(rot: np.ndarray, z: np.ndarray, x: np.ndarray) -> np.ndarray:
  """Roll (deg) of the tool x axis about the handle axis z, in each wrist frame,
  measured from the wrist x axis projected off z."""
  zr, xr = to_frame(rot, z), to_frame(rot, x)
  u = np.array([1.0, 0.0, 0.0]) - zr[:, :1] * zr
  u /= np.linalg.norm(u, axis=-1, keepdims=True)
  v = np.cross(zr, u)
  return np.degrees(np.arctan2((xr * v).sum(-1), (xr * u).sum(-1)))


def roll_summary(deg: np.ndarray) -> dict:
  r = np.degrees(np.unwrap(np.radians(deg)))
  dev = np.abs(r - np.median(r))
  return {
    "range": float(np.ptp(r)),
    "abs_dev_median": float(np.median(dev)),
    "abs_dev_p95": float(np.percentile(dev, 95)),
  }


def tool_roll(lmat, rmat, z, x) -> dict:
  return {
    "in_left_wrist_deg": roll_summary(roll_in_wrist(lmat, z, x)),
    "in_right_wrist_deg": roll_summary(roll_in_wrist(rmat, z, x)),
  }


def reference_tool_axes(lpos, lmat, rpos, rmat) -> tuple[np.ndarray, np.ndarray]:
  """Handle axis z and head axis x of the pickaxe the task places from the wrists
  (PickaxeMotionCommand.pickaxe_pose_from_wrists, in numpy)."""
  pl = lpos + lmat @ np.array(GRIP_L)
  pr = rpos + rmat @ np.array(GRIP_R)
  z = pr - pl
  z /= np.linalg.norm(z, axis=-1, keepdims=True)
  x = lmat @ np.array(HEAD_X_IN_LEFT_WRIST)
  x -= (x * z).sum(-1, keepdims=True) * z
  x /= np.linalg.norm(x, axis=-1, keepdims=True)
  roll = np.radians(HEAD_ROLL_DEG)
  x = np.cos(roll) * x + np.sin(roll) * np.cross(z, x)
  return z, x


def yaw_of(rot: np.ndarray) -> np.ndarray:
  return np.arctan2(rot[..., 1, 0], rot[..., 0, 0])


def relative_reference(
  ref_pos, ref_anchor_pos, ref_anchor_rot, rob_anchor_pos, rob_anchor_rot
):
  """mjlab's body_pos_relative_w for one step: reference bodies (B, 3) moved to the
  robot anchor's x, y and heading, keeping the reference anchor height."""
  dyaw = yaw_of(rob_anchor_rot) - yaw_of(ref_anchor_rot)
  c, s = np.cos(dyaw), np.sin(dyaw)
  rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
  base = np.array([rob_anchor_pos[0], rob_anchor_pos[1], ref_anchor_pos[2]])
  return base + (ref_pos - ref_anchor_pos) @ rz.T


def reference_report(robot: mujoco.MjModel, names: list[str], ref) -> dict:
  pos, quat = ref["body_pos_w"], ref["body_quat_w"]
  mat = quat_to_mat(quat)
  d = mujoco.MjData(robot)
  fk = []
  for f in range(pos.shape[0]):
    d.qpos[:3], d.qpos[3:7], d.qpos[7:] = pos[f, 0], quat[f, 0], ref["joint_pos"][f]
    mujoco.mj_kinematics(robot, d)
    fk.append(np.linalg.norm(d.xpos[1:] - pos[f], axis=-1).max())
  feet = {}
  for foot in FEET:
    i = names.index(foot)
    p, r = pos[:, i], mat[:, i]
    pitch = np.degrees(np.arcsin(np.clip(-r[:, 2, 0], -1, 1)))
    move = np.linalg.norm(p[:, :2] - p[0, :2], axis=-1).max()
    feet[foot.split("_")[0]] = {
      "horizontal_move_max_mm": float(1000 * move),
      "height_cm": [float(100 * p[:, 2].min()), float(100 * p[:, 2].max())],
      "toe_down_pitch_deg": [float(pitch.min()), float(pitch.max())],
    }
  il, ir = (names.index(w) for w in WRISTS)
  z, x = reference_tool_axes(pos[:, il], mat[:, il], pos[:, ir], mat[:, ir])
  return {
    "frames": int(pos.shape[0]),
    "consistency_fk_max_cm": float(100 * max(fk)),
    "feet": feet,
    "grip": grip_fit(pos[:, il], mat[:, il], pos[:, ir], mat[:, ir]),
    "tool_roll": tool_roll(mat[:, il], mat[:, ir], z, x),
  }


def rollout_report(robot: mujoco.MjModel, names: list[str], ref, traj, model) -> dict:
  m = mujoco.MjModel.from_binary_path(model)
  d = mujoco.MjData(m)

  def body(n: str) -> int:
    return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)

  rb = {n: body(f"robot/{n}") for n in names}
  tool = body("pickaxe/pickaxe")
  joints = [robot.joint(j).name for j in range(1, robot.njnt)]
  qadr = [
    m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"robot/{j}")]
    for j in joints
  ]
  pos, mat = ref["body_pos_w"], quat_to_mat(ref["body_quat_w"])
  t_len, ia = pos.shape[0], names.index("torso_link")
  data = np.load(traj)
  qpos = data["qpos"]
  assert not data["done"][SKIP_STEPS:].any(), (
    "rollout has a reset; frames would not line up"
  )

  lp, lm, rp, rm, tz, tx, frames, jerr = ([] for _ in range(8))
  err = {b: [] for b in TRACKED}
  for i in range(SKIP_STEPS, len(qpos)):
    f = (START_FRAME + i + 1) % t_len
    d.qpos[:] = qpos[i]
    mujoco.mj_kinematics(m, d)
    lp.append(d.xpos[rb[WRISTS[0]]].copy())
    lm.append(d.xmat[rb[WRISTS[0]]].reshape(3, 3).copy())
    rp.append(d.xpos[rb[WRISTS[1]]].copy())
    rm.append(d.xmat[rb[WRISTS[1]]].reshape(3, 3).copy())
    rt = d.xmat[tool].reshape(3, 3)
    tz.append(rt[:, 2].copy())
    tx.append(rt[:, 0].copy())
    torso = rb["torso_link"]
    rel = relative_reference(
      pos[f], pos[f, ia], mat[f, ia], d.xpos[torso], d.xmat[torso].reshape(3, 3)
    )
    for b in TRACKED:
      err[b].append(d.xpos[rb[b]] - rel[names.index(b)])
    jerr.append(qpos[i][qadr] - ref["joint_pos"][f])
    frames.append(f)
  frames = np.array(frames)
  lp, lm, rp, rm, tz, tx = map(np.array, (lp, lm, rp, rm, tz, tx))

  tracking = {}
  for b in TRACKED:
    e = np.array(err[b])
    n = 100 * np.linalg.norm(e, axis=-1)
    per_frame = np.array([n[frames == k].mean() for k in range(t_len)])
    worst = np.argsort(per_frame)[::-1][:3]
    tracking[b] = {
      "mean_cm": float(n.mean()),
      "mean_vertical_cm": float(100 * e[:, 2].mean()),
      "mean_horizontal_cm": float(100 * np.linalg.norm(e[:, :2], axis=-1).mean()),
      "worst_frames_cm": [[int(k), float(per_frame[k])] for k in worst],
      "mean_vertical_cm_by_frames": {
        f"{lo}-{hi}": float(100 * e[(frames >= lo) & (frames <= hi), 2].mean())
        for lo, hi in PHASES
      },
    }
  je = np.degrees(np.array(jerr))
  rms = np.sqrt((je**2).mean(0))
  return {
    "checkpoint": os.path.basename(str(data["checkpoint"]).replace("\\", "/")),
    "policy_steps_used": int(len(qpos) - SKIP_STEPS),
    "grip": grip_fit(lp, lm, rp, rm),
    "tool_roll": tool_roll(lm, rm, tz, tx),
    "tracking": tracking,
    "joint_error_l2_rad_mean": float(np.radians(np.linalg.norm(je, axis=1)).mean()),
    "joints_by_rms_deg": [
      {"joint": joints[k], "rms": float(rms[k]), "mean": float(je[:, k].mean())}
      for k in np.argsort(rms)[::-1]
    ],
  }


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("--motion-file", required=True)
  p.add_argument("--traj")
  p.add_argument("--model")
  a = p.parse_args()

  robot = _g1_dex3_grip_spec().compile()
  names = [robot.body(i).name for i in range(1, robot.nbody)]
  ref = np.load(a.motion_file)
  assert ref["body_pos_w"].shape[1] == len(names), "body count differs from the robot"
  out = {"reference": reference_report(robot, names, ref)}
  if a.traj and a.model:
    out["robot_rollout"] = rollout_report(robot, names, ref, a.traj, a.model)
  print(json.dumps(out, indent=2))


if __name__ == "__main__":
  main()
