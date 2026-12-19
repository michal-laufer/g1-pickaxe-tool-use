"""Reward terms of the pickaxe task (functions referenced by env_cfg.py)."""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING, Callable

import torch
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import (
  quat_apply,
  quat_apply_inverse,
  quat_conjugate,
  quat_error_magnitude,
  quat_from_matrix,
  quat_mul,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

from .command import (
  _H,
  HEAD_ROLL_DEG,
  PICKAXE_HANDLE_HALF_LEN,
  PickaxeMotionCommand,
  _grip_dists,
  _loop_done,
)


def pickaxe_held(
  env: ManagerBasedRlEnv, command_name: str, threshold: float
) -> torch.Tensor:
  """1 while both grip centers are within `threshold` of the handle axis segment.

  Sliding along the handle is free; only leaving the hand (or its end) counts.
  """
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  return (_grip_dists(cmd).max(-1).values < threshold).float()


def pickaxe_hands_lost(
  env: ManagerBasedRlEnv,
  command_name: str,
  left_sensor_name: str,
  right_sensor_name: str,
  max_steps: int,
) -> torch.Tensor:
  """1 while the pickaxe has not touched both hands for more than `max_steps` steps."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  left: ContactSensor = env.scene[left_sensor_name]
  right: ContactSensor = env.scene[right_sensor_name]
  assert left.data.found is not None and right.data.found is not None
  both = (left.data.found.squeeze(-1) > 0) & (right.data.found.squeeze(-1) > 0)
  cmd.no_contact_steps = torch.where(both, 0.0, cmd.no_contact_steps + 1)
  return (cmd.no_contact_steps > max_steps).float()


def pickaxe_hand_off(
  env: ManagerBasedRlEnv, command_name: str, threshold: float
) -> torch.Tensor:
  """1 while either grip center is farther than `threshold` from the handle axis."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  return (_grip_dists(cmd).max(-1).values > threshold).float()


def _strike_cmd(env, command_name, sensor_name, min_free_steps) -> PickaxeMotionCommand:
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  cmd.update_strike((sensor.data.found > 0).flatten(1).any(-1), min_free_steps)
  return cmd


def _in_frames(
  cmd: PickaxeMotionCommand,
  r: torch.Tensor,
  frame_start: int | None,
  frame_end: int | None,
) -> torch.Tensor:
  """r in reference frames frame_start..frame_end (inclusive; start > end wraps through
  the last frame), 0 elsewhere. No window when either bound is None."""
  if frame_start is None or frame_end is None:
    return r
  t = cmd.time_steps
  if frame_start <= frame_end:
    inside = (t >= frame_start) & (t <= frame_end)
  else:
    inside = (t >= frame_start) | (t <= frame_end)
  return torch.where(inside, r, 0.0)


def pickaxe_strike_height(
  env: ManagerBasedRlEnv,
  command_name: str,
  sensor_name: str,
  min_free_steps: int,
  frame_start: int | None = None,
  frame_end: int | None = None,
) -> torch.Tensor:
  """At a strike: highest handle point (m, higher axis end) since the previous strike. Divided by
  step_dt so the term weight is the reward per strike (the manager scales by dt).
  Optional reference-frame window (see _in_frames)."""
  cmd = _strike_cmd(env, command_name, sensor_name, min_free_steps)
  return _in_frames(cmd, cmd.strike_peak / env.step_dt, frame_start, frame_end)


def pickaxe_head_vertical_acc(
  env: ManagerBasedRlEnv, command_name: str, sensor_name: str, min_free_steps: int
) -> torch.Tensor:
  """Squared vertical acceleration of the head, (m/s^2)^2: jerky lifting."""
  cmd = _strike_cmd(env, command_name, sensor_name, min_free_steps)
  return cmd.head_az.square()


def pickaxe_strike_overhead(
  env: ManagerBasedRlEnv,
  command_name: str,
  sensor_name: str,
  min_free_steps: int,
  std: float,
  frame_start: int | None = None,
  frame_end: int | None = None,
) -> torch.Tensor:
  """At a strike: exp(-d^2/std^2), d = horizontal distance between the pickaxe head
  and the robot's head at the swing's highest point. Per strike (see above)."""
  cmd = _strike_cmd(env, command_name, sensor_name, min_free_steps)
  r = torch.exp(-cmd.strike_peak_dxy.square() / std**2)
  r = torch.where(cmd.strike, r, 0.0) / env.step_dt
  return _in_frames(cmd, r, frame_start, frame_end)


def pickaxe_strike_handle_overhead(
  env: ManagerBasedRlEnv,
  command_name: str,
  sensor_name: str,
  min_free_steps: int,
  std: float,
  frame_start: int | None = None,
  frame_end: int | None = None,
) -> torch.Tensor:
  """At a strike: exp(-d^2/std^2), d = horizontal distance between the handle's higher
  end and the robot's head at the handle's highest point. Per strike (see above)."""
  cmd = _strike_cmd(env, command_name, sensor_name, min_free_steps)
  r = torch.exp(-cmd.strike_handle_dxy.square() / std**2)
  r = torch.where(cmd.strike, r, 0.0) / env.step_dt
  return _in_frames(cmd, r, frame_start, frame_end)


def pickaxe_strike_pick_down(
  env: ManagerBasedRlEnv,
  command_name: str,
  sensor_name: str,
  min_free_steps: int,
  frame_start: int | None = None,
  frame_end: int | None = None,
) -> torch.Tensor:
  """At a strike: cos of the angle between the pick and straight down (0 if not
  pointing down). Per strike (see above)."""
  cmd = _strike_cmd(env, command_name, sensor_name, min_free_steps)
  return _in_frames(cmd, cmd.strike_pick_down / env.step_dt, frame_start, frame_end)


def pickaxe_strike_handle_sagittal(
  env: ManagerBasedRlEnv,
  command_name: str,
  sensor_name: str,
  min_free_steps: int,
  frame_start: int | None = None,
  frame_end: int | None = None,
) -> torch.Tensor:
  """At a strike: 1 - a/90deg, a = angle of the handle axis out of the pelvis heading's
  vertical plane (1 = handle in the robot's front-back vertical plane, 0 = pointing
  sideways). Per strike (see above)."""
  cmd = _strike_cmd(env, command_name, sensor_name, min_free_steps)
  r = cmd.strike_handle_sagittal / env.step_dt
  return _in_frames(cmd, r, frame_start, frame_end)


def pickaxe_strike_head_down(
  env: ManagerBasedRlEnv,
  command_name: str,
  sensor_name: str,
  min_free_steps: int,
  frame_start: int | None = None,
  frame_end: int | None = None,
) -> torch.Tensor:
  """At a strike: 1 - a/90deg, a = angle between the head's velocity just before the
  contact and straight down (1 = falls vertically; clamped to 0). Per strike."""
  cmd = _strike_cmd(env, command_name, sensor_name, min_free_steps)
  return _in_frames(cmd, cmd.strike_head_down / env.step_dt, frame_start, frame_end)


def pickaxe_strike_angle(
  env: ManagerBasedRlEnv,
  command_name: str,
  sensor_name: str,
  min_free_steps: int,
  scale_deg: float,
  frame_start: int | None = None,
  frame_end: int | None = None,
) -> torch.Tensor:
  """At a strike: (handle angle out of the front-back plane + head-velocity angle from
  straight down) / scale_deg. A cost (use a negative weight). Per strike."""
  cmd = _strike_cmd(env, command_name, sensor_name, min_free_steps)
  r = (cmd.strike_side_deg + cmd.strike_head_deg) / scale_deg / env.step_dt
  return _in_frames(cmd, r, frame_start, frame_end)


def fingers_down(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Mean over both hands of cos(angle between the finger direction and straight
  down). Finger direction = +x of *_wrist_yaw_link (palm -> fingertips, Dex3 mount)."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  quat = cmd.robot.data.body_link_quat_w
  x_axis = torch.tensor([1.0, 0.0, 0.0], device=quat.device).expand(cmd.num_envs, 3)
  down = [-quat_apply(quat[:, i], x_axis)[:, 2] for i in (cmd._lid, cmd._rid)]
  return 0.5 * (down[0] + down[1])


def wrist_peak_tracking(
  env: ManagerBasedRlEnv, command_name: str, body_name: str, window: int, std: float
) -> torch.Tensor:
  """exp(-d^2/std^2) in the reference frames within `window` of the frame where
  `body_name` is highest in the motion, d = robot vs. reference body position
  (reference aligned to the robot anchor, as in the motion_body_pos reward)."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  i = cmd.cfg.body_names.index(body_name)
  peak = int(cmd.motion.body_pos_w[:, i, 2].argmax())
  total = cmd.motion.time_step_total
  dt = (cmd.time_steps - peak).abs()
  dt = torch.minimum(dt, total - dt)  # cyclic motion
  err = (cmd.body_pos_relative_w[:, i] - cmd.robot_body_pos_w[:, i]).square().sum(-1)
  return torch.where(dt <= window, torch.exp(-err / std**2), 0.0)


def downswing_lateral_speed(
  env: ManagerBasedRlEnv,
  command_name: str,
  min_down_speed: float,
  min_horiz_speed: float,
) -> torch.Tensor:
  """Straight downswing. While the head falls faster than `min_down_speed` (m/s), the
  swing direction is latched from the head's horizontal velocity the first time it
  exceeds `min_horiz_speed`; then the cost is the squared horizontal speed of the head
  and both wrists across that direction, summed (curving sideways). 0 otherwise."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  _, head_vel = cmd._point_state(cmd._head_local)
  falling = head_vel[:, 2] < -min_down_speed
  vxy = head_vel[:, :2]
  speed = vxy.norm(dim=-1)
  latch = falling & ~cmd.swing_dir_set & (speed > min_horiz_speed)
  cmd.swing_dir = torch.where(
    latch[:, None], vxy / speed.clamp(min=1e-6)[:, None], cmd.swing_dir
  )
  cmd.swing_dir_set = (cmd.swing_dir_set | latch) & falling
  lat = torch.stack([-cmd.swing_dir[:, 1], cmd.swing_dir[:, 0]], -1)
  vel = cmd.robot.data.body_link_lin_vel_w
  cost = sum(
    ((v[:, :2] * lat).sum(-1)).square()
    for v in (head_vel, vel[:, cmd._lid], vel[:, cmd._rid])
  )
  return torch.where(cmd.swing_dir_set, cost, 0.0)


def pick_leads_swing(
  env: ManagerBasedRlEnv, command_name: str, min_down_speed: float
) -> torch.Tensor:
  """While the head falls faster than `min_down_speed` (m/s): cos of the angle between
  the pick and the head's velocity (1 = pick leads, front strike; 0 = side first;
  negative clamped to 0). 0 otherwise."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  _, head_vel = cmd._point_state(cmd._head_local)
  x_axis = torch.tensor([1.0, 0.0, 0.0], device=cmd.device).expand(cmd.num_envs, 3)
  pick_dir = quat_apply(cmd.pickaxe.data.root_link_quat_w, x_axis)
  cos = (pick_dir * head_vel).sum(-1) / head_vel.norm(dim=-1).clamp(min=1e-6)
  return torch.where(head_vel[:, 2] < -min_down_speed, cos.clamp(min=0.0), 0.0)


def pickaxe_regrip(
  env: ManagerBasedRlEnv,
  command_name: str,
  frame_start: int,
  frame_end: int,
  std_deg: float,
) -> torch.Tensor:
  """While the motion frame is in [frame_start, frame_end] (the lift): exp(-(a/std)^2),
  a = angle between the pick and where place_pickaxe would put it from the current
  left wrist (the head rolled in the hand). 0 outside the window."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  n = cmd.num_envs
  q = cmd.pickaxe.data.root_link_quat_w
  z = quat_apply(q, torch.tensor([0.0, 0.0, 1.0], device=cmd.device).expand(n, 3))
  pick = quat_apply(q, torch.tensor([1.0, 0.0, 0.0], device=cmd.device).expand(n, 3))
  ql = cmd.robot.data.body_link_quat_w[:, cmd._lid]
  x = quat_apply(ql, cmd._head_x.expand(n, 3))
  x = x - (x * z).sum(-1, keepdim=True) * z
  x = x / x.norm(dim=-1, keepdim=True).clamp(min=1e-6)
  roll = math.radians(HEAD_ROLL_DEG)
  nominal = math.cos(roll) * x + math.sin(roll) * torch.cross(z, x, dim=-1)
  ang = torch.acos((pick * nominal).sum(-1).clamp(-1.0, 1.0))
  t = cmd.time_steps
  active = (t >= frame_start) & (t <= frame_end)
  return torch.where(active, torch.exp(-((ang / math.radians(std_deg)) ** 2)), 0.0)


def _frame_window(cmd: PickaxeMotionCommand, frame: int, window: int) -> torch.Tensor:
  """True within +-window reference frames of `frame` (cyclic)."""
  total = cmd.motion.time_step_total
  dt = (cmd.time_steps - frame).abs()
  return torch.minimum(dt, total - dt) <= window


def body_back_and_close(
  env: ManagerBasedRlEnv, command_name: str, body_name: str, frame: int, window: int
) -> torch.Tensor:
  """Within +-window reference frames of `frame`: -x - |y| (m) of the body in the
  pelvis frame (x forward, y left): larger the further back and the closer to the
  body's midline. 0 elsewhere."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  b = cmd.robot.body_names.index(body_name)
  p = cmd.robot.body_names.index("pelvis")
  pos = cmd.robot.data.body_link_pos_w
  d = quat_apply_inverse(cmd.robot.data.body_link_quat_w[:, p], pos[:, b] - pos[:, p])
  r = -d[:, 0] - d[:, 1].abs()
  return torch.where(_frame_window(cmd, frame, window), r, 0.0)


def body_in_front_of_back(
  env: ManagerBasedRlEnv,
  command_name: str,
  body_name: str,
  frame: int,
  window: int,
  back_x: float,
) -> torch.Tensor:
  """Within +-window reference frames of `frame`: how far (m) the body is in front of
  the torso's back plane, x = back_x in the torso_link frame (x forward); 0 behind it
  and outside the window."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  b = cmd.robot.body_names.index(body_name)
  t = cmd.robot.body_names.index("torso_link")
  pos = cmd.robot.data.body_link_pos_w
  d = quat_apply_inverse(cmd.robot.data.body_link_quat_w[:, t], pos[:, b] - pos[:, t])
  r = (d[:, 0] - back_x).clamp(min=0.0)
  return torch.where(_frame_window(cmd, frame, window), r, 0.0)


def _offset_in_torso(cmd: PickaxeMotionCommand, body_name: str, origin_name: str):
  """(N, 3) body position relative to `origin_name`, in the torso_link frame."""
  names = cmd.robot.body_names
  b, o, t = names.index(body_name), names.index(origin_name), names.index("torso_link")
  pos = cmd.robot.data.body_link_pos_w
  return quat_apply_inverse(
    cmd.robot.data.body_link_quat_w[:, t], pos[:, b] - pos[:, o]
  )


def body_lateral_out(
  env: ManagerBasedRlEnv,
  command_name: str,
  body_name: str,
  origin_name: str,
  frame: int,
  window: int,
  out_sign: float,
) -> torch.Tensor:
  """Within +-window reference frames of `frame`: sideways offset (m) of the body from
  `origin_name` in the torso_link frame, positive outwards (out_sign -1 for the right
  side, y is left). 0 elsewhere."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  r = out_sign * _offset_in_torso(cmd, body_name, origin_name)[:, 1]
  return torch.where(_frame_window(cmd, frame, window), r, 0.0)


def body_behind(
  env: ManagerBasedRlEnv,
  command_name: str,
  body_name: str,
  origin_name: str,
  frame: int,
  window: int,
) -> torch.Tensor:
  """Within +-window reference frames of `frame`: how far (m) the body is behind
  `origin_name` in the torso_link frame (x forward); 0 in front and elsewhere."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  r = (-_offset_in_torso(cmd, body_name, origin_name)[:, 0]).clamp(min=0.0)
  return torch.where(_frame_window(cmd, frame, window), r, 0.0)


def right_grip_near_end(
  env: ManagerBasedRlEnv,
  command_name: str,
  target: float,
  std: float,
  threshold: float,
  sensor_name: str,
) -> torch.Tensor:
  """exp(-(s - target)^2/std^2) while the right grip center is within `threshold` of
  the handle axis and the right hand touches the pickaxe (`sensor_name`); s = distance
  (m) along the handle from the right grip center to the handle's right-hand (knob)
  end. 0 otherwise."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  n = cmd.num_envs
  q = cmd.robot.data.body_link_quat_w[:, cmd._rid]
  pr = cmd.robot.data.body_link_pos_w[:, cmd._rid] + quat_apply(
    q, cmd._grip_r.expand(n, 3)
  )
  z_axis = torch.tensor([0.0, 0.0, 1.0], device=pr.device).expand(n, 3)
  z = quat_apply(cmd.pickaxe.data.root_link_quat_w, z_axis)
  s = PICKAXE_HANDLE_HALF_LEN - ((pr - cmd.pickaxe.data.root_link_pos_w) * z).sum(-1)
  held = (_grip_dists(cmd)[:, 1] < threshold) & (contact_found(env, sensor_name) > 0)
  return torch.where(held, torch.exp(-(s - target).square() / std**2), 0.0)


def right_grip_end_dev(
  env: ManagerBasedRlEnv, command_name: str, target: float
) -> torch.Tensor:
  """|s - target| (m), s = distance along the handle from the right grip center to the
  handle's knob end (as in right_grip_near_end), every step."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  n = cmd.num_envs
  q = cmd.robot.data.body_link_quat_w[:, cmd._rid]
  pr = cmd.robot.data.body_link_pos_w[:, cmd._rid] + quat_apply(
    q, cmd._grip_r.expand(n, 3)
  )
  _, z = _handle_frame(cmd)
  s = PICKAXE_HANDLE_HALF_LEN - ((pr - cmd.pickaxe.data.root_link_pos_w) * z).sum(-1)
  return (s - target).abs()


def _handle_frame(cmd: PickaxeMotionCommand) -> tuple[torch.Tensor, torch.Tensor]:
  """Handle center (N, 3) and unit axis z (N, 3), z towards the knob (right-hand) end."""
  n = cmd.num_envs
  z_axis = torch.tensor([0.0, 0.0, 1.0], device=cmd.device).expand(n, 3)
  return cmd.pickaxe.data.root_link_pos_w, quat_apply(
    cmd.pickaxe.data.root_link_quat_w, z_axis
  )


def body_ref_rms_error(
  env: ManagerBasedRlEnv, command_name: str, body_names: tuple[str, ...], kind: str
) -> torch.Tensor:
  """RMS tracking error over `body_names` (motion command bodies): kind "pos" = position
  error (m, anchor-relative as motion_body_pos), "ori" = orientation error (rad)."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  idx = [i for i, n in enumerate(cmd.cfg.body_names) if n in body_names]
  if kind == "pos":
    e = (
      (cmd.body_pos_relative_w[:, idx] - cmd.robot_body_pos_w[:, idx]).square().sum(-1)
    )
  else:
    e = quat_error_magnitude(
      cmd.body_quat_relative_w[:, idx], cmd.robot_body_quat_w[:, idx]
    )
    e = e.square()
  return e.mean(-1).sqrt()


def _pickaxe_apex(cmd: PickaxeMotionCommand, frame_start: int, frame_end: int):
  """Once per env step: running max of the pickaxe head height (m) within reference
  frames frame_start..frame_end. Returns (N,) the max at frame_end (the swing's apex),
  NaN on all other steps."""
  step = cmd._env.common_step_counter
  if cmd._apex_step != step:
    cmd._apex_step = step
    t = cmd.time_steps
    head, _ = cmd._point_state(cmd._head_local)
    inside = (t >= frame_start) & (t <= frame_end)
    cmd.apex_max = torch.where(
      inside,
      torch.maximum(cmd.apex_max, head[:, 2]),
      torch.full_like(cmd.apex_max, -1e9),
    )
    at_end = (t == frame_end) & (cmd.apex_max > -1e8)
    cmd.apex_out = torch.where(at_end, cmd.apex_max, float("nan"))
  return cmd.apex_out


def pickaxe_apex_below(
  env: ManagerBasedRlEnv,
  command_name: str,
  limit: float,
  frame_start: int,
  frame_end: int,
) -> torch.Tensor:
  """Once per swing, at frame_end: how far (m) the pickaxe head's highest point in
  frame_start..frame_end stayed below `limit`. 0 on all other steps."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  a = _pickaxe_apex(cmd, frame_start, frame_end)
  return torch.nan_to_num((limit - a).clamp(min=0.0), nan=0.0)


def pickaxe_apex_gain(
  env: ManagerBasedRlEnv,
  command_name: str,
  base: float,
  frame_start: int,
  frame_end: int,
) -> torch.Tensor:
  """Once per swing, at frame_end: how far (m) the pickaxe head's highest point in
  frame_start..frame_end rose above `base`, uncapped. 0 on all other steps."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  a = _pickaxe_apex(cmd, frame_start, frame_end)
  return torch.nan_to_num((a - base).clamp(min=0.0), nan=0.0)


def pickaxe_head_above(
  env: ManagerBasedRlEnv,
  command_name: str,
  limit: float,
  frame_start: int,
  frame_end: int,
) -> torch.Tensor:
  """In reference frames frame_start..frame_end: how far (m) the pickaxe head is above
  `limit`, uncapped. 0 below it and elsewhere."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  head, _ = cmd._point_state(cmd._head_local)
  return _in_frames(cmd, (head[:, 2] - limit).clamp(min=0.0), frame_start, frame_end)


def knob_end_above(
  env: ManagerBasedRlEnv,
  command_name: str,
  limit: float,
  frame_start: int,
  frame_end: int,
) -> torch.Tensor:
  """In reference frames frame_start..frame_end: how far (m) the handle's knob
  (right-hand) end is above `limit`, uncapped. 0 below it and elsewhere."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  c, z = _handle_frame(cmd)
  knob = c[:, 2] + PICKAXE_HANDLE_HALF_LEN * z[:, 2]
  return _in_frames(cmd, (knob - limit).clamp(min=0.0), frame_start, frame_end)


def scaled_in_frames(
  env: ManagerBasedRlEnv,
  command_name: str,
  func: Callable[..., torch.Tensor],
  func_params: dict,
  scale: float,
  frame_start: int,
  frame_end: int,
) -> torch.Tensor:
  """func(env, **func_params), times `scale` in reference frames frame_start..frame_end."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  r = func(env, **func_params)
  inside = _in_frames(cmd, torch.ones_like(r), frame_start, frame_end) > 0
  return torch.where(inside, r * scale, r)


def _left_grip_s(cmd: PickaxeMotionCommand):
  """Left grip center: (N,) position along the handle axis from its center (m, -H =
  head end, +H = knob end), (N,) distance from the axis; (N,) same position of the
  right grip center."""
  c, z = _handle_frame(cmd)
  pos, quat = cmd.robot.data.body_link_pos_w, cmd.robot.data.body_link_quat_w
  n = cmd.num_envs
  pl = pos[:, cmd._lid] + quat_apply(quat[:, cmd._lid], cmd._grip_l.expand(n, 3))
  pr = pos[:, cmd._rid] + quat_apply(quat[:, cmd._rid], cmd._grip_r.expand(n, 3))
  sl = ((pl - c) * z).sum(-1)
  sr = ((pr - c) * z).sum(-1)
  dl = (pl - (c + sl[:, None] * z)).norm(dim=-1)
  return sl, dl, sr


def left_grip_along_handle(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
  threshold: float,
  frame_start: int,
  frame_end: int,
  head_end_offset: float | None = None,
  right_offset: float | None = None,
) -> torch.Tensor:
  """In reference frames frame_start..frame_end, while the left grip center is within
  `threshold` (m) of the handle axis: exp(-(s - target)^2/std^2), s = left grip center
  along the handle. target = head_end_offset (m) from the head end, or right_offset (m)
  from the right grip center towards the head. 0 otherwise."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  sl, dl, sr = _left_grip_s(cmd)
  if head_end_offset is not None:
    target = torch.full_like(sl, -PICKAXE_HANDLE_HALF_LEN + head_end_offset)
  else:
    assert right_offset is not None
    target = sr - right_offset
  r = torch.exp(-(sl - target).square() / std**2)
  return _in_frames(cmd, torch.where(dl < threshold, r, 0.0), frame_start, frame_end)


def left_grip_ramp(
  env: ManagerBasedRlEnv,
  command_name: str,
  target: float,
  width: float,
  threshold: float,
  frame_start: int,
  frame_end: int,
) -> torch.Tensor:
  """In reference frames frame_start..frame_end, while the left grip center is within
  `threshold` (m) of the handle axis: max(0, 1 - |s - target| / width), s = left grip
  center along the handle from its center (m, -H = head end, +H = knob end). Linear,
  so it still points the way at large distances. 0 otherwise."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  sl, dl, _ = _left_grip_s(cmd)
  r = (1.0 - (sl - target).abs() / width).clamp(min=0.0)
  return _in_frames(cmd, torch.where(dl < threshold, r, 0.0), frame_start, frame_end)


def left_grip_past(
  env: ManagerBasedRlEnv,
  command_name: str,
  limit: float,
  frame_start: int,
  frame_end: int,
) -> torch.Tensor:
  """In reference frames frame_start..frame_end: max(0, limit - s) (m), s = left grip
  center along the handle from its center (-H = head end): how far the left hand went
  past `limit` towards the head. 0 otherwise."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  sl, _, _ = _left_grip_s(cmd)
  return _in_frames(cmd, (limit - sl).clamp(min=0.0), frame_start, frame_end)


def pick_plane_slip(
  env: ManagerBasedRlEnv, command_name: str, min_down_speed: float
) -> torch.Tensor:
  """While the head falls faster than `min_down_speed` (m/s): angle (rad) between the
  head velocity and the pickaxe's own plane (handle axis z + spike x), i.e. asin of the
  velocity component along the pickaxe's local y. 0 = moving edge-on. 0 otherwise."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  _, head_vel = cmd._point_state(cmd._head_local)
  y_axis = torch.tensor([0.0, 1.0, 0.0], device=cmd.device).expand(cmd.num_envs, 3)
  normal = quat_apply(cmd.pickaxe.data.root_link_quat_w, y_axis)
  s = (normal * head_vel).sum(-1).abs() / head_vel.norm(dim=-1).clamp(min=1e-6)
  ang = torch.asin(s.clamp(max=1.0))
  return torch.where(head_vel[:, 2] < -min_down_speed, ang, 0.0)


def robot_head_above(
  env: ManagerBasedRlEnv,
  command_name: str,
  limit: float,
  frame_start: int,
  frame_end: int,
) -> torch.Tensor:
  """In reference frames frame_start..frame_end: how far (m) the robot head (center of
  head_collision) is above `limit`. 0 below it and elsewhere."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  q = cmd.robot.data.body_link_quat_w[:, cmd._torso]
  head = cmd.robot.data.body_link_pos_w[:, cmd._torso] + quat_apply(
    q, cmd._robot_head_local.expand(cmd.num_envs, 3)
  )
  return _in_frames(cmd, (head[:, 2] - limit).clamp(min=0.0), frame_start, frame_end)


def wrist_distance(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Distance between the two wrist_yaw_link origins (m)."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  pos = cmd.robot.data.body_link_pos_w
  return (pos[:, cmd._lid] - pos[:, cmd._rid]).norm(dim=-1)


def joint_angle_excess(
  env: ManagerBasedRlEnv,
  command_name: str,
  joint_names: tuple[str, ...],
  limit_deg: float,
) -> torch.Tensor:
  """Sum over the joints of (|q| - limit)^2 (rad^2), 0 while |q| <= limit."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  idx = [cmd.robot.joint_names.index(n) for n in joint_names]
  q = cmd.robot.data.joint_pos[:, idx]
  return (q.abs() - math.radians(limit_deg)).clamp(min=0.0).square().sum(-1)


def joint_ref_excess(
  env: ManagerBasedRlEnv,
  command_name: str,
  joint_names: tuple[str, ...],
  limit_deg: float,
) -> torch.Tensor:
  """Sum over the joints of (|q - q_ref| - limit)^2 (rad^2), q_ref = reference motion."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  idx = [cmd.robot.joint_names.index(n) for n in joint_names]
  err = cmd.robot.data.joint_pos[:, idx] - cmd.joint_pos[:, idx]
  return (err.abs() - math.radians(limit_deg)).clamp(min=0.0).square().sum(-1)


def body_pelvis_x_target(
  env: ManagerBasedRlEnv,
  command_name: str,
  body_name: str,
  frame: int,
  window: int,
  target: float,
  std: float,
) -> torch.Tensor:
  """Within +-window reference frames of `frame` (cyclic): exp(-(x - target)^2/std^2),
  x = forward offset (m) of the body from the pelvis in the pelvis frame."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  total = cmd.motion.time_step_total
  dt = (cmd.time_steps - frame).abs()
  dt = torch.minimum(dt, total - dt)
  b = cmd.robot.body_names.index(body_name)
  p = cmd.robot.body_names.index("pelvis")
  pos = cmd.robot.data.body_link_pos_w
  x = quat_apply_inverse(cmd.robot.data.body_link_quat_w[:, p], pos[:, b] - pos[:, p])[
    :, 0
  ]
  return torch.where(dt <= window, torch.exp(-(x - target).square() / std**2), 0.0)


def _body_ref_dist(
  env: ManagerBasedRlEnv, command_name: str, body_name: str
) -> torch.Tensor:
  """World distance (m) between a robot body and the same body in the reference."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  b = cmd.robot.body_names.index(body_name)
  m = list(cmd.cfg.body_names).index(body_name)
  return (cmd.robot.data.body_link_pos_w[:, b] - cmd.body_pos_w[:, m]).norm(dim=-1)


def body_ref_pos_exp(
  env: ManagerBasedRlEnv, command_name: str, body_name: str, std: float
) -> torch.Tensor:
  """exp(-d^2/std^2), d = body's world distance from the reference (m)."""
  return torch.exp(-_body_ref_dist(env, command_name, body_name).square() / std**2)


def body_ref_pos_excess(
  env: ManagerBasedRlEnv, command_name: str, body_name: str, limit: float
) -> torch.Tensor:
  """max(d - limit, 0) (m), d = body's world distance from the reference."""
  return (_body_ref_dist(env, command_name, body_name) - limit).clamp(min=0.0)


def wrist_distance_target(
  env: ManagerBasedRlEnv,
  command_name: str,
  frame: int,
  window: int,
  target: float,
  std: float,
  closer_ok: bool = False,
) -> torch.Tensor:
  """exp(-(d - target)^2/std^2) in the reference frames within `window` of `frame`
  (cyclic), d = wrist distance (m); 0 elsewhere. With `closer_ok`, d <= target gives
  the full 1.0 (closer is never worse)."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  total = cmd.motion.time_step_total
  dt = (cmd.time_steps - frame).abs()
  dt = torch.minimum(dt, total - dt)  # cyclic motion
  err = wrist_distance(env, command_name) - target
  if closer_ok:
    err = err.clamp(min=0.0)
  return torch.where(dt <= window, torch.exp(-err.square() / std**2), 0.0)


def contact_found(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """1 while the contact sensor reports a contact on any of its primaries."""
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  return (sensor.data.found > 0).flatten(1).any(-1).float()


def contact_found_in_frames(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str,
  frame_start: int,
  frame_end: int,
) -> torch.Tensor:
  """contact_found, only in reference frames frame_start..frame_end (see _in_frames)."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  return _in_frames(cmd, contact_found(env, sensor_name), frame_start, frame_end)


def _rknee_pelvis_x_err(cmd: PickaxeMotionCommand, target: float) -> torch.Tensor:
  """(N,) (right-knee world X - pelvis world X) - target (m)."""
  pos = cmd.robot.data.body_link_pos_w
  return pos[:, cmd._rknee, 0] - pos[:, cmd._pelvis, 0] - target


def pickaxe_rknee_pelvis_x_off(
  env: ManagerBasedRlEnv, command_name: str, target: float, margin: float
) -> torch.Tensor:
  """Every step: metres the right-knee vs. pelvis world-X gap is off `target`,
  beyond `margin`."""
  cmd = env.command_manager.get_term(command_name)
  return (_rknee_pelvis_x_err(cmd, target).abs() - margin).clamp(min=0.0)


def pickaxe_rknee_pelvis_x_exp(
  env: ManagerBasedRlEnv, command_name: str, target: float, std: float
) -> torch.Tensor:
  """Every step: exp(-e^2/std^2), e = right-knee vs. pelvis world-X gap - target."""
  cmd = env.command_manager.get_term(command_name)
  return torch.exp(-_rknee_pelvis_x_err(cmd, target).square() / std**2)


def handle_bottom_in_frames(
  env: ManagerBasedRlEnv, command_name: str, frame: int, window: int
) -> torch.Tensor:
  """Height (m, world z) of the handle's lower axis end (the pickaxe's bottom) within
  +-window reference frames of `frame`; 0 elsewhere."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  q = cmd.pickaxe.data.root_link_quat_w
  c = cmd.pickaxe.data.root_link_pos_w
  low = (
    torch.stack(
      [
        (c + quat_apply(q, e.expand(cmd.num_envs, 3)))[:, 2]
        for e in cmd._handle_ends_local
      ],
      -1,
    )
    .min(-1)
    .values
  )
  return torch.where(_frame_window(cmd, frame, window), low, 0.0)


HEAD_CENTER_TORSO = (0.0, 0.0, 0.43)  # head_collision sphere (r 6 cm) in torso_link

HEAD_RADIUS = 0.06


def _rel_head_torso(cmd: PickaxeMotionCommand, p: torch.Tensor) -> torch.Tensor:
  """(N, 3) world point `p` relative to the robot head centre, in the torso_link
  frame (x forward, y left, z up)."""
  t = list(cmd.robot.body_names).index("torso_link")
  tq = cmd.robot.data.body_link_quat_w[:, t]
  tp = cmd.robot.data.body_link_pos_w[:, t]
  hc = tp + quat_apply(
    tq, torch.tensor(HEAD_CENTER_TORSO, device=cmd.device).expand_as(tp)
  )
  return quat_apply_inverse(tq, p - hc)


def pickaxe_head_side_of_head(
  env: ManagerBasedRlEnv, command_name: str, frame_start: int, frame_end: int
) -> torch.Tensor:
  """Reference frames frame_start..frame_end: |sideways offset| (m) of the pickaxe
  head from the robot head centre (torso frame y)."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  head, _ = cmd._point_state(cmd._head_local)
  return _in_frames(cmd, _rel_head_torso(cmd, head)[:, 1].abs(), frame_start, frame_end)


def _handle_ends_w(cmd: PickaxeMotionCommand) -> torch.Tensor:
  """(N, 2, 3) world positions of both handle axis ends."""
  q = cmd.pickaxe.data.root_link_quat_w
  c = cmd.pickaxe.data.root_link_pos_w
  return torch.stack(
    [c + quat_apply(q, e.expand(cmd.num_envs, 3)) for e in cmd._handle_ends_local], 1
  )


def handle_ends_arrow_off(
  env: ManagerBasedRlEnv,
  command_name: str,
  margin: float,
  frame_start: int,
  frame_end: int,
) -> torch.Tensor:
  """Reference frames frame_start..frame_end: sum over both handle ends of
  (|dx| - margin)+ (m), dx = distance off the arrow line."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  dx = _handle_ends_w(cmd)[..., 0] - cmd.xline_origin_xy()[:, None, 0]
  r = (dx.abs() - margin).clamp(min=0.0).sum(-1)
  return _in_frames(cmd, r, frame_start, frame_end)


def handle_ends_arrow_exp(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
  frame_start: int,
  frame_end: int,
) -> torch.Tensor:
  """Reference frames frame_start..frame_end: mean over both handle ends of
  exp(-dx^2/std^2), dx = distance off the arrow line."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  dx = _handle_ends_w(cmd)[..., 0] - cmd.xline_origin_xy()[:, None, 0]
  r = torch.exp(-(dx**2) / std**2).mean(-1)
  return _in_frames(cmd, r, frame_start, frame_end)


def _wrists_dy(cmd: PickaxeMotionCommand) -> torch.Tensor:
  """(N, 2) |dy| (m) of the left and right wrist from the arrow's X axis."""
  y = cmd.robot.data.body_link_pos_w[:, [cmd._lid, cmd._rid], 1]
  return (y - cmd.xline_origin_xy()[:, None, 1]).abs()


def wrists_xaxis_off(
  env: ManagerBasedRlEnv,
  command_name: str,
  margin: float,
  frame_start: int,
  frame_end: int,
) -> torch.Tensor:
  """Reference frames frame_start..frame_end: sum over both wrists of
  (|dy| - margin)+ (m), dy = distance from the arrow's X axis."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  r = (_wrists_dy(cmd) - margin).clamp(min=0.0).sum(-1)
  return _in_frames(cmd, r, frame_start, frame_end)


def wrists_xaxis_exp(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
  frame_start: int,
  frame_end: int,
) -> torch.Tensor:
  """Reference frames frame_start..frame_end: mean over both wrists of
  exp(-dy^2/std^2), dy = distance from the arrow's X axis."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  r = torch.exp(-(_wrists_dy(cmd) ** 2) / std**2).mean(-1)
  return _in_frames(cmd, r, frame_start, frame_end)


def wrists_xaxis_beyond_rknee(
  env: ManagerBasedRlEnv, command_name: str, frame_start: int, frame_end: int
) -> torch.Tensor:
  """Reference frames frame_start..frame_end: sum over both wrists of
  (|dy wrist| - |dy right knee|)+ (m): how much further from the arrow's X axis the
  wrist is than the right knee."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  ky = (
    cmd.robot.data.body_link_pos_w[:, cmd._rknee, 1] - cmd.xline_origin_xy()[:, 1]
  ).abs()
  r = (_wrists_dy(cmd) - ky[:, None]).clamp(min=0.0).sum(-1)
  return _in_frames(cmd, r, frame_start, frame_end)


def rwrist_outside_rknee_x(
  env: ManagerBasedRlEnv,
  command_name: str,
  frame_start: int,
  frame_end: int,
  inside: float = 0.0,
) -> torch.Tensor:
  """Reference frames frame_start..frame_end: (x right wrist - x right knee + inside)+
  (m), world X (across the RotY arrow, +X = the robot's right): how far the right wrist
  is short of `inside` metres inside (towards -X of) the right knee."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  pos = cmd.robot.data.body_link_pos_w
  r = (pos[:, cmd._rid, 0] - pos[:, cmd._rknee, 0] + inside).clamp(min=0.0)
  return _in_frames(cmd, r, frame_start, frame_end)


def _strike_tip_ahead_pelvis_err(
  env: ManagerBasedRlEnv,
  command_name: str,
  sensor_name: str,
  min_free_steps: int,
  target: float,
):
  """(cmd, e): e (N,) = pick tip minus pelvis along world +Y at the strike, minus
  `target` (m)."""
  cmd = _strike_cmd(env, command_name, sensor_name, min_free_steps)
  py = cmd.robot.data.body_link_pos_w[:, cmd._pelvis, 1] - cmd.xline_origin_xy()[:, 1]
  return cmd, cmd.strike_tip_dxy[:, 1] - py - target


def strike_tip_ahead_pelvis_exp(
  env: ManagerBasedRlEnv,
  command_name: str,
  sensor_name: str,
  min_free_steps: int,
  target: float,
  std: float,
  frame_start: int | None = None,
  frame_end: int | None = None,
) -> torch.Tensor:
  """At a strike: exp(-e^2/std^2), e = (pick tip - pelvis) along world +Y (the RotY
  arrow) minus `target` (m). Per strike."""
  cmd, e = _strike_tip_ahead_pelvis_err(
    env, command_name, sensor_name, min_free_steps, target
  )
  r = torch.where(cmd.strike, torch.exp(-e.square() / std**2), 0.0) / env.step_dt
  return _in_frames(cmd, r, frame_start, frame_end)


def strike_tip_short_of_target(
  env: ManagerBasedRlEnv,
  command_name: str,
  sensor_name: str,
  min_free_steps: int,
  target: float,
  margin: float,
  frame_start: int | None = None,
  frame_end: int | None = None,
) -> torch.Tensor:
  """At a strike: (-e - margin)+ (m), how far the pick tip lands short of `target`
  ahead of the pelvis along world +Y. Per strike."""
  cmd, e = _strike_tip_ahead_pelvis_err(
    env, command_name, sensor_name, min_free_steps, target
  )
  r = torch.where(cmd.strike, (-e - margin).clamp(min=0.0), 0.0) / env.step_dt
  return _in_frames(cmd, r, frame_start, frame_end)


def joint_ref_excess_in_frames(
  env: ManagerBasedRlEnv,
  command_name: str,
  joint_names: tuple[str, ...],
  limit_deg: float,
  frame_start: int,
  frame_end: int,
) -> torch.Tensor:
  """joint_ref_excess in reference frames frame_start..frame_end, 0 elsewhere."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  r = joint_ref_excess(env, command_name, joint_names, limit_deg)
  return _in_frames(cmd, r, frame_start, frame_end)


def body_ori_excess_in_frames(
  env: ManagerBasedRlEnv,
  command_name: str,
  body_names: tuple[str, ...],
  limit_deg: float,
  frame_start: int,
  frame_end: int,
) -> torch.Tensor:
  """sum_b max(0, e_b - limit)^2 (rad^2), e_b = orientation error (rad) of motion
  command body b vs the reference (anchor-relative, as motion_body_ori), in reference
  frames frame_start..frame_end, 0 elsewhere."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  idx = [i for i, n in enumerate(cmd.cfg.body_names) if n in body_names]
  assert len(idx) == len(body_names), body_names
  e = quat_error_magnitude(
    cmd.body_quat_relative_w[:, idx], cmd.robot_body_quat_w[:, idx]
  )
  r = (e - math.radians(limit_deg)).clamp(min=0.0).square().sum(-1)
  return _in_frames(cmd, r, frame_start, frame_end)


def action_rate_l2_joints(
  env: ManagerBasedRlEnv, action_name: str, joint_regex: str
) -> torch.Tensor:
  """action_rate_l2 over the action entries of term `action_name` whose target joint
  name fully matches `joint_regex` (raw policy output, as action_rate_l2)."""
  term = env.action_manager.get_term(action_name)
  names = term.target_names
  assert env.action_manager.action.shape[1] == len(names), "single action term only"
  idx = [i for i, n in enumerate(names) if re.fullmatch(joint_regex, n)]
  d = env.action_manager.action[:, idx] - env.action_manager.prev_action[:, idx]
  return d.square().sum(-1)


def _cmd_body(cmd: PickaxeMotionCommand, body_name: str) -> int:
  return list(cmd.cfg.body_names).index(body_name)


def feet_speed_l2(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Every step: sum over both ankles of the squared horizontal linear speed (m/s)."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  v = cmd.robot.data.body_link_lin_vel_w[:, [cmd._lankle, cmd._rankle], :2]
  return v.square().sum((-1, -2))


def _ref_world(cmd: PickaxeMotionCommand, frame: int | None):
  """Reference body positions (N, B, 3, world) and quats (N, B, 4) at `frame` (None:
  the current reference frame)."""
  if frame is None:
    return cmd.body_pos_w, cmd.body_quat_w
  off = cmd._env.scene.env_origins[:, None, :]
  pos = cmd.motion.body_pos_w[frame][None] + off
  quat = cmd.motion.body_quat_w[frame][None].expand(cmd.num_envs, -1, -1)
  return pos, quat


def _no_twist_quat(z: torch.Tensor) -> torch.Tensor:
  """Pickaxe quat with handle axis z (N, 3) and y = world +X projected off z."""
  xw = torch.zeros_like(z)
  xw[:, 0] = 1.0
  y = xw - (xw * z).sum(-1, keepdim=True) * z
  y = y / y.norm(dim=-1, keepdim=True).clamp(min=1e-6)
  x = torch.cross(y, z, dim=-1)
  return quat_from_matrix(torch.stack([x, y, z], dim=-1))


def _ref_pickaxe(cmd: PickaxeMotionCommand, frame: int | None):
  """Reference pickaxe pose at `frame` (placed from the reference wrists) and the
  reference left / right grip positions s along its handle."""
  pos, quat = _ref_world(cmd, frame)
  names = list(cmd.cfg.body_names)
  li, ri = names.index("left_wrist_yaw_link"), names.index("right_wrist_yaw_link")
  c, q = cmd.pickaxe_pose_from_wrists(pos[:, li], quat[:, li], pos[:, ri], quat[:, ri])
  n = cmd.num_envs
  z = quat_apply(q, torch.tensor([0.0, 0.0, 1.0], device=cmd.device).expand(n, 3))
  if cmd.cfg.ref_pickaxe_no_twist:
    q = _no_twist_quat(z)
  pl = pos[:, li] + quat_apply(quat[:, li], cmd._grip_l.expand(n, 3))
  pr = pos[:, ri] + quat_apply(quat[:, ri], cmd._grip_r.expand(n, 3))
  return c, q, ((pl - c) * z).sum(-1), ((pr - c) * z).sum(-1)


def loop_close_exp(
  env: ManagerBasedRlEnv, command_name: str, frame: int, part: str, std: float
) -> torch.Tensor:
  """At the loop end only (else 0): exp(-e^2/std^2) vs the reference at `frame`.
  part: "body_pos" (mean squared world distance over the command bodies, m),
  "body_ori" (mean squared orientation error, rad), "joint" (mean squared joint
  error, rad), "pickaxe_pos" (m), "pickaxe_ori" (rad), "grips" (sum of squared
  left / right grip s errors, m)."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  done = _loop_done(env, cmd, frame)
  if part in ("body_pos", "body_ori"):
    pos, quat = _ref_world(cmd, frame)
    if part == "body_pos":
      e2 = (cmd.robot_body_pos_w - pos).square().sum(-1).mean(-1)
    else:
      e2 = quat_error_magnitude(cmd.robot_body_quat_w, quat).square().mean(-1)
  elif part == "joint":
    q_ref = cmd.motion.joint_pos[frame][None]
    e2 = (cmd.robot.data.joint_pos - q_ref).square().mean(-1)
  else:
    c, q, sl_ref, sr_ref = _ref_pickaxe(cmd, frame)
    if part == "pickaxe_pos":
      e2 = (cmd.pickaxe.data.root_link_pos_w - c).square().sum(-1)
    elif part == "pickaxe_ori":
      e2 = quat_error_magnitude(cmd.pickaxe.data.root_link_quat_w, q).square()
    else:
      assert part == "grips", part
      sl, _, sr = _left_grip_s(cmd)
      e2 = (sl - sl_ref).square() + (sr - sr_ref).square()
  return torch.exp(-e2 / std**2) * done.float()


def body_world_pos_exp(
  env: ManagerBasedRlEnv, command_name: str, body_names: tuple[str, ...], std: float
) -> torch.Tensor:
  """Every step: exp(-mean_b |p_b - p_ref_b|^2 / std^2), world positions (m)."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  idx = [_cmd_body(cmd, b) for b in body_names]
  e2 = (cmd.robot_body_pos_w[:, idx] - cmd.body_pos_w[:, idx]).square().sum(-1)
  return torch.exp(-e2.mean(-1) / std**2)


def body_world_ori_exp(
  env: ManagerBasedRlEnv, command_name: str, body_names: tuple[str, ...], std: float
) -> torch.Tensor:
  """Every step: exp(-mean_b err_b^2 / std^2), err = world orientation error (rad)."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  idx = [_cmd_body(cmd, b) for b in body_names]
  e = quat_error_magnitude(cmd.robot_body_quat_w[:, idx], cmd.body_quat_w[:, idx])
  return torch.exp(-e.square().mean(-1) / std**2)


def pickaxe_world_ori_exp(
  env: ManagerBasedRlEnv, command_name: str, std: float
) -> torch.Tensor:
  """Every step: exp(-err^2/std^2), err = pickaxe world orientation vs the reference
  pickaxe (placed from the reference wrists at the current frame), rad."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  _, q, _, _ = _ref_pickaxe(cmd, None)
  e = quat_error_magnitude(cmd.pickaxe.data.root_link_quat_w, q)
  return torch.exp(-e.square() / std**2)


def body_ang_acc_l2(
  env: ManagerBasedRlEnv,
  command_name: str,
  body_names: tuple[str, ...],
  frame_start: int | None = None,
  frame_end: int | None = None,
) -> torch.Tensor:
  """Every step: sum over the bodies of |w_t - w_{t-1}|^2, w = world angular velocity
  (rad/s), i.e. rotation jitter (aimed at a tremble of the pelvis and torso). 0 on
  the first step after a reset. Optionally only in reference frames
  frame_start..frame_end. The previous velocity is kept per body set, so several
  terms can use this function."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  idx = [cmd.robot.find_bodies(b)[0][0] for b in body_names]
  w = cmd.robot.data.body_link_ang_vel_w[:, idx]
  store = cmd.__dict__.setdefault("_ang_acc_prev_by", {})
  prev = store.get(tuple(body_names))
  store[tuple(body_names)] = w.clone()
  if prev is None or prev.shape != w.shape:
    return torch.zeros(env.num_envs, device=env.device)
  fresh = (env.episode_length_buf <= 1).float()
  r = (w - prev).square().sum((-1, -2)) * (1.0 - fresh)
  return _in_frames(cmd, r, frame_start, frame_end)


def _iron_ends_w(cmd: PickaxeMotionCommand) -> torch.Tensor:
  """(N, 2, 3) world positions of the iron's two ends: pick tip, chisel end."""
  q = cmd.pickaxe.data.root_link_quat_w
  c = cmd.pickaxe.data.root_link_pos_w
  ends = (cmd._tip_local, torch.tensor([-0.15, 0.0, -_H + 0.025], device=cmd.device))
  return torch.stack([c + quat_apply(q, e.expand(cmd.num_envs, 3)) for e in ends], 1)


def iron_ends_behind_head(
  env: ManagerBasedRlEnv, command_name: str, frame_start: int, frame_end: int
) -> torch.Tensor:
  """Reference frames frame_start..frame_end: sum over both iron ends (pick tip,
  chisel end) of how far (m) each is behind the back of the robot head (torso frame
  x = -HEAD_RADIUS from the head centre); signed, negative in front: the further
  behind the head at the top of the swing, the better."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  ends = _iron_ends_w(cmd)
  x = torch.stack([_rel_head_torso(cmd, ends[:, i])[:, 0] for i in range(2)], -1)
  return _in_frames(cmd, -(x + HEAD_RADIUS).sum(-1), frame_start, frame_end)


def iron_tip_above_chisel(
  env: ManagerBasedRlEnv,
  command_name: str,
  frame_start: int,
  frame_end: int,
  max_dz: float,
) -> torch.Tensor:
  """Reference frames frame_start..frame_end: world height (m) of the pick tip above
  the chisel end, capped at max_dz, negative when lower (at the top of the swing the
  pick should point up)."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  z = _iron_ends_w(cmd)[..., 2]
  return _in_frames(cmd, (z[:, 0] - z[:, 1]).clamp(max=max_dz), frame_start, frame_end)


def joint_vel_reversal(
  env: ManagerBasedRlEnv, command_name: str, joint_names: tuple[str, ...]
) -> torch.Tensor:
  """Every step: sum over the joints of max(0, -a_t * a_{t-1}), a = per-step joint
  velocity change (rad/s): only back-and-forth (oscillating) acceleration counts, a
  smooth one-way acceleration (e.g. the left hand sliding along the handle) costs
  nothing, so the left elbow stops flailing while the left hand can still slide.
  0 for two steps after a reset. State kept per joint set."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  ids = [list(cmd.robot.joint_names).index(n) for n in joint_names]
  v = cmd.robot.data.joint_vel[:, ids]
  store = cmd.__dict__.setdefault("_joint_rev_prev_by", {})
  prev_v, prev_a = store.get(tuple(joint_names), (None, None))
  zero = torch.zeros(env.num_envs, device=env.device)
  if prev_v is None or prev_v.shape != v.shape:
    store[tuple(joint_names)] = (v.clone(), torch.zeros_like(v))
    return zero
  a = v - prev_v
  store[tuple(joint_names)] = (v.clone(), a.clone())
  valid = (env.episode_length_buf > 2).float()
  return (-(a * prev_a)).clamp(min=0.0).sum(-1) * valid


def pickaxe_center_below(
  env: ManagerBasedRlEnv,
  command_name: str,
  limit: float,
  frame_start: int,
  frame_end: int,
) -> torch.Tensor:
  """Reference frames frame_start..frame_end: metres the pickaxe centre (handle
  midpoint, body origin) is below `limit` (world z), 0 above (raises the swing
  apex)."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  z = cmd.pickaxe.data.root_link_pos_w[:, 2]
  return _in_frames(cmd, (limit - z).clamp(min=0.0), frame_start, frame_end)


def joint_vel_ref_exp(
  env: ManagerBasedRlEnv, command_name: str, joint_names: tuple[str, ...], std: float
) -> torch.Tensor:
  """Every step: exp(-sum_j (qdot_j - qdot_ref_j)^2 / std^2) (rad/s): rewards as few
  motor rotations as possible beyond those of the reference motion (used on the left
  arm to keep the elbow steady)."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  ids = [list(cmd.robot.joint_names).index(n) for n in joint_names]
  e2 = (cmd.robot.data.joint_vel[:, ids] - cmd.joint_vel[:, ids]).square().sum(-1)
  return torch.exp(-e2 / std**2)


def pickaxe_strike_speed_clean(
  env: ManagerBasedRlEnv,
  command_name: str,
  sensor_name: str,
  other_sensor_name: str,
  min_free_steps: int,
  max_speed: float,
  frame_start: int | None = None,
  frame_end: int | None = None,
) -> torch.Tensor:
  """pickaxe_strike_speed, but 0 for a strike if any other pickaxe part (handle, knob,
  eye, chisel) touched the ground while the pick was off it before this strike, or
  touches it at the strike step, so a handle-first hit earns nothing."""
  cmd = _strike_cmd(env, command_name, sensor_name, min_free_steps)
  pick: ContactSensor = env.scene[sensor_name]
  assert pick.data.found is not None
  pick_now = (pick.data.found > 0).flatten(1).any(-1)
  other = contact_found(env, other_sensor_name) > 0
  flag = cmd.__dict__.get("_other_touched")
  if flag is None or flag.shape != other.shape:
    flag = torch.zeros_like(other)
  flag = flag & (env.episode_length_buf > 1)
  dirty = flag | other
  r = cmd.strike_speed.clamp(max=max_speed) / env.step_dt * (~dirty).float()
  cmd.__dict__["_other_touched"] = torch.where(pick_now, False, flag | other)
  return _in_frames(cmd, r, frame_start, frame_end)


def pickaxe_ref_pos_exp(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
  frame_start: int,
  frame_end: int,
) -> torch.Tensor:
  """Reference frames frame_start..frame_end: exp(-d^2/std^2), d = world distance (m)
  of the pickaxe centre (handle midpoint) from the reference pickaxe centre (placed
  from the reference wrists); places the pickaxe over the head more accurately."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  c, _, _, _ = _ref_pickaxe(cmd, None)
  d2 = (cmd.pickaxe.data.root_link_pos_w - c).square().sum(-1)
  return _in_frames(cmd, torch.exp(-d2 / std**2), frame_start, frame_end)


def pickaxe_in_hand_exp(
  env: ManagerBasedRlEnv, command_name: str, std: float
) -> torch.Tensor:
  """Every step: exp(-a^2/std^2), a = angle (rad) between the pickaxe orientation
  relative to the right wrist now and at the episode start. A pickaxe that turns in
  the hands ends up hitting with the handle."""
  cmd: PickaxeMotionCommand = env.command_manager.get_term(command_name)
  q_rel = quat_mul(
    quat_conjugate(cmd.robot.data.body_link_quat_w[:, cmd._rid]),
    cmd.pickaxe.data.root_link_quat_w,
  )
  q0 = cmd.__dict__.get("_in_hand_q0")
  fresh = env.episode_length_buf <= 1
  if q0 is None or q0.shape != q_rel.shape:
    q0 = q_rel.clone()
  q0 = torch.where(fresh[:, None], q_rel, q0)
  cmd.__dict__["_in_hand_q0"] = q0
  a = quat_error_magnitude(q_rel, q0)
  return torch.exp(-a.square() / std**2)
