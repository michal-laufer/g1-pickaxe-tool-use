"""Motion command for the pickaxe task.

Extends mjlab's MotionCommand with a cyclic reference, the pickaxe placement at
every reset and the per-step state the rewards read (strikes, swing apex, loop
closure, grip positions along the handle)."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.entity import Entity
from mjlab.tasks.tracking.mdp.commands import MotionCommand, MotionCommandCfg
from mjlab.utils.lab_api.math import (
  quat_apply,
  quat_from_euler_xyz,
  quat_from_matrix,
  quat_mul,
  sample_uniform,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

from .pickaxe_asset import PICKAXE_HANDLE_HALF_LEN, PICKAXE_TRIM_L, PICKAXE_TRIM_R

_H = PICKAXE_HANDLE_HALF_LEN

# Grip cylinder centers in the *_wrist_yaw_link frame: palm offset
# (0.0415, +-0.003, 0) + solved grip center in the palm frame (0.0719, -+0.0376, 0).
GRIP_L = (0.0415 + 0.0719, 0.003 - 0.0376, 0.0)

GRIP_R = (0.0415 + 0.0719, -0.003 + 0.0376, 0.0)

# Pick direction in the left_wrist_yaw_link frame, measured at reference frame 53
# (pick pointing away from the robot), so the head sits in the hand the same way
# whatever frame an episode starts at.
HEAD_X_IN_LEFT_WRIST = (0.935, -0.292, -0.201)

# Extra roll of the head about the handle axis applied on top of HEAD_X_IN_LEFT_WRIST
# (degrees, right-handed about the left->right grip direction).
# -45 came from a sweep over the roll angle (best share of strikes in front of the
# robot x pick verticality). MJLAB_PICKAXE_ROLL overrides it, e.g. for a preview.
HEAD_ROLL_DEG = float(os.environ.get("MJLAB_PICKAXE_ROLL", "-45.0"))


class CyclicMotionCommand(MotionCommand):
  """mjlab's MotionCommand with two additions this task needs.

  - ``sampling_mode="start"`` starts every episode at ``cfg.start_frame`` (upstream
    always uses frame 0).
  - ``cfg.cyclic``: the reference is one loopable cycle. After its last frame it
    continues from frame 0 instead of resampling, so the robot is never teleported
    at the wrap and the transition between cycles is trained.

  Both methods below are copies of the upstream ones (mjlab 033ae22) with only the
  marked lines changed.
  """

  cfg: CyclicMotionCommandCfg

  def _resample_command(self, env_ids: torch.Tensor):
    if self.cfg.sampling_mode == "start":
      self.time_steps[env_ids] = self.cfg.start_frame  # upstream: 0
    elif self.cfg.sampling_mode == "uniform":
      self._uniform_sampling(env_ids)
    else:
      assert self.cfg.sampling_mode == "adaptive"
      self._adaptive_sampling(env_ids)

    root_pos = self.body_pos_w[env_ids, 0].clone()
    root_ori = self.body_quat_w[env_ids, 0].clone()
    root_lin_vel = self.body_lin_vel_w[env_ids, 0].clone()
    root_ang_vel = self.body_ang_vel_w[env_ids, 0].clone()

    range_list = [
      self.cfg.pose_range.get(key, (0.0, 0.0))
      for key in ["x", "y", "z", "roll", "pitch", "yaw"]
    ]
    ranges = torch.tensor(range_list, device=self.device)
    rand_samples = sample_uniform(
      ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device
    )
    root_pos += rand_samples[:, 0:3]
    orientations_delta = quat_from_euler_xyz(
      rand_samples[:, 3], rand_samples[:, 4], rand_samples[:, 5]
    )
    root_ori = quat_mul(orientations_delta, root_ori)
    range_list = [
      self.cfg.velocity_range.get(key, (0.0, 0.0))
      for key in ["x", "y", "z", "roll", "pitch", "yaw"]
    ]
    ranges = torch.tensor(range_list, device=self.device)
    rand_samples = sample_uniform(
      ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device
    )
    root_lin_vel += rand_samples[:, :3]
    root_ang_vel += rand_samples[:, 3:]

    joint_pos = self.joint_pos[env_ids].clone()
    joint_vel = self.joint_vel[env_ids]

    joint_pos += sample_uniform(
      lower=self.cfg.joint_position_range[0],
      upper=self.cfg.joint_position_range[1],
      size=joint_pos.shape,
      device=joint_pos.device,  # type: ignore
    )

    self._write_reference_state_to_sim(
      env_ids,
      root_pos,
      root_ori,
      root_lin_vel,
      root_ang_vel,
      joint_pos,
      joint_vel,
    )
    self._pending_forward = True

  def _update_command(self, env_ids: torch.Tensor | None = None):
    if env_ids is None:
      self.time_steps += 1
    else:
      self.time_steps[env_ids] += 1
    if self.cfg.cyclic:
      # One loopable cycle: continue from frame 0 without teleporting the robot.
      self.time_steps %= self.motion.time_step_total
    else:
      wrap_ids = torch.where(self.time_steps >= self.motion.time_step_total)[0]
      if wrap_ids.numel() > 0:
        self._resample_command(wrap_ids)

    # _resample_command writes qpos/qvel but does not refresh derived
    # quantities; forward() so update_relative_body_poses reads the
    # post-teleport robot anchor instead of the stale pre-resample pose.
    # Covers both the wraparound above and a timer-expiry resample that ran
    # in compute before this call.
    if self._pending_forward:
      self._pending_forward = False
      self._env.sim.forward()

    self.update_relative_body_poses()

    # Fold failure counts into the EMA only on the per-step update so
    # manual resets do not decay it faster.
    if env_ids is None and self.cfg.sampling_mode == "adaptive":
      self.bin_failed_count = (
        self.cfg.adaptive_alpha * self._current_bin_failed
        + (1 - self.cfg.adaptive_alpha) * self.bin_failed_count
      )
      self._current_bin_failed.zero_()


@dataclass(kw_only=True)
class CyclicMotionCommandCfg(MotionCommandCfg):
  start_frame: int = 0
  """Frame used by sampling_mode="start"."""
  cyclic: bool = False
  """Loop the reference: after the last frame continue from frame 0."""

  def build(self, env: ManagerBasedRlEnv) -> CyclicMotionCommand:
    return CyclicMotionCommand(self, env)


class PickaxeMotionCommand(CyclicMotionCommand):
  cfg: PickaxeMotionCommandCfg

  def __init__(self, cfg: PickaxeMotionCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.pickaxe: Entity = env.scene[cfg.pickaxe_entity]
    self._lid = self.robot.find_bodies("left_wrist_yaw_link")[0][0]
    self._rid = self.robot.find_bodies("right_wrist_yaw_link")[0][0]
    self._grip_l = torch.tensor(GRIP_L, device=self.device)
    self._grip_r = torch.tensor(GRIP_R, device=self.device)
    hx = torch.tensor(HEAD_X_IN_LEFT_WRIST, device=self.device)
    self._head_x = hx / hx.norm()
    # Head (eye) center and pick tip in the pickaxe body frame (see PICKAXE_XML).
    self._head_local = torch.tensor([0.0, 0.0, -_H + 0.02], device=self.device)
    self._tip_local = torch.tensor([0.17 + 0.011, 0.0, -_H + 0.04], device=self.device)
    # Handle axis ends in the pickaxe body frame (head end, knob end).
    self._handle_ends_local = torch.tensor(
      [[0.0, 0.0, -_H], [0.0, 0.0, _H]], device=self.device
    )
    # Robot head: center of head_collision (torso_link frame, g1_dex3_grip.xml).
    self._torso = self.robot.find_bodies("torso_link")[0][0]
    self._robot_head_local = torch.tensor([0.0, 0.0, 0.43], device=self.device)
    # Consecutive env steps without pickaxe contact on both hands (pickaxe_hands_lost).
    self.no_contact_steps = torch.zeros(self.num_envs, device=self.device)
    # Consecutive env steps with a grip center off the handle axis (pickaxe_lost).
    self.off_steps = torch.zeros(self.num_envs, device=self.device)
    # Strike tracking (see update_strike): steps since the pick last touched the
    # ground, highest head point since the last strike, previous head vertical speed.
    self.pick_free_steps = torch.zeros(self.num_envs, device=self.device)
    self.head_peak = torch.zeros(self.num_envs, device=self.device)
    # Highest handle point (higher axis end) since the last strike (pickaxe_strike_height).
    self.handle_peak = torch.zeros(self.num_envs, device=self.device)
    self.head_vz_prev = torch.zeros(self.num_envs, device=self.device)
    self.tip_vz_prev = torch.zeros(self.num_envs, device=self.device)
    self.head_vz_valid = torch.zeros(
      self.num_envs, dtype=torch.bool, device=self.device
    )
    self.strike = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
    self.strike_peak = torch.zeros(self.num_envs, device=self.device)
    self.strike_speed = torch.zeros(self.num_envs, device=self.device)
    self.head_az = torch.zeros(self.num_envs, device=self.device)
    # Horizontal head-to-robot-head distance at the highest point since the last
    # strike, and the values latched at a strike.
    self.head_peak_dxy = torch.zeros(self.num_envs, device=self.device)
    self.strike_peak_dxy = torch.zeros(self.num_envs, device=self.device)
    # Same for the handle's higher end at the handle's highest point.
    self.handle_peak_dxy = torch.zeros(self.num_envs, device=self.device)
    self.strike_handle_dxy = torch.zeros(self.num_envs, device=self.device)
    self.strike_pick_down = torch.zeros(self.num_envs, device=self.device)
    # Vertical strike: handle in the robot's front-back vertical plane
    # and head falling straight down at the strike (strike_handle_sagittal / head_down).
    self._pelvis = self.robot.find_bodies("pelvis")[0][0]
    self.head_vel_prev = torch.zeros(self.num_envs, 3, device=self.device)
    self.strike_handle_sagittal = torch.zeros(self.num_envs, device=self.device)
    self.strike_head_down = torch.zeros(self.num_envs, device=self.device)
    # Same as angles (deg): handle out of that plane, head velocity from straight down.
    self.strike_side_deg = torch.zeros(self.num_envs, device=self.device)
    self.strike_head_deg = torch.zeros(self.num_envs, device=self.device)
    self._lankle = self.robot.find_bodies("left_ankle_roll_link")[0][0]
    self._rankle = self.robot.find_bodies("right_ankle_roll_link")[0][0]
    self._rknee = self.robot.find_bodies("right_knee_link")[0][0]
    self._strike_step = -1
    # Straight downswing (downswing_lateral_speed): latched horizontal swing direction.
    self.swing_dir = torch.zeros(self.num_envs, 2, device=self.device)
    self.swing_dir_set = torch.zeros(
      self.num_envs, dtype=torch.bool, device=self.device
    )
    # Pickaxe head apex (pickaxe_apex_*): running max of the head height in a reference
    # window, emitted once at the window's last frame.
    self.apex_max = torch.full((self.num_envs,), -1e9, device=self.device)
    self.apex_out = torch.full((self.num_envs,), float("nan"), device=self.device)
    self._apex_step = -1
    self.strike_tip_dxy = torch.zeros(self.num_envs, 2, device=self.device)

  def _resample_command(self, env_ids: torch.Tensor):
    super()._resample_command(env_ids)
    self.place_pickaxe(env_ids)

  def reset_to_frame(self, env_ids: torch.Tensor, frame: int) -> None:
    super().reset_to_frame(env_ids, frame)
    self.place_pickaxe(env_ids)

  # Fixed x-line: world +X through the starting pelvis of the reference (frame 96),
  # the line the strike is aimed along.
  XLINE_ORIGIN = (-6.755, -1.099)

  def xline_origin_xy(self) -> torch.Tensor:
    """(N, 2) x-line origin per env: XLINE_ORIGIN shifted by the env origin and the
    reference cycle offset, like the reference body positions."""
    off = self._env.scene.env_origins[:, :2]
    return off + torch.tensor(self.XLINE_ORIGIN, device=self.device)

  def place_pickaxe(self, env_ids: torch.Tensor) -> None:
    # Robot qpos was just written; refresh kinematics to read the wrist poses.
    self._env.sim.forward()
    pos = self.robot.data.body_link_pos_w[env_ids]
    quat = self.robot.data.body_link_quat_w[env_ids]
    n = len(env_ids)
    state = torch.zeros(n, 13, device=self.device)
    state[:, :3], state[:, 3:7] = self.pickaxe_pose_from_wrists(
      pos[:, self._lid], quat[:, self._lid], pos[:, self._rid], quat[:, self._rid]
    )
    self.pickaxe.write_root_state_to_sim(state, env_ids=env_ids)
    self._pending_forward = True
    self.no_contact_steps[env_ids] = 0
    self.off_steps[env_ids] = 0
    self.pick_free_steps[env_ids] = 0
    self.head_peak[env_ids] = 0
    self.handle_peak[env_ids] = 0
    self.head_vz_valid[env_ids] = False
    self.swing_dir_set[env_ids] = False
    self.apex_max[env_ids] = -1e9

  def pickaxe_pose_from_wrists(
    self,
    lpos: torch.Tensor,
    lquat: torch.Tensor,
    rpos: torch.Tensor,
    rquat: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Pickaxe root (pos (N, 3), quat (N, 4)) held in both grips, given the left and
    right wrist_yaw_link poses (as placed at every reset)."""
    n = lpos.shape[0]
    pl = lpos + quat_apply(lquat, self._grip_l.expand(n, 3))
    pr = rpos + quat_apply(rquat, self._grip_r.expand(n, 3))
    z = pr - pl
    z = z / z.norm(dim=-1, keepdim=True)
    x = quat_apply(lquat, self._head_x.expand(n, 3))
    x = x - (x * z).sum(-1, keepdim=True) * z
    x = x / x.norm(dim=-1, keepdim=True)
    roll = math.radians(HEAD_ROLL_DEG)
    x = math.cos(roll) * x + math.sin(roll) * torch.cross(z, x, dim=-1)
    y = torch.cross(z, x, dim=-1)
    # Shift the center so the trimmed ends stay where the untrimmed ones were.
    c = 0.5 * (pl + pr) + 0.5 * (PICKAXE_TRIM_L - PICKAXE_TRIM_R) * z
    if self.cfg.right_grip_from_end is not None:
      c = pr - (PICKAXE_HANDLE_HALF_LEN - self.cfg.right_grip_from_end) * z
    return c, quat_from_matrix(torch.stack([x, y, z], dim=-1))

  def _point_state(self, local: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """World position and velocity of a point fixed in the pickaxe body frame."""
    n = self.num_envs
    q = self.pickaxe.data.root_link_quat_w
    r = quat_apply(q, local.expand(n, 3))
    pos = self.pickaxe.data.root_link_pos_w + r
    vel = self.pickaxe.data.root_link_lin_vel_w + torch.cross(
      self.pickaxe.data.root_link_ang_vel_w, r, dim=-1
    )
    return pos, vel

  def update_strike(self, pick_contact: torch.Tensor, min_free_steps: int) -> None:
    """Once per env step: detect strikes (pick touches the ground after at least
    `min_free_steps` steps off it) and track head height / vertical acceleration."""
    step = self._env.common_step_counter
    if self._strike_step == step:
      return
    self._strike_step = step
    head_pos, head_vel = self._point_state(self._head_local)
    _, tip_vel = self._point_state(self._tip_local)
    vz = head_vel[:, 2]
    dt = self._env.step_dt
    # Impact steps are excluded: the strike itself is a hard stop, not jerky lifting.
    self.head_az = torch.where(
      self.head_vz_valid & ~pick_contact, (vz - self.head_vz_prev) / dt, 0.0
    )
    q_t = self.robot.data.body_link_quat_w[:, self._torso]
    robot_head = self.robot.data.body_link_pos_w[:, self._torso] + quat_apply(
      q_t, self._robot_head_local.expand(self.num_envs, 3)
    )
    dxy = (head_pos[:, :2] - robot_head[:, :2]).norm(dim=-1)
    higher = head_pos[:, 2] >= self.head_peak
    self.head_peak_dxy = torch.where(higher, dxy, self.head_peak_dxy)
    self.head_peak = torch.maximum(self.head_peak, head_pos[:, 2])
    q = self.pickaxe.data.root_link_quat_w
    ends = torch.stack(
      [
        self.pickaxe.data.root_link_pos_w + quat_apply(q, e.expand(self.num_envs, 3))
        for e in self._handle_ends_local
      ],
      dim=1,
    )
    top_idx = ends[:, :, 2].argmax(-1)
    top_end = ends[torch.arange(self.num_envs, device=self.device), top_idx]
    handle_top = top_end[:, 2]
    handle_dxy = (top_end[:, :2] - robot_head[:, :2]).norm(dim=-1)
    self.handle_peak_dxy = torch.where(
      handle_top >= self.handle_peak, handle_dxy, self.handle_peak_dxy
    )
    self.handle_peak = torch.maximum(self.handle_peak, handle_top)
    self.strike = pick_contact & (self.pick_free_steps >= min_free_steps)
    self.strike_peak = torch.where(self.strike, self.handle_peak, 0.0)
    self.strike_handle_dxy = torch.where(self.strike, self.handle_peak_dxy, 0.0)
    # Speed from the step before contact (the contact step is already braked).
    self.strike_speed = torch.where(
      self.strike, (-self.tip_vz_prev).clamp(min=0.0), 0.0
    )
    self.strike_peak_dxy = torch.where(self.strike, self.head_peak_dxy, 0.0)
    x_axis = torch.tensor([1.0, 0.0, 0.0], device=self.device).expand(self.num_envs, 3)
    pick_dir = quat_apply(self.pickaxe.data.root_link_quat_w, x_axis)
    self.strike_pick_down = torch.where(
      self.strike, (-pick_dir[:, 2]).clamp(min=0.0), 0.0
    )
    # Handle axis (pickaxe z) vs the pelvis heading's vertical plane: 1 - |lateral
    # component| of the unit axis, lateral = horizontal, perpendicular to the heading.
    z_axis = torch.tensor([0.0, 0.0, 1.0], device=self.device).expand(self.num_envs, 3)
    handle_dir = quat_apply(self.pickaxe.data.root_link_quat_w, z_axis)
    fwd = quat_apply(self.robot.data.body_link_quat_w[:, self._pelvis], x_axis)[:, :2]
    fwd = fwd / fwd.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    lat = handle_dir[:, 0] * -fwd[:, 1] + handle_dir[:, 1] * fwd[:, 0]
    side_deg = torch.rad2deg(torch.asin(lat.abs().clamp(max=1.0)))
    # Head velocity from the step before contact (the contact step is already braked):
    # its angle to straight down.
    v = self.head_vel_prev
    cos_down = -v[:, 2] / v.norm(dim=-1).clamp(min=1e-6)
    head_deg = torch.rad2deg(torch.acos(cos_down.clamp(-1.0, 1.0)))
    self.strike_side_deg = torch.where(self.strike, side_deg, 0.0)
    self.strike_head_deg = torch.where(self.strike, head_deg, 0.0)
    # Pick tip at the strike relative to the x-line origin (starting pelvis, see
    # xline_origin_xy): (dx along world X, dy along world Y), metres.
    tip_xy = (
      self.pickaxe.data.root_link_pos_w[:, :2]
      + quat_apply(q, self._tip_local.expand(self.num_envs, 3))[:, :2]
    )
    self.strike_tip_dxy = torch.where(
      self.strike[:, None], tip_xy - self.xline_origin_xy(), 0.0
    )
    # Linear in the angle: 1 at 0 deg, 0 at >= 90 deg (a cosine would be flat near 0,
    # so small angles would barely count).
    self.strike_handle_sagittal = torch.where(self.strike, 1.0 - side_deg / 90.0, 0.0)
    self.strike_head_down = torch.where(
      self.strike, (1.0 - head_deg / 90.0).clamp(min=0.0), 0.0
    )
    self.head_peak = torch.where(self.strike, head_pos[:, 2], self.head_peak)
    self.handle_peak = torch.where(self.strike, handle_top, self.handle_peak)
    self.handle_peak_dxy = torch.where(self.strike, handle_dxy, self.handle_peak_dxy)
    self.head_peak_dxy = torch.where(self.strike, dxy, self.head_peak_dxy)
    self.pick_free_steps = torch.where(pick_contact, 0.0, self.pick_free_steps + 1)
    self.head_vz_prev = vz
    self.tip_vz_prev = torch.where(self.head_vz_valid, tip_vel[:, 2], 0.0)
    self.head_vel_prev = torch.where(self.head_vz_valid[:, None], head_vel, 0.0)
    self.head_vz_valid[:] = True


@dataclass(kw_only=True)
class PickaxeMotionCommandCfg(CyclicMotionCommandCfg):
  pickaxe_entity: str = "pickaxe"
  # At reset: None = the handle centered between the grips (trim-shifted); a value =
  # the pickaxe placed so the right grip center is this far (m) from the knob end.
  right_grip_from_end: float | None = None
  # Reference pickaxe (loop / world orientation rewards) without the twist about the
  # handle: True = handle axis from the reference grips, pickaxe y axis = world +X
  # projected off the handle. Derived from the reference left wrist, the reference
  # pickaxe turned ~180 deg about the handle and back every loop.
  ref_pickaxe_no_twist: bool = False

  def build(self, env: ManagerBasedRlEnv) -> PickaxeMotionCommand:
    return PickaxeMotionCommand(self, env)


def _grip_dists(cmd: PickaxeMotionCommand) -> torch.Tensor:
  """(N, 2) distance of the left/right grip centers from the handle axis segment."""
  n = cmd.num_envs
  pos = cmd.robot.data.body_link_pos_w
  quat = cmd.robot.data.body_link_quat_w
  pl = pos[:, cmd._lid] + quat_apply(quat[:, cmd._lid], cmd._grip_l.expand(n, 3))
  pr = pos[:, cmd._rid] + quat_apply(quat[:, cmd._rid], cmd._grip_r.expand(n, 3))
  c = cmd.pickaxe.data.root_link_pos_w
  z_axis = torch.tensor([0.0, 0.0, 1.0], device=c.device).expand(n, 3)
  z = quat_apply(cmd.pickaxe.data.root_link_quat_w, z_axis)
  out = []
  for p in (pl, pr):
    t = ((p - c) * z).sum(-1).clamp(-PICKAXE_HANDLE_HALF_LEN, PICKAXE_HANDLE_HALF_LEN)
    out.append((p - (c + t[:, None] * z)).norm(dim=-1))
  return torch.stack(out, -1)


def _loop_done(env: ManagerBasedRlEnv, cmd: PickaxeMotionCommand, frame: int):
  half = cmd.motion.time_step_total // 2
  return (cmd.time_steps == frame) & (env.episode_length_buf >= half)
