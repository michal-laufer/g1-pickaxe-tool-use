"""Environment config of the final pickaxe task (checkpoint 22472).

Built on mjlab's G1 motion-tracking task. Everything that differs from it is set
here: the Dex3 grip robot, the 2.0 kg pickaxe, a cyclic reference that starts at
frame 40, a low-pass action filter, contact sensors, the asymmetric critic input,
domain randomization, terminations and the 99 reward terms.

The reference motion is not part of this repository; pass it with
``--env.commands.motion.motion-file`` (see README).
"""

from __future__ import annotations

from dataclasses import fields

from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.tracking import mdp as tracking_mdp
from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg

from . import observations, rewards, terminations
from .actions import FilteredJointPositionActionCfg
from .command import PickaxeMotionCommandCfg
from .pickaxe_asset import get_pickaxe_cfg
from .robot import get_robot_cfg

PICKAXE_MASS_KG = 2.0
PICKAXE_NOMINAL_MASS_KG = 0.715  # sum of the geom masses in pickaxe_asset.PICKAXE_XML
START_FRAME = 40  # every episode starts here (backswing), as in training
NUM_ENVS = 4800

TRACKED_BODIES = (
  "pelvis",
  "left_hip_roll_link",
  "left_knee_link",
  "left_ankle_roll_link",
  "right_hip_roll_link",
  "right_knee_link",
  "right_ankle_roll_link",
  "torso_link",
  "left_shoulder_roll_link",
  "left_elbow_link",
  "right_shoulder_roll_link",
  "right_elbow_link",
)


def pickaxe_env_cfg(play: bool = False, motion_file: str = ""):
  cfg = unitree_g1_flat_tracking_env_cfg(play=play)
  if not play:
    cfg.scene.num_envs = NUM_ENVS

  # --- Scene: robot with Dex3 grip hands + a free pickaxe ---------------------------
  cfg.scene.entities["robot"] = get_robot_cfg()
  cfg.scene.entities["pickaxe"] = get_pickaxe_cfg(
    mass_scale=PICKAXE_MASS_KG / PICKAXE_NOMINAL_MASS_KG
  )
  terrain = ContactMatch(mode="body", pattern="terrain")
  cfg.scene.sensors = cfg.scene.sensors + (
    *(
      ContactSensorCfg(
        name=f"pickaxe_{side}_contact",
        primary=ContactMatch(mode="body", pattern="pickaxe", entity="pickaxe"),
        secondary=ContactMatch(
          mode="geom", pattern=rf"{side}_hand_.*_collision", entity="robot"
        ),
        fields=("found",),
        reduce="maxforce",
        num_slots=1,
      )
      for side in ("left", "right")
    ),
    ContactSensorCfg(
      name="pick_ground_contact",
      primary=ContactMatch(mode="geom", pattern="head_pick", entity="pickaxe"),
      secondary=terrain,
      fields=("found",),
      reduce="maxforce",
      num_slots=1,
    ),
    ContactSensorCfg(
      name="pickaxe_other_ground_contact",
      primary=ContactMatch(
        mode="geom",
        pattern=("handle_geom", "handle_knob", "head_eye", "head_chisel"),
        entity="pickaxe",
      ),
      secondary=terrain,
      fields=("found",),
      reduce="maxforce",
      num_slots=1,
    ),
  )

  # --- Simulation -------------------------------------------------------------------
  # mujoco_warp's Newton solver returned NaN on palm-handle contacts; CG did not.
  cfg.sim.mujoco.solver = "cg"
  # Contact buffers sized so 4,800 envs fit in 8 GB (handle condim 6: 10 rows/contact).
  cfg.sim.nconmax = 60
  cfg.sim.njmax = 320

  # --- Motion command: cyclic reference, pickaxe placed in the grips at reset -------
  base = cfg.commands["motion"]
  cfg.commands["motion"] = PickaxeMotionCommandCfg(
    **{f.name: getattr(base, f.name) for f in fields(base)},
    right_grip_from_end=0.1,
  )
  cmd = cfg.commands["motion"]
  cmd.motion_file = motion_file
  cmd.cyclic = True
  cmd.sampling_mode = "start"
  cmd.start_frame = START_FRAME

  # --- Action: joint position targets through a low-pass filter ---------------------
  # target = 0.75 * previous + 0.25 * new
  base_action = cfg.actions["joint_pos"]
  cfg.actions["joint_pos"] = FilteredJointPositionActionCfg(
    **{f.name: getattr(base_action, f.name) for f in fields(base_action)}, alpha=0.75
  )

  # --- Observations: the actor never sees the pickaxe; the critic does --------------
  cfg.observations["critic"].terms["pickaxe_state_b"] = ObservationTermCfg(
    func=observations.pickaxe_state_b, params={"command_name": "motion"}
  )

  # --- Domain randomization ---------------------------------------------------------
  if "push_robot" in cfg.events:
    cfg.events["push_robot"].params["velocity_range"] = {
      "x": (-0.25, 0.25),
      "y": (-0.25, 0.25),
      "z": (-0.1, 0.1),
      "roll": (-0.26, 0.26),
      "pitch": (-0.26, 0.26),
      "yaw": (-0.39, 0.39),
    }
  cfg.events["pickaxe_friction"] = EventTermCfg(
    func=dr.geom_friction,
    mode="startup",
    params={
      "asset_cfg": SceneEntityCfg("pickaxe", geom_names=(".*",)),
      "operation": "abs",
      "ranges": (0.3, 1.6),
    },
  )

  # --- Terminations -----------------------------------------------------------------
  # Tool lost: a grip more than 5 cm off the handle axis for more than 10 steps.
  cfg.terminations["pickaxe_lost"] = TerminationTermCfg(
    func=terminations.pickaxe_lost,
    params={"command_name": "motion", "threshold": 0.05, "max_steps": 10},
  )
  if play:
    # Face the robot from the front, a bit closer than the default.
    cfg.viewer.azimuth = 233.0
    cfg.viewer.distance = 2.0
  else:
    # Training episodes: two loops from the start frame, then a time-out.
    cfg.episode_length_s = 4.4
    cfg.terminations["loop_done"] = TerminationTermCfg(
      func=terminations.loop_done,
      params={"command_name": "motion", "frame": START_FRAME, "loops": 2},
      time_out=True,
    )

  # --- Rewards ----------------------------------------------------------------------
  cfg.rewards = reward_terms()
  return cfg


def reward_terms() -> dict[str, RewardTermCfg]:
  """The 99 reward terms of checkpoint 22472, in training order.

  The order matters: some terms update per-step state of the motion command that
  later terms read in the same step (strike detection, swing apex, swing direction).
  It is therefore kept as trained, and the blocks below follow it; related terms can
  appear in more than one block. docs/decisions.md explains why each block exists.

  Reading the weights: mjlab multiplies every term by its weight and by the step
  duration dt (0.02 s). Weights are not comparable across terms. The tracking terms
  are in 0..1 and paid every step. Many task terms are distances in metres beyond a
  limit (typically 0.01-0.1 m), active only in a few reference frames, or paid once
  per strike or loop, so they need weights of 100-3000 to weigh as much.
  "frame" / "frame_start..frame_end" are reference frames of the 106-frame cycle
  (50 Hz); windows like 100..10 wrap around the cycle end. The main strike lands in
  frames 100..10, the top of the swing is around frame 90, the loop starts at 40.
  """
  return {
    # Motion tracking of the reference and basic regularization.
    "motion_global_root_pos": RewardTermCfg(
      func=tracking_mdp.motion_global_anchor_position_error_exp,
      weight=0.5,
      params={"command_name": "motion", "std": 0.3},
    ),
    "motion_global_root_ori": RewardTermCfg(
      func=tracking_mdp.motion_global_anchor_orientation_error_exp,
      weight=0.5,
      params={"command_name": "motion", "std": 0.4},
    ),
    "motion_body_pos": RewardTermCfg(
      func=tracking_mdp.motion_relative_body_position_error_exp,
      weight=1.0,
      params={"command_name": "motion", "std": 0.3},
    ),
    "motion_body_ori": RewardTermCfg(
      func=tracking_mdp.motion_relative_body_orientation_error_exp,
      weight=1.0,
      params={"command_name": "motion", "std": 0.4, "body_names": TRACKED_BODIES},
    ),
    "motion_body_lin_vel": RewardTermCfg(
      func=tracking_mdp.motion_global_body_linear_velocity_error_exp,
      weight=1.0,
      params={"command_name": "motion", "std": 1.0},
    ),
    "motion_body_ang_vel": RewardTermCfg(
      func=tracking_mdp.motion_global_body_angular_velocity_error_exp,
      weight=1.0,
      params={"command_name": "motion", "std": 3.14, "body_names": TRACKED_BODIES},
    ),
    "action_rate_l2": RewardTermCfg(
      func=envs_mdp.action_rate_l2,
      weight=-0.5,
      params={},
    ),
    "joint_limit": RewardTermCfg(
      func=envs_mdp.joint_pos_limits,
      weight=-10.0,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
    ),
    "self_collisions": RewardTermCfg(
      func=tracking_mdp.self_collision_cost,
      weight=-10.0,
      params={"sensor_name": "self_collision", "force_threshold": 10.0},
    ),
    # Holding the tool: grips on the handle, no hand losing contact, only the pick
    # touching the ground.
    "pickaxe_held": RewardTermCfg(
      func=rewards.pickaxe_held,
      weight=1.0,
      params={"command_name": "motion", "threshold": 0.05},
    ),
    "pickaxe_hands_lost": RewardTermCfg(
      func=rewards.pickaxe_hands_lost,
      weight=-2.0,
      params={
        "command_name": "motion",
        "left_sensor_name": "pickaxe_left_contact",
        "right_sensor_name": "pickaxe_right_contact",
        "max_steps": 10,
      },
    ),
    "pick_ground_contact": RewardTermCfg(
      func=rewards.contact_found_in_frames,
      weight=0.2,
      params={
        "sensor_name": "pick_ground_contact",
        "command_name": "motion",
        "frame_start": 100,
        "frame_end": 10,
      },
    ),
    "pickaxe_other_ground_contact": RewardTermCfg(
      func=rewards.contact_found,
      weight=-50.0,
      params={"sensor_name": "pickaxe_other_ground_contact"},
    ),
    "pickaxe_hand_off": RewardTermCfg(
      func=rewards.pickaxe_hand_off,
      weight=-2.0,
      params={"command_name": "motion", "threshold": 0.05},
    ),
    # Strike quality, paid once per strike: a strike is a pick-ground contact after
    # >= 10 steps without one, inside the strike window.
    "pickaxe_strike_height": RewardTermCfg(
      func=rewards.pickaxe_strike_height,
      weight=5.0,
      params={
        "command_name": "motion",
        "sensor_name": "pick_ground_contact",
        "min_free_steps": 10,
        "frame_start": 100,
        "frame_end": 10,
      },
    ),
    # (m/s^2)^2, so a tiny weight: penalizes jerky lifting of the head.
    "pickaxe_head_vertical_acc": RewardTermCfg(
      func=rewards.pickaxe_head_vertical_acc,
      weight=-0.001,
      params={
        "command_name": "motion",
        "sensor_name": "pick_ground_contact",
        "min_free_steps": 10,
      },
    ),
    "pickaxe_strike_overhead": RewardTermCfg(
      func=rewards.pickaxe_strike_overhead,
      weight=1.0,
      params={
        "command_name": "motion",
        "sensor_name": "pick_ground_contact",
        "min_free_steps": 10,
        "frame_start": 100,
        "frame_end": 10,
        "std": 0.2,
      },
    ),
    "pickaxe_strike_pick_down": RewardTermCfg(
      func=rewards.pickaxe_strike_pick_down,
      weight=1.0,
      params={
        "command_name": "motion",
        "sensor_name": "pick_ground_contact",
        "min_free_steps": 10,
        "frame_start": 100,
        "frame_end": 10,
      },
    ),
    "pickaxe_strike_handle_overhead": RewardTermCfg(
      func=rewards.pickaxe_strike_handle_overhead,
      weight=10.0,
      params={
        "command_name": "motion",
        "sensor_name": "pick_ground_contact",
        "min_free_steps": 10,
        "frame_start": 100,
        "frame_end": 10,
        "std": 0.25,
      },
    ),
    # Arm and grip posture at key frames of the swing.
    "wrist_spacing_hold": RewardTermCfg(
      func=rewards.wrist_distance_target,
      weight=5.0,
      params={
        "command_name": "motion",
        "frame": 53,
        "window": 5,
        "target": 0.438,
        "std": 0.05,
      },
    ),
    "wrist_pitch_excess": RewardTermCfg(
      func=rewards.joint_angle_excess,
      weight=-10.0,
      params={
        "command_name": "motion",
        "joint_names": ("left_wrist_pitch_joint", "right_wrist_pitch_joint"),
        "limit_deg": 30.0,
      },
    ),
    "right_wrist_roll_ref": RewardTermCfg(
      func=rewards.joint_ref_excess,
      weight=-10.0,
      params={
        "command_name": "motion",
        "joint_names": ("right_wrist_roll_joint",),
        "limit_deg": 20.0,
      },
    ),
    "left_wrist_yaw_ref": RewardTermCfg(
      func=rewards.joint_ref_excess,
      weight=-20.0,
      params={
        "command_name": "motion",
        "joint_names": ("left_wrist_yaw_joint",),
        "limit_deg": 10.0,
      },
    ),
    "right_arm_ref": RewardTermCfg(
      func=rewards.scaled_in_frames,
      weight=-10.0,
      params={
        "command_name": "motion",
        "func": rewards.joint_ref_excess,
        "func_params": {
          "command_name": "motion",
          "joint_names": (
            "right_shoulder_pitch_joint",
            "right_shoulder_yaw_joint",
            "right_elbow_joint",
          ),
          "limit_deg": 15.0,
        },
        "scale": 0.3,
        "frame_start": 57,
        "frame_end": 75,
      },
    ),
    "left_hand_back": RewardTermCfg(
      func=rewards.body_pelvis_x_target,
      weight=5.0,
      params={
        "command_name": "motion",
        "body_name": "left_wrist_yaw_link",
        "frame": 47,
        "window": 5,
        "target": -0.03,
        "std": 0.05,
      },
    ),
    # Pelvis kept on its reference position.
    "pelvis_pos": RewardTermCfg(
      func=rewards.body_ref_pos_exp,
      weight=5.0,
      params={"command_name": "motion", "body_name": "pelvis", "std": 0.05},
    ),
    "pelvis_pos_far": RewardTermCfg(
      func=rewards.body_ref_pos_excess,
      weight=-5.0,
      params={"command_name": "motion", "body_name": "pelvis", "limit": 0.05},
    ),
    "left_wrist_peak": RewardTermCfg(
      func=rewards.wrist_peak_tracking,
      weight=1.0,
      params={
        "command_name": "motion",
        "body_name": "left_wrist_yaw_link",
        "window": 3,
        "std": 0.1,
      },
    ),
    "motion_wrist_pos": RewardTermCfg(
      func=tracking_mdp.motion_relative_body_position_error_exp,
      weight=1.0,
      params={
        "command_name": "motion",
        "std": 0.1,
        "body_names": ("left_wrist_yaw_link", "right_wrist_yaw_link"),
      },
    ),
    "fingers_down": RewardTermCfg(
      func=rewards.fingers_down,
      weight=0.5,
      params={"command_name": "motion"},
    ),
    "pick_leads_swing": RewardTermCfg(
      func=rewards.pick_leads_swing,
      weight=0.5,
      params={"command_name": "motion", "min_down_speed": 0.3},
    ),
    "pickaxe_regrip": RewardTermCfg(
      func=rewards.pickaxe_regrip,
      weight=1.0,
      params={
        "command_name": "motion",
        "frame_start": 45,
        "frame_end": 96,
        "std_deg": 20.0,
      },
    ),
    "handle_top_f90": RewardTermCfg(
      func=rewards.handle_bottom_in_frames,
      weight=15.0,
      params={"command_name": "motion", "frame": 90, "window": 3},
    ),
    "right_elbow_out_f35": RewardTermCfg(
      func=rewards.body_lateral_out,
      weight=75.0,
      params={
        "command_name": "motion",
        "body_name": "right_elbow_link",
        "origin_name": "right_shoulder_pitch_link",
        "frame": 35,
        "window": 5,
        "out_sign": -1.0,
      },
    ),
    "right_elbow_behind_f35": RewardTermCfg(
      func=rewards.body_behind,
      weight=-75.0,
      params={
        "command_name": "motion",
        "body_name": "right_elbow_link",
        "origin_name": "right_shoulder_pitch_link",
        "frame": 35,
        "window": 5,
      },
    ),
    "right_grip_near_end": RewardTermCfg(
      func=rewards.right_grip_near_end,
      weight=50.0,
      params={
        "command_name": "motion",
        "target": 0.1,
        "std": 0.05,
        "threshold": 0.05,
        "sensor_name": "pickaxe_right_contact",
      },
    ),
    # Swing height and a vertical downswing.
    "pickaxe_apex_low": RewardTermCfg(
      func=rewards.pickaxe_apex_below,
      weight=-50.0,
      params={
        "command_name": "motion",
        "frame_start": 90,
        "frame_end": 105,
        "limit": 1.635,
      },
    ),
    # Metres above 1.5 m, paid once per swing: hence the large weight.
    "pickaxe_apex_gain": RewardTermCfg(
      func=rewards.pickaxe_apex_gain,
      weight=3000.0,
      params={
        "command_name": "motion",
        "frame_start": 90,
        "frame_end": 105,
        "base": 1.5,
      },
    ),
    "pick_plane_slip": RewardTermCfg(
      func=rewards.pick_plane_slip,
      weight=-5.0,
      params={"command_name": "motion", "min_down_speed": 0.5},
    ),
    "downswing_lateral": RewardTermCfg(
      func=rewards.downswing_lateral_speed,
      weight=-2.0,
      params={"command_name": "motion", "min_down_speed": 0.5, "min_horiz_speed": 0.3},
    ),
    "robot_head_high_f85_95": RewardTermCfg(
      func=rewards.robot_head_above,
      weight=-50.0,
      params={
        "command_name": "motion",
        "frame_start": 85,
        "frame_end": 95,
        "limit": 1.16,
      },
    ),
    # Leg tracking, stronger than the base tracking terms.
    "motion_leg_pos": RewardTermCfg(
      func=tracking_mdp.motion_relative_body_position_error_exp,
      weight=10.0,
      params={
        "command_name": "motion",
        "std": 0.1,
        "body_names": (
          "left_hip_roll_link",
          "left_knee_link",
          "left_ankle_roll_link",
          "right_hip_roll_link",
          "right_knee_link",
          "right_ankle_roll_link",
        ),
      },
    ),
    "motion_leg_ori": RewardTermCfg(
      func=tracking_mdp.motion_relative_body_orientation_error_exp,
      weight=5.0,
      params={
        "command_name": "motion",
        "std": 0.4,
        "body_names": (
          "left_hip_roll_link",
          "left_knee_link",
          "left_ankle_roll_link",
          "right_hip_roll_link",
          "right_knee_link",
          "right_ankle_roll_link",
        ),
      },
    ),
    "leg_pos_err": RewardTermCfg(
      func=rewards.body_ref_rms_error,
      weight=-3.0,
      params={
        "command_name": "motion",
        "body_names": (
          "left_hip_roll_link",
          "left_knee_link",
          "left_ankle_roll_link",
          "right_hip_roll_link",
          "right_knee_link",
          "right_ankle_roll_link",
        ),
        "kind": "pos",
      },
    ),
    "leg_ori_err": RewardTermCfg(
      func=rewards.body_ref_rms_error,
      weight=-1.0,
      params={
        "command_name": "motion",
        "body_names": (
          "left_hip_roll_link",
          "left_knee_link",
          "left_ankle_roll_link",
          "right_hip_roll_link",
          "right_knee_link",
          "right_ankle_roll_link",
        ),
        "kind": "ori",
      },
    ),
    # Left hand back along the body on the backswing (metres, a few frames only).
    # Term names keep the frames they were created with (they are the training log
    # keys); the windows were moved later. The params below are what was trained.
    "left_hand_back_close_f60": RewardTermCfg(
      func=rewards.body_back_and_close,
      weight=300.0,
      params={
        "command_name": "motion",
        "body_name": "left_wrist_yaw_link",
        "frame": 66,
        "window": 9,
      },
    ),
    "left_hand_front_of_back_f60": RewardTermCfg(
      func=rewards.body_in_front_of_back,
      weight=-300.0,
      params={
        "command_name": "motion",
        "body_name": "left_wrist_yaw_link",
        "frame": 66,
        "window": 9,
        "back_x": -0.3,
      },
    ),
    # Strike in the robot's sagittal plane, not from the side.
    "strike_handle_sagittal": RewardTermCfg(
      func=rewards.pickaxe_strike_handle_sagittal,
      weight=10.0,
      params={
        "command_name": "motion",
        "sensor_name": "pick_ground_contact",
        "min_free_steps": 10,
        "frame_start": 100,
        "frame_end": 10,
      },
    ),
    "strike_head_down": RewardTermCfg(
      func=rewards.pickaxe_strike_head_down,
      weight=10.0,
      params={
        "command_name": "motion",
        "sensor_name": "pick_ground_contact",
        "min_free_steps": 10,
        "frame_start": 100,
        "frame_end": 10,
      },
    ),
    "strike_angle_penalty": RewardTermCfg(
      func=rewards.pickaxe_strike_angle,
      weight=-10.0,
      params={
        "command_name": "motion",
        "sensor_name": "pick_ground_contact",
        "min_free_steps": 10,
        "frame_start": 100,
        "frame_end": 10,
        "scale_deg": 30.0,
      },
    ),
    # Right hand stays at the handle's knob end: metres off the target, every step.
    "right_grip_end_dev": RewardTermCfg(
      func=rewards.right_grip_end_dev,
      weight=-1500.0,
      params={"command_name": "motion", "target": 0.1},
    ),
    # Top of the swing: head and knob high, head not beside the robot's head.
    "pickaxe_head_high_f90_105": RewardTermCfg(
      func=rewards.pickaxe_head_above,
      weight=150.0,
      params={
        "command_name": "motion",
        "frame_start": 90,
        "frame_end": 105,
        "limit": 1.5,
      },
    ),
    "knob_high_f85_97": RewardTermCfg(
      func=rewards.knob_end_above,
      weight=50.0,
      params={
        "command_name": "motion",
        "limit": 1.1,
        "frame_start": 85,
        "frame_end": 97,
      },
    ),
    "pickaxe_head_over_head": RewardTermCfg(
      func=rewards.pickaxe_head_side_of_head,
      weight=-100.0,
      params={"command_name": "motion", "frame_start": 90, "frame_end": 105},
    ),
    # Strike along the world +Y axis (reference rotated, see decisions, section 9):
    # handle ends on the strike line, wrists near the crossing line along world X and
    # closer to it than the right knee, right wrist inside the knee, pick tip ahead of
    # the pelvis. Metres beyond a margin, in frames around the strike.
    "handle_arrow_off": RewardTermCfg(
      func=rewards.handle_ends_arrow_off,
      weight=-100.0,
      params={
        "command_name": "motion",
        "frame_start": 2,
        "frame_end": 8,
        "margin": 0.03,
      },
    ),
    "handle_arrow_exp": RewardTermCfg(
      func=rewards.handle_ends_arrow_exp,
      weight=30.0,
      params={"command_name": "motion", "frame_start": 2, "frame_end": 8, "std": 0.05},
    ),
    "wrists_xaxis_off": RewardTermCfg(
      func=rewards.wrists_xaxis_off,
      weight=-500.0,
      params={
        "command_name": "motion",
        "frame_start": 2,
        "frame_end": 8,
        "margin": 0.03,
      },
    ),
    "wrists_xaxis_exp": RewardTermCfg(
      func=rewards.wrists_xaxis_exp,
      weight=150.0,
      params={"command_name": "motion", "frame_start": 2, "frame_end": 8, "std": 0.05},
    ),
    "wrists_beyond_rknee": RewardTermCfg(
      func=rewards.wrists_xaxis_beyond_rknee,
      weight=-500.0,
      params={"command_name": "motion", "frame_start": 2, "frame_end": 8},
    ),
    "rwrist_outside_rknee": RewardTermCfg(
      func=rewards.rwrist_outside_rknee_x,
      weight=-2000.0,
      params={
        "command_name": "motion",
        "frame_start": 0,
        "frame_end": 10,
        "inside": 0.05,
      },
    ),
    "strike_tip_ahead_exp": RewardTermCfg(
      func=rewards.strike_tip_ahead_pelvis_exp,
      weight=20.0,
      params={
        "command_name": "motion",
        "sensor_name": "pick_ground_contact",
        "min_free_steps": 10,
        "frame_start": 100,
        "frame_end": 10,
        "target": 0.81,
        "std": 0.05,
      },
    ),
    "strike_tip_short": RewardTermCfg(
      func=rewards.strike_tip_short_of_target,
      weight=-200.0,
      params={
        "command_name": "motion",
        "sensor_name": "pick_ground_contact",
        "min_free_steps": 10,
        "frame_start": 100,
        "frame_end": 10,
        "target": 0.81,
        "margin": 0.02,
      },
    ),
    # x dt = -200 per early termination, so the policy cannot escape a hard phase by
    # resetting.
    "terminated": RewardTermCfg(
      func=envs_mdp.is_terminated,
      weight=-10000.0,
      params={},
    ),
    # Left hand slides along the handle: toward the head on the backswing, back
    # to the knob before the strike. Linear ramps give a gradient from far away;
    # the bonuses sharpen the target; the last term stops it overshooting.
    # As above, the _fNN suffixes are the original windows, the params the trained ones.
    "left_grip_head_end_f45_75": RewardTermCfg(
      func=rewards.left_grip_ramp,
      weight=800.0,
      params={
        "command_name": "motion",
        "width": 0.4,
        "threshold": 0.05,
        "frame_start": 50,
        "frame_end": 70,
        "target": -0.25,
      },
    ),
    "left_grip_knob_f94_10": RewardTermCfg(
      func=rewards.left_grip_ramp,
      weight=800.0,
      params={
        "command_name": "motion",
        "width": 0.6,
        "threshold": 0.05,
        "frame_start": 85,
        "frame_end": 10,
        "target": 0.22,
      },
    ),
    "left_grip_head_end_bonus": RewardTermCfg(
      func=rewards.left_grip_along_handle,
      weight=400.0,
      params={
        "command_name": "motion",
        "std": 0.05,
        "threshold": 0.05,
        "frame_start": 50,
        "frame_end": 70,
        "head_end_offset": 0.155,
      },
    ),
    "left_grip_knob_bonus": RewardTermCfg(
      func=rewards.left_grip_along_handle,
      weight=400.0,
      params={
        "command_name": "motion",
        "std": 0.05,
        "threshold": 0.05,
        "frame_start": 85,
        "frame_end": 10,
        "head_end_offset": 0.625,
      },
    ),
    "left_grip_head_past": RewardTermCfg(
      func=rewards.left_grip_past,
      weight=-300.0,
      params={
        "command_name": "motion",
        "limit": -0.25,
        "frame_start": 45,
        "frame_end": 75,
      },
    ),
    # Right knee out to the side (every step); right arm and hand orientation around
    # the strike.
    "rknee_out_off": RewardTermCfg(
      func=rewards.pickaxe_rknee_pelvis_x_off,
      weight=-300.0,
      params={"command_name": "motion", "target": 0.165, "margin": 0.02},
    ),
    "rknee_out_exp": RewardTermCfg(
      func=rewards.pickaxe_rknee_pelvis_x_exp,
      weight=25.0,
      params={"command_name": "motion", "target": 0.165, "std": 0.05},
    ),
    "right_arm_twist_f0_10": RewardTermCfg(
      func=rewards.joint_ref_excess_in_frames,
      weight=-200.0,
      params={
        "command_name": "motion",
        "joint_names": ("right_shoulder_yaw_joint", "right_wrist_roll_joint"),
        "limit_deg": 10.0,
        "frame_start": 0,
        "frame_end": 10,
      },
    ),
    "rhand_ori_f100_10": RewardTermCfg(
      func=rewards.body_ori_excess_in_frames,
      weight=-1000.0,
      params={
        "command_name": "motion",
        "body_names": ("right_wrist_yaw_link",),
        "limit_deg": 10.0,
        "frame_start": 100,
        "frame_end": 10,
      },
    ),
    # Smoother legs and waist (anti-tremor).
    "action_rate_legs_waist": RewardTermCfg(
      func=rewards.action_rate_l2_joints,
      weight=-4.0,
      params={
        "action_name": "joint_pos",
        "joint_regex": ".*_(hip|knee|ankle)_.*|waist_.*",
      },
    ),
    # Loop closure: at each loop end the robot and the tool are compared with the
    # start frame (40). Paid once per loop, hence the large weights.
    "loop_body_pos": RewardTermCfg(
      func=rewards.loop_close_exp,
      weight=500.0,
      params={"command_name": "motion", "frame": 40, "part": "body_pos", "std": 0.05},
    ),
    "loop_body_ori": RewardTermCfg(
      func=rewards.loop_close_exp,
      weight=500.0,
      params={"command_name": "motion", "frame": 40, "part": "body_ori", "std": 0.2},
    ),
    "loop_joint": RewardTermCfg(
      func=rewards.loop_close_exp,
      weight=500.0,
      params={"command_name": "motion", "frame": 40, "part": "joint", "std": 0.1},
    ),
    "loop_pickaxe_pos": RewardTermCfg(
      func=rewards.loop_close_exp,
      weight=500.0,
      params={
        "command_name": "motion",
        "frame": 40,
        "part": "pickaxe_pos",
        "std": 0.05,
      },
    ),
    "loop_pickaxe_ori": RewardTermCfg(
      func=rewards.loop_close_exp,
      weight=500.0,
      params={"command_name": "motion", "frame": 40, "part": "pickaxe_ori", "std": 0.2},
    ),
    "loop_grips": RewardTermCfg(
      func=rewards.loop_close_exp,
      weight=500.0,
      params={"command_name": "motion", "frame": 40, "part": "grips", "std": 0.03},
    ),
    # World-frame tracking of pelvis, torso, feet and the tool's orientation, on top of
    # the anchor-relative terms above.
    "world_body_pos": RewardTermCfg(
      func=rewards.body_world_pos_exp,
      weight=20.0,
      params={
        "command_name": "motion",
        "body_names": (
          "pelvis",
          "torso_link",
          "left_ankle_roll_link",
          "right_ankle_roll_link",
        ),
        "std": 0.05,
      },
    ),
    "world_body_ori": RewardTermCfg(
      func=rewards.body_world_ori_exp,
      weight=10.0,
      params={
        "command_name": "motion",
        "body_names": ("pelvis", "torso_link"),
        "std": 0.2,
      },
    ),
    "pickaxe_world_ori": RewardTermCfg(
      func=rewards.pickaxe_world_ori_exp,
      weight=10.0,
      params={"command_name": "motion", "std": 0.2},
    ),
    # Anti-tremor: pelvis and torso angular acceleration.
    "pelvis_torso_ang_acc": RewardTermCfg(
      func=rewards.body_ang_acc_l2,
      weight=-20.0,
      params={"command_name": "motion", "body_names": ("pelvis", "torso_link")},
    ),
    # Pick speed just before contact, capped at 8 m/s; 0 for a strike if another
    # pickaxe part touched the ground first.
    "pickaxe_strike_speed": RewardTermCfg(
      func=rewards.pickaxe_strike_speed_clean,
      weight=20.0,
      params={
        "command_name": "motion",
        "sensor_name": "pick_ground_contact",
        "min_free_steps": 10,
        "max_speed": 8.0,
        "frame_start": 100,
        "frame_end": 10,
        "other_sensor_name": "pickaxe_other_ground_contact",
      },
    ),
    # Feet in the world frame and no sliding.
    "left_foot_world": RewardTermCfg(
      func=rewards.body_world_pos_exp,
      weight=50.0,
      params={
        "command_name": "motion",
        "body_names": ("left_ankle_roll_link",),
        "std": 0.03,
      },
    ),
    "right_foot_world": RewardTermCfg(
      func=rewards.body_world_pos_exp,
      weight=50.0,
      params={
        "command_name": "motion",
        "body_names": ("right_ankle_roll_link",),
        "std": 0.03,
      },
    ),
    "feet_slide": RewardTermCfg(
      func=rewards.feet_speed_l2,
      weight=-2.0,
      params={"command_name": "motion"},
    ),
    # Anti-tremor for the wrists and left arm; the reversal term penalizes only
    # back-and-forth joint velocity, so the swing itself is not damped.
    "wrists_ang_acc": RewardTermCfg(
      func=rewards.body_ang_acc_l2,
      weight=-5.0,
      params={
        "command_name": "motion",
        "body_names": ("right_wrist_yaw_link",),
        "frame_start": 15,
        "frame_end": 95,
      },
    ),
    "action_rate_left_arm": RewardTermCfg(
      func=rewards.action_rate_l2_joints,
      weight=-2.0,
      params={
        "action_name": "joint_pos",
        "joint_regex": "left_(shoulder|elbow|wrist)_.*",
      },
    ),
    "left_wrist_ang_acc": RewardTermCfg(
      func=rewards.body_ang_acc_l2,
      weight=-20.0,
      params={
        "command_name": "motion",
        "body_names": ("left_wrist_yaw_link",),
        "frame_start": 15,
        "frame_end": 85,
      },
    ),
    # Top of the swing: pickaxe head behind the robot's head, pick above the chisel,
    # pickaxe centre high and near its reference position.
    "iron_behind_head": RewardTermCfg(
      func=rewards.iron_ends_behind_head,
      weight=100.0,
      params={"command_name": "motion", "frame_start": 85, "frame_end": 97},
    ),
    "iron_tip_up": RewardTermCfg(
      func=rewards.iron_tip_above_chisel,
      weight=100.0,
      params={
        "command_name": "motion",
        "frame_start": 85,
        "frame_end": 97,
        "max_dz": 0.25,
      },
    ),
    "left_arm_jerk": RewardTermCfg(
      func=rewards.joint_vel_reversal,
      weight=-5.0,
      params={
        "command_name": "motion",
        "joint_names": (
          "left_shoulder_pitch_joint",
          "left_shoulder_roll_joint",
          "left_shoulder_yaw_joint",
          "left_elbow_joint",
        ),
      },
    ),
    "pickaxe_center_high": RewardTermCfg(
      func=rewards.pickaxe_center_below,
      weight=-1000.0,
      params={
        "command_name": "motion",
        "limit": 1.4,
        "frame_start": 85,
        "frame_end": 97,
      },
    ),
    "left_arm_vel_ref": RewardTermCfg(
      func=rewards.joint_vel_ref_exp,
      weight=20.0,
      params={
        "command_name": "motion",
        "joint_names": (
          "left_shoulder_pitch_joint",
          "left_shoulder_roll_joint",
          "left_shoulder_yaw_joint",
          "left_elbow_joint",
          "left_wrist_roll_joint",
          "left_wrist_pitch_joint",
          "left_wrist_yaw_joint",
        ),
        "std": 3.0,
      },
    ),
    # Wider loop-closure kernels for the tool (std 0.2 m / 1.0 rad): non-zero even
    # far from the start pose.
    "loop_pickaxe_pos_wide": RewardTermCfg(
      func=rewards.loop_close_exp,
      weight=500.0,
      params={"command_name": "motion", "frame": 40, "part": "pickaxe_pos", "std": 0.2},
    ),
    "loop_pickaxe_ori_wide": RewardTermCfg(
      func=rewards.loop_close_exp,
      weight=500.0,
      params={"command_name": "motion", "frame": 40, "part": "pickaxe_ori", "std": 1.0},
    ),
    "pickaxe_top_ref_pos": RewardTermCfg(
      func=rewards.pickaxe_ref_pos_exp,
      weight=150.0,
      params={"command_name": "motion", "frame_start": 85, "frame_end": 97, "std": 0.1},
    ),
    # Constant grip: the tool's angle in the right hand stays as at the start (added
    # against the slip found on the mass ladder).
    "pickaxe_in_hand": RewardTermCfg(
      func=rewards.pickaxe_in_hand_exp,
      weight=50.0,
      params={"command_name": "motion", "std": 0.3},
    ),
  }
