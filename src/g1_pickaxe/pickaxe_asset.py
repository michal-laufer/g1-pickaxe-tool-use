"""Pickaxe model: a free body with an oval handle, a knob and an iron head."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import mujoco
from mjlab.entity import EntityCfg

if TYPE_CHECKING:
  pass

# Handle: a 0.9 m stick trimmed by 3 cm at the head end and 6 cm at the knob end,
# 35 mm across (the minor axis of a real 42 x 35 mm pick handle).
PICKAXE_TRIM_L, PICKAXE_TRIM_R = 0.03, 0.06
PICKAXE_HANDLE_R = 0.0175
PICKAXE_HANDLE_HALF_LEN = 0.45 - 0.5 * (PICKAXE_TRIM_L + PICKAXE_TRIM_R)
_H = PICKAXE_HANDLE_HALF_LEN

# Oval handle (slightly flattened so it cannot roll in the fixed grip, like an axe
# handle): semi-axes 17.5 mm along the pick (local x), 13 mm across (local y);
# stays inside the old 35 mm round handle. Convex 32-gon prism mesh.
PICKAXE_HANDLE_RY = 0.013

_IRON = 'rgba="0.35 0.35 0.38 1" friction="1.0 0.5 0.5" condim="3"'

_OVAL = " ".join(
  f"{PICKAXE_HANDLE_R * math.cos(2 * math.pi * k / 32):.6f} "
  f"{PICKAXE_HANDLE_RY * math.sin(2 * math.pi * k / 32):.6f} {z:.6f}"
  for z in (-_H, _H)
  for k in range(32)
)

# Nominal masses below total 0.715 kg (iron head 0.52 kg at the left-hand end); the
# task scales every geom alike to 2.0 kg (env_cfg.PICKAXE_MASS_KG), so the centre of
# mass does not move. Local +x = pick (spike), -x = flat chisel, z = handle axis
# (left -> right hand).
# Handle condim 6 (stops the pickaxe rolling in the hands): torsional + rolling
# friction 0.02 m (about the handle radius), sliding friction 1.0.
# Knob at the right-hand end (the handle used to slide out of the right hand): r 2.5 cm vs
# handle 1.75 cm, 2 cm long, 20 g taken from the handle so the total mass is unchanged.
# The right grip sits 14-31 cm from the end over the cycle.
PICKAXE_XML = f"""
<mujoco model="pickaxe">
  <asset>
    <mesh name="handle_oval" vertex="{_OVAL}"/>
  </asset>
  <worldbody>
    <body name="pickaxe">
      <freejoint name="pickaxe_free_joint"/>
      <geom name="handle_geom" type="mesh" mesh="handle_oval"
            mass="0.175" rgba="0.75 0.55 0.3 1" friction="1.0 0.02 0.02" condim="6"/>
      <geom name="handle_knob" type="cylinder" size="0.025 0.01" pos="0 0 {_H - 0.01}"
            mass="0.02" rgba="0.75 0.55 0.3 1" friction="1.0 0.02 0.02" condim="6"/>
      <geom name="head_eye" type="box" size="0.025 0.022 0.03"
            pos="0 0 {-_H + 0.02}" mass="0.182" {_IRON}/>
      <geom name="head_pick" type="capsule"
            fromto="0.02 0 {-_H + 0.02} 0.17 0 {-_H + 0.04}"
            size="0.011" mass="0.182" {_IRON}/>
      <geom name="head_chisel" type="box" size="0.065 0.02 0.005"
            pos="-0.085 0 {-_H + 0.025}" mass="0.156" {_IRON}/>
    </body>
  </worldbody>
</mujoco>
"""


def _pickaxe_spec(priority: int, mass_scale: float = 1.0) -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_string(PICKAXE_XML)
  for g in spec.geoms:
    g.priority = priority
    # Every geom scaled alike: CoM unchanged, inertia (from geom masses) scales too.
    g.mass *= mass_scale
  return spec


def get_pickaxe_cfg(priority: int = 0, mass_scale: float = 1.0) -> EntityCfg:
  """priority 1 (V2): MuJoCo then takes the pickaxe's condim and friction for its
  contacts instead of the element-wise max with the other geom, so friction
  randomisation of the pickaxe takes effect (hand geoms keep the default 1.0).
  Nominal values are unchanged: max(1.0, 1.0) = 1.0, condim 6 either way."""
  return EntityCfg(
    spec_fn=lambda: _pickaxe_spec(priority, mass_scale),
    init_state=EntityCfg.InitialStateCfg(pos=(0.0, 0.0, 3.0)),
  )
