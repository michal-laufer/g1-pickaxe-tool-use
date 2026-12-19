"""Unitree G1 with Dex3 hands whose fingers are welded in the pickaxe grip pose.

The robot is mjlab's G1 (29 actuated joints, same actuators and collisions); only the
MuJoCo model changes: the rubber hands are replaced by Dex3 hands with every finger
segment fixed in a grasp pose solved by optimization (each segment touches a 35 mm
handle without penetrating it). The fingers are not actuated, so the action space
stays 29-D.

Meshes: the 16 Dex3 meshes ship with this package (from Unitree's ``unitree_ros``,
``dexterous_hand_description/dex3_1``); all other G1 meshes are read from mjlab.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import G1_XML, get_g1_robot_cfg
from mjlab.entity import EntityCfg

ASSETS = Path(__file__).parent / "assets"
G1_DEX3_GRIP_XML = ASSETS / "g1_dex3_grip.xml"
DEX3_MESHES = ASSETS / "meshes"


def _g1_dex3_grip_spec() -> mujoco.MjSpec:
  xml = G1_DEX3_GRIP_XML.read_text(encoding="utf-8")
  # Upstream G1 meshes from mjlab; Dex3 meshes from this package (absolute paths
  # take precedence over meshdir).
  xml = xml.replace(
    'meshdir="assets"', f'meshdir="{(G1_XML.parent / "assets").as_posix()}"'
  )
  for p in DEX3_MESHES.glob("*.STL"):
    xml = xml.replace(f'file="{p.name}"', f'file="{p.as_posix()}"')
  return mujoco.MjSpec.from_string(xml)


def get_robot_cfg() -> EntityCfg:
  cfg = get_g1_robot_cfg()
  cfg.spec_fn = _g1_dex3_grip_spec
  return cfg
