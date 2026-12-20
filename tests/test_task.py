"""Fast checks that need no GPU and run no simulation: configs build, assets
compile with plain MuJoCo, and the reward count and tool mass match the evaluated
checkpoint's task."""

import mujoco
import pytest
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from g1_pickaxe import TASK_ID
from g1_pickaxe.env_cfg import PICKAXE_MASS_KG, START_FRAME, pickaxe_env_cfg


@pytest.mark.parametrize("play", [False, True])
def test_config_builds(play):
  cfg = pickaxe_env_cfg(play=play)
  assert len(cfg.rewards) == 99
  assert cfg.commands["motion"].start_frame == START_FRAME
  assert cfg.commands["motion"].cyclic
  assert "pickaxe_lost" in cfg.terminations
  assert ("loop_done" in cfg.terminations) is not play


def test_registered():
  assert len(load_env_cfg(TASK_ID).rewards) == 99
  assert load_rl_cfg(TASK_ID).experiment_name == "g1_pickaxe"


def test_pickaxe_mass():
  ent = pickaxe_env_cfg().scene.entities["pickaxe"]
  model = ent.spec_fn().compile()
  assert sum(model.body_mass) == pytest.approx(PICKAXE_MASS_KG, abs=1e-9)


def test_robot_compiles():
  model = pickaxe_env_cfg().scene.entities["robot"].spec_fn().compile()
  assert model.nq == 36  # free joint (7) + 29 body joints; fingers are welded
  assert model.nmesh == 49  # G1 meshes + 16 Dex3 meshes shipped in assets/
  assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MESH, "left_hand_palm_link") >= 0
