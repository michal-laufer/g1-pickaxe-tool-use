"""The robustness options of scripts/evaluate.py change only what they name, in the
config, without running a simulation."""

import argparse
import importlib.util
import re
from pathlib import Path

import pytest
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import G1_ARTICULATION

from g1_pickaxe.env_cfg import PICKAXE_MASS_KG, pickaxe_env_cfg

_spec = importlib.util.spec_from_file_location(
  "evaluate", Path(__file__).parents[1] / "scripts" / "evaluate.py"
)
evaluate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(evaluate)


def _opts(delay_ms=0.0, pd_scale=1.0, tool_mass=PICKAXE_MASS_KG, push_scale=0.0):
  return argparse.Namespace(
    delay_ms=delay_ms, pd_scale=pd_scale, tool_mass=tool_mass, push_scale=push_scale
  )


@pytest.mark.parametrize("play", [True, False])
def test_defaults_change_nothing(play):
  cfg = pickaxe_env_cfg(play=play)
  ref = pickaxe_env_cfg(play=play)
  evaluate.apply_perturbations(cfg, _opts())
  # Function addresses (spec_fn lambdas) differ between two builds; nothing else.
  addr = re.compile(r" at 0x[0-9A-Fa-f]+")
  assert addr.sub("", repr(cfg)) == addr.sub("", repr(ref))


def test_delay_in_physics_steps():
  cfg = pickaxe_env_cfg(play=True)
  evaluate.apply_perturbations(cfg, _opts(delay_ms=20.0))
  acts = cfg.scene.entities["robot"].articulation.actuators
  assert {(a.delay_min_lag, a.delay_max_lag) for a in acts} == {(4, 4)}
  # mjlab's shared G1 config is not mutated.
  assert {a.delay_max_lag for a in G1_ARTICULATION.actuators} == {0}
  with pytest.raises(AssertionError):
    evaluate.apply_perturbations(pickaxe_env_cfg(play=True), _opts(delay_ms=7.0))


def test_pd_scale_event():
  cfg = pickaxe_env_cfg(play=True)
  evaluate.apply_perturbations(cfg, _opts(pd_scale=0.8))
  ev = cfg.events["eval_pd_gains"]
  assert ev.mode == "startup"
  assert ev.params["kp_range"] == ev.params["kd_range"] == (0.8, 0.8)


def test_tool_mass():
  cfg = pickaxe_env_cfg(play=True)
  evaluate.apply_perturbations(cfg, _opts(tool_mass=2.6))
  model = cfg.scene.entities["pickaxe"].spec_fn().compile()
  assert sum(model.body_mass) == pytest.approx(2.6, abs=1e-9)


@pytest.mark.parametrize("play", [True, False])
def test_push_scale(play):
  train_range = (
    pickaxe_env_cfg(play=False).events["push_robot"].params["velocity_range"]
  )
  cfg = pickaxe_env_cfg(play=play)
  evaluate.apply_perturbations(cfg, _opts(push_scale=2.0))
  got = cfg.events["push_robot"].params["velocity_range"]
  assert got == {k: (2 * lo, 2 * hi) for k, (lo, hi) in train_range.items()}
