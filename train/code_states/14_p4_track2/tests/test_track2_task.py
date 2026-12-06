"""Phase4-Track2: Phase4-Track with the three faults measured on its final checkpoint removed
(scripts/term_probe.py, model 3900): robots that leave the world end as a timeout and not as a
fall, the front and rear wheel of one side must keep apart, and the obstacle column reaches the
problem statement's 10 cm at the rows the fleet trains on."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from mjlab.tasks.velocity import mdp as mjlab_mdp
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase4_track2_env_cfg import dhav1w_phase4_track2_env_cfg
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase4_track_env_cfg import dhav1w_phase4_track_env_cfg
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

REPO = Path(__file__).resolve().parents[1]
SITE = SceneEntityCfg("robot")
SITE.site_ids = [0, 1, 2, 3]            # FL, FR, RL, RR


def _clearance_env(points):
    robot = SimpleNamespace(data=SimpleNamespace(site_pos_w=torch.tensor([points], dtype=torch.float32)))
    return SimpleNamespace(num_envs=1, device="cpu", scene={"robot": robot})


def test_wheel_clearance_can_be_limited_to_some_pairs():
    kw = dict(site_cfg=SITE, pairs=((0, 2), (1, 3)), d_safe=0.38, d_touch=0.18)
    stance = [[0.23, 0.20, 0.0], [0.23, -0.20, 0.0], [-0.31, 0.20, 0.0], [-0.31, -0.20, 0.0]]
    assert xr.wheel_clearance(_clearance_env(stance), **kw).item() == 0.0            # 0.54 m
    # The fast gait's closest approach on the left side (0.29 m); the right side is at 0.42 m.
    stride = [[0.10, 0.20, 0.0], [0.18, -0.20, 0.0], [-0.19, 0.20, 0.0], [-0.24, -0.20, 0.0]]
    assert xr.wheel_clearance(_clearance_env(stride), **kw).item() == pytest.approx(0.45, abs=1e-5)
    # A narrow left-right track is not this term's business.
    narrow = [[0.23, 0.05, 0.0], [0.23, -0.05, 0.0], [-0.31, 0.20, 0.0], [-0.31, -0.20, 0.0]]
    assert xr.wheel_clearance(_clearance_env(narrow), **kw).item() == 0.0
    both = [[0.00, 0.20, 0.0], [0.00, -0.20, 0.0], [-0.18, 0.20, 0.0], [-0.18, -0.20, 0.0]]
    assert xr.wheel_clearance(_clearance_env(both), **kw).item() == pytest.approx(2.0)


def test_leaving_the_world_is_a_timeout_in_training_only():
    cfg = dhav1w_phase4_track2_env_cfg(stage=5)
    out = cfg.terminations["out_of_bounds"]
    assert out.func is mjlab_mdp.out_of_terrain_bounds and out.time_out is True
    assert out.params == {"margin": 2.0}
    for name in ("fell_over", "self_collision", "base_contact", "bad_root_state"):
        assert cfg.terminations[name].time_out is False
    assert "out_of_bounds" not in dhav1w_phase4_track_env_cfg(stage=5).terminations
    assert "out_of_bounds" not in dhav1w_phase4_track2_env_cfg(play=True, stage=5).terminations


def test_same_side_wheels_are_kept_apart_from_before_the_stride_brings_them_close():
    R = dhav1w_phase4_track2_env_cfg(stage=5).rewards
    fa = R["wheel_clearance_fore_aft"]
    assert fa.func is xr.wheel_clearance and fa.weight == -2.0
    assert fa.params["pairs"] == ((0, 2), (1, 3))
    assert (fa.params["d_safe"], fa.params["d_touch"]) == (0.38, 0.18)
    assert tuple(fa.params["site_cfg"].site_names) == ("FL_axle", "FR_axle", "RL_axle", "RR_axle")
    assert fa.params["site_cfg"].preserve_order is True
    wc = R["wheel_clearance"]                                   # Track's all-pairs term stays
    assert wc.weight == -1.0 and wc.params["d_safe"] == 0.26 and "pairs" not in wc.params


def test_obstacles_reach_ten_centimetres_and_the_rest_is_track():
    new, old = dhav1w_phase4_track2_env_cfg(stage=5), dhav1w_phase4_track_env_cfg(stage=5)
    g_new, g_old = (c.scene.terrain.terrain_generator for c in (new, old))
    lo, hi = g_new.sub_terrains["obstacles"].obstacle_height_range
    assert (lo, hi) == (0.05, 0.12)
    assert lo + (hi - lo) * 13 / 19 == pytest.approx(0.098, abs=1e-3)    # row 13 of 20
    assert list(g_new.sub_terrains) == list(g_old.sub_terrains)
    assert [s.proportion for s in g_new.sub_terrains.values()] == [s.proportion for s in g_old.sub_terrains.values()]
    assert (g_new.size, g_new.num_rows, g_new.border_width) == (g_old.size, g_old.num_rows, g_old.border_width)
    assert set(new.rewards) == set(old.rewards) | {"wheel_clearance_fore_aft"}
    for name, term in old.rewards.items():
        assert new.rewards[name].weight == term.weight, name
    assert set(new.terminations) == set(old.terminations) | {"out_of_bounds"}
    assert new.commands["twist"].turn_accel_budget == old.commands["twist"].turn_accel_budget
    assert new.curriculum["speed_levels"].params == old.curriculum["speed_levels"].params


def test_track2_task_registered_at_stage5():
    code = (
        "import xterra_loco.mjlab.tasks.velocity.config.dhav1w\n"
        "from mjlab.tasks.registry import list_tasks, load_env_cfg\n"
        "t = 'xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Track2'\n"
        "assert t in list_tasks()\n"
        "c = load_env_cfg(t)\n"
        "assert c.terminations['out_of_bounds'].time_out\n"
        "assert 'wheel_clearance_fore_aft' in c.rewards\n"
        "print('TRACK2_OK')\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "XT_STAGE"}
    env.update(PYTHONUTF8="1", PYTHONPATH=str(REPO))
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True,
                         text=True, encoding="utf-8", errors="replace", timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "TRACK2_OK" in out.stdout
