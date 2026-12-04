"""Run 5 (Phase3-Safe): Robust + any self-contact ends the episode (as the evaluator scores it),
the self-contact penalty x10, 30 % of the payload envs at the corners of the problem statement's
COM envelope, and xTerra's 2 m drop column back in the terrain mix."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from mjlab.tasks.velocity import mdp as mjlab_mdp

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase3_robust_env_cfg import dhav1w_phase3_robust_env_cfg
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase3_safe_env_cfg import dhav1w_phase3_safe_env_cfg
from xterra_loco.mjlab.terrains import HfDropPlatformTerrainCfg

REPO = Path(__file__).resolve().parents[1]
M0, C0 = 8.07906075, (0.0, 0.0, -0.011647)   # trunk mass and COM in dhav1w.xml


def test_safe_env_cfg():
    cfg = dhav1w_phase3_safe_env_cfg(stage=5)
    rob = dhav1w_phase3_robust_env_cfg(stage=5)
    gen = cfg.scene.terrain.terrain_generator
    assert list(gen.sub_terrains) == list(rob.scene.terrain.terrain_generator.sub_terrains) + ["drop2m"]
    drop = gen.sub_terrains["drop2m"]
    assert isinstance(drop, HfDropPlatformTerrainCfg)
    assert (drop.drop_height, drop.min_drop, drop.platform_size) == (2.0, 0.2, 3.0)
    assert abs(sum(s.proportion for s in gen.sub_terrains.values()) - 1.0) < 1e-9
    term = cfg.terminations["self_collision"]
    assert term.func is mjlab_mdp.illegal_contact and term.params["sensor_name"] == "self_contact"
    assert not term.time_out
    assert cfg.rewards["self_collision"].weight == -10.0
    for name in cfg.rewards:
        if name != "self_collision":
            assert cfg.rewards[name].weight == rob.rewards[name].weight, name
    assert set(cfg.rewards) == set(rob.rewards)
    p = cfg.events["base_inertia"].params
    assert p["corner_frac"] == 0.3
    assert cfg.commands["twist"].terrain_target_caps["drop2m"] == 1.5
    caps = cfg.curriculum["terrain_target_caps"].params
    assert caps["caps"]["drop2m"] == (1.5, 3.0) and caps["exam_min_row"]["drop2m"] == 13
    for g in ("actor", "critic", "estimator_target"):
        assert list(cfg.observations[g].terms) == list(rob.observations[g].terms), g
    assert list(cfg.actions) == list(rob.actions)


def test_payload_corner_ranges_are_a_box_payload_at_the_envelope_corners():
    """alpha = 0.5 ln((m0 + m) / m0), t = m / (m0 + m) (p - c0) for m = 8..12 kg mounted at
    p = (+-0.07, +-0.07, +0.14) m: the ranges cover exactly that."""
    import math

    p = dhav1w_phase3_safe_env_cfg(stage=5).events["base_inertia"].params
    for m in (8.0, 10.0, 12.0):
        a = 0.5 * math.log((M0 + m) / M0)
        txy = m / (M0 + m) * 0.07
        t3 = m / (M0 + m) * (0.14 - C0[2])
        assert p["corner_alpha_range"][0] - 1e-3 <= a <= p["corner_alpha_range"][1] + 1e-3
        assert p["corner_txy_range"][0] - 1e-3 <= txy <= p["corner_txy_range"][1] + 1e-3
        assert p["corner_t3_range"][0] - 1e-3 <= t3 <= p["corner_t3_range"][1] + 1e-3


def test_self_contact_termination_fires_on_any_contact():
    found = torch.tensor([[0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 2.0]])
    env = SimpleNamespace(scene={"self_contact": SimpleNamespace(
        data=SimpleNamespace(found=found, force_history=None))})
    out = mjlab_mdp.illegal_contact(env, sensor_name="self_contact", force_threshold=0.0)
    assert out.tolist() == [False, True, True]


def test_safe_play_cfg_keeps_the_drop_and_the_termination():
    cfg = dhav1w_phase3_safe_env_cfg(play=True, stage=5)
    assert "drop2m" in cfg.scene.terrain.terrain_generator.sub_terrains
    assert "self_collision" in cfg.terminations
    assert "push_force" not in cfg.events and not cfg.curriculum


def test_safe_task_registered_at_stage5():
    code = (
        "import xterra_loco.mjlab.tasks.velocity.config.dhav1w\n"
        "from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg\n"
        "t = 'xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Safe'\n"
        "assert t in list_tasks()\n"
        "c = load_env_cfg(t)\n"
        "assert 'self_collision' in c.terminations and 'drop2m' in c.scene.terrain.terrain_generator.sub_terrains\n"
        "r = load_rl_cfg(t)\n"
        "assert r.algorithm.entropy_coef == 0.001 and r.actor.distribution_cfg['std_range'][1] == 0.4\n"
        "print('SAFE_OK')\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "XT_STAGE"}
    env.update(PYTHONUTF8="1", PYTHONPATH=str(REPO))
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True,
                         text=True, encoding="utf-8", errors="replace", timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "SAFE_OK" in out.stdout
