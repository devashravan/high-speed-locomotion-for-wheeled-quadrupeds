"""Stage M.24 (ClearGap): the wheel-cylinder clearance geometry, the barrier, and the config deltas against Clear.

    pytest tests/test_clear_gap.py -q
"""

from __future__ import annotations

import math
from dataclasses import asdict

import pytest
import torch

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401  (registers the tasks)
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from xterra_loco.mjlab.tasks.velocity.mdp.rewards import cylinder_pair_clearance

B = ("xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRef"
     "Lat15SpeedUnlockTile40PrivLat12AbsCaps")
SUFFIX = "H12BlendXml-Dhav1w-Phase1"
CLEAR, GAP = B + "Clear" + SUFFIX, B + "ClearGap" + SUFFIX
R, H = 0.086, 0.027
Y = torch.tensor([[0.0, 1.0, 0.0]])


def _gap(dx=0.0, dy=0.0, dz=0.0, axis_b=Y):
    pa = torch.zeros(1, 3)
    pb = torch.tensor([[dx, dy, dz]])
    return float(cylinder_pair_clearance(pa, pb, Y, axis_b, R, H))


# ---------------------------------------------------------------- geometry
def test_coplanar_wheels_gap_is_the_radial_distance_minus_a_diameter():
    assert _gap(dx=0.30) == pytest.approx(0.30 - 2 * R)
    assert _gap(dx=0.12, dz=0.16) == pytest.approx(0.20 - 2 * R)  # x-z distance 0.2


def test_touching_and_overlapping_wheels():
    assert _gap(dx=2 * R) == pytest.approx(0.0, abs=1e-6)
    assert _gap(dx=0.16) == pytest.approx(0.16 - 2 * R)  # -0.012: penetration


def test_side_by_side_wheels_are_apart_by_the_axial_gap():
    # Same x-z position, 8 cm apart laterally: the gap is axial, 0.08 - 2 x 0.027.
    assert _gap(dy=0.08) == pytest.approx(0.08 - 2 * H)


def test_a_corner_gap_combines_both():
    g = _gap(dx=2 * R + 0.03, dy=2 * H + 0.04)
    assert g == pytest.approx(math.hypot(0.03, 0.04))


def test_overlap_in_both_directions_returns_the_shallower_penetration():
    assert _gap(dx=2 * R - 0.01, dy=2 * H - 0.03) == pytest.approx(-0.01)


def test_tilted_axes_pad_the_reach_so_the_gap_is_conservative():
    # Axes 0.3 rad apart: each is 0.15 rad off the mean, so the radial reach is R cos + H sin per wheel.
    tilt = torch.tensor([[0.0, math.cos(0.3), math.sin(0.3)]])
    phi = 0.15
    assert _gap(dx=0.2, axis_b=tilt) == pytest.approx(0.2 - 2 * (R * math.cos(phi) + H * math.sin(phi)), abs=1e-5)
    assert _gap(dx=0.2, axis_b=tilt) < _gap(dx=0.2)  # never larger than the parallel-axis gap
    # Side by side: the mean axis is itself tilted by phi, so the 0.08 m offset projects to 0.08 cos(phi) along it.
    axial = 0.08 * math.cos(phi) - 2 * (H * math.cos(phi) + R * math.sin(phi))
    assert _gap(dy=0.08, axis_b=tilt) == pytest.approx(axial, abs=1e-5)
    assert _gap(dy=0.08, axis_b=tilt) < _gap(dy=0.08)


# ---------------------------------------------------------------- config
def test_clear_gap_replaces_only_the_same_side_clearance_term():
    old, new = load_env_cfg(CLEAR), load_env_cfg(GAP)
    assert set(old.rewards) - set(new.rewards) == {"leg_pair_clearance_xz"}
    assert set(new.rewards) - set(old.rewards) == {"wheel_pair_clearance"}
    for k in set(old.rewards) & set(new.rewards):
        assert (old.rewards[k].weight, repr(dict(old.rewards[k].params))) == (
            new.rewards[k].weight, repr(dict(new.rewards[k].params))), k
    t = new.rewards["wheel_pair_clearance"]
    assert t.weight == -5.0 and t.func.__name__ == "wheel_pair_clearance"
    p = t.params
    assert p["pairs"] == ((0, 2), (1, 3)) and p["radius"] == R and p["half_len"] == H and p["safe_gap"] == 0.05
    assert tuple(p["asset_cfg"].body_names) == ("FL_wheel", "FR_wheel", "RL_wheel", "RR_wheel")
    for sec in ("terminations", "events", "curriculum", "commands"):
        assert repr(getattr(old, sec)) == repr(getattr(new, sec)), sec
    assert list(old.observations["actor"].terms) == list(new.observations["actor"].terms)
    assert list(old.observations["critic"].terms) == list(new.observations["critic"].terms)


def test_play_config_builds_and_keeps_the_termination():
    cfg = load_env_cfg(GAP, play=True)
    assert "wheel_pair_clearance" in cfg.rewards and "self_collision" in cfg.terminations


def test_rl_cfg_and_network_are_clears_so_model_6800_resumes_strictly():
    assert asdict(load_rl_cfg(GAP)) == asdict(load_rl_cfg(CLEAR))


# ---------------------------------------------------------------- live env against MuJoCo's own geometry
def test_the_term_on_the_live_env_matches_mujoco_geom_distance():
    """Random leg poses on the built ClearGap env: the reward term against the same barrier computed from
    ``mujoco.mj_geomDistance`` between the wheel collision geoms (CPU MuJoCo, same qpos). Checks the body order, the
    wheel axis convention and the simulator data path, and that the conservative gap never misses a near pair."""
    import mujoco
    import numpy as np
    from mjlab.envs import ManagerBasedRlEnv

    from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

    cfg = load_env_cfg(GAP)
    n = 64
    cfg.scene.num_envs = n
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    try:
        env.reset()
        rob = env.scene["robot"]
        tc = env.reward_manager.get_term_cfg("wheel_pair_clearance")
        assert [rob.body_names[i] for i in tc.params["asset_cfg"].body_ids] == ["FL_wheel", "FR_wheel", "RL_wheel", "RR_wheel"]
        assert torch.all(xr.wheel_pair_clearance(env, **tc.params) == 0.0)  # default pose: wheels far apart
        g = torch.Generator().manual_seed(0)
        q = rob.data.default_joint_pos.clone()
        lim = rob.data.soft_joint_pos_limits
        for j in [i for i in range(16) if i % 4 != 3]:  # leg joints, not wheels
            q[:, j] = torch.rand(n, generator=g) * (lim[:, j, 1] - lim[:, j, 0]) + lim[:, j, 0]
        rob.write_joint_state_to_sim(q, torch.zeros_like(q))
        env.sim.forward()
        ours = xr.wheel_pair_clearance(env, **tc.params).numpy()

        p = tc.params
        mm = env.sim.mj_model
        md = mujoco.MjData(mm)
        gid = {leg: mm.geom(f"robot/{leg}_wheel_collision").id for leg in ("FL", "FR", "RL", "RR")}
        qpos = np.asarray(env.sim.data.qpos)
        ref = np.zeros(n)
        for i in range(n):
            md.qpos[:] = qpos[i]
            mujoco.mj_kinematics(mm, md)
            for a, b in (("FL", "RL"), ("FR", "RR")):
                d = mujoco.mj_geomDistance(mm, md, gid[a], gid[b], 0.3, None)
                # mj_geomDistance sometimes reports ~0 for cylinders far apart (7 of 2718 random poses with centres
                # > 38 cm apart, MuJoCo 3.10). Each wheel fits in a sphere of radius |(R, H)|, so the gap is at least
                # the centre distance minus two of those: a reading below that bound is MuJoCo's error, not a touch.
                lb = np.linalg.norm(md.geom_xpos[gid[a]] - md.geom_xpos[gid[b]]) - 2 * np.hypot(p["radius"], p["half_len"])
                d = max(d, lb)
                c = max(d, p["min_gap"])
                ref[i] += max(p["safe_gap"] - c, 0.0) ** 2 / p["safe_gap"] ** 2
        assert (ref > 0).sum() >= 3, "the random poses should bring some wheel pairs within the margin"
        bad = np.nonzero(ours < ref - 0.05)[0]
        assert bad.size == 0, ("the conservative gap must not under-charge a near pair", bad, ours[bad], ref[bad])
        assert np.corrcoef(ref, ours)[0, 1] > 0.95
    finally:
        env.close()
