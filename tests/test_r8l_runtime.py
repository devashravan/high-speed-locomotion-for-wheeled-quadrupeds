"""rl_ownfast r8l: grade masks from the pyramid geometry, fixed slope commands, masked reward terms, leg / wheel BC split.
Run with XT_D2_MIX_FLAT and XT_S_FRAC=0.4 set as in the launcher, and XT_R8L_POSE=0.25 to cover the leg arm."""
from __future__ import annotations

import math
import os
import warnings

import pytest
import torch


@pytest.fixture(scope="module")
def env():
    os.environ.setdefault("XT_R8L_POSE", "0.25")
    from mjlab.envs import ManagerBasedRlEnv
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_r8l_env_cfg as m
    cfg = m.r8l_env_cfg(play=False)
    cfg.seed = 11
    cfg.scene.num_envs = 512
    cfg.events.pop("push_force", None)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        e = ManagerBasedRlEnv(cfg, device=device)
    e.reset()
    yield e
    e.close()


def _place(env, ids, dx, yaw):
    """Put envs ``ids`` at tile-local x offset ``dx`` (y = 0) with heading ``yaw``, on the terrain surface (z unchanged)."""
    from mjlab.utils.lab_api.math import quat_from_euler_xyz
    robot = env.scene["robot"]
    pos = robot.data.root_link_pos_w[ids].clone()
    pos[:, 0] = env.scene.env_origins[ids, 0] + dx
    pos[:, 1] = env.scene.env_origins[ids, 1]
    z = torch.zeros(ids.numel(), device=env.device)
    q = quat_from_euler_xyz(z, z, torch.full_like(z, yaw))
    robot.write_root_link_pose_to_sim(torch.cat((pos, q), dim=1), env_ids=ids)
    env.sim.forward()


def test_grade_geometry(env):
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_r6b_env_cfg as r6b
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_r8l_env_cfg as m
    inv = m._geom(env)[0]
    sl = r6b._mask(env)
    down, up = (sl & ~inv).nonzero().squeeze(1), (sl & inv).nonzero().squeeze(1)
    assert down.numel() > 5 and up.numel() > 5
    lo, hi = math.tan(math.radians(20)) - 1e-3, math.tan(math.radians(25)) + 1e-3
    # platform centre: flat
    _place(env, torch.cat((down, up)), 0.0, 0.0)
    g, ramp = m.slope_grade(env)
    assert not bool(ramp[down].any()) and not bool(ramp[up].any())
    # 5 m out along +x, facing +x: descent on the pyramid (down tiles), ascent on the inverted one (up tiles)
    _place(env, torch.cat((down, up)), 5.0, 0.0)
    g, ramp = m.slope_grade(env)
    assert bool(ramp[down].all()) and bool(ramp[up].all())
    assert float(g[down].max()) < -lo + 2e-3 and float(g[down].min()) > -hi
    assert float(g[up].min()) > lo - 2e-3 and float(g[up].max()) < hi
    # facing back to the centre flips the sign; facing across the grade is ~0
    _place(env, down, 5.0, math.pi)
    assert float(m.slope_grade(env)[0][down].min()) > 0
    _place(env, down, 5.0, math.pi / 2)
    g, ramp = m.slope_grade(env)
    assert float(g[down].abs().max()) < 1e-4 and not bool(ramp[down].any())
    # other tiles: never a ramp
    assert not bool(m.slope_grade(env)[1][~sl].any())


def test_slope_commands(env):
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_r6b_env_cfg as r6b
    tw = env.command_manager.get_term("twist")
    sl = r6b._mask(env)
    tw._resample_command(torch.arange(env.num_envs, device=env.device))
    c = tw.vel_command_b
    mv = sl & ~tw.is_standing_env
    assert int(mv.sum()) > 10
    vals = set(round(float(v), 3) for v in c[mv, 0])
    assert vals <= {3.0, 4.0, 5.0} and len(vals) >= 2, vals
    assert float(c[mv, 1:].abs().max()) == 0.0


def test_rewards_and_logs(env):
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_r8l_env_cfg as m
    rm = env.reward_manager
    for n in ("r8l_ascent", "r8l_descent", "r8_progress", "r6b_over", *m.POSE_TERMS):
        assert n in rm.active_terms, n
    for n in m.POSE_TERMS:
        assert rm.get_term_cfg(n).func.__name__.startswith("r8l_ramp_"), n
    assert rm.get_term_cfg("r8_progress").func.__name__.startswith("r8l_ramp_")
    assert rm.get_term_cfg("r6b_over").func.__name__.startswith("r8l_desc_")
    assert "r8_acc" not in env.termination_manager.active_terms
    for _ in range(3):
        env.step(torch.zeros(env.num_envs, 16, device=env.device))
    out = m._r8l_stats(env, torch.arange(env.num_envs, device=env.device))
    assert "r8l_asc_steps" in out and "r8l_desc_steps" in out


def test_masked_wrapper_scales_only_ramp(env):
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_r8l_env_cfg as m
    ones = lambda e: torch.ones(e.num_envs, device=e.device)
    mv, asc, desc, *_ = m._ramp_state(env)
    v = m._masked(ones, "ramp", 0.25)(env)
    assert torch.allclose(v[asc | desc], torch.full_like(v[asc | desc], 0.25))
    assert torch.allclose(v[~(asc | desc)], torch.ones_like(v[~(asc | desc)]))


def test_bc_split():
    from xterra_loco.mjlab.rl.r8l_bc import LEGS, WHEELS, R8lBCPPO
    obj = R8lBCPPO.__new__(R8lBCPPO)
    obj._sb_scale, obj._leg_scale = 0.25, 0.05
    W = torch.full((3, 16), 0.25)
    rows = torch.tensor([True, False, True])
    held = torch.tensor([False, False, True])
    # bypass the parent: test the post-processing only
    import xterra_loco.mjlab.rl.r6b_bc as r6b_bc
    orig = r6b_bc.R6bBCPPO._r1_weights
    r6b_bc.R6bBCPPO._r1_weights = lambda self, obs: (W.clone(), None, {"r6b_slope_move": rows, "r6_hip_hold": held})
    try:
        out, _, _ = obj._r1_weights(None)
    finally:
        r6b_bc.R6bBCPPO._r1_weights = orig
    assert torch.allclose(out[0, LEGS], torch.full((12,), 0.05)) and torch.allclose(out[0, WHEELS], torch.full((4,), 0.25))
    assert torch.allclose(out[1], torch.full((16,), 0.25))
    assert torch.allclose(out[2, [0, 4, 8, 12]], torch.full((4,), 0.25))          # held hips untouched
    assert torch.allclose(out[2, [1, 2, 5, 6]], torch.full((4,), 0.05))
