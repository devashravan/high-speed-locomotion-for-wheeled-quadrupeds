"""Stage M.27 (drive posture: thigh sweep, stance knee extension, stance wheel push) and the terrain-level remap by
column name on a resume across a terrain change.

    pytest tests/test_m27_drive.py -q
"""

from __future__ import annotations

from dataclasses import asdict
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401  (registers the tasks)
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from xterra_loco.mjlab.rl.runner import TerrainCurriculumMixin

B = ("xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRef"
     "Lat15SpeedUnlockTile40PrivLat12AbsCaps")
S = "H12BlendXml-Dhav1w-Phase1"
CLEAR, BOTH = B + "Clear" + S, B + "ClearStackWheelGapSpeed" + S
DRIVE, CSW_DRIVE = B + "ClearDrive" + S, B + "ClearStackWheelGapSpeedDrive" + S
DRIVE_TERMS = {"stance_knee_band", "stance_thigh_sweep", "stance_wheel_drive", "leg_load_balance"}


def _key(t):
    return (t.func, t.weight, repr(t.params))


# ---------------------------------------------------------------- configs
@pytest.mark.parametrize("base,task", [(CLEAR, DRIVE), (BOTH, CSW_DRIVE)])
def test_drive_adds_only_its_three_terms(base, task):
    a, b = load_env_cfg(base), load_env_cfg(task)
    extra = {"front_touchdown_overreach"} if task == CSW_DRIVE else set()
    assert set(b.rewards) - set(a.rewards) == DRIVE_TERMS | extra and not set(a.rewards) - set(b.rewards)
    reach_band = {"front_touchdown_reach"} if task == CSW_DRIVE else set()
    for k in set(a.rewards) - {"calf_over_no_load"} - reach_band:
        assert _key(a.rewards[k]) == _key(b.rewards[k]), k
    assert (a.rewards["calf_over_no_load"].weight, b.rewards["calf_over_no_load"].weight) == (-15.0, -45.0)
    R = b.rewards
    assert (R["stance_knee_band"].weight, R["stance_thigh_sweep"].weight, R["stance_wheel_drive"].weight,
            R["leg_load_balance"].weight) == (-6.0, 2.0, 2.0, -2.0)
    assert (R["stance_knee_band"].params["q_lower"], R["stance_knee_band"].params["q_upper"]) == (-1.45, -1.15) and R["stance_knee_band"].params["terrains"] == ("flat", "random_rough")
    for g in ("actor", "critic"):
        assert list(a.observations[g].terms) == list(b.observations[g].terms)
    assert asdict(load_rl_cfg(task)) == asdict(load_rl_cfg(CLEAR))
    assert repr(a.events) == repr(b.events) and repr(a.terminations) == repr(b.terminations)
    load_env_cfg(task, play=True)


def test_drive_terms_ramp_in():
    single = load_env_cfg(DRIVE).curriculum
    assert set(single["drive_ramp"].params["terms"]) == DRIVE_TERMS
    both = load_env_cfg(CSW_DRIVE).curriculum
    assert "drive_ramp" not in both  # one ramp per env: the drive terms join the wheel ramp
    assert DRIVE_TERMS <= set(both["wheel_headroom_ramp"].params["terms"])
    assert list(both)[-1] == "stack_levels"


# ---------------------------------------------------------------- terrain remap
def test_remap_keeps_levels_by_column_name():
    saved_names = ["flat", "random_rough", "obstacles", "blocks", "drop", "uneven"]
    names = saved_names + ["bars"]
    n = 700
    old_types = torch.arange(n) % 6
    old_levels = torch.where(old_types == 0, 15, torch.where(old_types == 3, 4, 10))
    new_types = torch.arange(n) % 7
    terrain = SimpleNamespace(terrain_types=new_types.clone(), terrain_levels=torch.zeros(n, dtype=torch.long))
    lv, ty = TerrainCurriculumMixin._remap_levels_by_name(terrain, old_levels, old_types, saved_names, names, 20)
    assert torch.equal(ty, new_types)
    assert torch.all(lv[new_types == 0] == 15) and torch.all(lv[new_types == 3] == 4)
    assert torch.all(lv[new_types == 5] == 10)  # uneven: same name, carried
    assert torch.all(lv[new_types == 6] == 0)  # bars: new column, fresh
    lv, _ = TerrainCurriculumMixin._remap_levels_by_name(terrain, old_levels, old_types, saved_names, names, 8)
    assert int(lv.max()) == 7  # clamped to the grid


# ---------------------------------------------------------------- live env
@pytest.fixture(scope="module")
def env():
    from mjlab.envs import ManagerBasedRlEnv

    cfg = load_env_cfg(DRIVE)
    cfg.scene.num_envs = 16
    e = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    e.reset()
    yield e
    e.close()


def test_thigh_sweep_velocity_matches_mujoco_jacobian(env):
    """The thigh's part of the axle velocity, (qd a) x (p_axle - p_thigh), against mj_jacSite's thigh column."""
    from mjlab.utils.lab_api.math import quat_apply

    rob = env.scene["robot"]
    t = env.reward_manager.get_term_cfg("stance_thigh_sweep").params
    q = rob.data.default_joint_pos.clone()
    v = torch.zeros_like(q)
    th = [rob.joint_names.index(f"{l}_thigh_joint") for l in ("FL", "FR", "RL", "RR")]
    q[:, th] = torch.tensor([0.77, 0.78, 1.15, 1.17])
    v[:, th] = 5.0
    rob.write_joint_state_to_sim(q, v)
    env.sim.forward()
    B, W = env.num_envs, 4
    quat = rob.data.body_link_quat_w[:, t["thigh_body_cfg"].body_ids]
    y = torch.zeros(B * W, 3)
    y[:, 1] = 1.0
    axis = quat_apply(quat.reshape(-1, 4), y).view(B, W, 3)
    r = rob.data.site_pos_w[:, t["site_cfg"].site_ids] - rob.data.body_link_pos_w[:, t["thigh_body_cfg"].body_ids]
    ours = torch.cross(5.0 * axis, r, dim=-1)[0].numpy()  # env 0
    mm, md = env.sim.mj_model, mujoco.MjData(env.sim.mj_model)
    md.qpos[:] = np.asarray(env.sim.data.qpos)[0]
    mujoco.mj_kinematics(mm, md)
    mujoco.mj_comPos(mm, md)
    for k, leg in enumerate(("FL", "FR", "RL", "RR")):
        jac = np.zeros((3, mm.nv))
        mujoco.mj_jacSite(mm, md, jac, None, mm.site(f"robot/{leg}_axle").id)
        col = jac[:, mm.jnt_dofadr[mm.joint(f"robot/{leg}_thigh_joint").id]] * 5.0
        assert np.allclose(ours[k], col, atol=1e-3), (leg, ours[k], col)  # float32 sim data


def test_knee_and_wheel_terms_on_the_live_env(env):
    from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

    rm = env.reward_manager
    for name in DRIVE_TERMS:
        assert rm.get_term_cfg(name).weight == 0.0  # ramp starts at 0
        out = rm.get_term_cfg(name).func(env, **rm.get_term_cfg(name).params)
        assert out.shape == (env.num_envs,) and torch.isfinite(out).all() and (out >= 0).all(), name
    p = rm.get_term_cfg("stance_knee_band").params
    ids = p["asset_cfg"].joint_ids
    assert [env.scene["robot"].joint_names[i] for i in ids] == [f"{l}_calf_joint" for l in ("FL", "FR", "RL", "RR")]
    p = rm.get_term_cfg("stance_wheel_drive").params
    xr.stance_wheel_drive(env, **p)
    from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import WHEEL_JOINT_DAMPING, WHEEL_JOINT_FRICTIONLOSS

    b, f = env._xt_wheel_loss[tuple(p["wheel_cfg"].joint_ids)]
    assert torch.allclose(b, torch.full_like(b, WHEEL_JOINT_DAMPING)) and torch.allclose(f, torch.full_like(f, WHEEL_JOINT_FRICTIONLOSS))


def test_load_balance_charges_only_an_uneven_split(env):
    """Equal RMS use across the legs costs 0; one leg of a type carrying the load costs that type's capped CV excess;
    the term reads the 16 joints type-major."""
    from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

    p = env.reward_manager.get_term_cfg("leg_load_balance").params
    names = [env.scene["robot"].joint_names[i] for i in p["asset_cfg"].joint_ids]
    assert names[:4] == [f"{l}_hip_joint" for l in ("FL", "FR", "RL", "RR")] and names[-4:] == [f"{l}_wheel_joint" for l in ("FL", "FR", "RL", "RR")]
    orig = xr.dc_torque_use
    try:
        cmd = env.command_manager.get_command("twist")
        cmd[:, 0] = 3.0
        xr.dc_torque_use = lambda e, a, j: torch.full((e.num_envs, 16), 0.5)
        env._xt_load_ema = None
        assert torch.allclose(xr.leg_load_balance(env, **p), torch.zeros(env.num_envs))
        one = torch.zeros(env.num_envs, 16)
        one[:, 4] = 0.8  # FL thigh carries all the thigh load: CV = sqrt(3) > dead zone + cap
        one[:, [0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15]] = 0.5
        xr.dc_torque_use = lambda e, a, j: one
        env._xt_load_ema = None
        assert torch.allclose(xr.leg_load_balance(env, **p), torch.full((env.num_envs,), 1.0))
    finally:
        xr.dc_torque_use = orig
        env._xt_load_ema = None


def test_knee_band_charges_both_ends(env):
    """0 inside [-1.45, -1.15]; 1 at -1.60 (crouch) and at -1.00 (too straight), for legs in stance at speed on flat."""
    from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

    p = dict(env.reward_manager.get_term_cfg("stance_knee_band").params)
    rob = env.scene["robot"]
    ids = p["asset_cfg"].joint_ids
    orig_gate, orig_mask, orig_stance = xr.speed_gate, xr._terrain_mask, xr._stance_mask
    try:
        xr.speed_gate = lambda e, c, a, b: torch.ones(e.num_envs)
        xr._terrain_mask = lambda e, t: torch.ones(e.num_envs, dtype=torch.bool)
        xr._stance_mask = lambda e, s, f: torch.ones(e.num_envs, 4)
        for q, want in ((-1.30, 0.0), (-1.45, 0.0), (-1.15, 0.0), (-1.60, 1.0), (-1.00, 1.0)):
            qq = rob.data.joint_pos.clone()
            qq[:, ids] = q
            rob.write_joint_state_to_sim(qq, torch.zeros_like(qq))
            assert torch.allclose(xr.stance_knee_band(env, **p), torch.full((env.num_envs,), want), atol=1e-4), q
    finally:
        xr.speed_gate, xr._terrain_mask, xr._stance_mask = orig_gate, orig_mask, orig_stance


def test_csw_drive_front_landing_band_and_csw_both_untouched():
    both, drive = load_env_cfg(BOTH).rewards, load_env_cfg(CSW_DRIVE).rewards
    assert both["front_touchdown_reach"].params["x_hi"] == 0.12 and "front_touchdown_overreach" not in both
    r, o = drive["front_touchdown_reach"], drive["front_touchdown_overreach"]
    assert (r.params["x_lo"], r.params["x_hi"], r.weight) == (0.0, 0.05, 3.0)
    assert (o.func, o.params["x_lo"], o.params["x_hi"], o.weight) == (r.func, 0.07, 0.12, -3.0)
    assert {k: v for k, v in o.params.items() if k not in ("x_lo", "x_hi")} == {k: v for k, v in r.params.items() if k not in ("x_lo", "x_hi")}
    assert "front_touchdown_overreach" in load_env_cfg(CSW_DRIVE).curriculum["wheel_headroom_ramp"].params["terms"]
    assert "front_touchdown_reach" not in load_env_cfg(DRIVE).rewards  # only_drive has no reach term


def test_rank_sweeps_payload_filter_and_constrained_pick(tmp_path):
    import json
    import subprocess
    import sys

    def run(folder, cases):
        for (g, c), m in cases.items():
            d = tmp_path / folder / g / c
            d.mkdir(parents=True)
            base = {"fell": False, "end_reason": "distance", "self_collision": False, "leg_speed_peak_frac": 1.0,
                    "wheel_speed_peak": 40.0, "dash_time_s": None}
            (d / "metrics.json").write_text(json.dumps({"metrics": {**base, **m}}))
    run("fast_unsafe", {("A", "dash_flat_s0"): {"dash_time_s": 18.0}, ("C", "m10_none_s0"): {}, ("C", "m25_none_s0"): {},
                        ("E", "bars_s0"): {"self_collision": True}})
    run("slow_safe", {("A", "dash_flat_s0"): {"dash_time_s": 20.0}, ("C", "m10_none_s0"): {},
                      ("C", "m25_none_s0"): {"fell": True}, ("E", "bars_s0"): {}})
    out = subprocess.run([sys.executable, "scripts/rank_sweeps.py", str(tmp_path / "fast_unsafe"), str(tmp_path / "slow_safe"),
                          "--max-payload", "10", "--constrained", "--min-pass", "3", "--max-selfcol", "0"],
                         capture_output=True, text=True, check=True).stdout
    lines = out.splitlines()
    assert any(l.startswith("slow_safe") and " 3 " in l for l in lines)  # 3 runs: the 25 kg case is dropped
    pick = out.split("constrained")[1]
    assert "slow_safe" in pick and "fast_unsafe" not in pick
