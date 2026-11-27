"""Exp B3d "terrain, turn ladder": the turn-ladder command lane,
turn_ladder_level, straight_only and the config's changes against B3c (no
simulator)."""

import dataclasses
from types import SimpleNamespace

import torch
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase2_env_cfg_split_vpies_terrain_turn import (
    dhav1w_phase2_split_vpies_terrain_turn_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase2_env_cfg_split_vpies_terrain_yaw import (
    dhav1w_phase2_split_vpies_terrain_yaw_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.split_vpies_terrain_turn_rl_cfg import (
    dhav1w_split_vpies_terrain_turn_ppo_runner_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.split_vpies_terrain_yaw_rl_cfg import (
    dhav1w_split_vpies_terrain_yaw_ppo_runner_cfg,
)
from xterra_loco.mjlab.tasks.velocity.mdp import curriculums as xc
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.tasks.velocity.mdp.commands import XTerraVelocityCommand


def _twist_cfg():
    return dhav1w_phase2_split_vpies_terrain_turn_env_cfg().commands["twist"]


def _term(n, cfg, cap_x=6.0, standing=None, heading=None, forward=None):
    """An XTerraVelocityCommand without a simulator: only the state the lanes read."""
    t = object.__new__(XTerraVelocityCommand)
    t.cfg = dataclasses.replace(cfg, ranges=dataclasses.replace(cfg.ranges, lin_vel_x=(-1.0, cap_x)))
    t._env = SimpleNamespace(num_envs=n, device="cpu")
    t.vel_command_b, t.vel_command_w = torch.zeros(n, 3), torch.zeros(n, 3)
    b = lambda v: torch.tensor(v) if v is not None else torch.zeros(n, dtype=torch.bool)  # noqa: E731
    t.is_standing_env, t.is_heading_env, t.is_forward_env = b(standing), b(heading), b(forward)
    for k in ("is_probe_env", "is_lowspeed_env", "is_sprint_env", "is_atcap_env", "is_axis_only_env",
              "is_turn_ladder_env"):
        setattr(t, k, torch.zeros(n, dtype=torch.bool))
    t.probe_axis = torch.zeros(n, dtype=torch.long)
    t.time_since_resample = torch.zeros(n)
    t.column_cap_x, t.column_x_reverse = None, float("inf")
    t.turn_ladder_v = float(cfg.turn_ladder_v_start)
    return t


def _resample(t, ids):
    orig = UniformVelocityCommand._resample_command
    UniformVelocityCommand._resample_command = lambda self, env_ids: None  # sim-side sampling off
    try:
        t._resample_lanes(ids)
        t._apply_speed_coupling(ids)
    finally:
        UniformVelocityCommand._resample_command = orig


def test_ladder_lane_commands_hard_turns_under_the_ladder_speed():
    torch.manual_seed(0)
    cfg = dataclasses.replace(_twist_cfg(), rel_turn_ladder_envs=1.0, rel_atcap_envs=0.0, rel_lowspeed_envs=0.0,
                              rel_axis_only_envs=0.0, rel_probe_envs=0.0)
    n = 4000
    t = _term(n, cfg)
    for v in (2.5, 4.0):
        t.turn_ladder_v = v
        _resample(t, torch.arange(n))
        c = t.vel_command_b
        assert t.is_turn_ladder_env.all()
        assert (c[:, 0] >= 1.5 - 1e-6).all() and (c[:, 0] <= v + 1e-6).all() and (c[:, 1] == 0).all()
        wz_max = torch.clamp(6.0 / c[:, 0], max=1.5)
        frac = c[:, 2].abs() / wz_max
        assert (frac >= 0.6 - 1e-5).all() and (frac <= 1.0 + 1e-5).all()  # untouched by the 6 m/s^2 coupling
        assert 0.4 < (c[:, 2] > 0).float().mean() < 0.6
    assert c[:, 0].max() > 3.9  # reaches the ladder speed


def test_ladder_lane_skips_standing_heading_forward_and_is_disjoint():
    torch.manual_seed(1)
    cfg = dataclasses.replace(_twist_cfg(), rel_turn_ladder_envs=1.0, rel_atcap_envs=1.0, rel_lowspeed_envs=1.0,
                              rel_axis_only_envs=1.0, rel_probe_envs=1.0)
    t = _term(4, cfg, standing=[True, False, False, False], heading=[False, True, False, False],
              forward=[False, False, True, False])
    _resample(t, torch.arange(4))
    assert t.is_turn_ladder_env.tolist() == [False, False, False, True]
    for k in ("is_atcap_env", "is_lowspeed_env", "is_axis_only_env", "is_probe_env"):
        assert not getattr(t, k)[3], k


def test_ladder_lane_off_by_default():
    torch.manual_seed(2)
    base = dhav1w_phase2_split_vpies_terrain_yaw_env_cfg().commands["twist"]
    assert base.rel_turn_ladder_envs == 0.0
    t = _term(500, base)
    _resample(t, torch.arange(500))
    assert not t.is_turn_ladder_env.any()


def _ladder_env(err, mag, cnt, step_counter=10_000, v=2.5):
    term = SimpleNamespace(turn_ladder_v=v, metrics={
        "ladder_yaw_err": torch.tensor([err]), "ladder_yaw_mag": torch.tensor([mag]),
        "ladder_vx_sum": torch.tensor([2.0 * cnt]), "ladder_cnt": torch.tensor([cnt])})
    return SimpleNamespace(common_step_counter=step_counter,
                           command_manager=SimpleNamespace(get_term=lambda name: term)), term


def test_turn_ladder_level_up_down_and_bounds():
    kw = {"v_min": 2.5, "v_max": 6.0, "step": 0.25, "up_rel_err": 0.3, "down_rel_err": 0.5, "min_count": 100,
          "cooldown_steps": 480}
    env, term = _ladder_env(err=20.0, mag=100.0, cnt=200.0)  # 20 % error -> up
    out = xc.turn_ladder_level(env, torch.tensor([0]), "twist", **kw)
    assert term.turn_ladder_v == 2.75 and float(out["ladder_vx"]) == 2.0
    env.common_step_counter += 100  # inside the cooldown: no change
    xc.turn_ladder_level(env, torch.tensor([0]), "twist", **kw)
    assert term.turn_ladder_v == 2.75
    env, term = _ladder_env(err=60.0, mag=100.0, cnt=200.0)  # 60 % -> down, floored at v_min
    xc.turn_ladder_level(env, torch.tensor([0]), "twist", **kw)
    assert term.turn_ladder_v == 2.5
    env, term = _ladder_env(err=40.0, mag=100.0, cnt=200.0, v=4.0)  # 40 %: hold
    xc.turn_ladder_level(env, torch.tensor([0]), "twist", **kw)
    assert term.turn_ladder_v == 4.0
    env, term = _ladder_env(err=1.0, mag=100.0, cnt=50.0)  # window too small: no judgement
    xc.turn_ladder_level(env, torch.tensor([0]), "twist", **kw)
    assert term.turn_ladder_v == 2.5 and env._xt_ladder_win[3] == 50.0


def test_straight_only():
    c = torch.tensor([[6.0, 0.0, 0.0], [6.0, 0.0, 0.3], [4.0, 0.0, 1.0], [2.0, 0.0, 1.0]])
    env = SimpleNamespace(command_manager=SimpleNamespace(get_command=lambda name: c))
    out = xr.straight_only(env, lambda env, k: torch.full((4,), k), straight_accel_max=2.0, k=3.0)
    assert out.tolist() == [3.0, 3.0, 0.0, 3.0]


def test_config_changes_against_b3c():
    a, b = dhav1w_phase2_split_vpies_terrain_yaw_env_cfg(), dhav1w_phase2_split_vpies_terrain_turn_env_cfg()
    for part in ("observations", "actions", "terminations", "events"):
        assert repr(getattr(a, part)) == repr(getattr(b, part)), part
    assert repr(a.scene.terrain.terrain_generator) == repr(b.scene.terrain.terrain_generator)
    ta, tb = a.commands["twist"], b.commands["twist"]
    diff = {f.name for f in dataclasses.fields(ta) if repr(getattr(ta, f.name)) != repr(getattr(tb, f.name))}
    assert diff == {"rel_turn_ladder_envs"}
    assert tb.rel_turn_ladder_envs == 0.25 and tb.turn_ladder_v_start == 2.5 and tb.turn_ladder_vx_min == 1.5
    assert tb.turn_ladder_wz_frac == (0.6, 1.0) and tb.max_turn_accel == 6.0
    assert set(a.rewards) == set(b.rewards)
    changed = {n for n in a.rewards if repr(a.rewards[n]) != repr(b.rewards[n])}
    assert changed == {"sprint_speed", "launch_speed_deficit"}
    for n in changed:
        ra, rb = a.rewards[n], b.rewards[n]
        assert ra.func is rb.func is xr.tracking_relaxed_turn and ra.weight == rb.weight
        pa, pb = dict(ra.params), dict(rb.params)
        assert pb.pop("relax_func") is xr.straight_only and pb.pop("straight_func") is pa.pop("relax_func")
        assert pb.pop("straight_accel_max") == 2.0 and pa == pb
    assert set(b.curriculum) - set(a.curriculum) == {"turn_ladder"}
    lad = b.curriculum["turn_ladder"]
    assert lad.func is xc.turn_ladder_level
    assert lad.params == {"command_name": "twist", "v_min": 2.5, "v_max": 6.0, "step": 0.25, "up_rel_err": 0.3,
                          "down_rel_err": 0.5, "min_count": 20000, "cooldown_steps": 480}
    pa, pb = a.curriculum["speed_terrain_levels"].params, b.curriculum["speed_terrain_levels"].params
    assert {k for k in pb if repr(pa.get(k)) != repr(pb[k])} == {"start_level_by_column"}
    assert pb["start_level_by_column"] == {"uneven": 15, "potholes": 8, "blocks": 9, "hurdles": 6}
    assert pb["start_cap_by_column"] == {"flat": 6.0}
    play = dhav1w_phase2_split_vpies_terrain_turn_env_cfg(play=True)
    assert play.commands["twist"].rel_turn_ladder_envs == 0.0 and "turn_ladder" not in play.curriculum
    assert play.rewards["sprint_speed"].params["relax_func"] is xr.straight_only


def test_rl_cfg_is_b3c_with_its_own_experiment():
    da = dataclasses.asdict(dhav1w_split_vpies_terrain_yaw_ppo_runner_cfg())
    db = dataclasses.asdict(dhav1w_split_vpies_terrain_turn_ppo_runner_cfg())
    assert db.pop("experiment_name") == "mjlab/dhav1w_split_vpies_terrain_turn"
    da.pop("experiment_name")
    assert da == db and db["max_iterations"] == 150 and db["save_interval"] == 50
