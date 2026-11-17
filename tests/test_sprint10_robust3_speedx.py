"""Robust3 and SpeedX configs (17 Nov) and the ``line_drift`` reward."""

import math
from types import SimpleNamespace

import torch

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_stride3_gait_sprint10_robust3_env_cfg import (
    dhav1w_highspeed_stride3_gait_sprint10_robust3_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_stride3_gait_sprint10_speedx_env_cfg import (
    dhav1w_highspeed_stride3_gait_sprint10_speedx_env_cfg,
    dhav1w_highspeed_stride3_gait_sprint10_speedx_kd1_env_cfg,
    dhav1w_highspeed_stride3_gait_sprint10_speedx_tall_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

_DROP = ("leg_saturation", "energy_eff_run", "front_touchdown_ahead", "front_stance_pitch_up")


def test_robust3_cfg():
    cfg = dhav1w_highspeed_stride3_gait_sprint10_robust3_env_cfg()
    tw = cfg.commands["twist"]
    assert "curbs" not in tw.terrain_speed_caps and "curbs_inv" not in tw.terrain_speed_caps
    assert {"curbs", "curbs_inv"} <= set(tw.dash_terrains)
    assert {"curbs", "curbs_inv"} <= set(tw.dash_terrain_ranges)
    assert cfg.commands["twist_target"].caps["curbs"] == (3.0, 9.0)
    assert "curbs" in cfg.curriculum["speed_envelope"].params["rough_columns"]
    assert cfg.rewards["launch_accel"].weight == 1.5
    assert cfg.rewards["line_drift"].weight == -1.0
    assert cfg.rewards["heading_hold"].params["max_err"] > 3.0
    gen = cfg.scene.terrain.terrain_generator
    assert abs(sum(t.proportion for t in gen.sub_terrains.values()) - 1.0) < 1e-6
    dhav1w_highspeed_stride3_gait_sprint10_robust3_env_cfg(play=True)


def _kd(cfg):
    return {a.target_names_expr: a.damping for a in cfg.scene.entities["robot"].articulation.actuators}


def test_speedx_cfgs():
    for fn, kd, h in ((dhav1w_highspeed_stride3_gait_sprint10_speedx_env_cfg, 0.5, 0.44049),
                      (dhav1w_highspeed_stride3_gait_sprint10_speedx_kd1_env_cfg, 1.0, 0.44049),
                      (dhav1w_highspeed_stride3_gait_sprint10_speedx_tall_env_cfg, 0.5, 0.4749)):
        cfg = fn()
        assert not set(_DROP) & set(cfg.rewards)
        d = _kd(cfg)
        thigh = d.get((".*_thigh_joint",), d.get((".*_hip_joint", ".*_thigh_joint")))
        assert thigh == kd
        assert d.get((".*_hip_joint",), 1.0) == 1.0 and d[(".*_calf_joint",)] == 1.0
        assert abs(cfg.commands["base_pose"].default_height - h) < 1e-4
        fn(play=True)


def _fake_env(pos, heading, cmd, since, step):
    data = SimpleNamespace(root_link_pos_w=pos, heading_w=heading)
    term = SimpleNamespace(time_since_resample=since)
    cm = SimpleNamespace(get_term=lambda n: term, get_command=lambda n: cmd)
    return SimpleNamespace(scene={"robot": SimpleNamespace(data=data)}, command_manager=cm,
                           episode_length_buf=torch.tensor([step, step]), step_dt=0.02, num_envs=2)


def test_line_drift():
    cmd = torch.tensor([[5.0, 0.0, 0.0], [5.0, 0.0, 0.5]])          # straight, turning
    h = torch.zeros(2)
    env = _fake_env(torch.zeros(2, 3), h, cmd, torch.zeros(2), 0)
    assert torch.allclose(xr.line_drift(env, "twist"), torch.zeros(2))
    # 10 m along, 0.7 m sideways, heading rotated (circling): lateral is 0.7
    env2 = _fake_env(torch.tensor([[10.0, 0.7, 0.0], [10.0, 0.7, 0.0]]), torch.full((2,), math.pi / 4),
                     cmd, torch.ones(2), 50)
    env2._xt_line_p0, env2._xt_line_dir = env._xt_line_p0, env._xt_line_dir
    r = xr.line_drift(env2, "twist")
    assert abs(float(r[0]) - 0.7) < 1e-5 and float(r[1]) == 0.0


def test_robust4_cfg():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_stride3_gait_sprint10_robust4_env_cfg import (
        dhav1w_highspeed_stride3_gait_sprint10_robust4_env_cfg,
    )
    cfg = dhav1w_highspeed_stride3_gait_sprint10_robust4_env_cfg()
    p = cfg.events["lane_payload"].params
    assert p["mass_range"] == p["mass_range_hard"] == (5.0, 10.0)
    assert p["com_scale"] == 1.0 and p["corner_frac"] == p["corner_frac_hard"]
    assert cfg.events["yaw_moment"].params["torque_range"] == cfg.events["yaw_moment"].params["torque_range_hard"]
    ap = cfg.events["payload"].params
    assert ap["mass_range"] == (5.0, 10.0) and abs(ap["shift_y"][1] - 0.056) < 1e-6
    assert cfg.commands["twist"].dash_straight_frac == 0.5
    assert cfg.rewards["line_drift"].weight == -2.0
    dhav1w_highspeed_stride3_gait_sprint10_robust4_env_cfg(play=True)
