"""Checks for the highspeed_stride3_gait_sprint10 pieces (CPU only).

    python -m pytest tests/test_sprint10.py -q

* the three sprint10 cfgs against sprint9: heading weight, yaw disturbance,
  heading-dash share, payload corners / ramp, envelope filters; Gap: CaT gap and
  self-collision weight; Spread: default pose only, same nominal height;
* the spread pose by FK: wheels 2 cm forward / 4 cm back, level, same height;
* ``shift_default_pose.py --to spread`` keeps the joint targets.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "mjlab"))
sys.path.insert(0, str(ROOT / "tests"))


def test_sprint10_cfgs():
    pytest.importorskip("mjlab")
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import highspeed_stride3_gait_sprint9_env_cfg as s9
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import highspeed_stride3_gait_sprint10_env_cfg as s10

    base = s10.dhav1w_highspeed_stride3_gait_sprint10_env_cfg()
    assert base.rewards["heading_hold"].weight == -2.5
    assert tuple(base.events["yaw_moment"].params["torque_range"]) == (-4.0, 4.0)
    assert base.commands["twist"].dash_heading_frac == 0.45
    p = base.events["payload"].params
    assert p["corner_frac"] == 0.5 and p["severity_start"] == 0.75 and p["ramp_steps"] == 300 * 24
    e = base.curriculum["speed_envelope"].params
    assert (e["max_payload_kg"], e["min_friction"], e["margin"]) == (2.0, 0.5, 0.5)
    cat = base.observations["cat"].terms["cat_delta"].params
    assert cat["wheel_gap_margin"] == 0.03 and base.rewards["self_collision"].weight == -3.0
    assert base.scene.entities["robot"].init_state.joint_pos["FL_thigh_joint"] == 0.65

    gap = s10.dhav1w_highspeed_stride3_gait_sprint10_gap_env_cfg()
    gc = gap.observations["cat"].terms["cat_delta"].params
    assert (gc["wheel_gap_margin"], gc["wheel_gap_lookahead"]) == (0.06, 0.06)
    assert gap.rewards["self_collision"].weight == -10.0

    spr = s10.dhav1w_highspeed_stride3_gait_sprint10_spread_env_cfg()
    jp = spr.scene.entities["robot"].init_state.joint_pos
    assert (jp["FL_thigh_joint"], jp["RR_calf_joint"]) == (0.5912, -1.2977)
    assert spr.commands["base_pose"].default_height == pytest.approx(0.44049)
    assert spr.scene.entities["robot"].init_state.pos == s9.dhav1w_highspeed_stride3_gait_sprint9_env_cfg().scene.entities["robot"].init_state.pos


def test_spread_pose_fk():
    mujoco = pytest.importorskip("mujoco")
    pytest.importorskip("mjlab")
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_stride3_gait_sprint10_env_cfg import SPREAD_POSE
    m = mujoco.MjModel.from_xml_path(str(ROOT / "xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml"))
    d = mujoco.MjData(m)

    def wheels(pose):
        d.qpos[:] = 0
        d.qpos[3:7] = [1, 0, 0, 0]
        for leg, (t, c) in pose.items():
            d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{leg}_thigh_joint")]] = t
            d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{leg}_calf_joint")]] = c
        mujoco.mj_forward(m, d)
        b = d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")]
        return {leg: d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{leg}_wheel")] - b for leg in pose}

    nom = wheels({"FL": (0.65, -1.44), "FR": (0.65, -1.44), "RL": (0.87, -1.37528), "RR": (0.87, -1.37528)})
    spr = wheels(SPREAD_POSE)
    for leg, dx in (("FL", 0.02), ("FR", 0.02), ("RL", -0.04), ("RR", -0.04)):
        assert spr[leg][0] - nom[leg][0] == pytest.approx(dx, abs=2e-3), leg
        assert spr[leg][2] == pytest.approx(nom[leg][2], abs=2e-3), leg


def test_shift_to_spread_keeps_targets():
    pytest.importorskip("mjlab")
    sdp = pytest.importorskip("shift_default_pose")
    from test_sprint9 import _random_actor
    hist = 12
    sd = _random_actor(hist)
    old = {k: v.clone() for k, v in sd.items()}
    d_old, d_new = sdp.pose_vector(sdp.get_pose("nominal")), sdp.pose_vector(sdp.get_pose("spread"))
    dq, beta = sdp.shift_vectors(d_old, d_new)
    s_a = sdp.frame_shift(dq, beta, hist, estimator=False)
    sdp.shift_first_layer(sd, "mlp.0", s_a, extra=3)
    sdp.shift_first_layer(sd, "estimator.0", sdp.frame_shift(dq, beta, hist, estimator=True))
    sd["mlp.6.bias"] = (sd["mlp.6.bias"].double() + beta).float()
    x = torch.randn(16, 60 * hist, dtype=torch.float64)
    scale = torch.tensor(sdp.SCALE * 4, dtype=torch.float64)
    t_old = d_old + scale * sdp._forward(old, x, hist, True)
    t_new = d_new + scale * sdp._forward(sd, x + s_a, hist, True)
    assert (t_old - t_new).abs().max() < 1e-4


def test_speed_probe_cfg():
    pytest.importorskip("mjlab")
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import highspeed_stride3_gait_sprint10_speed_env_cfg as sp
    from xterra_loco.mjlab.tasks.velocity.mdp import curriculums as xc
    c = sp.dhav1w_highspeed_stride3_gait_sprint10_speed_env_cfg()
    R = c.rewards
    assert R["sprint_speed"].weight == 3.0 and R["sprint_speed"].params["v_ceiling"] == 9.5
    assert R["calf_speed_reserve"].params["u0"] == 0.9 and R["thigh_speed_reserve"].params["u0"] == 0.9
    assert tuple(R["thigh_speed_reserve"].params["asset_cfg"].joint_names) == (
        "FL_thigh_joint", "FR_thigh_joint", "RL_thigh_joint", "RR_thigh_joint")
    assert R["stance_stroke"].params["s_max"] == 6.0 and R["touchdown_cycle"].params["f_max"] == 5.0
    assert R["base_height"].params["_relax"] == 1.0 and R["overspeed"].weight == -1.0
    assert c.curriculum["speed_envelope"].func is xc.speed_envelope_schedule
    assert c.curriculum["speed_levels"].params["x_max"] == 9.5
    for a in c.scene.entities["robot"].articulation.actuators:
        assert a.delay_max_lag == 4
        assert (a.stiffness, a.damping) in ((40.0, 1.0), (0.0, 0.5))
    assert c.commands["twist"].rel_dash_envs == 0.55
    assert c.events["payload"].params["shift_z"] == pytest.approx((0.0, 0.042))


def test_envelope_schedule_steps_and_pauses():
    import types
    from xterra_loco.mjlab.tasks.velocity.mdp import curriculums as xc
    from test_sprint9 import _Twist
    term = _Twist(8)
    env = types.SimpleNamespace(command_manager=types.SimpleNamespace(get_term=lambda n: term),
                                common_step_counter=0, device="cpu")
    for _ in range(10):
        env.common_step_counter += 2400
        xc.speed_envelope_schedule(env, torch.arange(2), start_hi=6.8, max_hi=7.4, step=0.2, period_steps=2400)
    assert env._xt_envelope["hi"] == pytest.approx(7.4) and term.cfg.dash_range[1] == pytest.approx(7.4)
    env2 = types.SimpleNamespace(command_manager=types.SimpleNamespace(get_term=lambda n: _Twist(8)),
                                 common_step_counter=0, device="cpu", _xt_speed_fall_frac=0.5)
    for _ in range(5):
        env2.common_step_counter += 2400
        xc.speed_envelope_schedule(env2, torch.arange(2), start_hi=6.8, max_hi=9.5, period_steps=2400)
    assert env2._xt_envelope["hi"] == pytest.approx(6.8)


def test_speed_probe_stage2():
    pytest.importorskip("mjlab")
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import highspeed_stride3_gait_sprint10_speed_env_cfg as sp
    p = sp.dhav1w_highspeed_stride3_gait_sprint10_speed2_env_cfg().curriculum["speed_envelope"].params
    assert (p["start_hi"], p["fall_max"], p["max_hi"]) == (7.2, 0.30, 9.5)
    p1 = sp.dhav1w_highspeed_stride3_gait_sprint10_speed_env_cfg().curriculum["speed_envelope"].params
    assert (p1["start_hi"], p1["fall_max"]) == (6.8, 0.15)


def test_speed3_cfg():
    pytest.importorskip("mjlab")
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import highspeed_stride3_gait_sprint10_speed3_env_cfg as s3
    from xterra_loco.mjlab.tasks.velocity.mdp import curriculums as xc
    c = s3.dhav1w_highspeed_stride3_gait_sprint10_speed3_env_cfg()
    env = c.curriculum["speed_envelope"]
    assert env.func is xc.speed_envelope_follow
    assert (env.params["start_hi"], env.params["max_hi"], env.params["fall_max"]) == (7.8, 9.0, 0.30)
    assert env.params["max_payload_kg"] == 2.0 and env.params["min_friction"] == 0.5
    R = c.rewards
    assert R["airborne_share_excess"].weight == -3.0 and R["stance_brake_power"].weight == -0.5
    assert R["soft_landing"].weight == -0.004 and R["launch_accel"].params["a_ref"] == 3.0
    pl = c.events["payload"].params
    assert pl["mass_range"] == (5.0, 11.0) and pl["zero_frac"] == 0.30
    assert abs(pl["shift_x"][1] - 0.042) < 1e-6 and abs(pl["shift_z"][1] - 0.084) < 1e-6
    # unchanged: motor reserve, kp/kd live in the robot cfg
    assert R["calf_speed_reserve"].params["u0"] == 0.9 and R["thigh_speed_reserve"].params["u0"] == 0.9


def test_speed5_cfg():
    pytest.importorskip("mjlab")
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import highspeed_stride3_gait_sprint10_speed3_env_cfg as s3
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import highspeed_stride3_gait_sprint10_speed5_env_cfg as s5
    from xterra_loco.mjlab.tasks.velocity.mdp import curriculums as xc
    from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
    a = s3.dhav1w_highspeed_stride3_gait_sprint10_speed3_env_cfg()
    c = s5.dhav1w_highspeed_stride3_gait_sprint10_speed5_env_cfg()
    R = c.rewards
    for name in ("wheel_brake", "touchdown_rim_match"):
        assert R[name].params["absolute_spin"] is True and R[name].weight == a.rewards[name].weight
        assert "absolute_spin" not in a.rewards[name].params          # Speed3 itself is unchanged
    assert (R["wheel_brake"].weight, R["touchdown_rim_match"].weight) == (-0.02, -3.0)
    h = R["stance_leg_height"]
    assert h.func is xr.stance_leg_height and h.weight == 4.0
    assert (h.params["h0"], h.params["h1"], h.params["command_name"]) == (0.32, 0.40, "twist_target")
    assert "airborne_share_excess" not in R and R["stance_brake_power"].weight == -0.5
    gen = c.scene.terrain.terrain_generator
    assert {k: v.proportion for k, v in gen.sub_terrains.items()} == {"flat": 0.78, "random_rough": 0.14,
                                                                     "obstacles": 0.08}
    env = c.curriculum["speed_envelope"]
    assert env.func is xc.speed_envelope_ratio
    assert (env.params["start_hi"], env.params["max_hi"], env.params["ratio_up"]) == (7.8, 9.0, 0.84)
    assert c.events["payload"].params == a.events["payload"].params  # Speed3's payload
    assert set(R) - set(a.rewards) == {"stance_leg_height"} and set(a.rewards) - set(R) == {"airborne_share_excess"}
    p = s5.dhav1w_highspeed_stride3_gait_sprint10_speed5_env_cfg(play=True)
    assert set(p.scene.terrain.terrain_generator.sub_terrains) == {"flat", "random_rough", "obstacles"}


def test_speed6_cfg():
    pytest.importorskip("mjlab")
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import highspeed_stride3_gait_sprint10_speed5_env_cfg as s5
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import highspeed_stride3_gait_sprint10_speed6_env_cfg as s6
    from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
    a = s5.dhav1w_highspeed_stride3_gait_sprint10_speed5_env_cfg()
    c = s6.dhav1w_highspeed_stride3_gait_sprint10_speed6_env_cfg()
    R = c.rewards
    assert set(R) - set(a.rewards) == {"front_touchdown_ahead", "front_stance_pitch_up"} and not set(a.rewards) - set(R)
    rim = R["touchdown_rim_match"]
    assert rim.params["one_sided"] is True and rim.params["absolute_spin"] is True and rim.weight == -3.0
    assert "one_sided" not in a.rewards["touchdown_rim_match"].params          # Speed5 unchanged
    fa = R["front_touchdown_ahead"]
    assert fa.func is xr.touchdown_ahead_of_hip and fa.weight == -5.0
    assert fa.params["wheel_ids"] == (0, 1) and (fa.params["x_max"], fa.params["x_scale"]) == (0.02, 0.05)
    assert fa.params["asset_cfg"].body_names == ("FL_thigh_link", "FR_thigh_link")
    assert fa.params["site_cfg"].site_names == ("FL_axle", "FR_axle")
    pu = R["front_stance_pitch_up"]
    assert pu.func is xr.stance_pitch_up and pu.weight == -0.5 and pu.params["wheel_ids"] == (0, 1)
    h = R["stance_leg_height"].params
    assert (h["h0"], h["h1"]) == (0.36, 0.41)
    env = c.curriculum["speed_envelope"].params
    assert (env["start_hi"], env["ratio_up"], env["max_hi"]) == (8.0, 0.80, 9.0)
    for k in ("payload", "push_force", "motor_strength"):
        assert c.events[k].params == a.events[k].params
    s6.dhav1w_highspeed_stride3_gait_sprint10_speed6_env_cfg(play=True)


def test_touchdown_ahead_and_pitch_up_terms():
    """Front landing term: touchdown position corrected by stroke x contact time;
    pitch term: nose-up rate only while a front wheel is down."""
    pytest.importorskip("mjlab")
    from types import SimpleNamespace
    from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
    B = 1
    # heading +x; hips at x = 0.2, axles at 0.2 + [0.10, 0.00]; base 7 m/s, axles 3 m/s -> stroke 4
    data = SimpleNamespace(
        heading_w=torch.zeros(B),
        body_link_pos_w=torch.tensor([[[0.2, 0.1, 0.4], [0.2, -0.1, 0.4]]]),
        site_pos_w=torch.tensor([[[0.30, 0.1, 0.09], [0.20, -0.1, 0.09]]]),
        root_link_lin_vel_w=torch.tensor([[7.0, 0.0, 0.0]]),
        site_lin_vel_w=torch.tensor([[[3.0, 0.0, 0.0], [3.0, 0.0, 0.0]]]),
        root_link_ang_vel_b=torch.tensor([[0.0, -2.0, 0.0]]))
    asset = SimpleNamespace(data=data)
    first = torch.tensor([[True, True, False, False]])
    contact = SimpleNamespace(
        data=SimpleNamespace(current_contact_time=torch.tensor([[0.01, 0.0, 0.0, 0.0]])),
        compute_first_contact=lambda dt: first)
    cmd = SimpleNamespace(get_command=lambda name: torch.tensor([[8.0, 0.0, 0.0]]))
    env = SimpleNamespace(scene={"robot": asset, "c": contact}, step_dt=0.02, command_manager=cmd)
    cfg = SimpleNamespace(name="robot", body_ids=[0, 1], site_ids=[0, 1])
    r = xr.touchdown_ahead_of_hip(env, "c", "twist", cfg, cfg, wheel_ids=(0, 1), x_max=0.02, x_scale=0.05)
    # FL: x 0.10 + 4 * 0.01 = 0.14 -> (0.14 - 0.02) / 0.05 = 2.4 -> clamp 2.0; FR: 0.00 -> 0
    assert abs(float(r[0]) - 2.0) < 1e-5
    stance = SimpleNamespace(data=SimpleNamespace(current_contact_time=torch.tensor([[0.0, 0.0, 0.03, 0.0]])))
    env.scene["c"] = stance
    assert float(xr.stance_pitch_up(env, "c", "twist", wheel_ids=(0, 1), asset_cfg=cfg)[0]) == 0.0
    stance.data.current_contact_time = torch.tensor([[0.0, 0.02, 0.0, 0.0]])
    assert abs(float(xr.stance_pitch_up(env, "c", "twist", wheel_ids=(0, 1), asset_cfg=cfg)[0]) - 2.0) < 1e-5


def test_speed3b_cfg():
    pytest.importorskip("mjlab")
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import highspeed_stride3_gait_sprint10_speed3_env_cfg as s3
    a = s3.dhav1w_highspeed_stride3_gait_sprint10_speed3_env_cfg()
    b = s3.dhav1w_highspeed_stride3_gait_sprint10_speed3b_env_cfg()
    pa, pb = a.events["payload"].params, b.events["payload"].params
    assert pa["mass_range"] == (5.0, 11.0) and pb["mass_range"] == (0.0, 10.0)
    assert abs(pb["shift_x"][1] - 0.021) < 1e-6 and pb["corner_frac"] == 0.2 and pb["zero_frac"] == 0.30
    for k in ("airborne_share_excess", "stance_brake_power", "soft_landing", "launch_accel"):
        assert a.rewards[k].weight == b.rewards[k].weight
    assert a.curriculum["speed_envelope"].params == b.curriculum["speed_envelope"].params


def test_speed4_cfg():
    pytest.importorskip("mjlab")
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import highspeed_stride3_gait_sprint10_speed4_env_cfg as s4
    from xterra_loco.mjlab.tasks.velocity.mdp import curriculums as xc
    c = s4.dhav1w_highspeed_stride3_gait_sprint10_speed4_env_cfg()
    gen = c.scene.terrain.terrain_generator
    assert {k: v.proportion for k, v in gen.sub_terrains.items()} == {"flat": 0.55, "random_rough": 0.38,
                                                                     "obstacles": 0.07}
    assert gen.sub_terrains["random_rough"].noise_range == (0.005, 0.06)
    assert c.commands["twist_target"].caps == {"random_rough": (6.0, 9.0), "obstacles": (5.0, 9.0)}
    R = c.rewards
    assert "airborne_share_excess" not in R and R["stance_brake_power"].weight == -0.25
    assert R["heading_hold"].weight == -2.5 and R["soft_landing"].weight == -0.004
    pl = c.events["payload"].params
    assert pl["mass_range"] == (0.0, 10.0) and pl["severity_start"] == 0.5 and pl["ramp_steps"] > 0
    assert abs(pl["shift_x"][1] - 0.042) < 1e-6
    assert c.events["push_force"].params["force_magnitude"] == (100.0, 250.0)
    assert c.events["push_force"].params["push_relax"] == 0.0
    assert c.events["yaw_moment"].params["torque_range"] == (-3.0, 3.0)
    env = c.curriculum["speed_envelope"]
    assert env.func is xc.speed_envelope_ratio
    assert (env.params["start_hi"], env.params["max_hi"], env.params["ratio_up"]) == (7.8, 9.5, 0.80)
    p = s4.dhav1w_highspeed_stride3_gait_sprint10_speed4_env_cfg(play=True)
    assert set(p.scene.terrain.terrain_generator.sub_terrains) == {"flat", "random_rough", "obstacles"}


class _Robot:
    def __init__(self, vx):
        import torch
        self.data = type("D", (), {})()
        self.data.root_link_lin_vel_b = torch.stack([vx, torch.zeros_like(vx), torch.zeros_like(vx)], 1)


def test_envelope_ratio_rises_and_holds():
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    from xterra_loco.mjlab.tasks.velocity.mdp import curriculums as xc
    n = 8
    cfg = SimpleNamespace(dash_range=(4.5, 7.8), evaldash_range=None, step_range_hi=None, cruise_range=None,
                          launch_window_s=0.0, dash_terrain_ranges={})
    term = SimpleNamespace(cfg=cfg, is_dash_episode=torch.ones(n, dtype=torch.bool),
                           command=torch.tensor([[7.6, 0.0, 0.0]] * n), robot=_Robot(torch.full((n,), 6.4)))
    env = SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda name: term), device="cpu",
                          episode_length_buf=torch.full((n,), 400), step_dt=0.02, common_step_counter=0)
    kw = dict(period_steps=10, min_samples=1, min_friction=0.0, columns=(), max_payload_kg=99.0)
    xc.speed_envelope_ratio(env, None, **kw)
    env.common_step_counter = 10
    out = xc.speed_envelope_ratio(env, None, **kw)          # 6.4 / 7.6 = 0.84 >= 0.83 -> +0.2
    assert abs(float(out["envelope_hi"]) - 8.0) < 1e-6 and cfg.dash_range[1] == pytest.approx(8.0)
    term.command = torch.tensor([[8.0, 0.0, 0.0]] * n)      # commands now at the new top
    term.robot = _Robot(torch.full((n,), 5.0))              # robot stops following: ratio falls, top holds
    for k in range(20, 400, 10):
        env.common_step_counter = k
        out = xc.speed_envelope_ratio(env, None, **kw)
    assert float(out["envelope_ratio"]) < 0.83 and float(out["envelope_hi"]) < 8.3


def test_wheel_spin_speed_absolute():
    """A wheel carried by a sweeping leg: absolute spin = wheel + thigh + calf
    joint rates + the base rate about the (hip-tilted) axle."""
    pytest.importorskip("mjlab")
    import math
    from types import SimpleNamespace
    from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
    legs = ("FL", "FR", "RL", "RR")
    names = [f"{leg}_{j}_joint" for leg in legs for j in ("hip", "thigh", "calf", "wheel")]
    qd = torch.zeros(1, 16)
    q = torch.zeros(1, 16)
    qd[0, 3], qd[0, 1], qd[0, 2] = 30.0, 8.0, 1.5          # FL wheel, thigh, calf
    qd[0, 15], qd[0, 13] = 40.0, -5.0                      # RR wheel, thigh (swinging forward)
    q[0, 12] = 0.3                                         # RR hip abduction
    data = SimpleNamespace(joint_vel=qd, joint_pos=q, root_link_ang_vel_b=torch.tensor([[0.7, 2.0, -1.0]]))
    asset = SimpleNamespace(joint_names=names, data=data)
    wheel_cfg = SimpleNamespace(joint_ids=[3, 7, 11, 15])
    assert torch.equal(xr.wheel_spin_speed(asset, wheel_cfg, absolute=False), qd[:, [3, 7, 11, 15]])
    w = xr.wheel_spin_speed(asset, wheel_cfg, absolute=True)[0]
    assert abs(float(w[0]) - (30.0 + 8.0 + 1.5 + 2.0)) < 1e-5
    assert abs(float(w[1]) - 2.0) < 1e-5 and abs(float(w[2]) - 2.0) < 1e-5
    assert abs(float(w[3]) - (40.0 - 5.0 + 2.0 * math.cos(0.3) - 1.0 * math.sin(0.3))) < 1e-5
    # a skid-free sweep: v_axle = (joint + thigh) * R; the joint-speed "rim" misreads it by thigh * R
    assert abs((float(w[0]) - 30.0) * 0.086 - 0.989) < 1e-3

