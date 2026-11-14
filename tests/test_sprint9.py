"""Checks for the highspeed_stride3_gait_sprint9 pieces (CPU only).

    python -m pytest tests/test_sprint9.py -q

* the whole-robot COM payload: placement formula, the shift actually reached,
  pseudo-inertia additivity (mass / COM of trunk + box), and agreement with the
  hidden-check stand-in's payload placement;
* ``terminations.self_contact`` (found and force-history modes);
* ``curriculums.speed_envelope_follow``: rises with the reached speed, never
  falls, holds when the fall share is high, moves every lane;
* ``scripts/mjlab/shift_default_pose.py``: same joint targets after the pose
  change, mirror on and off (random weights);
* the sprint9 cfgs: latency 0-40 ms on every group, kp / kd untouched,
  self-contact termination, payload / push / motor events, reward-side command,
  envelope, tall pose and its nominal height (needs mjlab).
"""

from __future__ import annotations

import math
import sys
import types
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "mjlab"))

from xterra_loco.mjlab.tasks.velocity.mdp import curriculums as xc  # noqa: E402
from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as xdr  # noqa: E402
from xterra_loco.mjlab.tasks.velocity.mdp import terminations as xt  # noqa: E402


# --------------------------------------------------------------------------- #
# payload
# --------------------------------------------------------------------------- #
def test_payload_reaches_whole_body_shift():
    shift = torch.tensor([[0.07, -0.07, 0.14], [-0.07, 0.07, 0.0], [0.0, 0.0, 0.0]])
    m = torch.tensor([10.0, 15.0, 5.0])
    p, real = xdr.payload_target_position(shift, m)
    assert torch.allclose(real, shift, atol=1e-6)
    c0 = torch.tensor(xdr.DHAV1W_WHOLE_COM_B)
    M = xdr.DHAV1W_MASS_KG
    new_com = (M * c0 + m.unsqueeze(-1) * p) / (M + m.unsqueeze(-1))
    assert torch.allclose(new_com - c0, shift, atol=1e-6)


def test_light_payload_is_clipped_to_the_placement_box():
    p, real = xdr.payload_target_position(torch.tensor([[0.07, 0.07, 0.14]]), torch.tensor([1.0]))
    rel = p - torch.tensor(xdr.DHAV1W_WHOLE_COM_B)
    assert rel[0, 0] <= 0.30 + 1e-6 and rel[0, 1] <= 0.25 + 1e-6 and rel[0, 2] <= 0.55 + 1e-6
    assert (real.abs() < torch.tensor([0.07, 0.07, 0.14])).all()     # 1 kg cannot move the COM 7 cm
    _, zero = xdr.payload_target_position(torch.tensor([[0.07, 0.07, 0.14]]), torch.tensor([0.0]))
    assert torch.all(zero == 0)


def test_pseudo_inertia_of_trunk_plus_box():
    body = pytest.importorskip("mjlab.envs.mdp.dr.body")
    mb, cb = torch.tensor([[8.079]]), torch.tensor([[[0.0, 0.0, -0.011647]]])
    J = body._reconstruct_pseudo_inertia_J(mb, cb, torch.tensor([[[0.05, 0.1, 0.12]]]),
                                           torch.tensor([[[1.0, 0.0, 0.0, 0.0]]]))
    mp, pp = torch.tensor([[10.0]]), torch.tensor([[[0.2, -0.2, 0.37]]])
    Jp = body._reconstruct_pseudo_inertia_J(mp, pp, torch.tensor([[[0.01, 0.02, 0.03]]]),
                                            torch.tensor([[[1.0, 0.0, 0.0, 0.0]]]))
    mass, ipos, _, _ = body._decompose_pseudo_inertia_J(J + Jp)
    assert torch.allclose(mass, mb + mp, atol=1e-4)
    assert torch.allclose(ipos, (mb.unsqueeze(-1) * cb + mp.unsqueeze(-1) * pp) / (mb + mp).unsqueeze(-1), atol=1e-5)


def test_gate_and_training_place_the_payload_alike():
    gate = pytest.importorskip("hidden_gate_dhav1w")
    for kg in (10.0, 15.0):
        for shift in ((0.07, 0.07, 0.14), (-0.07, 0.07, 0.14), (0.07, -0.07, 0.0)):
            p_gate = torch.tensor(gate.payload_position(shift, kg))
            p_train, _ = xdr.payload_target_position(torch.tensor([shift]), torch.tensor([kg]))
            assert torch.allclose(p_gate.float(), p_train[0], atol=1e-4), (kg, shift)


# --------------------------------------------------------------------------- #
# self-contact termination
# --------------------------------------------------------------------------- #
def _env_with_sensor(found, force_hist=None):
    data = types.SimpleNamespace(found=torch.as_tensor(found, dtype=torch.float32),
                                 force=None if force_hist is None else torch.zeros(len(found), 1, 3),
                                 force_history=None if force_hist is None else torch.as_tensor(force_hist))
    return types.SimpleNamespace(scene={"self_contact": types.SimpleNamespace(data=data)})


def test_self_contact_found():
    env = _env_with_sensor([[0.0], [1.0], [0.0]])
    assert xt.self_contact(env).tolist() == [False, True, False]


def test_self_contact_force_history_catches_a_substep():
    hist = torch.zeros(2, 1, 4, 3)
    hist[1, 0, 2] = torch.tensor([0.0, 3.0, 0.0])        # one substep, 3 N
    env = _env_with_sensor([[0.0], [0.0]], hist)
    assert xt.self_contact(env, force_threshold=1.0).tolist() == [False, True]


# --------------------------------------------------------------------------- #
# envelope curriculum
# --------------------------------------------------------------------------- #
class _Twist:
    def __init__(self, n):
        self.cfg = types.SimpleNamespace(dash_range=(4.5, 6.9), evaldash_range=(6.3, 6.9), step_range_hi=(3.5, 6.9),
                                         cruise_range=(1.0, 6.9), cruise_bin=0.5, launch_window_s=6.0,
                                         dash_terrain_ranges={"random_rough": (4.5, 6.9), "obstacles": (4.5, 6.9)})
        self.n_cruise_bins = 12
        self.cruise_badness = torch.ones(12) * 0.3
        self.is_dash_episode = torch.ones(n, dtype=torch.bool)
        self.vx = torch.zeros(n)
        self.robot = types.SimpleNamespace(data=types.SimpleNamespace(root_link_lin_vel_b=None))
        self._cmd = torch.zeros(n, 3)

    @property
    def command(self):
        return self._cmd


def _env_env(n=64):
    term = _Twist(n)
    env = types.SimpleNamespace(command_manager=types.SimpleNamespace(get_term=lambda name: term),
                                episode_length_buf=torch.full((n,), 500), step_dt=0.02, common_step_counter=0,
                                device="cpu")
    return env, term


def _drive(env, term, v_body, cmd, steps, every=24):
    for _ in range(steps):
        env.common_step_counter += every
        term._cmd[:, 0] = cmd
        term.robot.data.root_link_lin_vel_b = torch.stack(
            [torch.full_like(term.vx, v_body), torch.zeros_like(term.vx), torch.zeros_like(term.vx)], dim=1)
        out = xc.speed_envelope_follow(env, torch.arange(4), rough_columns=("random_rough", "obstacles"),
                                       period_steps=240, min_samples=10, ema=0.5)
    return out


def test_envelope_rises_with_reached_speed_and_moves_every_lane():
    env, term = _env_env()
    _drive(env, term, v_body=6.8, cmd=6.9, steps=40)
    hi = env._xt_envelope["hi"]
    assert abs(hi - 7.4) < 1e-3, hi
    c = term.cfg
    assert c.dash_range[1] == hi and c.step_range_hi[1] == hi and c.cruise_range == (1.0, hi)
    assert c.evaldash_range == (hi - 0.6, hi)
    assert c.dash_terrain_ranges["random_rough"][1] == hi and c.dash_terrain_ranges["obstacles"][1] == hi
    assert term.n_cruise_bins == round((hi - 1.0) / 0.5) == term.cruise_badness.numel()


def test_envelope_never_falls_and_caps_at_max():
    env, term = _env_env()
    _drive(env, term, v_body=6.8, cmd=6.9, steps=40)
    out = _drive(env, term, v_body=5.0, cmd=7.0, steps=40)          # slower now: hold
    assert abs(float(out["envelope_hi"]) - 7.4) < 1e-3
    out = _drive(env, term, v_body=9.5, cmd=8.9, steps=40)
    assert float(out["envelope_hi"]) == 9.0


def test_envelope_ignores_rough_columns_and_heavy_payloads():
    env, term = _env_env()
    flat = torch.zeros(64, dtype=torch.bool)
    flat[:32] = True
    term._column_mask = lambda ids, names: flat[ids]
    env._xt_payload_kg = torch.zeros(64)
    env._xt_payload_kg[16:32] = 14.0
    for _ in range(40):
        env.common_step_counter += 24
        term._cmd[:, 0] = 6.9
        v = torch.full((64,), 4.5)
        v[:16] = 6.8                     # flat, light: the only ones that count
        term.robot.data.root_link_lin_vel_b = torch.stack([v, torch.zeros(64), torch.zeros(64)], dim=1)
        xc.speed_envelope_follow(env, torch.arange(4), period_steps=240, min_samples=10, ema=0.5)
    assert abs(env._xt_envelope["hi"] - 7.4) < 1e-3, env._xt_envelope


def test_envelope_holds_while_the_fleet_falls():
    env, term = _env_env()
    env._xt_speed_fall_frac = 0.3
    out = _drive(env, term, v_body=6.8, cmd=6.9, steps=40)
    assert abs(float(out["envelope_hi"]) - 6.9) < 1e-6


# --------------------------------------------------------------------------- #
# default-pose shift
# --------------------------------------------------------------------------- #
def _random_actor(hist):
    from xterra_loco.mjlab.rl.velocity_estimator import ACTOR_TERMS, ESTIMATOR_EXCLUDED_TERMS
    a_in = 60 * hist
    e_in = sum(d for n, d in ACTOR_TERMS if n not in ESTIMATOR_EXCLUDED_TERMS) * hist
    g = torch.Generator().manual_seed(1)
    r = lambda *s: torch.randn(*s, generator=g) * 0.1  # noqa: E731
    return {"estimator.0.weight": r(64, e_in), "estimator.0.bias": r(64), "estimator.2.weight": r(32, 64),
            "estimator.2.bias": r(32), "estimator.4.weight": r(3, 32), "estimator.4.bias": r(3),
            "mlp.0.weight": r(64, a_in + 3), "mlp.0.bias": r(64), "mlp.2.weight": r(32, 64), "mlp.2.bias": r(32),
            "mlp.4.weight": r(16, 32), "mlp.4.bias": r(16), "mlp.6.weight": r(16, 16), "mlp.6.bias": r(16)}


@pytest.mark.parametrize("hist", [6, 12])
def test_shift_default_pose_keeps_joint_targets(hist):
    sdp = pytest.importorskip("shift_default_pose")
    sd = _random_actor(hist)
    old = {k: v.clone() for k, v in sd.items()}
    tall = {"FL": (0.5433, -1.2), "FR": (0.5433, -1.2), "RL": (0.7392, -1.1305), "RR": (0.7392, -1.1305)}
    d_old, d_new = sdp.pose_vector(sdp.NOMINAL), sdp.pose_vector(tall)
    dq, beta = sdp.shift_vectors(d_old, d_new)
    s_a = sdp.frame_shift(dq, beta, hist, estimator=False)
    sdp.shift_first_layer(sd, "mlp.0", s_a, extra=3)
    sdp.shift_first_layer(sd, "estimator.0", sdp.frame_shift(dq, beta, hist, estimator=True))
    sd["mlp.6.bias"] = (sd["mlp.6.bias"].double() + beta).float()
    x = torch.randn(32, 60 * hist, dtype=torch.float64)
    scale = torch.tensor(sdp.SCALE * 4, dtype=torch.float64)
    for mirror in (False, True):
        t_old = d_old + scale * sdp._forward(old, x, hist, mirror)
        t_new = d_new + scale * sdp._forward(sd, x + s_a, hist, mirror)
        assert (t_old - t_new).abs().max() < 1e-4


# --------------------------------------------------------------------------- #
# cfgs (mjlab)
# --------------------------------------------------------------------------- #
def test_sprint9_cfgs():
    pytest.importorskip("mjlab")
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import highspeed_stride3_gait_sprint9_env_cfg as s9
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import highspeed_stride3_gait_sprint9_rl_cfg as s9rl

    cfg = s9.dhav1w_highspeed_stride3_gait_sprint9_env_cfg()
    for a in cfg.scene.entities["robot"].articulation.actuators:
        assert (a.delay_min_lag, a.delay_max_lag, a.delay_update_period) == (0, 8, 1000)
        if "wheel" in " ".join(a.target_names_expr):
            assert a.stiffness == 0.0 and a.damping == 0.5
        else:
            assert a.stiffness == 40.0 and a.damping == 1.0
    assert cfg.terminations["self_contact"].func is xt.self_contact
    assert [s for s in cfg.scene.sensors if s.name == "self_contact"][0].history_length == 4
    assert "base_inertia" not in cfg.events and cfg.events["payload"].func is xdr.payload_whole_body_com
    assert cfg.events["push_force"].params["push_relax_start"] == 0.0
    assert cfg.events["motor_strength"].func is xdr.motor_characterisation_scale
    assert cfg.curriculum["speed_levels"].params["x_max"] == 9.0
    assert cfg.curriculum["speed_envelope"].func is xc.speed_envelope_follow
    assert cfg.commands["twist_target"].caps == {"random_rough": (5.0, 9.0), "obstacles": (4.5, 9.0)}
    assert cfg.rewards["overspeed"].params["command_name"] == "twist"
    assert cfg.rewards["track_lin_vel_x"].params["_cmd"] == "twist_target"
    assert cfg.rewards["sprint_speed"].params["v_ceiling"] == 9.0
    assert cfg.commands["twist"].cruise_range == (1.0, 6.9)
    assert cfg.observations["actor"].history_length == 12
    assert s9.dhav1w_highspeed_stride3_gait_sprint9_hist16_env_cfg().observations["actor"].history_length == 16

    tall = s9.dhav1w_highspeed_stride3_gait_sprint9_tall_env_cfg()
    jp = tall.scene.entities["robot"].init_state.joint_pos
    assert jp["FL_calf_joint"] == -1.2 and jp["RL_thigh_joint"] == 0.7392
    assert tall.commands["base_pose"].default_height == s9.TALL_NOMINAL_HEIGHT

    rl = s9rl.dhav1w_highspeed_stride3_gait_sprint9_ppo_runner_cfg()
    assert rl.algorithm.schedule == "fixed" and rl.algorithm.learning_rate == 1.0e-4
    assert rl.actor.distribution_cfg["std_range"][1] == 0.35 and rl.algorithm.entropy_coef == 0.001


def test_tall_pose_nominal_height_matches_fk():
    mujoco = pytest.importorskip("mujoco")
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_stride3_gait_sprint9_env_cfg import (
        TALL_NOMINAL_HEIGHT,
        TALL_POSE,
    )
    m = mujoco.MjModel.from_xml_path(str(ROOT / "xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml"))
    d = mujoco.MjData(m)
    d.qpos[3:7] = [1, 0, 0, 0]
    for leg, (t, c) in TALL_POSE.items():
        d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{leg}_thigh_joint")]] = t
        d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{leg}_calf_joint")]] = c
    mujoco.mj_forward(m, d)
    base = d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")]
    zs = [d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{leg}_wheel")][2] - base[2] for leg in TALL_POSE]
    assert max(zs) - min(zs) < 2e-3                                      # level
    assert abs(-min(zs) + 0.086 - TALL_NOMINAL_HEIGHT) < 2e-3
    assert math.isclose(TALL_NOMINAL_HEIGHT, 0.4749, abs_tol=1e-4)
