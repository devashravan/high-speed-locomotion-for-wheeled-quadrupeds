"""Clock-indexed guards, decoded action-rate terms, residual penalties and ``tg_state`` (spec 5, 3D).

Stub env only (``conftest.stub_env``): the clock is a plain namespace with the attributes the
terms read (``phase``, ``offsets``, ``swing``, ``h_s``, ``freq``, ``on``).
"""
import math
from types import SimpleNamespace

import torch

from xterra_loco.mjlab.tasks.velocity.mdp import observations as xo
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.tg.decoder import LEG_COLS, WHEEL_COLS, tg_speeds, wheel_nominal

BOUND = (0.0, 0.0, 0.5, 0.5)


def _clock(phase, offsets=BOUND, swing=0.65, h_s=0.05, freq=2.5, on=True):
    phase = torch.as_tensor(phase, dtype=torch.float32).reshape(-1)
    B = phase.shape[0]
    return SimpleNamespace(
        phase=phase.clone(),
        offsets=torch.tensor(offsets, dtype=torch.float32).expand(B, 4).clone(),
        swing=torch.full((B,), float(swing)),
        h_s=torch.full((B,), float(h_s)),
        freq=torch.full((B,), float(freq)),
        on=torch.full((B,), bool(on)),
    )


def _env(stub_env, clock, vx=5.0, force=None, heights=None, vx_body=None):
    B = clock.phase.shape[0]
    env = stub_env(B, twist_vx=vx, contact_force=force, heights=heights, terms={"gait_clock": clock})
    v = torch.zeros(B, 3)
    v[:, 0] = vx if vx_body is None else vx_body
    env.scene._sensors["robot"] = SimpleNamespace(data=SimpleNamespace(root_link_lin_vel_b=v))
    return env


def test_desired_contact_prob_edges():
    # bound s 0.65, all offsets 0 here: stance iff phi < 0.35
    s = 0.65
    clock = _clock([0.5 * (1 - s), (1 - s) + 0.5 * s, 1 - s, 0.0], offsets=(0, 0, 0, 0), swing=s)
    c = xr.desired_contact_prob(clock)
    assert c.shape == (4, 4)
    assert float(c[0].min()) > 0.99          # mid-stance
    assert float(c[1].max()) < 0.01          # mid-swing
    assert torch.allclose(c[2], torch.full((4,), 0.5), atol=0.01)   # stance -> swing boundary
    assert torch.allclose(c[3], torch.full((4,), 0.5), atol=0.01)   # swing -> stance boundary (phi 0)


def test_swing_clear_no_dead_zone(stub_env):
    # FL, FR at mid-swing (psi 0.5, target = h_s), RL, RR at mid-stance; lift 0 .. h_s in 1 cm steps
    h_s = 0.06
    lifts = torch.arange(0.0, h_s + 1e-6, 0.01)
    B = lifts.shape[0]
    clock = _clock(torch.full((B,), 0.35 + 0.5 * 0.65), swing=0.65, h_s=h_s)
    heights = torch.full((B, 4, 9), 1.0)            # off-centre rays are garbage on purpose
    heights[:, :, 4] = 0.086
    heights[:, :2, 4] = 0.086 + lifts[:, None]
    raw = xr.tg_swing_clear(_env(stub_env, clock, heights=heights), height_sensor_name="foot_terrain_patch")
    assert raw.shape == (B,)
    assert abs(float(raw[0]) - 1.0) < 1e-5          # grounded at mid-swing: full error
    assert bool((raw[1:] < raw[:-1]).all()), raw     # every cm of lift strictly improves
    assert float(raw[-1]) < 1e-5                    # on the profile: no penalty
    clock.on[:] = False
    assert torch.count_nonzero(xr.tg_swing_clear(_env(stub_env, clock, heights=heights),
                                                 height_sensor_name="foot_terrain_patch")) == 0


def test_swing_force_linear_in_load(stub_env):
    loads = torch.tensor([0.0, 25.0, 50.0, 100.0, 150.0])
    B = loads.shape[0]
    clock = _clock(torch.full((B,), 0.35 + 0.5 * 0.65))   # FL, FR mid-swing; RL, RR mid-stance
    F = torch.zeros(B, 4, 3)
    F[:, 0, 2] = loads                                     # load on one swing wheel only
    F[:, 2:, 2] = 60.0                                     # stance wheels loaded: C ~ 1, no charge
    raw = xr.tg_swing_force(_env(stub_env, clock, force=F), sensor_name="wheels_ground_contact")
    assert float(raw[0]) < 1e-3                           # stance-edge leakage only
    assert bool((raw[1:4] > raw[0:3]).all()), raw
    assert abs(float(raw[2] - raw[1]) - float(raw[1] - raw[0])) < 1e-5   # linear below 100 N
    assert abs(float(raw[4] - raw[3])) < 1e-6             # saturated at 100 N
    assert abs(float(raw[3]) - 0.25) < 0.01               # mean over the 4 legs of (1 - C) * 1
    clock.on[:] = False
    assert torch.count_nonzero(xr.tg_swing_force(_env(stub_env, clock, force=F),
                                                 sensor_name="wheels_ground_contact")) == 0


def test_stance_load(stub_env):
    clock = _clock(torch.full((3,), 0.35 + 0.5 * 0.65))   # RL, RR planned stance
    F = torch.zeros(3, 4, 3)
    F[1, 2:, 2] = 56.0
    F[2, 2, 2] = 56.0
    raw = xr.tg_stance_load(_env(stub_env, clock, force=F), sensor_name="wheels_ground_contact")
    assert float(raw[0]) == 0.0
    assert float(raw[1]) > 0.99
    assert abs(float(raw[2]) - 0.5 * float(raw[1])) < 1e-6
    clock.on[:] = False
    assert torch.count_nonzero(xr.tg_stance_load(_env(stub_env, clock, force=F),
                                                 sensor_name="wheels_ground_contact")) == 0


def test_clock_off_gated(stub_env):
    inner = "xterra_loco.mjlab.tasks.velocity.mdp.rewards.speed_gate"
    clock = _clock([0.1, 0.2], on=True)
    env = _env(stub_env, clock, vx=5.0)
    assert float(xr.speed_gate(env, "twist").min()) == 1.0
    assert torch.count_nonzero(xr.clock_off_gated(env, _inner=inner, command_name="twist")) == 0
    assert torch.equal(xr.clock_on_gated(env, _inner=inner, command_name="twist"), torch.ones(2))
    clock.on[:] = False
    assert torch.equal(xr.clock_off_gated(env, _inner=inner, command_name="twist"), torch.ones(2))
    assert torch.count_nonzero(xr.clock_on_gated(env, _inner=inner, command_name="twist")) == 0


def _action_env(stub_env, B=2):
    term = SimpleNamespace(
        r16=torch.zeros(B, 16), r16_prev=torch.zeros(B, 16), r16_prev_prev=torch.zeros(B, 16),
        residual_action=torch.zeros(B, 20), residual_prev=torch.zeros(B, 20),
        residual_prev_prev=torch.zeros(B, 20),
    )
    am = SimpleNamespace(
        action=torch.zeros(B, 20), prev_action=torch.zeros(B, 20), prev_prev_action=torch.zeros(B, 20),
        get_term=lambda name: {"tg": term}[name],
    )
    env = stub_env(B, twist_vx=5.0)
    env.action_manager = am
    return env, term, am


def test_decoded_rate_reads_r16(stub_env):
    env, term, am = _action_env(stub_env)
    term.r16[:, 1] = 0.5          # FL thigh (a leg column)
    term.r16_prev_prev[:, 3] = 2.0  # FL wheel, two steps back
    rate_leg = xr.decoded_action_rate_l2(env, action_name="tg", cols=LEG_COLS)
    rate_wheel = xr.decoded_action_rate_l2(env, action_name="tg", cols=WHEEL_COLS)
    assert torch.allclose(rate_leg, torch.full((2,), 0.25))
    assert torch.count_nonzero(rate_wheel) == 0
    smooth_leg = xr.decoded_smoothness(env, action_name="tg", cols=LEG_COLS)
    smooth_wheel = xr.decoded_smoothness(env, action_name="tg", cols=WHEEL_COLS)
    assert torch.allclose(smooth_leg, torch.full((2,), 0.25))
    assert torch.allclose(smooth_wheel, torch.full((2,), 4.0))
    assert torch.count_nonzero(am.action) == 0 and torch.count_nonzero(am.prev_action) == 0


def test_residual_rate_reads_residual(stub_env):
    """v2.4: the action-rate family acts on the 20-d residual; legs = dphi + dp, wheels = dv."""
    env, term, am = _action_env(stub_env)
    term.r16[:] = 3.0               # the decoded action (TG nominal motion) is not read
    term.residual_action[:, 0] = 0.5        # dphi FL
    term.residual_action[:, 5] = 0.5        # dp (a leg dim)
    term.residual_prev_prev[:, 17] = 2.0    # dv FR, two steps back
    legs, wheels = ("phi", "p"), ("v",)
    assert torch.allclose(xr.residual_action_rate_l2(env, action_name="tg", blocks=legs), torch.full((2,), 0.5))
    assert torch.count_nonzero(xr.residual_action_rate_l2(env, action_name="tg", blocks=wheels)) == 0
    assert torch.allclose(xr.residual_smoothness(env, action_name="tg", blocks=legs), torch.full((2,), 0.5))
    assert torch.allclose(xr.residual_smoothness(env, action_name="tg", blocks=wheels), torch.full((2,), 4.0))
    term.residual_prev[:, 0] = 0.5
    term.residual_prev[:, 5] = 0.5
    assert torch.count_nonzero(xr.residual_action_rate_l2(env, action_name="tg", blocks=legs)) == 0
    assert torch.count_nonzero(am.action) == 0 and torch.count_nonzero(am.prev_action) == 0


def test_residual_l1_blocks(stub_env):
    env, term, _ = _action_env(stub_env)
    term.residual_action[:, 0:4] = -1.0
    term.residual_action[:, 4:16] = 0.5
    term.residual_action[:, 16:20] = 2.0
    for block, want in (("phi", 4.0), ("p", 6.0), ("v", 8.0)):
        got = xr.tg_residual_l1(env, action_name="tg", block=block)
        assert torch.allclose(got, torch.full((2,), want)), (block, got)


def test_tg_state_layout(stub_env):
    clock = _clock([0.3, 0.7], offsets=(0.6, 0.5, 0.0, 0.1), swing=0.72, h_s=0.05, freq=2.5)
    clock.on[1] = False
    env = _env(stub_env, clock, vx=5.0, vx_body=4.2)      # v_ref = clamp(5.0, 3.2, 5.2) = 5.0
    twist = env.command_manager.get_command("twist")
    twist[:, 1] = 0.2
    twist[:, 2] = 0.4
    obs = xo.tg_state(env, clock_name="gait_clock", twist_name="twist")
    assert obs.shape == (2, 8)
    v_hub, v_ret, _ = tg_speeds(twist[:, 0], clock.on, clock.swing, clock.freq, torch.full((2,), 4.2))
    w = wheel_nominal(v_hub, twist[:, 1], twist[:, 2])
    assert torch.allclose(obs[:, 0:4], w / 45.0, atol=1e-6)
    assert torch.allclose(obs[0, 4:], torch.tensor([0.72, 2.5 / 4.0, 0.5, (5.0 - 3.44) / 3.0]), atol=1e-3)
    # the true body speed enters through v_ref: from 3.0 m/s the reference is 4.0, not 5.0
    slow = xo.tg_state(_env(stub_env, clock, vx=5.0, vx_body=3.0), clock_name="gait_clock", twist_name="twist")
    assert abs(float(slow[0, 7]) - (4.0 - 3.44) / 3.0) < 1e-5
    assert torch.count_nonzero(obs[1, 4:]) == 0          # scalars zero while the clock is off
    assert float(obs[1, 0]) > 0.0                        # the driving row still rolls


def test_tg_state_mirror(stub_env):
    perm = [1, 0, 3, 2]
    gallop = (0.6, 0.5, 0.0, 0.1)
    clock = _clock([0.3], offsets=gallop, swing=0.72)
    env = _env(stub_env, clock, vx=5.0)
    env.command_manager.get_command("twist")[:, 1:] = torch.tensor([0.2, 0.4])
    obs = xo.tg_state(env, clock_name="gait_clock", twist_name="twist")
    clock_m = _clock([0.3], offsets=tuple(gallop[p] for p in perm), swing=0.72)
    env_m = _env(stub_env, clock_m, vx=5.0)
    env_m.command_manager.get_command("twist")[:, 1:] = torch.tensor([-0.2, -0.4])
    obs_m = xo.tg_state(env_m, clock_name="gait_clock", twist_name="twist")
    want = torch.cat([obs[:, perm], obs[:, 4:]], dim=-1)
    assert torch.allclose(obs_m, want, atol=1e-6)


def test_gait_gated(stub_env):
    task = (("xterra_loco.mjlab.tasks.velocity.mdp.rewards.speed_gate", 2.0, {"command_name": "twist"}),)
    clock = _clock(torch.full((2,), 0.35 + 0.5 * 0.65))      # FL, FR mid-swing
    F = torch.zeros(2, 4, 3)
    F[1, 0, 2] = 100.0                                        # env 1: a loaded swing wheel
    heights = torch.full((2, 4, 9), 0.086)
    heights[:, :2, 4] = 0.086 + 0.05                          # swing wheels on the profile
    env = _env(stub_env, clock, force=F, heights=heights)
    kw = dict(task_terms=task, sensor_name="wheels_ground_contact", height_sensor_name="foot_terrain_patch")
    g = xr.gait_gated(env, **kw)
    assert abs(float(g[0]) - 2.0) < 1e-3                       # no guard active: the task sum
    aux = float(xr.tg_swing_force(env, sensor_name="wheels_ground_contact")[1])
    aux += float(xr.tg_swing_clear(env, height_sensor_name="foot_terrain_patch")[1])
    assert abs(float(g[1]) - 2.0 * math.exp(-aux / 0.25)) < 1e-4
    clock.on[:] = False
    assert torch.allclose(xr.gait_gated(env, **kw), torch.full((2,), 2.0))
