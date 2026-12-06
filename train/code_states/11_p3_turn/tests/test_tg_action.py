"""``GaitTGAction`` in a real 4-env teacher env (spec 3C) and the clock switch-on step.

The env is the session fixture ``tg_env`` (``conftest.py``): every twist command is a sprint
command, so the clock is on everywhere.
"""
from types import SimpleNamespace

import pytest
import torch

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.tasks.velocity.mdp.commands import GAIT_TABLE
from xterra_loco.mjlab.tg.decoder import (
    DEPLOY_JOINT_NAMES, LEG_COLS, WHEEL_COLS, GaitTGDecoder, action_scale16, default_q16,
)

ACTIONS_NEWEST = slice(5 * 16 + 246, 6 * 16 + 246)   # actor group: 5 terms x 6 frames before `actions`


def _term(env):
    return env.action_manager.get_term("tg")


def _zeros(env):
    return torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)


def test_action_manager_layout(tg_env):
    am = tg_env.action_manager
    assert list(am.active_terms) == ["tg"]
    assert am.total_action_dim == 20 and _term(tg_env).action_dim == 20


def test_raw_action_is_16_deploy_order(tg_env):
    env, term = tg_env, _term(tg_env)
    robot = env.scene["robot"]
    ids, names = robot.find_joints(list(DEPLOY_JOINT_NAMES), preserve_order=True)
    assert tuple(names) == DEPLOY_JOINT_NAMES and ids == list(range(16))
    res = 0.3 * torch.randn(env.num_envs, 20, device=env.device)
    obs, *_ = env.step(res)
    r16 = term.raw_action
    assert r16.shape == (env.num_envs, 16) and r16 is term.r16
    assert term.residual_action.shape == (env.num_envs, 20)
    assert torch.allclose(term.residual_action, res)
    # The stock Pos_* / Vel_* terms fed r16 would command exactly the targets the TG term applied
    # (JointPositionAction: default + scale * a - encoder_bias; the stage-5 env randomises the bias).
    q0 = robot.data.default_joint_pos[:, ids]
    bias = robot.data.encoder_bias[:, ids]
    scale = action_scale16(device=env.device)
    leg, wheel = list(LEG_COLS), list(WHEEL_COLS)
    tgt_pos = robot.data.joint_pos_target[:, ids]
    tgt_vel = robot.data.joint_vel_target[:, ids]
    assert torch.allclose(tgt_pos[:, leg], q0[:, leg] + scale[leg] * r16[:, leg] - bias[:, leg], atol=1e-5)
    assert torch.allclose(tgt_pos[:, leg], term.q_des - bias[:, leg], atol=1e-6)
    assert torch.allclose(tgt_vel[:, wheel], scale[wheel] * r16[:, wheel], atol=1e-4)
    assert torch.count_nonzero(tgt_vel[:, leg]) == 0          # no leg feed-forward channels
    assert torch.count_nonzero(robot.data.joint_effort_target[:, ids]) == 0
    # The actor's `actions` term reads it (newest frame), not the 20-d residual.
    assert torch.allclose(obs["actor"][:, ACTIONS_NEWEST], r16.clamp(-100, 100))


def test_r16_equals_decoder_output(tg_env):
    env, term = tg_env, _term(tg_env)
    clock = env.command_manager.get_term("gait_clock")
    twist = env.command_manager.get_command("twist")
    robot = env.scene["robot"]
    res = 0.5 * torch.randn(env.num_envs, 20, device=env.device)
    dec = GaitTGDecoder(env.num_envs, env.device, default_q16(device=env.device), step_dt=env.step_dt)
    want = dec(clock, twist, robot.data.projected_gravity_b, res, robot.data.root_link_lin_vel_b[:, 0])
    term.process_actions(res)
    assert torch.allclose(term.r16, want.raw16, atol=1e-6)


def test_buffer_shift_and_reset(tg_env):
    env, term = tg_env, _term(tg_env)
    dec = []
    for k in range(3):
        term.process_actions(torch.full((env.num_envs, 20), 0.2 * (k + 1), device=env.device))
        dec.append(term.r16.clone())
    assert not torch.equal(dec[0], dec[1]) and not torch.equal(dec[1], dec[2])
    assert torch.equal(term.r16, dec[2])
    assert torch.equal(term.r16_prev, dec[1])
    assert torch.equal(term.r16_prev_prev, dec[0])
    term.reset(env_ids=torch.tensor([1], device=env.device))
    for buf, want in ((term.r16, dec[2]), (term.r16_prev, dec[1]), (term.r16_prev_prev, dec[0])):
        assert torch.count_nonzero(buf[1]) == 0
        keep = [0, 2, 3]
        assert torch.equal(buf[keep], want[keep])
    assert torch.count_nonzero(term.residual_action[1]) == 0
    term.reset(env_ids=None)
    assert torch.count_nonzero(term.r16) + torch.count_nonzero(term.r16_prev_prev) == 0


def test_residual_history_shift_and_reset(tg_env):
    env, term = tg_env, _term(tg_env)
    res = [torch.full((env.num_envs, 20), 0.2 * (k + 1), device=env.device) for k in range(3)]
    ptrs = (term.residual_prev.data_ptr(), term.residual_prev_prev.data_ptr())
    for r in res:
        term.process_actions(r)
    assert (term.residual_prev.data_ptr(), term.residual_prev_prev.data_ptr()) == ptrs  # in place
    assert torch.equal(term.residual_action, res[2])
    assert torch.equal(term.residual_prev, res[1]) and torch.equal(term.residual_prev_prev, res[0])
    term.reset(env_ids=torch.tensor([1], device=env.device))
    keep = [0, 2, 3]
    for buf, want in ((term.residual_prev, res[1]), (term.residual_prev_prev, res[0])):
        assert torch.count_nonzero(buf[1]) == 0 and torch.equal(buf[keep], want[keep])
    term.reset(env_ids=None)
    assert torch.count_nonzero(term.residual_prev) + torch.count_nonzero(term.residual_prev_prev) == 0


def test_zero_residual_pays_no_action_rate(tg_env):
    """v2.4: the TG's own nominal motion is not charged; the decoded targets do move."""
    env, term = tg_env, _term(tg_env)
    for _ in range(4):
        env.step(_zeros(env))
    legs = ("phi", "p")
    assert torch.count_nonzero(xr.residual_action_rate_l2(env, "tg", legs)) == 0
    assert torch.count_nonzero(xr.residual_smoothness(env, "tg", ("v",))) == 0
    assert float(xr.decoded_action_rate_l2(env, "tg", LEG_COLS).max()) > 0.0


def test_clamp_count_reaches_clock(tg_env):
    env, term = tg_env, _term(tg_env)
    clock = env.command_manager.get_term("gait_clock")
    robot = env.scene["robot"]
    dec = GaitTGDecoder(env.num_envs, env.device, default_q16(device=env.device), step_dt=env.step_dt)
    want = dec(clock, env.command_manager.get_command("twist"), robot.data.projected_gravity_b, _zeros(env),
               robot.data.root_link_lin_vel_b[:, 0])
    cnt0 = clock.metrics["tg_clamp_frac_cnt"].clone()
    sum0 = clock.metrics["tg_clamp_frac_sum"].clone()
    term.process_actions(_zeros(env))
    assert torch.equal(clock.metrics["tg_clamp_frac_cnt"] - cnt0, want.n_stance)   # 0 in a flight phase
    assert torch.equal(clock.metrics["tg_clamp_frac_sum"] - sum0, want.n_clamped)


def test_decoded_rewards_read_term_buffers(tg_env):
    env, term = tg_env, _term(tg_env)
    for _ in range(3):
        env.step(0.3 * torch.randn(env.num_envs, 20, device=env.device))
    leg = list(LEG_COLS)
    rate = (term.r16[:, leg] - term.r16_prev[:, leg]).square().sum(-1)
    jerk = (term.r16[:, leg] - 2 * term.r16_prev[:, leg] + term.r16_prev_prev[:, leg]).square().sum(-1)
    assert torch.allclose(xr.decoded_action_rate_l2(env, "tg", LEG_COLS), rate)
    assert torch.allclose(xr.decoded_smoothness(env, "tg", LEG_COLS), jerk)


def test_action_writable_after_inference_step(tg_env):
    env, term = tg_env, _term(tg_env)
    with torch.inference_mode():
        env.step(_zeros(env))
    for buf in (term.r16, term.r16_prev, term.r16_prev_prev, term.residual_action):
        assert not buf.is_inference()
    term.reset(env_ids=torch.tensor([0], device=env.device))
    term.process_actions(_zeros(env))
    term.apply_actions()
    # mjlab's own actuator delay buffer rebinds a tensor inside step(), so a stock env (stage 5
    # included) can only be reset under inference mode after an inference step; probes do that.
    with torch.inference_mode():
        env.reset()


# ---------------------------------------------------------------------------------------------
# Clock switch-on (time_on = 0): swing legs get the full lift at once (Task 5 carried note)
# ---------------------------------------------------------------------------------------------

def _corners():
    for row, gr in GAIT_TABLE.items():
        for f_lo, f_hi, s_lo, s_hi in gr.cells:
            for s in sorted({s_lo, s_hi}):
                for vx in (3.5, 4.5, 5.0, 5.5, 6.0):
                    if vx <= gr.v_max:
                        yield row, f_lo, s, vx


def test_switch_on_fixed_onset_no_jump(tg_env):
    """Real clock + action term, fixed mode (student / probe: phase 0 at the crossing): the first
    on-step targets are finite and within 0.5 rad of the last off-step targets on every joint (v2.2:
    equal to them, the ramp starts at 0), and so is every control step of the 0.2 s ramp."""
    env, term = tg_env, _term(tg_env)
    clock = env.command_manager.get_term("gait_clock")
    twist = env.command_manager.get_term("twist")
    saved_cmd, saved_mode = twist.vel_command_b.clone(), (clock.cfg.mode, clock.cfg.fixed)
    worst = 0.0
    try:
        for row, f, s, vx in _corners():
            clock.set_fixed(row, f, s, 0.06)
            twist.vel_command_b[:] = torch.tensor([3.4, 0.0, 0.0], device=env.device)
            clock._update_command()
            assert not bool(clock.on.any())
            term.process_actions(_zeros(env))
            q_off = term.q_des.clone()
            twist.vel_command_b[:, 0] = vx
            clock._update_command()
            assert bool(clock.on.all()) and torch.all(clock.time_on == 0)
            term.process_actions(_zeros(env))
            assert bool(torch.isfinite(term.q_des).all())
            jump = float((term.q_des - q_off).abs().max())
            assert jump <= 0.5, (row, f, s, vx, jump)
            assert jump < 1e-5, (row, f, s, vx, jump)
            prev = term.q_des.clone()
            for _ in range(10):                                  # the 0.2 s ramp
                clock._update_command()
                term.process_actions(_zeros(env))
                step = float((term.q_des - prev).abs().max())
                assert bool(torch.isfinite(term.q_des).all()) and step <= 0.5, (row, f, s, vx, step)
                worst = max(worst, step)
                prev = term.q_des.clone()
    finally:
        twist.vel_command_b.copy_(saved_cmd)
        clock.cfg.mode, clock.cfg.fixed = saved_mode
        with torch.inference_mode():
            env.reset()
    assert worst > 0.05   # the ramp does move the legs


def _switch_on_jumps(n_phase=200, ramp_steps=10):
    """Sample-mode onset (every phase) with the body at 3.4 m/s: (first on-step targets, jump from
    the last off step, largest control-step change over the 0.2 s ramp that follows)."""
    dec = GaitTGDecoder(n_phase, "cpu", default_q16())
    g = torch.tensor([0.0, 0.0, -1.0]).expand(n_phase, 3)
    res = torch.zeros(n_phase, 20)
    phase = torch.arange(n_phase) / n_phase
    vb = torch.full((n_phase,), 3.4)
    out = {}
    for row, f, s, vx in _corners():
        def clk(t, on=True):
            return SimpleNamespace(phase=(phase + f * t) % 1.0, freq=torch.full((n_phase,), f),
                                   swing=torch.full((n_phase,), s), h_s=torch.full((n_phase,), 0.06),
                                   offsets=torch.tensor(GAIT_TABLE[row].offsets).expand(n_phase, 4),
                                   time_on=torch.full((n_phase,), t), on=torch.full((n_phase,), on))
        tw = torch.tensor([vx, 0.0, 0.0]).expand(n_phase, 3)
        q_off = dec(clk(0.0, on=False), torch.tensor([3.4, 0.0, 0.0]).expand(n_phase, 3), g, res, vb).q_des
        q_on = dec(clk(0.0), tw, g, res, vb).q_des
        prev, ramp = q_on, 0.0
        for k in range(1, ramp_steps + 1):
            q = dec(clk(0.02 * k), tw, g, res, vb).q_des
            ramp = max(ramp, (q - prev).abs().max().item())
            prev = q
        out[(row, f, s, vx)] = (q_on, (q_on - q_off).abs().max().item(), ramp)
    return out


def test_switch_on_sample_onset_finite():
    """Sample mode (teacher: any onset phase): finite targets at every phase and corner."""
    for key, (q_on, _, _) in _switch_on_jumps().items():
        assert bool(torch.isfinite(q_on).all()), key


def test_switch_on_sample_onset_no_jump():
    """v2.2 switch-on ramp: sweep, lift and lead start at 0 (time_on 0), so the first on-step equals
    the driving row (v2.1: up to 1.72 rad); the 0.2 s ramp that follows moves < 0.5 rad per step."""
    jumps = _switch_on_jumps()
    worst = max(j for _, j, _ in jumps.values())
    assert worst <= 0.5, {k: j for k, (_, j, _) in jumps.items()}
    assert worst < 1e-5
    ramp = max(r for _, _, r in jumps.values())
    assert ramp <= 0.5, {k: r for k, (_, _, r) in jumps.items()}
