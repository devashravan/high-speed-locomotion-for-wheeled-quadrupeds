import math

import torch

from xterra_loco.mjlab.tasks.velocity.mdp.commands import GAIT_TABLE, GaitClockCommandCfg


def test_phase_advances_and_wraps(stub_env):
    env = stub_env(2, twist_vx=5.0)
    cfg = GaitClockCommandCfg(mode="fixed", fixed=("bound", 2.5, 0.4))
    term = cfg.build(env)
    term._resample_command(torch.arange(2))
    term.phase[:] = 0.99
    term._update_command()
    assert torch.allclose(term.phase, torch.full((2,), 0.04), atol=1e-6)  # 0.99 + 2.5*0.02 wraps


def test_command_layout_and_offsets(stub_env):
    env = stub_env(1, twist_vx=5.0)
    term = GaitClockCommandCfg(mode="fixed", fixed=("gallop", 3.0, 0.35)).build(env)
    term._resample_command(torch.arange(1))
    term.phase[:] = 0.0
    term._update_command()
    c = term.command[0]
    phi = (0.06 + torch.tensor([0, 0.1, 0.6, 0.5])) % 1.0
    assert torch.allclose(c[0:8:2], torch.sin(2 * math.pi * phi), atol=1e-5)
    assert torch.allclose(c[1:8:2], torch.cos(2 * math.pi * phi), atol=1e-5)
    assert c[8] == 0.35 and c[9] == 0.75


def test_zero_when_below_v_on(stub_env):
    env = stub_env(1, twist_vx=1.0)
    term = GaitClockCommandCfg(mode="fixed").build(env)
    term._resample_command(torch.arange(1))
    term._update_command()
    assert torch.count_nonzero(term.command) == 0 and not bool(term.on[0])


def test_sample_mode_draws_within_table(stub_env):
    env = stub_env(512, twist_vx=5.0)
    term = GaitClockCommandCfg(mode="sample").build(env)
    term._resample_command(torch.arange(512))
    assert set(term.gait_idx.tolist()) == {0, 1, 2}
    assert term.freq.min() >= 3.0 and term.freq.max() <= 4.5
    for g, i in zip(term.gait_names, range(3)):
        lo, hi = GAIT_TABLE[g].duty
        d = term.duty[term.gait_idx == i]
        assert d.min() >= lo and d.max() <= hi


def test_phase_lock_metric(stub_env):
    # bound at phase 0.3, duty 0.4 (stance iff frac < 0.6): FL, FR frac 0.3 -> stance; RL, RR frac 0.8 -> swing
    F = torch.zeros(1, 4, 3)
    F[0, :2, 2] = 50.0
    env = stub_env(1, twist_vx=5.0, contact_force=F)
    term = GaitClockCommandCfg(mode="fixed", fixed=("bound", 3.0, 0.4)).build(env)
    term._resample_command(torch.arange(1))
    term.phase[:] = 0.3
    assert term.lock_now().tolist() == [1.0]
    term._update_metrics()
    term._update_metrics()
    # episode accumulators (TensorBoard ratio = phase_lock_sum / phase_lock_cnt), like sprint_v_sum / sprint_cnt
    assert float(term.metrics["phase_lock_sum"][0]) == 2.0 and float(term.metrics["phase_lock_cnt"][0]) == 2.0
    env.scene["wheels_ground_contact"].data.force[0, 2, 2] = 50.0  # RL down while planned in swing -> 3 of 4 match
    assert term.lock_now().tolist() == [0.75]


def test_phase_lock_not_counted_while_clock_off(stub_env):
    F = torch.zeros(1, 4, 3)
    F[0, :, 2] = 50.0
    env = stub_env(1, twist_vx=1.0, contact_force=F)
    term = GaitClockCommandCfg(mode="fixed", fixed=("bound", 3.0, 0.4)).build(env)
    term._resample_command(torch.arange(1))
    term._update_metrics()
    assert float(term.metrics["phase_lock_cnt"][0]) == 0.0 and float(term.metrics["phase_lock_sum"][0]) == 0.0


def test_phase_update_inside_inference_mode_keeps_phase_writable(stub_env):
    # Rollouts run under torch.inference_mode(); a phase tensor re-created there is an
    # inference tensor and the next reset / set_fixed outside it raised
    # "Inplace update to inference tensor outside InferenceMode" (probe crash).
    env = stub_env(2, twist_vx=5.0)
    term = GaitClockCommandCfg(mode="fixed", fixed=("bound", 3.0, 0.5)).build(env)
    term._resample_command(torch.arange(2))
    with torch.inference_mode():
        term._update_command()
    term.set_fixed("gallop", 3.5, 0.6)
    assert not term.phase.is_inference() and not term.command.is_inference()


def test_metrics_stay_writable_after_an_inference_mode_step(stub_env):
    # CommandTerm.reset zeroes the metrics in place; a metric re-created under
    # inference mode in _update_metrics would make that raise outside it.
    F = torch.zeros(2, 4, 3)
    F[:, :2, 2] = 100.0
    env = stub_env(2, twist_vx=5.0, contact_force=F)
    term = GaitClockCommandCfg(mode="sample").build(env)
    term._resample_command(torch.arange(2))
    with torch.inference_mode():
        term._update_command()
        term._update_metrics()
    assert all(not m.is_inference() for m in term.metrics.values())
    term.metrics["frac_bound"][0] = 0.0  # the in-place write reset() performs


def test_gait_table_is_flight_capable():
    # A gait only has a flight phase when the swing duty exceeds the largest gap between
    # leg stance starts: 0.5 for bound and trot, 0.6 for the rotary gallop (0, .1, .6, .5).
    assert GAIT_TABLE["bound"].duty == (0.50, 0.70) and GAIT_TABLE["bound"].freq == (3.0, 4.5)
    assert GAIT_TABLE["gallop"].duty == (0.60, 0.75) and GAIT_TABLE["gallop"].freq == (3.0, 4.5)
    assert GAIT_TABLE["trot"].duty == (0.50, 0.65) and GAIT_TABLE["trot"].freq == (3.0, 4.5)
