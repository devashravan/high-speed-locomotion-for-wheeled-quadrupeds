"""Checks for the highspeed_stride3_gait_sprint4 pieces (CPU only).

    python -m pytest tests/test_sprint4.py -q

* ``touchdown_cycle_excess``: only real strides shorter than 1 / f_max cost.
* ``adaptive_scaled`` + ``adaptive_penalty_weights``: phase ramp, dual ascent,
  always-on vs phase-only terms.
* the sprint4 env / rl cfgs: the phase A values, the phase B wiring.
"""

from __future__ import annotations

import types

import pytest
import torch

from xterra_loco.mjlab.tasks.velocity.mdp import curriculums as xc
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr


class _Cmd:
    def __init__(self, cmd):
        self._cmd = cmd

    def get_command(self, name):
        return self._cmd


class _Contact:
    def __init__(self, first, last_air, last_con):
        self._first = torch.as_tensor(first, dtype=torch.bool)
        self.data = types.SimpleNamespace(last_air_time=torch.as_tensor(last_air, dtype=torch.float32),
                                          last_contact_time=torch.as_tensor(last_con, dtype=torch.float32))

    def compute_first_contact(self, dt):
        return self._first


def _env(cmd_vx=6.0, n=1):
    env = types.SimpleNamespace(step_dt=0.02, device="cpu", common_step_counter=0, num_envs=n)
    env.command_manager = _Cmd(torch.tensor([[cmd_vx, 0.0, 0.0]] * n))
    return env


def test_touchdown_cycle_costs_only_short_real_strides():
    env = _env()
    # wheel 0: 0.196 s stride (5.1 Hz) -> short; wheel 1: 0.30 s -> fine;
    # wheel 2: flicker (air 0.01 s) -> ignored; wheel 3: no touchdown this step.
    env.scene = {"c": _Contact([[True, True, True, False]], [[0.16, 0.25, 0.01, 0.10]],
                               [[0.036, 0.05, 0.03, 0.03]])}
    r = xr.touchdown_cycle_excess(env, "c", "twist", f_max=4.2)
    t_min = 1.0 / 4.2
    expect = (t_min - 0.196) / t_min / env.step_dt
    assert torch.allclose(r, torch.tensor([expect]), atol=1e-4)
    slow = _env(cmd_vx=2.0)
    slow.scene = env.scene
    assert float(xr.touchdown_cycle_excess(slow, "c", "twist")) == 0.0   # below the speed gate


def _const(env, value=1.0):
    return torch.full((env.num_envs,), float(value))


def test_adaptive_schedule_and_dual_ascent():
    env = _env(n=4)
    inner = f"{__name__}._const"
    terms = {"always": {"always_on": True, "target_frac": 0.5},
             "phase": {"target_frac": 0.5},
             "fixed": {"adaptive": False}}
    kw = dict(terms=terms, start_step=100, ramp_steps=100, period_steps=10, eta=0.2, mult_max=10.0)

    def step(value=1.0):
        for k in terms:
            xr.adaptive_scaled(env, _ainner=inner, _akey=k, value=value)

    step()
    out = xc.adaptive_penalty_weights(env, None, **kw)            # before the phase
    assert float(out["ramp"]) == 0.0
    assert float(out["always_mult"]) == 1.0 and float(out["phase_mult"]) == 0.0
    assert float(out["fixed_mult"]) == 0.0

    env.common_step_counter = 150                                  # mid-ramp, first update
    step()
    out = xc.adaptive_penalty_weights(env, None, **kw)
    assert float(out["ramp"]) == pytest.approx(0.5)
    assert float(out["fixed_mult"]) == pytest.approx(0.5)
    # rate 1.0 vs target 0.5 x ref(1.0) -> dual x exp(0.2)
    d = torch.exp(torch.tensor(0.2)).item()
    assert float(out["phase_mult"]) == pytest.approx(0.5 * d, rel=1e-4)
    assert float(out["always_mult"]) == pytest.approx(1.0 + 0.5 * (d - 1.0), rel=1e-4)

    for s in range(160, 1000, 10):                                 # rate stays high -> dual grows, capped
        env.common_step_counter = s
        step()
        out = xc.adaptive_penalty_weights(env, None, **kw)
    assert float(out["phase_mult"]) == pytest.approx(10.0)
    assert float(out["fixed_mult"]) == 1.0

    for s in range(1000, 3000, 10):                                # rate drops below target -> dual falls to 1
        env.common_step_counter = s
        step(value=0.1)
        out = xc.adaptive_penalty_weights(env, None, **kw)
    assert float(out["phase_mult"]) == pytest.approx(1.0)
    r = xr.adaptive_scaled(env, _ainner=inner, _akey="phase", value=2.0)
    assert torch.allclose(r, torch.full((4,), 2.0))


def test_sprint4_cfgs():
    pytest.importorskip("mjlab")
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_stride3_gait_sprint3_env_cfg import (
        dhav1w_highspeed_stride3_gait_sprint3_env_cfg,
    )
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_stride3_gait_sprint4_env_cfg import (
        dhav1w_highspeed_stride3_gait_sprint4_env_cfg,
    )
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_stride3_gait_sprint4_rl_cfg import (
        dhav1w_highspeed_stride3_gait_sprint4_ppo_runner_cfg,
    )
    from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as xdr

    old, new = dhav1w_highspeed_stride3_gait_sprint3_env_cfg(), dhav1w_highspeed_stride3_gait_sprint4_env_cfg()
    R0, R1 = old.rewards, new.rewards
    assert R1["sprint_speed"].params["v_ceiling"] == 7.5
    assert R1["stance_stroke"].params["s_max"] == 4.5
    assert R1["wheel_brake"].weight == -1.0e-2
    assert R1["directional_progress"].params["max_progress_rate"] == 8.0
    assert R1["touchdown_cycle"].weight == -0.3
    assert R1["calf_end_stop"].func is xr.adaptive_scaled and R1["calf_end_stop"].weight == -30.0
    assert R1["calf_end_stop"].params["_ainner"].endswith("joint_end_stop")
    added = set(R1) - set(R0)
    assert added == {"touchdown_cycle", "leg_saturation", "leg_action_rate_run", "leg_smoothness_run"}, added
    assert set(R0) <= set(R1)
    unchanged = {k for k in R0 if k in R1 and R1[k].weight == R0[k].weight and R1[k].params == R0[k].params}
    assert set(R0) - unchanged == {"sprint_speed", "stance_stroke", "wheel_brake", "directional_progress",
                                   "calf_end_stop"}, set(R0) - unchanged
    assert new.curriculum["speed_levels"].params["x_max"] == 7.5
    tw = new.commands["twist"]
    assert tw.evaldash_range == (6.0, 7.5) and tw.dash_range == (4.5, 7.5) and tw.step_range_hi == (3.5, 7.0)
    pb = new.curriculum["phase_b"]
    assert pb.func is xc.adaptive_penalty_weights
    assert set(pb.params["terms"]) == {"calf_end_stop", "leg_saturation", "leg_action_rate_run",
                                       "leg_smoothness_run"}
    assert pb.params["start_step"] == 800 * 24 and pb.params["ramp_steps"] == 400 * 24
    assert new.events["wheel_contact_softness"].func is xdr.scheduled_wheel_contact_softness
    assert new.events["motor_strength"].func is xdr.scheduled_motor_strength_scale
    assert new.events["motor_strength"].params["scale_range"] == (0.9, 1.1)
    assert new.events["motor_strength"].params["scale_range_end"] == (0.85, 1.1)

    play = dhav1w_highspeed_stride3_gait_sprint4_env_cfg(play=True)
    assert play.rewards["sprint_speed"].params["v_ceiling"] == 7.5

    rl = dhav1w_highspeed_stride3_gait_sprint4_ppo_runner_cfg()
    assert rl.max_iterations == 2500
    assert rl.experiment_name == "mjlab/dhav1w_highspeed_stride3_gait_sprint4"
