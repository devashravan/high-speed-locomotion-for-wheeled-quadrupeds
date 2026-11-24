"""Unit tests for the A5 additions: ``wheel_air_time``'s speed-scheduled cap,
``_speed_blend`` and ``joint_upper_stop`` (fake env, no simulator)."""

from types import SimpleNamespace

import pytest
import torch

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr


class _Sensor:
    def __init__(self, last_air):
        self.data = SimpleNamespace(last_air_time=torch.tensor([last_air]))

    def compute_first_contact(self, dt):
        return torch.ones_like(self.data.last_air_time, dtype=torch.bool)


def _env(vx, last_air):
    cmd = torch.tensor([[vx, 0.0, 0.0]])
    return SimpleNamespace(
        scene={"contact": _Sensor(last_air)},
        command_manager=SimpleNamespace(get_command=lambda n: cmd),
        step_dt=0.02,
    )


def _air(vx, last_air, **kw):
    params = dict(sensor_name="contact", command_name="twist", v0=0.0, v1=1e-3, min_air=0.08, max_air=0.25)
    params.update(kw)
    return float(xr.wheel_air_time(_env(vx, last_air), **params))


def test_air_time_unchanged_without_schedule():
    assert _air(5.5, 0.22) == pytest.approx(0.14)
    assert _air(5.5, 0.40) == pytest.approx(0.17)


def test_air_time_cap_blends_with_command():
    sched = {"fast_speeds": (4.5, 5.5), "fast_max_air": 0.16}
    assert _air(4.0, 0.22, **sched) == pytest.approx(0.14)  # below v_lo: as before
    assert _air(5.5, 0.22, **sched) == pytest.approx(0.08)  # at v_hi: capped at 0.16 - 0.08
    assert _air(5.0, 0.22, **sched) == pytest.approx(0.125)  # halfway: cap 0.205
    assert _air(6.5, 0.12, **sched) == pytest.approx(0.04)  # short swings unaffected


def test_faster_strides_pay_more_with_the_fast_cap():
    # per wheel-second: strides/s x paid air per landing, duty 0.2
    def per_second(f, cap_kw):
        t_air = 0.8 / f
        return f * _air(5.5, t_air, **cap_kw)

    sched = {"fast_speeds": (4.5, 5.5), "fast_max_air": 0.16}
    assert per_second(5.0, {}) < per_second(4.0, {})  # old cap: fewer, longer swings win
    assert per_second(5.0, sched) > per_second(4.0, sched)  # fast cap: more strides win


def test_joint_upper_stop():
    asset = SimpleNamespace(
        data=SimpleNamespace(
            joint_pos=torch.tensor([[-1.20, -0.88, -0.83]]),
            joint_pos_limits=torch.tensor([[[-2.8, -0.86], [-2.8, -0.86], [-2.8, -0.86]]]),
        )
    )
    env = SimpleNamespace(scene={"robot": asset})
    cfg = SimpleNamespace(name="robot", joint_ids=[0, 1, 2])
    # -1.20: far from the stop -> 0; -0.88: 0.01 into the 0.03 margin -> (1/3)^2;
    # -0.83: 0.03 past the stop -> 2^2
    assert float(xr.joint_upper_stop(env, cfg, margin=0.03)) == pytest.approx((1 / 3) ** 2 + 4.0, rel=1e-4)
