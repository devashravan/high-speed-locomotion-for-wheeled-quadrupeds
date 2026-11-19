"""SprintTrotStrideLegClearFlyTrotLongFlight: task diff vs FlyTrot and the
long-flight pay (CPU).

    pytest tests/test_leg_clear_fly_trot_long_flight.py -q
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401  (registers the tasks)
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

from test_sprint import _norm
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import sprint_trot_stride_leg_clear_fly_trot_long_flight_h12_env_cfg as lf
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

FLY = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotH12BlendXml-Dhav1w-Phase1"
LONG = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotLongFlightH12BlendXml-Dhav1w-Phase1"


def test_long_flight_task_changes_only_the_flight_term():
    env, ref = load_env_cfg(LONG), load_env_cfg(FLY)
    for k in ("observations", "actions", "terminations", "curriculum", "commands", "events", "scene", "sim"):
        assert _norm(getattr(env, k)) == _norm(getattr(ref, k)), k
    assert (env.decimation, env.episode_length_s) == (ref.decimation, ref.episode_length_s)
    assert set(env.rewards) == set(ref.rewards)
    for name in set(ref.rewards) - {"sprint_flight_time_to"}:
        assert _norm(env.rewards[name]) == _norm(ref.rewards[name]), name
    t, r = env.rewards["sprint_flight_time_to"], ref.rewards["sprint_flight_time_to"]
    assert t.func is xr.sprint_flight_time_long_to and r.func is xr.sprint_flight_time_to
    assert t.weight == r.weight
    p = dict(t.params)
    assert (p.pop("min_flight"), p.pop("max_ratio")) == (lf.MIN_FLIGHT, lf.MAX_RATIO) == (0.03, 2.0)
    assert _norm(p) == _norm(r.params)
    assert load_env_cfg(FLY).rewards["sprint_flight_time_to"].func is xr.sprint_flight_time_to  # parent untouched
    assert load_env_cfg(LONG, play=True).rewards["sprint_flight_time_to"].func is xr.sprint_flight_time_long_to


def test_long_flight_rl_cfg_and_runner_as_fly_trot():
    assert _norm(load_rl_cfg(LONG)) == _norm(load_rl_cfg(FLY))
    assert load_runner_cls(LONG) is load_runner_cls(FLY)


def _pay(monkeypatch, fn, dur, target=0.16):
    """``fn`` at flights of ``dur`` [s] that end this step, T_fl* = target, gate 1."""
    dur = torch.tensor(dur)
    monkeypatch.setattr(xr, "_flight_state", lambda env, sensor_name: (dur > 0, dur))
    monkeypatch.setattr(xr, "to_gait_target", lambda *a, **k: torch.full_like(dur, target))
    monkeypatch.setattr(xr, "sprint_gate", lambda *a, **k: torch.ones_like(dur))
    env = SimpleNamespace(step_dt=0.02)
    kw = dict(sensor_name="s", command_name="twist", v_grid=(), kg_grid=(), flight_grid=())
    if fn is xr.sprint_flight_time_long_to:
        kw.update(min_flight=lf.MIN_FLIGHT, max_ratio=lf.MAX_RATIO)
    return (fn(env, **kw) * env.step_dt).tolist()


def test_short_hops_pay_nothing_long_flights_pay_linearly(monkeypatch):
    durs = [0.0, 0.02, 0.04, 0.06, 0.10, 0.16, 0.20, 0.32, 0.34, 0.50]
    got = _pay(monkeypatch, xr.sprint_flight_time_long_to, durs)
    want = [0.0, 0.0, 0.01 / 0.13, 0.03 / 0.13, 0.07 / 0.13, 1.0, 1.0, 1.0, 0.0, 0.0]
    assert got == pytest.approx(want, abs=1e-6)
    # the old term paid the hops: 8 one-step hops earned one TO flight's pay
    old = _pay(monkeypatch, xr.sprint_flight_time_to, durs)
    assert old[1] * 8 == pytest.approx(old[5]) and old[-1] == 1.0


def test_pay_per_second_of_flight_rises_with_duration(monkeypatch):
    durs = [0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16]
    got = _pay(monkeypatch, xr.sprint_flight_time_long_to, durs)
    per_s = [g / d for g, d in zip(got, durs)]
    assert all(b > a for a, b in zip(per_s, per_s[1:]))


def test_loaded_target(monkeypatch):
    """15 kg TO flight ~0.13 s: full pay there, cut off past 0.26 s."""
    got = _pay(monkeypatch, xr.sprint_flight_time_long_to, [0.02, 0.13, 0.26, 0.28], target=0.13)
    assert got == pytest.approx([0.0, 1.0, 1.0, 0.0], abs=1e-6)
