"""Unit tests for ``swing_negative_work`` (fake env, no simulator)."""

from types import SimpleNamespace

import pytest
import torch

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

# joints: (FL_thigh, FL_calf, FR_thigh, FR_calf, RL_thigh, RL_calf, RR_thigh, RR_calf)


def _env(tau, omega, down):
    """down: per wheel, number of the 4 substeps with contact (40 N)."""
    fh = torch.zeros(1, 4, 4, 3)
    for w, n in enumerate(down):
        fh[0, w, :n, 2] = -40.0
    asset = SimpleNamespace(data=SimpleNamespace(qfrc_actuator=torch.tensor([tau]), joint_vel=torch.tensor([omega])))
    contact = SimpleNamespace(data=SimpleNamespace(force_history=fh))
    return SimpleNamespace(scene={"robot": asset, "contact": contact})


def _r(tau, omega, down, **kw):
    cfg = SimpleNamespace(name="robot", joint_ids=list(range(8)))
    return float(xr.swing_negative_work(_env(tau, omega, down), "contact", cfg, **kw))


def test_only_braking_power_of_swinging_legs():
    # FL swinging: thigh brakes 20 N.m x 2 rad/s (-40 W), knee drives (+60 W).
    tau = [20.0, 10.0, 0, 0, 0, 0, 0, 0]
    omega = [-2.0, 6.0, 0, 0, 0, 0, 0, 0]
    assert _r(tau, omega, down=[0, 4, 4, 4]) == pytest.approx(40.0)


def test_stance_is_free():
    tau = [20.0, 10.0, 0, 0, 0, 0, 0, 0]
    omega = [-2.0, -6.0, 0, 0, 0, 0, 0, 0]
    assert _r(tau, omega, down=[4, 4, 4, 4]) == 0.0
    assert _r(tau, omega, down=[1, 4, 4, 4]) == 0.0  # one substep of contact = stance


def test_sums_legs_and_clamps():
    tau = [10.0, 0, 0, 0, 0, 0, 30.0, -50.0]
    omega = [-1.0, 0, 0, 0, 0, 0, -1.0, 20.0]
    # FL thigh 10 W; RR thigh 30 W + RR calf 1000 W clamped to 500
    assert _r(tau, omega, down=[0, 0, 0, 0]) == pytest.approx(10.0 + 30.0 + 500.0)
