"""Measured leg torque-speed curve (judge, 21 Nov) in the MuJoCo eval actuator
model (``scripts/_actuator.py``, ``--leg-curve measured``)."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from _actuator import ActuatorModel, measured_leg_drive_limit  # noqa: E402

JOINTS = ["FL_hip_joint", "FL_thigh_joint", "FL_calf_joint", "FL_wheel_joint"]
EFFORT = [40.0, 40.0, 80.0, 14.0]


def _model(curve):
    return ActuatorModel(JOINTS, EFFORT, {}, SimpleNamespace(actuator_model="auto", leg_curve=curve))


def test_curve_shape_matches_the_judges_figure():
    # plateau 38.7 N.m up to the 9.9 rad/s corner, zero at 24.3 rad/s
    assert np.isclose(measured_leg_drive_limit(0.0), 38.71)
    assert np.isclose(measured_leg_drive_limit(9.9), 38.71, atol=0.05)
    assert measured_leg_drive_limit(10.5) < 38.71
    assert np.isclose(measured_leg_drive_limit(15.0), 53.34 - 0.9759 * 15 - 0.04997 * 225)
    assert measured_leg_drive_limit(24.2) > 0.0 and measured_leg_drive_limit(24.4) == 0.0
    # knee: torque x2, speed /2
    for w in (0.0, 3.0, 6.0, 9.5, 11.0):
        assert np.isclose(measured_leg_drive_limit(w, 2.0), 2.0 * measured_leg_drive_limit(2.0 * w))
    assert np.isclose(measured_leg_drive_limit(-15.0), measured_leg_drive_limit(15.0))


def test_limits_motoring_follows_the_curve_braking_keeps_the_plateau():
    m = _model("measured")
    dq = np.array([15.0, -15.0, 7.0, 30.0])
    lo, hi = m.limits(dq)
    t15 = measured_leg_drive_limit(15.0)
    assert np.isclose(hi[0], t15) and np.isclose(lo[0], -38.71)      # +speed: drive capped, brake full
    assert np.isclose(lo[1], -t15) and np.isclose(hi[1], 38.71)      # -speed: mirror
    assert np.isclose(hi[2], measured_leg_drive_limit(7.0, 2.0)) and np.isclose(lo[2], -77.42)
    # wheel keeps the linear DC law
    lin = _model("linear")
    assert np.allclose(m.limits(dq)[0][3], lin.limits(dq)[0][3]) and np.allclose(m.limits(dq)[1][3], lin.limits(dq)[1][3])
    # at standstill both directions get the plateau
    lo0, hi0 = m.limits(np.zeros(4))
    assert np.allclose(hi0[:3], [38.71, 38.71, 77.42]) and np.allclose(lo0[:3], [-38.71, -38.71, -77.42])


def test_torque_scale_scales_the_measured_curve():
    m = _model("measured")
    _, hi1 = m.limits(np.array([12.0, 12.0, 6.0, 0.0]))
    m.effort = m.effort * 0.85
    m.sat = m.sat * 0.85
    _, hi2 = m.limits(np.array([12.0, 12.0, 6.0, 0.0]))
    assert np.allclose(hi2[:3], 0.85 * hi1[:3])


def test_linear_is_unchanged_by_default():
    lin = _model("linear")
    assert not lin.measured.any()
    dq = np.array([10.0, -5.0, 4.0, 20.0])
    lo, hi = lin.limits(dq)
    # 40 N.m line to 19.0315 rad/s: 40 * (1 - 10 / 19.0315)
    assert np.isclose(hi[0], 40.0 * (1 - 10.0 / 19.0315))
