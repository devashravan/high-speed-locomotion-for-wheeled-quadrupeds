"""Training-side measured leg actuator == the CPU evaluator's law (scripts/_actuator.py).

Checks the control law directly (the function the fused GPU group calls), on CPU tensors:
both laws, both velocity signs, both torque signs, saturating requests, the speed grid
0 / 10 / 15 / 19 / 24.33 rad/s (motor units) plus an overspeed point, knee gearing,
the +-3 N.m offset and the braking bracket, the torque scale, and derating.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from mjlab.actuator.actuator import ActuatorCmd
from mjlab.actuator.dc_actuator import dc_motor_clip

from xterra_loco.mjlab.actuator.measured_leg import (
    MEASURED_LEG_NO_LOAD,
    MEASURED_LEG_PLATEAU,
    MeasuredLegActuator,
    measured_leg_curve,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import _actuator  # noqa: E402

NAMES = ["FL_hip_joint", "FL_thigh_joint", "FL_calf_joint"]
EFFORT = [40.0, 40.0, 80.0]
SAT = [40.0, 40.0, 80.0]
VNL = [19.0315, 19.0315, 9.51575]
GEAR = [1.0, 1.0, 2.0]
DEPLOY = {"actuator": {"kind": ["dc_motor"] * 3, "saturation_effort": SAT, "velocity_limit": VNL}}


def cpu_model(leg_curve: str, torque_scale: float = 1.0):
    args = argparse.Namespace(actuator_model="auto", leg_curve=leg_curve)
    m = _actuator.ActuatorModel(NAMES, EFFORT, DEPLOY, args)
    m.effort = m.effort * torque_scale
    m.sat = m.sat * torque_scale
    return m


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def law(vel: np.ndarray, request: np.ndarray, measured: float, offset=0.0, brake=1.0,
        torque_scale=1.0, derate_kp=1.0, margin=0.0, pos=None, device="cpu", dtype=torch.float64):
    """Call MeasuredLegActuator.control_law with a pure feed-forward request (kp = kd = 0),
    so the output is exactly the clipped request."""
    n = vel.shape[0]
    t = lambda x: torch.as_tensor(np.broadcast_to(np.asarray(x, float), (n, 3)).copy(), dtype=dtype, device=device)
    params = {
        "stiffness": t(0.0), "damping": t(0.0), "force_limit": t(np.array(EFFORT) * torque_scale),
        "saturation_effort": t(np.array(SAT) * torque_scale), "velocity_limit_motor": t(VNL),
        "law_measured": t(measured), "sat_nominal": t(SAT), "vel_nominal": t(VNL), "gear": t(GEAR),
        "drive_offset": t(offset), "brake_frac": t(brake), "derate_kp": t(derate_kp),
        "derate_margin": t(margin), "pos_lo": t(-1.0), "pos_hi": t(1.0),
        "os_alpha": t(0.0),  # stage-67 overspeed braking floor, off
    }
    z = t(0.0)
    cmd = ActuatorCmd(position_target=z, velocity_target=z, effort_target=t(request),
                      pos=z if pos is None else t(pos), vel=t(vel))
    return MeasuredLegActuator.control_law(params, cmd).double().cpu().numpy()


def grid():
    """Rows of joint velocities: motor-unit speeds 0 / 10 / 15 / 19 / 24.33 / 26 rad/s on
    hip/thigh, half of that on the knee (its gear is 2), both signs."""
    wm = np.array([0.0, 5.0, 9.9, 10.0, 15.0, 19.0, 24.0, MEASURED_LEG_NO_LOAD, 26.0])
    rows = []
    for s in (1.0, -1.0):
        for w in wm:
            rows.append([s * w, s * w, s * w / 2.0])
    return np.array(rows)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("torque_scale", [1.0, 0.85])
@pytest.mark.parametrize("leg_curve", ["linear", "measured"])
def test_matches_cpu_evaluator_both_laws(leg_curve, torque_scale, device):
    """float32 on the training device (CUDA on the training machine) against the float64 CPU evaluator."""
    vel = grid()
    cpu = cpu_model(leg_curve, torque_scale)
    lims = [cpu.limits(row) for row in vel]          # the CPU model works one step at a time
    lo = np.stack([a for a, _ in lims]); hi = np.stack([b for _, b in lims])
    big = np.full_like(vel, 1000.0)
    kw = dict(torque_scale=torque_scale, device=device, dtype=torch.float32)
    got_hi = law(vel, big, 1.0 if leg_curve == "measured" else 0.0, **kw)
    got_lo = law(vel, -big, 1.0 if leg_curve == "measured" else 0.0, **kw)
    np.testing.assert_allclose(got_hi, hi, atol=2e-4)
    np.testing.assert_allclose(got_lo, lo, atol=2e-4)


def test_measured_curve_landmarks():
    w = torch.tensor([0.0, 9.9, 15.0, 19.0, MEASURED_LEG_NO_LOAD, 30.0], dtype=torch.float64)
    c = measured_leg_curve(w).numpy()
    assert c[0] == pytest.approx(MEASURED_LEG_PLATEAU)
    assert c[1] == pytest.approx(38.71, abs=0.1)       # corner
    assert c[2] == pytest.approx(27.5, abs=0.1)        # judge's table: 27.5 at 15 rad/s
    assert c[3] == pytest.approx(16.8, abs=0.1)        # 16.8 at 19 rad/s
    assert c[4] == 0.0 and c[5] == 0.0


def test_knee_gearing():
    # knee joint speed 7.5 rad/s = motor 15 rad/s: torque 2 x 27.5
    vel = np.array([[0.0, 0.0, 7.5]])
    hi = law(vel, np.full((1, 3), 1000.0), 1.0)
    assert hi[0, 2] == pytest.approx(2 * measured_leg_curve(torch.tensor(15.0)).item(), abs=1e-6)


def test_offset_and_braking_bracket():
    vel = np.array([[15.0, 15.0, 7.5]])
    base = measured_leg_curve(torch.tensor(15.0)).item()
    # +3 N.m motor side on the motoring side; knee doubles it
    hi = law(vel, np.full((1, 3), 1000.0), 1.0, offset=3.0)
    np.testing.assert_allclose(hi[0], [base + 3, base + 3, 2 * (base + 3)], atol=1e-6)
    # -3 N.m cannot make the motoring limit negative, and no torque at/above no-load
    vel2 = np.array([[23.9, 24.5, 12.3]])
    hi2 = law(vel2, np.full((1, 3), 1000.0), 1.0, offset=-3.0)
    assert (hi2 >= 0.0).all() and hi2[0, 1] == 0.0 and hi2[0, 2] == 0.0
    # braking at 19 rad/s (curve 16.8) with brake_frac 0.7: 0.7 x plateau = 27.1
    v19 = np.array([[19.0, 19.0, 9.5]])
    lo = law(v19, np.full((1, 3), -1000.0), 1.0, brake=0.7)
    np.testing.assert_allclose(-lo[0], [0.7 * MEASURED_LEG_PLATEAU, 0.7 * MEASURED_LEG_PLATEAU,
                                        2 * 0.7 * MEASURED_LEG_PLATEAU], atol=1e-6)
    # at 15 rad/s the curve (27.46) is above 0.7 x plateau (27.10): braking never drops below it
    lo15 = law(vel, np.full((1, 3), -1000.0), 1.0, brake=0.7)
    np.testing.assert_allclose(-lo15[0], [base, base, 2 * base], atol=1e-6)
    # at rest braking never drops below motoring: symmetric limits, for any offset
    for off in (-3.0, 0.0, 3.0):
        up = law(np.zeros((1, 3)), np.full((1, 3), 1000.0), 1.0, offset=off, brake=0.7)
        dn = law(np.zeros((1, 3)), np.full((1, 3), -1000.0), 1.0, offset=off, brake=0.7)
        np.testing.assert_allclose(up[0], -dn[0], atol=1e-9)
        np.testing.assert_allclose(up[0], [38.71 + off, 38.71 + off, 2 * (38.71 + off)], atol=1e-6)
    # braking never below the scattered motoring limit: 15 rad/s, +3 N.m, brake 0.7
    lo3 = law(vel, np.full((1, 3), -1000.0), 1.0, offset=3.0, brake=0.7)
    np.testing.assert_allclose(-lo3[0], [base + 3, base + 3, 2 * (base + 3)], atol=1e-6)


def test_linear_law_ignores_measured_parameters():
    vel = grid()
    big = np.full_like(vel, 1000.0)
    a = law(vel, big, 0.0)
    b = law(vel, big, 0.0, offset=3.0, brake=0.7)
    np.testing.assert_allclose(a, b)
    ref = dc_motor_clip(torch.as_tensor(big), torch.tensor(SAT, dtype=torch.float64),
                        torch.tensor(VNL, dtype=torch.float64), torch.tensor(EFFORT, dtype=torch.float64),
                        torch.as_tensor(vel)).numpy()
    np.testing.assert_allclose(a, ref, atol=1e-9)


def test_derating_scales_kp_only_near_the_limit():
    """kp 40, target 0.5 rad away; derated within 0.05 rad of the +-1 rad limits."""
    n = 3
    t = lambda x: torch.full((n, 3), float(x), dtype=torch.float64)
    params = {
        "stiffness": t(40.0), "damping": t(0.0), "force_limit": t(80.0), "saturation_effort": t(80.0),
        "velocity_limit_motor": t(100.0), "law_measured": t(0.0), "sat_nominal": t(80.0),
        "vel_nominal": t(100.0), "gear": t(1.0), "drive_offset": t(0.0), "brake_frac": t(1.0),
        "derate_kp": t(0.3), "derate_margin": t(0.05), "pos_lo": t(-1.0), "pos_hi": t(1.0),
        "os_alpha": t(0.0),  # stage-67 overspeed braking floor, off
    }
    pos = torch.tensor([[0.0] * 3, [0.97] * 3, [-0.97] * 3], dtype=torch.float64)
    target = pos - 0.5
    cmd = ActuatorCmd(position_target=target, velocity_target=t(0.0), effort_target=t(0.0),
                      pos=pos, vel=t(0.0))
    out = MeasuredLegActuator.control_law(params, cmd).numpy()
    np.testing.assert_allclose(out[0], -20.0)          # far from the limits: full kp
    np.testing.assert_allclose(out[1], -6.0)           # within 0.05 of +1: kp x 0.3
    np.testing.assert_allclose(out[2], -6.0)           # within 0.05 of -1: kp x 0.3
