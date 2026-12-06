"""Swing / stance profiles of the TG teacher (spec 2026-11-07 §3B step 4, §11)."""
from __future__ import annotations

import pytest
import torch

from xterra_loco.mjlab.tg.kinematics import Y_C, Z_C, leg_fk, leg_ik
from xterra_loco.mjlab.tg.profiles import (
    DEFAULT_TABLE_PATH, SwingTable, hermite_lift, stance_x, swing_x,
)

V_RIM = 3.44
# Library cells (spec §3A): (f_lo, f_hi, s_lo, s_hi); leg order FL, FR, RL, RR.
LIBRARY = {
    "trot": [(2.5, 3.0, 0.60, 0.70)],
    "bound": [(2.5, 3.0, 0.60, 0.65), (3.0, 3.5, 0.65, 0.65)],
    "gallop": [(2.5, 3.0, 0.70, 0.75)],
}
H_S = (0.04, 0.06)

# Thigh model of the utilisation test (brief): tau = M qdd + b qd + 0.2 sign(qd);
# DC limit 40 (1 - |qd| / 19.03) in the driving quadrant, 40 when braking.
M_THIGH = torch.tensor([0.168, 0.168, 0.175, 0.175], dtype=torch.float64)
B_THIGH, F_THIGH = 0.1, 0.2
T_S, W_NL = 40.0, 19.03

# Corners that fail the utilisation test and await the controller's ruling (see
# .superpowers/sdd/2026-11-07-tg-teacher/task-2-report.md). Empty: every corner passes.
EXCLUDED_CORNERS: list[tuple[str, float, float, float]] = []

# Spec §3A: the cells that stay feasible at 5.5 m/s (time-optimal ratio <= 0.8).
FAST_SUBSET = [("trot", 2.5, 0.65), ("trot", 2.5, 0.70), ("trot", 3.0, 0.70), ("bound", 2.5, 0.65),
               ("gallop", 2.5, 0.75), ("gallop", 3.0, 0.70), ("gallop", 3.0, 0.75)]


def corners():
    out = []
    for row, cells in LIBRARY.items():
        for f_lo, f_hi, s_lo, s_hi in cells:
            for f in sorted({f_lo, f_hi}):
                for s in sorted({s_lo, s_hi}):
                    for h in H_S:
                        if (row, f, s, h) not in out:
                            out.append((row, f, s, h))
    return out


def fast_corners():
    return [(row, f, s, h) for row, f, s in FAST_SUBSET for h in H_S]


def library_swings():
    return sorted({s for _, _, s, _ in corners()})


@pytest.fixture(scope="module")
def table():
    return SwingTable.load(DEFAULT_TABLE_PATH)


def speeds(v_cmd, f, s):
    v_hub = min(v_cmd, V_RIM)
    v_ret = v_cmd - v_hub
    t_st, t_sw = (1 - s) / f, s / f
    return v_ret, t_st, t_sw, v_ret * t_st


def hip_points(x, z):
    """[N] x, z (hip frame) -> [N, 4, 3] axle targets with y = y_c for all four legs."""
    p = torch.zeros(x.shape[0], 4, 3, dtype=torch.float64)
    p[..., 0] = x[:, None]
    p[..., 1] = Y_C.double()
    p[..., 2] = z[:, None]
    return p


def test_table_layout(table):
    assert table.X.shape == (5, 32, 64) and table.dX.shape == (5, 32, 64)
    assert table.v_ret.shape == (5,) and table.k.shape == (32,) and table.psi.shape == (64,)
    assert bool((table.k[1:] > table.k[:-1]).all()) and bool((table.v_ret[1:] > table.v_ret[:-1]).all())
    assert torch.allclose(table.v_ret, torch.tensor([4.0, 4.5, 5.0, 5.5, 6.0], dtype=torch.float64) - V_RIM)
    lo, hi = float(table.k[0]), float(table.k[-1])
    for s in library_swings():
        assert lo <= s / (1 - s) <= hi


def test_swing_boundary_conditions(table):
    eps = 1e-5
    for v_cmd in (3.5, 4.0, 4.75, 5.0, 5.25, 5.5, 6.0, 6.5):     # knots, off-knot, clamped
        v_ret = torch.tensor(v_cmd - V_RIM, dtype=torch.float64)
        for s in library_swings():
            st = torch.tensor([s] * 4, dtype=torch.float64)
            psi = torch.tensor([0.0, eps, 1.0 - eps, 1.0], dtype=torch.float64)
            X = swing_x(psi, st, v_ret, table)
            assert abs(float(X[0]) + 0.5) < 1e-6 and abs(float(X[3]) - 0.5) < 1e-6, (v_cmd, s, X)
            k = s / (1 - s)
            slope0 = float(X[1] - X[0]) / eps
            slope1 = float(X[3] - X[2]) / eps
            assert abs(slope0 + k) < 1e-2 and abs(slope1 + k) < 1e-2, (v_cmd, s, slope0, slope1, -k)


def test_swing_batched_shapes(table):
    psi = torch.rand(7, 4, dtype=torch.float64)
    s = torch.full((7, 4), 0.65, dtype=torch.float64)
    v_ret = torch.linspace(0.0, 3.0, 7, dtype=torch.float64)[:, None]      # per env, broadcast
    X = swing_x(psi, s, v_ret, table)
    assert X.shape == (7, 4) and torch.isfinite(X).all()
    Xf = swing_x(psi.float(), s.float(), v_ret.float(), table)
    assert Xf.dtype == torch.float32 and torch.allclose(Xf.double(), X, atol=1e-5)


def test_stance_x():
    u = torch.tensor([0.0, 0.25, 0.5, 0.999])
    assert torch.allclose(stance_x(u), 0.5 - u)


def test_swing_finite_at_zero_sweep(table):
    psi = torch.linspace(0, 1, 501, dtype=torch.float64)
    x_c = 0.0
    for v_cmd in (3.44, 3.5):
        for _, f, s, _ in corners():
            v_ret, *_, L = speeds(v_cmd, f, s)
            x = x_c + L * swing_x(psi, torch.full_like(psi, s), torch.tensor(v_ret, dtype=torch.float64), table)
            assert torch.isfinite(x).all()
            if v_cmd == 3.44:
                assert L == 0.0 and torch.equal(x, torch.full_like(psi, x_c))
            else:
                assert float(x.abs().max()) < 0.05


def test_hermite_lift():
    H = hermite_lift(torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64))
    assert torch.allclose(H, torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64), atol=1e-12)
    d = 1e-6
    psi = torch.tensor([0.5 - 2 * d, 0.5 - d, 0.5 + d, 0.5 + 2 * d], dtype=torch.float64)
    h = hermite_lift(psi)
    left, right = (h[1] - h[0]) / d, (h[3] - h[2]) / d
    assert abs(float(left - right)) < 1e-4 and abs(float(left)) < 1e-4
    assert float(hermite_lift(torch.linspace(0, 1, 101)).min()) >= 0.0


def thigh_utilisation(table, f, s, h, v_cmd=5.0, n=2001):
    """Peak thigh utilisation [4] (per leg) of the nominal swing path through IK and the DC curve."""
    v_ret, _, t_sw, L = speeds(v_cmd, f, s)
    psi = torch.linspace(0, 1, n, dtype=torch.float64)
    x = L * swing_x(psi, torch.full_like(psi, s), torch.tensor(v_ret, dtype=torch.float64), table)
    z = Z_C + h * hermite_lift(psi)
    p = hip_points(x, z)
    q = leg_ik(p)
    assert (leg_fk(q) - p).abs().max() < 1e-9, "swing path leaves the reachable set (IK clamped)"
    th = q[..., 1]
    dt = t_sw / (n - 1)
    qd = torch.gradient(th, spacing=dt, dim=0)[0]
    qdd = torch.gradient(qd, spacing=dt, dim=0)[0]
    tau = M_THIGH * qdd + B_THIGH * qd + F_THIGH * torch.sign(qd)
    driving = tau * qd > 0
    limit = torch.where(driving, T_S * (1 - qd.abs() / W_NL), torch.full_like(qd, T_S))
    util = torch.where(limit > 0, tau.abs() / limit.clamp_min(1e-12), torch.full_like(qd, float("inf")))
    return util.max(dim=0).values


def _utilisation_failures(table, corner_list, v_cmd):
    bad = []
    for corner in corner_list:
        if corner in EXCLUDED_CORNERS:
            continue
        _, f, s, h = corner
        u = float(thigh_utilisation(table, f, s, h, v_cmd=v_cmd).max())
        if not u <= 1.0:
            bad.append((corner, round(u, 3)))
    return bad


def test_thigh_utilisation_le_one(table):
    """Every library corner at 5.0 m/s, hub 3.44."""
    bad = _utilisation_failures(table, corners(), 5.0)
    assert not bad, bad


def test_thigh_utilisation_fast_subset(table):
    """The spec's 5.5 m/s feasible subset at the 5.5 knot and at the off-knot 5.25 m/s."""
    for v_cmd in (5.5, 5.25):
        bad = _utilisation_failures(table, fast_corners(), v_cmd)
        assert not bad, (v_cmd, bad)


def _stance_calf(f, s, v_cmd):
    """Stance sweep at z_c, x_c = 0 -> (max |x|, max calf); asserts no IK clamping."""
    *_, L = speeds(v_cmd, f, s)
    u = torch.linspace(0, 1, 401, dtype=torch.float64)
    x = L * stance_x(u)
    p = hip_points(x, torch.full_like(x, Z_C))
    q = leg_ik(p)
    assert (leg_fk(q) - p).abs().max() < 1e-9, (f, s, v_cmd, "IK clamped")
    return float(x.abs().max()), float(q[..., 2].max())


def test_reach_at_6ms():
    """v_cmd 6.0: nominal stance |x| <= 0.222 m and calf <= -0.957 (soft joint limit), unclamped.
    v_cmd 5.5: calf <= -1.044 (the go2_parity reward's penalty threshold)."""
    for corner in corners():
        _, f, s, _ = corner
        x_max, calf = _stance_calf(f, s, 6.0)
        assert x_max <= 0.222 and calf <= -0.957, (corner, x_max, calf)
        _, calf = _stance_calf(f, s, 5.5)
        assert calf <= -1.044, (corner, calf)
