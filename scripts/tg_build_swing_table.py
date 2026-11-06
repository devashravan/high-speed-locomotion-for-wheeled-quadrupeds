#!/usr/bin/env python3
"""Build the normalised swing-recovery table of the TG teacher.

    PYTHONUTF8=1 .venv/Scripts/python.exe scripts/tg_build_swing_table.py
    -> xterra_loco/mjlab/tg/data/swing_table.pt          (a few minutes on one CPU core)

The swing moves the axle (hip frame) from x = -L/2 to +L/2 in T_sw = s/f, leaving and landing with
the stance retraction velocity -v_ret, while z = z_c + h_s H(psi) (the paper's Hermite lift). The
table stores, per end slope k = s/(1-s) = T_sw/T_st, the normalised shape X(psi) = x/L and
dX/dpsi with X(0) = -1/2, X(1) = +1/2, X'(0) = X'(1) = -k (see ``xterra_loco/mjlab/tg/profiles.py``).

Thigh model -- ``gait_feasibility.thigh_tmin``'s DcMotor curve and losses: braking quadrant the full
T_s = 40 N.m, driving quadrant T_s (1 - |w|/w_nl), losses b w + F sign(w), plus its 2 N.m gravity
margin, rear-thigh inertia (0.175, the larger one). Unlike thigh_tmin the thigh angle comes from the
true planar leg IK q(x, z) with the lift included, so q.. = q_x x.. + q_z z.. + q_xx x.^2
+ 2 q_xz x. z. + q_zz z.^2: the curvature term q_xx x.^2 alone costs 15-20 N.m in the driving
quadrant at the 3-3.5 m/s peak foot speed, and the lift's thigh demand peaks at touchdown, in the
same direction as the landing reversal.

Shape per k -- minimum peak utilisation, not a bang-bang integration. The DcMotor bang-bang shapes
were tried first and rejected (task-2 report): thigh_tmin's frozen-knee shapes reach utilisation
1.3-1.6 mid-swing through the IK curvature, and a two-arc bang-bang on the true IK cannot land at
T_sw under the Hermite lift (it ends 7-10 % early). Instead X'' is a cubic B-spline (N_BASIS
functions, the two end ones dropped so X''(0) = X''(1) = 0: the acceleration is continuous with
the stance at lift-off and touchdown, and so is the PD position lead), the two remaining boundary
conditions are eliminated exactly, and the coefficients minimise a soft maximum (log-sum-exp,
sharpened in three stages) of the thigh utilisation over the reference problems: V_REF = 5.0 m/s
(hub 3.44, v_ret 1.56), f in F_REFS = (2.5, 3.0, 3.5) Hz (the library range), h_s in
H_REFS = (0.04, 0.06) m. The optimum is the smooth time-optimal swing: an early lift-off reversal
at the torque limit, a cruise near the speed the DC curve allows, and a landing reversal spread
over the second half where the lift loads the thigh. Velocities in physical units depend only on
v_ret (x. = v_ret X'/k), accelerations scale with f, so a shape stays inside the curve below the
speed and frequency it was built for.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import BSpline
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research_notes" / "TG teacher design"))

import gait_feasibility as gf  # noqa: E402  (research note, not a package)

from xterra_loco.mjlab.tg.kinematics import L2, L3, Z_C  # noqa: E402

OUT = ROOT / "xterra_loco" / "mjlab" / "tg" / "data" / "swing_table.pt"

V_REF = 5.0                      # reference body speed [m/s]
V_HUB = gf.V_RIM                 # 3.44 m/s rolling ceiling
V_RET = V_REF - V_HUB            # 1.56 m/s
F_REFS = (2.5, 3.0, 3.5)         # reference stride frequencies [Hz]
H_REFS = (0.04, 0.06)            # reference lifts [m]
M_THIGH = gf.M_THIGH_REAR        # 0.17472 kg m^2 (rear > front)
MARGIN = gf.G_TORQUE_MARGIN      # 2 N.m gravity margin
S_GRID = 0.50 + 0.01 * np.arange(32)    # s 0.50 ... 0.81: library s 0.60/0.65/0.70/0.75 on knots
K_GRID = S_GRID / (1.0 - S_GRID)        # table index k = s / (1 - s)
N_PSI = 64
N_BASIS = 22                     # cubic B-splines for X'' (20 after dropping the end ones)
N_FINE = 801                     # psi grid of the optimisation
BETAS = (20.0, 80.0, 300.0)      # log-sum-exp sharpness stages


# ---------------------------------------------------------------------------------------------
# Planar leg (hip angle 0: y = +-L_Y exactly, so the IK reduces to the sagittal two-link)
# ---------------------------------------------------------------------------------------------
def thigh_angle(x, z):
    c3 = np.clip((x * x + z * z - L2 * L2 - L3 * L3) / (2 * L2 * L3), -1.0, 1.0)
    t3 = -np.arccos(c3)
    return np.arctan2(-x, -z) - np.arctan2(L3 * np.sin(t3), L2 + L3 * np.cos(t3))


def thigh_jets(x, z, h=1e-4):
    """First and second partials of the thigh angle (central differences)."""
    q = thigh_angle(x, z)
    qxp, qxm = thigh_angle(x + h, z), thigh_angle(x - h, z)
    qzp, qzm = thigh_angle(x, z + h), thigh_angle(x, z - h)
    qx = (qxp - qxm) / (2 * h)
    qz = (qzp - qzm) / (2 * h)
    qxx = (qxp - 2 * q + qxm) / (h * h)
    qzz = (qzp - 2 * q + qzm) / (h * h)
    qxz = (thigh_angle(x + h, z + h) - thigh_angle(x + h, z - h)
           - thigh_angle(x - h, z + h) + thigh_angle(x - h, z - h)) / (4 * h * h)
    return qx, qz, qxx, qzz, qxz


def lift(p):
    """Paper's Hermite pair H and its first two psi-derivatives on [0, 1]."""
    lo = p < 0.5
    H = np.where(lo, -16 * p**3 + 12 * p**2, 16 * p**3 - 36 * p**2 + 24 * p - 4)
    Hd = np.where(lo, -48 * p**2 + 24 * p, 48 * p**2 - 72 * p + 24)
    Hdd = np.where(lo, -96 * p + 24, 96 * p - 72)
    return H, Hd, Hdd


# ---------------------------------------------------------------------------------------------
# Shape parameterisation: X'' = B c, X' = -k + I1 c, X = -1/2 - k psi + I2 c
# ---------------------------------------------------------------------------------------------
class Basis:
    def __init__(self, psi, n_basis=N_BASIS, deg=3):
        knots = np.concatenate([[0.0] * deg, np.linspace(0.0, 1.0, n_basis - deg + 1), [1.0] * deg])
        splines = [BSpline(knots, row, deg) for row in np.eye(n_basis)]
        self.psi = psi
        # the end splines are dropped: X''(0) = X''(1) = 0
        self.B = np.stack([b(psi) for b in splines], 1)[:, 1:-1]
        self.I1 = np.stack([b.antiderivative(1)(psi) for b in splines], 1)[:, 1:-1]
        self.I2 = np.stack([b.antiderivative(2)(psi) for b in splines], 1)[:, 1:-1]

    def shape(self, c, k):
        return -0.5 - k * self.psi + self.I2 @ c, -k + self.I1 @ c, self.B @ c


def utilisation(basis, c, k, f, h_s, margin=MARGIN, m_thigh=M_THIGH, v_ret=V_RET):
    """Thigh utilisation along the swing: (|required torque| + margin) / DcMotor curve."""
    s = k / (1 + k)
    T = s / f
    L = v_ret * (1 - s) / f
    X, V, A = basis.shape(c, k)
    x, xd, xdd = L * X, L * V / T, L * A / T**2
    H, Hd, Hdd = lift(basis.psi)
    z, zd, zdd = Z_C + h_s * H, h_s * Hd / T, h_s * Hdd / T**2
    qx, qz, qxx, qzz, qxz = thigh_jets(x, z)
    qd = qx * xd + qz * zd
    qdd = qx * xdd + qz * zdd + qxx * xd * xd + 2 * qxz * xd * zd + qzz * zd * zd
    tau = m_thigh * qdd + gf.B_JOINT * qd + gf.F_JOINT * np.sign(qd)
    driving = np.sign(tau) * qd > 0
    avail = np.where(driving, gf.T_S_THIGH * np.clip(1 - np.abs(qd) / gf.W_NL_THIGH, 1e-6, None),
                     gf.T_S_THIGH)
    return (np.abs(tau) + margin) / avail


def optimise_shape(basis, k):
    """Coefficients c minimising the peak utilisation over the reference problems."""
    G = np.stack([basis.I1[-1], basis.I2[-1]])      # X'(1) = -k and X(1) = +1/2
    r = np.array([0.0, 1.0 + k])
    c_p = np.linalg.lstsq(G, r, rcond=None)[0]
    N = np.linalg.svd(G)[2][2:].T                   # null space of the boundary conditions
    psi = basis.psi                                  # start: velocity-matched cubic Hermite
    a_herm = (12 * psi - 6) * -0.5 + (6 * psi - 4) * -k + (-12 * psi + 6) * 0.5 + (6 * psi - 2) * -k
    z = N.T @ (np.linalg.lstsq(basis.B, a_herm, rcond=None)[0] - c_p)

    def objective(zz, beta):
        c = c_p + N @ zz
        u = np.concatenate([utilisation(basis, c, k, f, h) for f in F_REFS for h in H_REFS])
        um = u.max()
        return um + np.log(np.exp(beta * (u - um)).sum()) / beta

    for beta in BETAS:
        z = minimize(objective, z, args=(beta,), method="L-BFGS-B", options=dict(maxiter=400)).x
    c = c_p + N @ z
    peak = max(utilisation(basis, c, k, f, h).max() for f in F_REFS for h in H_REFS)
    return c, float(peak)


def build():
    basis = Basis(np.linspace(0.0, 1.0, N_FINE))
    knots = Basis(np.linspace(0.0, 1.0, N_PSI))
    X_tab = np.zeros((len(K_GRID), N_PSI))
    V_tab = np.zeros((len(K_GRID), N_PSI))
    peaks = np.zeros(len(K_GRID))
    t0 = time.time()
    for i, k in enumerate(K_GRID):
        c, peaks[i] = optimise_shape(basis, k)
        X_tab[i], V_tab[i], _ = knots.shape(c, k)
        X_fine = basis.shape(c, k)[0]
        print(f"s {S_GRID[i]:.2f} (k {k:.3f}): peak utilisation (incl. {MARGIN:.0f} N.m margin) "
              f"{peaks[i]:.3f}, X in [{X_fine.min():+.3f}, {X_fine.max():+.3f}]  "
              f"({time.time() - t0:.0f} s)", flush=True)
    X_tab[:, 0], X_tab[:, -1] = -0.5, 0.5          # remove round-off on the end conditions
    V_tab[:, 0], V_tab[:, -1] = -K_GRID, -K_GRID
    meta = dict(v_ref=V_REF, v_hub=V_HUB, f_refs=list(F_REFS), h_refs=list(H_REFS),
                m_thigh=M_THIGH, margin=MARGIN, n_basis=N_BASIS, peak_util=peaks.tolist(),
                builder="scripts/tg_build_swing_table.py")
    return dict(k=torch.tensor(K_GRID), psi=torch.linspace(0.0, 1.0, N_PSI, dtype=torch.float64),
                X=torch.tensor(X_tab), dX=torch.tensor(V_tab), meta=meta)


def main():
    table = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(table, OUT)
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
