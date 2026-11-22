"""Write the speed-capped trajectory optimisation's flying trot as a Python
module for reference-state initialisation (RSI) and the joint-reference reward.

Reads ``runs/to_speedcap/trot_v<v>_p<kg>_t1_cap.json`` (``scratchpad
to_speedcap.py`` = ``scripts/sprint_feasibility_to.py`` with every joint speed
bounded by its motor's no-load speed, the limit the sim2sim evaluator fails;
``--src`` to read another folder). One JSON is half a cycle: diagonal A = FL +
RR in stance for ``T_stance``, then all four wheels up for ``T_flight``; the
second half is the same with the diagonals swapped. Over the full cycle
``period = 2 H`` from diagonal A's touchdown (t = 0):

    trunk (z, pitch, vx, vz, pitch rate): s(t mod H)        (half-periodic)
    FL = q_FA(t) for t < H, then q_FB(t - H);  RR = q_RA / q_RB
    FR = q_FB(t) for t < H, then q_FA(t - H);  RL = q_RB / q_RA

so FL and RR touched down ``t`` ago and FR and RL ``t + H`` (or ``t - H``)
ago. Each channel is resampled at ``N_PHASE`` phases ``p / N_PHASE`` of the
cycle (linear in time between collocation nodes). Angles are the robot's own
joint angles (TO and robot share the +y axis; pitch + = nose down, the MuJoCo
sign of :func:`sprint_pitch_to`).

Also writes ``JOINT_REF``, the thigh / calf cycle from a leg's OWN touchdown
in the layout of ``to_joint_reference.py`` (front thigh, front calf, rear
thigh, rear calf), and ``PERIOD``, so the reward and the start states come from
the same (speed-capped) solutions.

    python scripts/make_to_rsi_reference.py
    python scripts/make_to_rsi_reference.py --v_grid 3.5 4 4.5 5 5.5 6 6.5 7 7.5 --kg_grid 0 10 15 \
        --module to_rsi_reference_wide
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CFG_DIR = ROOT / "xterra_loco" / "mjlab" / "tasks" / "velocity" / "config" / "dhav1w"
V_GRID = (5.0, 5.5, 6.0, 6.5, 7.0, 7.5)
KG_GRID = (0.0, 15.0)
N_PHASE = 64
# q / qd rows: x, z, pitch, then (thigh, calf, wheel) x TO legs FA(FL), RA(RR), FB(FR), RB(RL)
ROW = {"FA": 3, "RA": 6, "FB": 9, "RB": 12}
# robot leg -> (TO leg in the first half, TO leg in the second half)
LEG_SRC = {"FL": ("FA", "FB"), "FR": ("FB", "FA"), "RL": ("RB", "RA"), "RR": ("RA", "RB")}
LEGS = ("FL", "FR", "RL", "RR")


def node_times(d: dict) -> np.ndarray:
    n1, n2 = d["args"]["n_stance"], d["args"]["n_flight"]
    st = np.linspace(0.0, d["T_stance"], n1 + 1)
    fl = d["T_stance"] + np.linspace(0.0, d["T_flight"], n2 + 1)[1:]
    return np.concatenate([st, fl])


def tables(d: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(base [5, P], legs [4, 5, P], joint_ref [4, P]) of one solution."""
    q, qd = np.asarray(d["traj"]["q"]), np.asarray(d["traj"]["qd"])
    t = node_times(d)
    H = t[-1]
    assert q.shape[1] == t.size and abs(2 * H - d["period"]) < 1e-6, (q.shape, t.size, H, d["period"])
    tc = np.arange(N_PHASE) / N_PHASE * d["period"]  # cycle time of each sample
    first = tc < H
    th = np.where(first, tc, tc - H)

    def at(row: np.ndarray) -> np.ndarray:
        return np.interp(th, t, row)

    base = np.stack([at(q[1]), at(q[2]), at(qd[0]), at(qd[1]), at(qd[2])])
    legs = np.zeros((4, 5, N_PHASE))
    for li, leg in enumerate(LEGS):
        a, b = (ROW[s] for s in LEG_SRC[leg])
        for c, (src, j) in enumerate(((q, 0), (q, 1), (qd, 0), (qd, 1), (qd, 2))):
            legs[li, c] = np.where(first, np.interp(th, t, src[a + j]), np.interp(th, t, src[b + j]))
    # own-touchdown cycle = the A legs' cycle (FL front, RR rear)
    jref = np.stack([legs[0, 0], legs[0, 1], legs[3, 0], legs[3, 1]])
    return base, legs, jref


def fmt(a: np.ndarray, nd: int = 4) -> str:
    if a.ndim == 1:
        return "(" + ", ".join(f"{float(x):.{nd}f}" for x in a) + ")"
    return "(" + ", ".join(fmt(x, nd) for x in a) + ")"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "runs" / "to_speedcap"))
    ap.add_argument("--v_grid", type=float, nargs="+", default=list(V_GRID))
    ap.add_argument("--kg_grid", type=float, nargs="+", default=list(KG_GRID))
    ap.add_argument("--module", default="to_rsi_reference", help="output module name in config/dhav1w/")
    args = ap.parse_args()
    src = Path(args.src)
    v_grid, kg_grid = tuple(float(v) for v in args.v_grid), tuple(float(k) for k in args.kg_grid)
    assert list(v_grid) == sorted(set(v_grid)) and list(kg_grid) == sorted(set(kg_grid)), "grids must increase"
    out = CFG_DIR / f"{args.module}.py"
    K, V = len(kg_grid), len(v_grid)
    base = np.zeros((K, V, 5, N_PHASE))
    legs = np.zeros((K, V, 4, 5, N_PHASE))
    jref = np.zeros((K, V, 4, N_PHASE))
    period = np.zeros((K, V))
    for k, kg in enumerate(kg_grid):
        for i, v in enumerate(v_grid):
            d = json.loads((src / f"trot_v{v:g}_p{kg:g}_t1_cap.json").read_text())
            assert d["ok"] and abs(d["v"] - v) < 1e-9, (v, kg)
            base[k, i], legs[k, i], jref[k, i] = tables(d)
            period[k, i] = d["period"]
    try:
        rel = src.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        rel = src.as_posix()
    a = d["args"]  # the last solution's solver settings (one folder = one setting)
    limits = f"mu {a['mu']:g}, joint speed <= {a.get('speed_frac')} x no-load"
    if a.get("abd_torque_max") is not None:
        limits += f", hip-abduction torque <= {a['abd_torque_max']:g} N.m"
    out.write_text(
        '"""The speed-capped trajectory optimisation\'s flying trot over one full cycle\n'
        f"(generated by ``scripts/make_to_rsi_reference.py`` from ``{rel}/\n"
        f"trot_v<v>_p<kg>_t1_cap.json``, {limits}; do not edit by hand).\n\n"
        "Phase ``p / N_PHASE`` of the cycle from diagonal A's (FL + RR) touchdown;\n"
        "FR and RL touched down half a cycle earlier. Grid: payload ``KG_GRID[k]``,\n"
        "speed ``V_GRID[i]``.\n\n"
        "``PERIOD[k][i]`` [s]: the full cycle.\n"
        "``BASE[k][i][c][p]``: trunk height above ground [m], pitch [rad, + nose down],\n"
        "forward and vertical velocity [m/s], pitch rate [rad/s].\n"
        "``LEGS[k][i][leg][c][p]``: legs FL, FR, RL, RR; thigh angle, calf angle [rad],\n"
        "thigh, calf, wheel joint speed [rad/s].\n"
        "``JOINT_REF[k][i][j][p]``: the cycle from a leg's OWN touchdown, joints front\n"
        "thigh, front calf, rear thigh, rear calf (layout of ``to_joint_reference.py``).\n"
        '"""\n\n'
        f"V_GRID = {v_grid}\nKG_GRID = {kg_grid}\nN_PHASE = {N_PHASE}\n"
        f"PERIOD = {fmt(period)}\n"
        f"BASE = {fmt(base)}\n"
        f"LEGS = {fmt(legs)}\n"
        f"JOINT_REF = {fmt(jref)}\n")
    print(f"wrote {out.relative_to(ROOT)}: period {period.round(3).tolist()}")
    print(f"  z {base[:, :, 0].min():.3f}..{base[:, :, 0].max():.3f} m, pitch {np.degrees(base[:, :, 1]).min():.1f}.."
          f"{np.degrees(base[:, :, 1]).max():.1f} deg, vx {base[:, :, 2].min():.2f}..{base[:, :, 2].max():.2f} m/s")
    print(f"  calf {legs[:, :, :, 1].min():.3f}..{legs[:, :, :, 1].max():.3f} rad, "
          f"|calf qd| max {np.abs(legs[:, :, :, 3]).max():.2f}, |wheel qd| max {np.abs(legs[:, :, :, 4]).max():.1f} rad/s")


if __name__ == "__main__":
    main()
