"""Step 1 gates from the physics-step logs (sub.npz), per run:
  torque dwell: share of substeps with applied |tau| >= 0.95 x the signed bound (tau_hi for positive torque, -tau_lo for
                negative; zero torque = 0) for rear thighs, rear knees and wheels (team 95 % rule: B must not exceed A)
  wheel-release gate (Codex 241): per wheel u = |tau_applied| / bound; dwell at u >= 0.90; burst = from the first u >= 0.90
                until u < 0.85 for >= 5 ms (10 substeps); longest burst in ms. Pass: B dwell <= A + 1 point and B longest
                burst <= A + 5 ms, per paired seed, W, delay, wheel.
Usage: python rt_gates.py <armA> <armB> <W> <L> [tag]"""
import glob, os, sys
import numpy as np

BASE = r"D:\inter iit\collab\obj5\rt_runs"
J_RT, J_RK, J_W = [9, 13], [10, 14], [3, 7, 11, 15]


def util(z):
    tau, lo, hi = z["tau"], z["tau_lo"], z["tau_hi"]
    b = np.where(tau >= 0, hi, -lo)
    u = np.where(np.abs(tau) < 1e-9, 0.0, np.abs(tau) / np.maximum(b, 1e-9))
    return u


def burst_ms(u, dt):
    best, i, n = 0, 0, len(u)
    rel = int(round(0.005 / dt))
    while i < n:
        if u[i] >= 0.90:
            j, low = i, 0
            while j < n:
                low = low + 1 if u[j] < 0.85 else 0
                if low >= rel:
                    j = j - rel + 1
                    break
                j += 1
            best = max(best, j - i)
            i = j + 1
        else:
            i += 1
    return best * dt * 1000


def gates(arm, W, L, s, tag):
    d = os.path.join(BASE, arm, f"subon_w{W}_l{L}_s{s}{tag}")
    z = np.load(os.path.join(d, "sub.npz"))
    dt = float(z["sim_dt"])
    u = util(z)
    out = {"thigh95": float((u[:, J_RT] >= 0.95).mean()), "knee95": float((u[:, J_RK] >= 0.95).mean()),
           "wheel95": float((u[:, J_W] >= 0.95).mean())}
    for k, j in enumerate(J_W):
        out[f"w{k}_dwell90"] = float((u[:, j] >= 0.90).mean())
        out[f"w{k}_burst"] = burst_ms(u[:, j], dt)
    return out


a, b, W, L = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
tag = sys.argv[5] if len(sys.argv) > 5 else ""
ok_all = True
print(f"== gates W {W}, {L} ms{tag}: {b} vs {a}")
for s in (0, 1, 2):
    ga, gb = gates(a, W, L, s, tag), gates(b, W, L, s, tag)
    wr = []
    for k in range(4):
        okk = (gb[f"w{k}_dwell90"] <= ga[f"w{k}_dwell90"] + 0.01) and (gb[f"w{k}_burst"] <= ga[f"w{k}_burst"] + 5.0)
        wr.append(okk)
    tq = (gb["thigh95"] <= ga["thigh95"] + 0.005) and (gb["knee95"] <= ga["knee95"] + 0.005) and (gb["wheel95"] <= ga["wheel95"] + 0.005)
    ok_all &= all(wr) and tq
    print(f"  seed {s}: >=95 % dwell thigh {ga['thigh95']:.3f}->{gb['thigh95']:.3f} knee {ga['knee95']:.3f}->{gb['knee95']:.3f} "
          f"wheel {ga['wheel95']:.3f}->{gb['wheel95']:.3f} | wheel dwell90 " +
          " ".join(f"{ga[f'w{k}_dwell90']:.3f}->{gb[f'w{k}_dwell90']:.3f}" for k in range(4)) +
          " | longest burst ms " + " ".join(f"{ga[f'w{k}_burst']:.0f}->{gb[f'w{k}_burst']:.0f}" for k in range(4)) +
          f" | torque gate {'pass' if tq else 'FAIL'} wheel-release {'pass' if all(wr) else 'FAIL ' + str(wr)}")
print("  ALL PASS" if ok_all else "  SOME FAIL")
