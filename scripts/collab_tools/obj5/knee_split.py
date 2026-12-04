"""Where does the knee hit the 95 % line? Per model, dash window, seed 0: for the worst knee, share of its saturated
physics steps in swing (its wheel without contact) vs stance, the knee joint speed when saturated, and the share of
saturated steps where the torque opposes the joint's motion (braking) vs drives it. m22 / m14 on the old wheel (W 40)
for comparison. Joint order: FL 0-3, FR 4-7, RL 8-11, RR 12-15 (hip, thigh, knee, wheel); wheel contact columns of nc
are in the same leg order (FL, FR, RL, RR) as in rt_events.py."""
import glob, os
import numpy as np

B = r"D:\inter iit\collab\obj5\rt_runs"
KNEES = {"FL": 2, "FR": 6, "RL": 10, "RR": 14}
LEG = {"FL": 0, "FR": 1, "RL": 2, "RR": 3}
for arm, W in (("id", 40), ("m14", 40), ("m26", 34), ("x5500", 34), ("xg90t29", 34)):
    d = os.path.join(B, arm, f"subon_w{W}_l0_s0")
    if not os.path.exists(os.path.join(d, "sub.npz")):
        continue
    ts = glob.glob(os.path.join(d, "**", "timeseries.npz"), recursive=True)[0]
    with np.load(ts) as tz:
        t0 = float(tz["t"][np.argmax(tz["cmd_vx"] > 0.1)])
    with np.load(os.path.join(d, "sub.npz")) as z:
        m = z["t"] >= t0
        tau, lo, hi, dq, nc = z["tau"][m], z["tau_lo"][m], z["tau_hi"][m], z["dq"][m], z["nc"][m]
    b = np.where(tau >= 0, hi, -lo)
    u = np.where(np.abs(tau) < 1e-9, 0.0, np.abs(tau) / np.maximum(b, 1e-9))
    out = []
    for name, j in KNEES.items():
        sat = u[:, j] >= 0.95
        swing = nc[:, LEG[name]] == 0
        brake = np.sign(tau[:, j]) != np.sign(dq[:, j])
        n = max(sat.sum(), 1)
        out.append(f"{name} {100 * sat.mean():4.1f}% (swing {100 * (sat & swing).sum() / n:3.0f}%, braking {100 * (sat & brake).sum() / n:3.0f}%, "
                   f"|dq| med {np.median(np.abs(dq[sat, j])):4.1f})")
    print(f"{arm:8s} W {W}: " + " | ".join(out))
