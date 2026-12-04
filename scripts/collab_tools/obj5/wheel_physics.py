"""How the slower-wheel model and the 95 % rule interact (4 Dec deep check).
(1) Model arithmetic: wheel losses (damping d(W) w + friction 0.2) as a share of the motor limit L(w) = 14 (1 - w/45) at
    wheel speeds near W: what is left for traction before the 95 % line is crossed.
(2) Measured: of the physics steps where a wheel's applied torque is >= 95 % of its limit (dash window), how many are
    at wheel speed >= 0.90 W / 0.95 W, and are they forward driving; m22 on the old wheel (W 40) for comparison."""
import glob, os
import numpy as np


def d(W):
    return (14.0 * (1.0 - W / 45.0) - 0.2) / W


def L(w):
    return 14.0 * (1.0 - w / 45.0)


print("(1) losses / motor limit at wheel speed w (no traction yet); traction headroom before 95 % = 0.95 L - losses")
for W in (40, 35, 34, 33):
    row = []
    for frac in (0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 1.00):
        w = frac * W
        loss = d(W) * w + 0.2
        row.append(f"{frac:.2f}W={w:4.1f}: {100 * loss / L(w):3.0f}% (+{0.95 * L(w) - loss:4.2f} Nm)")
    print(f"  W {W}: " + "  ".join(row))

B = r"D:\inter iit\collab\obj5\rt_runs"
WH = [3, 7, 11, 15]
print("\n(2) wheel ticks at >= 95 % of the limit, dash window: share at w >= 0.90 W / 0.95 W, share forward-driving")
for arm, W in (("id", 40), ("m14", 40), ("m26", 34), ("x5500", 34), ("g1", 34)):
    for s in (0,):
        dd = os.path.join(B, arm, f"subon_w{W}_l0_s{s}")
        if not os.path.exists(os.path.join(dd, "sub.npz")):
            continue
        ts = glob.glob(os.path.join(dd, "**", "timeseries.npz"), recursive=True)[0]
        with np.load(ts) as tz:
            t0 = float(tz["t"][np.argmax(tz["cmd_vx"] > 0.1)])
        with np.load(os.path.join(dd, "sub.npz")) as z:
            m = z["t"] >= t0
            tau, lo, hi, dq = z["tau"][m][:, WH], z["tau_lo"][m][:, WH], z["tau_hi"][m][:, WH], z["dq"][m][:, WH]
        b = np.where(tau >= 0, hi, -lo)
        u = np.where(np.abs(tau) < 1e-9, 0.0, np.abs(tau) / np.maximum(b, 1e-9))
        sat = u >= 0.95
        n = sat.sum()
        r = dq / W
        print(f"  {arm:6s} W {W}: saturated wheel-ticks {100 * sat.mean():4.1f} % of all | of those: w >= 0.90 W "
              f"{100 * (sat & (r >= 0.90)).sum() / n:4.1f} %, w >= 0.95 W {100 * (sat & (r >= 0.95)).sum() / n:4.1f} %, "
              f"forward drive (tau > 0, w > 0) {100 * (sat & (tau > 0) & (dq > 0)).sum() / n:4.1f} % | "
              f"wheel speed median when saturated {np.median(dq[sat]):.1f} rad/s")
