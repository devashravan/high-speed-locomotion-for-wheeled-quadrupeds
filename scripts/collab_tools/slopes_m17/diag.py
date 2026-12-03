"""What limits uphill speed: per saved run (rith-eval-local/out/xl_<label>_<set>_<cmd>...), last 40 % of the run:
speed, pitch, wheel speed / torque against the wheel DC curve (14 N m stall, 45 rad/s no load), leg torque use,
contact share per wheel (grf), leg sweep speed.
Usage: python diag.py <label> [sets...]     e.g. python diag.py m17a flat s15 s25
"""
import sys, glob, os
import numpy as np

EV = r"D:\inter iit\rith-eval-local\out"
lab = sys.argv[1]
sets = sys.argv[2:] or ["flat", "s15", "s25"]
LIM = np.array([40, 40, 80, 14] * 4, dtype=float)
NAMES = ["hip", "thigh", "calf", "wheel"]
print(f"{'set':5s} {'cmd':>4s} {'vx':>5s} {'pitch':>6s} {'height':>6s} | wheel: {'w rad/s':>7s} {'rim m/s':>7s} {'tau':>5s} {'tau/curve':>9s} {'sat%':>5s} | "
      f"{'thigh|tau|/lim':>14s} {'calf|tau|/lim':>13s} {'legsat%':>7s} | {'thigh rate':>10s}")
for st in sets:
    for d in sorted(glob.glob(os.path.join(EV, f"xl_{lab}_{st}_*_0_0_n1_l0")), key=lambda p: float(os.path.basename(p).split("_")[-5].replace("m", "-"))):
        cmd = os.path.basename(d).split("_")[-5].replace("m", "-")
        f = glob.glob(os.path.join(d, "**", "timeseries.npz"), recursive=True)
        if not f:
            continue
        z = np.load(f[0]); t = z["t"]; m = t >= t[-1] * 0.6
        jv, tau = z["jvel"][m], z["tau"][m]
        wv = np.abs(jv[:, 3::4]); wt = tau[:, 3::4] * np.sign(jv[:, 3::4])      # torque along the wheel's motion
        curve = 14.0 * np.clip(1 - wv / 45.0, 0, 1)
        use = np.where(curve > 0.05, wt / np.maximum(curve, 1e-3), 0)
        thigh = np.abs(tau[:, 1::4]).mean() / 40; calf = np.abs(tau[:, 2::4]).mean() / 80
        print(f"{st:5s} {cmd:>4s} {z['vx'][m].mean():5.2f} {np.degrees(z['pitch'][m].mean()):6.1f} {z['height'][m].mean():6.3f} | "
              f"{wv.mean():7.1f} {wv.mean() * 0.086:7.2f} {wt.mean():5.2f} {use.mean():9.2f} {100 * z['wheel_sat'][m].mean():5.1f} | "
              f"{thigh:14.2f} {calf:13.2f} {100 * z['leg_sat'][m].mean():7.1f} | {np.abs(jv[:, 1::4]).mean():10.2f}")
