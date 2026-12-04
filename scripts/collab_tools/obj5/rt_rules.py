"""Team lead's motor rules under the new wheel (4 Dec), from the physics-step logs (sub.npz):
  (1) every joint (12 leg joints + 4 wheel torques): share of time with applied |torque| >= 95 % of its signed limit must
      be < 35 %  -> report the worst joint per group (hip / thigh / knee / wheel) and pass / fail
  (2) wheel joint speed: share of time any wheel spins above 35 rad/s, as low as possible -> report it (and the share
      above the run's wheel limit W)
Window = the DASH: from the command step (first cmd_vx > 0.1 in timeseries.npz) to the end of the run (100 m).
(Fixed 4 Dec after Codex 245: the first version averaged the whole log, including the ~1.1 s stand before the command.)
Usage: python rt_rules.py <arm> [<arm> ...] -- W L [tag]"""
import glob, os, sys
import numpy as np

BASE = r"D:\inter iit\collab\obj5\rt_runs"
GROUPS = {"hip": [0, 4, 8, 12], "thigh": [1, 5, 9, 13], "knee": [2, 6, 10, 14], "wheel": [3, 7, 11, 15]}

i = sys.argv.index("--")
arms = sys.argv[1:i]
W, L = int(sys.argv[i + 1]), int(sys.argv[i + 2])
tag = sys.argv[i + 3] if len(sys.argv) > i + 3 else ""
print(f"== W {W}, {L} ms{tag}, dash window (command step -> 100 m): worst joint's share of time at >= 95 % of its limit "
      f"(rule < 35 %), wheel speed above 35 / above W")
for arm in arms:
    for s in range(12):
        d = os.path.join(BASE, arm, f"subon_w{W}_l{L}_s{s}{tag}")
        if not os.path.exists(os.path.join(d, "sub.npz")):
            continue
        ts = glob.glob(os.path.join(d, "**", "timeseries.npz"), recursive=True)
        with np.load(ts[0]) as tz:
            t0 = float(tz["t"][np.argmax(tz["cmd_vx"] > 0.1)])
        with np.load(os.path.join(d, "sub.npz")) as z:
            m = z["t"] >= t0
            tau, lo, hi, dq = z["tau"][m], z["tau_lo"][m], z["tau_hi"][m], z["dq"][m]
        b = np.where(tau >= 0, hi, -lo)
        u = np.where(np.abs(tau) < 1e-9, 0.0, np.abs(tau) / np.maximum(b, 1e-9))
        share = (u >= 0.95).mean(0)
        worst = {g: float(share[j].max()) for g, j in GROUPS.items()}
        wspd = np.abs(dq[:, GROUPS["wheel"]])
        above35 = float((wspd > 35.0).any(1).mean())
        aboveW = float((wspd > W).any(1).mean())
        ok = all(v < 0.35 for v in worst.values())
        print(f"  {arm:8s} s{s}: hip {100 * worst['hip']:4.1f} % thigh {100 * worst['thigh']:4.1f} % knee {100 * worst['knee']:4.1f} % "
              f"wheel {100 * worst['wheel']:4.1f} % -> {'PASS' if ok else 'FAIL'} | any wheel > 35 rad/s {100 * above35:4.1f} % of the time, > W {100 * aboveW:4.1f} %")
