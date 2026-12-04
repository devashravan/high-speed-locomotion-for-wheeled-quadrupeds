"""Print a stretch of one rear leg's swing/stance as the policy sees it (50 Hz) next to the true contact (physics rate),
to design a late-swing trigger. Usage: python rt_trace.py <run dir> <t0> <t1>"""
import glob, os, sys
import numpy as np

run, t0, t1 = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
ts = np.load(glob.glob(os.path.join(run, "**", "timeseries.npz"), recursive=True)[0])
sb = np.load(os.path.join(run, "sub.npz"))
X = ts["net_in"]
t = ts["t"]
DEF = np.array([0.0, 0.65, -1.44, 0.0, 0.0, 0.65, -1.44, 0.0, 0.0, 0.87, -1.37528, 0.0, 0.0, 0.87, -1.37528, 0.0])
jp = X[:, 54:150].reshape(-1, 6, 16)[:, -1] + DEF
jv = X[:, 150:246].reshape(-1, 6, 16)[:, -1] / 0.05
la = X[:, 246:342].reshape(-1, 6, 16)[:, -1]
th, kn = jp[:, 9], jp[:, 10]
x = -0.25 * np.sin(th) - 0.2209 * np.sin(th + kn)
z = -0.25 * np.cos(th) - 0.2209 * np.cos(th + kn)
phi = np.arctan2(x, -z)
st, F = sb["t"], sb["F"]
print("  t      phi    dphi/tick  thigh_vel  thigh_tgt-pos  knee_vel   true Fz (RL, max over the tick)")
for k in range(len(t)):
    if t0 <= t[k] <= t1:
        a = np.searchsorted(st, t[k])
        fz = F[max(0, a - 40):a + 1, 2, 2].max() if a < len(st) else 0
        tgt = DEF[9] + 0.25 * la[k, 9]
        print(f"{t[k]:6.2f}  {phi[k]:+.3f}  {phi[k] - phi[k - 1]:+.3f}     {jv[k, 9]:+6.2f}    {tgt - th[k]:+.3f}       {jv[k, 10]:+6.2f}   {fz:6.0f}")
