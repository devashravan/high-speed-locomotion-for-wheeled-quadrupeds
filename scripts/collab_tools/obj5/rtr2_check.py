"""Checks for rtr2.py: identity at DX = 0, untouched outputs, and when / how much the trigger fires on a real 20 ms g1
dash input, compared with the true touchdown times. Builds pk/rt2a (DX 20 mm) and pk/rt2b (DX 50 mm), PHI_ON -0.35.
Usage: python rtr2_check.py"""
import glob, os, shutil
import numpy as np
import torch
import rtr2

G1 = r"D:\inter iit\collab\obj5\pk\g1\final.pt"
run = r"D:\inter iit\collab\obj5\rt_runs\g1\subon_w34_l20_s0"
ts = np.load(glob.glob(os.path.join(run, "**", "timeseries.npz"), recursive=True)[0])
X = torch.tensor(ts["net_in"])
g1 = torch.jit.load(G1)
for name, dx in (("rt2a", 0.020), ("rt2b", 0.050)):
    d = os.path.join(r"D:\inter iit\collab\obj5\pk", name)
    os.makedirs(d, exist_ok=True)
    shutil.copy(r"D:\inter iit\collab\obj5\pk\g1\deploy.yaml", d)
    rtr2.build(G1, os.path.join(d, "final.pt"), dx, -0.35)
z0 = rtr2.build(G1, os.path.join(os.environ.get("TEMP", "."), "rt2_zero.pt"), 0.0, -0.35)
b = torch.jit.load(os.path.join(r"D:\inter iit\collab\obj5\pk\rt2b", "final.pt"))
with torch.no_grad():
    a, o0, ob = g1(X), z0(X), b(X)
print("identity DX=0 max |diff|:", float((o0 - a).abs().max()))
keep = [i for i in range(16) if i not in (9, 10, 13, 14)]
print("rt2b untouched outputs max |diff|:", float((ob[:, keep] - a[:, keep]).abs().max()))
dq = (ob - a)[:, [9, 10, 13, 14]] * 0.25
act = dq.abs().sum(1) > 1e-9
run_mask = ts["vx"] > 5.5
print("rt2b fires on %.1f %% of sprint ticks; thigh offset when on: median %.3f rad, knee %.3f rad" % (
    100 * float(act[run_mask].float().mean()), float(dq[act][:, [0, 2]].abs().median()), float(dq[act][:, [1, 3]].abs().median())))
# timing vs true RL touchdowns
sb = np.load(os.path.join(run, "sub.npz"))
st, F = sb["t"], sb["F"]
t = ts["t"]
on_rl = (dq[:, 0].abs() > 1e-9).numpy()
fz = F[:, 2, 2]
tds = [st[i] for i in range(1, len(st)) if fz[i] > 100 and fz[i - 1] <= 100]
lead = []
for td in tds:
    k = np.searchsorted(t, td)
    back = [j for j in range(max(0, k - 6), k) if on_rl[j]]
    if back:
        lead.append(td - t[back[0]])
print("RL touchdowns (Fz crossing 100 N): %d; with the trigger on in the 6 ticks before: %d; median first-on lead %.0f ms" % (
    len(tds), len(lead), 1000 * np.median(lead) if lead else float("nan")))
