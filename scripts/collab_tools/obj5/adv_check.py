"""Checks for adv.py (Codex 242 #1): identity at K = 0, untouched outputs, how often the cue fires on a real 20 ms g1
input, the size of the thigh target change, and the cue's lead to true primary RL touchdowns. Builds pk/adv90.
Usage: python adv_check.py"""
import glob, os, shutil
import numpy as np
import torch
import adv

G1 = r"D:\inter iit\collab\obj5\pk\g1\final.pt"
d = r"D:\inter iit\collab\obj5\pk\adv90"
os.makedirs(d, exist_ok=True)
shutil.copy(r"D:\inter iit\collab\obj5\pk\g1\deploy.yaml", d)
adv.build(G1, os.path.join(d, "final.pt"), 0.9)
z = adv.build(G1, os.path.join(os.environ.get("TEMP", "."), "adv_zero.pt"), 0.0)
m = torch.jit.load(os.path.join(d, "final.pt"))
g1 = torch.jit.load(G1)
for L in (20, 0):
    run = rf"D:\inter iit\collab\obj5\rt_runs\g1\subon_w34_l{L}_s0"
    ts = np.load(glob.glob(os.path.join(run, "**", "timeseries.npz"), recursive=True)[0])
    X = torch.tensor(ts["net_in"])
    with torch.no_grad():
        a, b, c = g1(X), z(X), m(X)
    keep = [i for i in range(16) if i not in (9, 13)]
    dq = ((c - a)[:, [9, 13]] * 0.25)
    on = dq.abs().sum(1) > 1e-9
    print(f"{L} ms: identity {float((b - a).abs().max()):.1e}; untouched outputs {float((c[:, keep] - a[:, keep]).abs().max()):.1e}; "
          f"cue fires on {100 * float(on[torch.tensor(ts['vx'] > 5.5)].float().mean()):.1f} % of sprint ticks; thigh target change "
          f"median {float(dq[on].abs().median()) if bool(on.any()) else 0:.3f} rad (max {float(dq.abs().max()):.3f})")
    sb = np.load(os.path.join(run, "sub.npz"))
    st, F, nc = sb["t"], sb["F"], sb["nc"]
    t = ts["t"]
    on_rl = (dq[:, 0].abs() > 1e-9).numpy()
    # primary touchdowns: contact after >= 60 ms without contact
    prim = []
    free = 0
    for i in range(len(st)):
        if nc[i, 2] == 0:
            free += 1
        else:
            if free >= 120:
                prim.append(st[i])
            free = 0
    leads = []
    for td in prim:
        k = np.searchsorted(t, td)
        b2 = [j for j in range(max(0, k - 6), k) if on_rl[j]]
        if b2:
            leads.append(td - t[b2[-1]])
    print(f"   RL primary touchdowns {len(prim)}, with a cue in the 6 ticks before {len(leads)}, median lead of the last cue "
          f"{1000 * np.median(leads) if leads else float('nan'):.0f} ms")
