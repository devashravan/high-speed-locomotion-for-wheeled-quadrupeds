"""Laptop test of the estimator veto in pwrap.py (keys ev / evo, 30 Nov). No training.
 (a) pwrap "ld=0.2,ldm=rt,qg=4.0,vg=5.6:6.4,ev=4.8:5.5" on m3 == Codex's lead-veto build (round194_probe.py)
 (b) pwrap "ld=0.2,ldm=rt,qg=4.0,vg=5.6:6.4" (no ev)   == the existing p1.pt (nothing else changed)
 (c) pwrap "gate=5:6,wg=30:36,fc=-0.01,evo=1,ev=4.8:5.5" == m3 on obstacle rows with true vx < 4.5, != m3 in the sprint
on the recorded policy inputs (net_in) of five runs."""
import os
import subprocess
import sys

import numpy as np
import torch

torch.set_num_threads(2)
REPO = "D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds"
PY = REPO + "/.venv/Scripts/python.exe"
M3 = REPO + "/runs/m3_2380/final.pt"
EV = "D:/inter iit/rith-eval-local/out"
TOOLS = "D:/inter iit/collab/tools"
WD = EV + "/ev_test"
os.makedirs(WD, exist_ok=True)


def build(name, spec):
    out = f"{WD}/{name}.pt"
    r = subprocess.run([PY, "-W", "ignore", f"{TOOLS}/pwrap.py", M3, out, spec], capture_output=True, text=True)
    if r.returncode != 0:
        print("BUILD FAILED", name, r.stderr[-1500:])
        sys.exit(1)
    return torch.jit.load(out)


a = build("a", "ld=0.2,ldm=rt,qg=4.0,vg=5.6:6.4,ev=4.8:5.5")
b = build("b", "ld=0.2,ldm=rt,qg=4.0,vg=5.6:6.4")
c = build("c", "gate=5:6,wg=30:36,fc=-0.01,evo=1,ev=4.8:5.5")
ident = build("id", "gate=5:6")
r = subprocess.run([PY, "-W", "ignore", "D:/inter iit/collab/brawl193/codex/round194_probe.py", "--mode", "lead-veto",
                    "--base", M3, "--reference", M3, "--out", f"{WD}/lv.pt"], capture_output=True, text=True)
if r.returncode != 0:
    print("CODEX BUILD FAILED", r.stderr[-1500:])
    sys.exit(1)
lv = torch.jit.load(f"{WD}/lv.pt")
p1 = torch.jit.load(EV + "/ld_wrapped/p1.pt")
m3 = torch.jit.load(M3)
ok = True
for d in ("dump_m3_flat_l0", "dump_m3_flat_l30", "dump_m3_step_n0", "dump_m3_step_n4", "dump_m3_mixed_n0"):
    z = np.load(f"{EV}/{d}/timeseries.npz")
    X = torch.from_numpy(z["net_in"])
    n = len(X)
    vx = z["vx"][:n] if len(z["vx"]) >= n else np.pad(z["vx"], (0, n - len(z["vx"])), mode="edge")
    with torch.no_grad():
        ya, yb, yc, yl, yp, ym, yi = a(X), b(X), c(X), lv(X), p1(X), m3(X), ident(X)
    da = float((ya - yl).abs().max())
    db = float((yb - yp).abs().max())
    did = float((yi - ym).abs().max())
    dc = (yc - ym).abs().max(dim=1).values.numpy()
    slow = vx < 4.5
    fast = vx >= 5.9
    line = (f"{d:18s} rows {n:5d} | (a) pwrap-ev vs Codex lead-veto max |diff| {da:.2e} | (b) no-ev vs p1 {db:.2e} | identity {did:.1e}"
            f" | (c) rows vx<4.5: {int(slow.sum())}, max |c - m3| there {dc[slow].max() if slow.any() else float('nan'):.2e}"
            f" | rows vx>=5.9: {int(fast.sum())}, share changed {float((dc[fast] > 1e-6).mean()) if fast.any() else float('nan'):.3f},"
            f" mean |change| there {float(dc[fast].mean()) if fast.any() else float('nan'):.4f} action units")
    print(line)
    obstacle = "step" in d or "mixed" in d
    ok &= da < 1e-5 and db < 1e-5 and did < 1e-6
    if obstacle:
        ok &= bool(dc[slow].max() < 1e-6)
    if d == "dump_m3_flat_l0":
        ok &= bool((dc[fast] > 1e-6).mean() > 0.9)
        # how much of the lead does the veto keep in the sprint, and how many rows differ between a and b
        ch = ((ya - ym).abs().max(dim=1).values.numpy() > 1e-6)
        chb = ((yb - ym).abs().max(dim=1).values.numpy() > 1e-6)
        print(f"   flat sprint rows where the lead acts: with veto {int((ch & fast).sum())}, without {int((chb & fast).sum())} of {int(fast.sum())}")
print("EV_TEST", "PASS" if ok else "FAIL")
