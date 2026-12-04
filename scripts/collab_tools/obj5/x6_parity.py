"""The m30 teacher file pk/x6k3_teacher.pt must act exactly like the screened pk/x6k3 (and run on the Mars GPU).
Inputs: model_5500's own policy inputs from a laptop dash log (rt_runs/x5500/subon_w34_l0_s1), saved to
x6_parity_inputs.npy for the GPU run. Usage: python x6_parity.py [device]"""
import glob, os, shutil, sys
import numpy as np
import torch

H = os.path.dirname(os.path.abspath(__file__))
dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
tf = os.path.join(H, "pk", "x6k3_teacher.pt")
if dev == "cpu" and not os.path.exists(tf):
    shutil.copyfile(os.path.join(H, "pk", "x6k3", "final.pt"), tf)
a = torch.jit.load(tf, map_location=dev)
logs = glob.glob(os.path.join(H, "rt_runs", "x5500", "subon_w34_l0_s1", "**", "timeseries.npz"), recursive=True)
if logs:
    X = np.asarray(np.load(logs[0])["net_in"], dtype=np.float32)
    np.save(os.path.join(H, "x6_parity_inputs.npy"), X[:2000])
else:
    X = np.load(os.path.join(H, "x6_parity_inputs.npy"))
x = torch.tensor(X, device=dev)
with torch.no_grad():
    ya = a(x)
    sc = os.path.join(H, "pk", "x6k3", "final.pt")
    if os.path.exists(sc):
        b = torch.jit.load(sc, map_location=dev)
        print("teacher file vs screened x6k3: max |diff|", float((ya - b(x)).abs().max()))
    out = ya.cpu().numpy()
    ref = os.path.join(H, "x6_parity_ref.npy")
    if dev == "cpu":
        np.save(ref, out)
        print("saved CPU reference", out.shape, "commands seen: min / max newest vx", float(X[:, 15].min()), float(X[:, 15].max()))
    elif os.path.exists(ref):
        print(f"{dev} vs laptop CPU: max |diff|", float(np.abs(out - np.load(ref)[: len(out)]).max()))
print("ok on", dev, torch.__version__)
