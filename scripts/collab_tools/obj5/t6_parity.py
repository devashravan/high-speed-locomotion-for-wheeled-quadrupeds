"""The m29 teacher file pk/t6k2_teacher.pt must act exactly like the screened pk/t6k2_w34 (same args; jit files differ
byte-wise). Optional arg: device (cuda on Mars) to check it runs there; inputs from a saved npy if no logs are present."""
import glob, os, sys
import numpy as np
import torch

H = os.path.dirname(os.path.abspath(__file__))
dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
a = torch.jit.load(os.path.join(H, "pk", "t6k2_teacher.pt"), map_location=dev)
logs = glob.glob(os.path.join(H, "rt_runs", "m26", "subon_w34_l0_s0", "**", "timeseries.npz"), recursive=True)
if logs:
    X = np.asarray(np.load(logs[0])["net_in"], dtype=np.float32)
    np.save(os.path.join(H, "t6_parity_inputs.npy"), X[:2000])
else:
    X = np.load(os.path.join(H, "t6_parity_inputs.npy"))
x = torch.tensor(X, device=dev)
with torch.no_grad():
    ya = a(x)
    if os.path.exists(os.path.join(H, "pk", "t6k2_w34", "final.pt")):
        b = torch.jit.load(os.path.join(H, "pk", "t6k2_w34", "final.pt"), map_location=dev)
        print("teacher file vs screened t6k2_w34: max |diff|", float((ya - b(x)).abs().max()))
    out = ya.cpu().numpy()
    ref = os.path.join(H, "t6_parity_ref.npy")
    if dev == "cpu":
        np.save(ref, out)
        print("saved CPU reference", out.shape)
    elif os.path.exists(ref):
        print(f"{dev} vs laptop CPU: max |diff|", float(np.abs(out - np.load(ref)[: len(out)]).max()))
print("ok on", dev, torch.__version__)
