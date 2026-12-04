"""Build launch-gate teachers (glaunch.py) on m22 and check: parent is m22, and with the command at 0 they equal g1."""
import os, shutil, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glaunch import build

os.chdir(os.path.dirname(os.path.abspath(__file__)))
g = torch.jit.load("pk/g1/final.pt")
i = torch.jit.load("pk/id/final.pt")
x = torch.randn(4, 360) * 0.3
print("pk/id == g1.base (m22):", float((g.base(x) - i(x)).abs().max()))
VARS = [a.split(":") for a in sys.argv[1:]] or [["gl0", "5", "0"], ["gl10", "5", "10"], ["gl20", "5", "20"]]
for nm, c0, wm in VARS:
    os.makedirs("pk/" + nm, exist_ok=True)
    shutil.copy("pk/g1/deploy.yaml", "pk/" + nm + "/deploy.yaml")
    m = build("pk/id/final.pt", "pk/" + nm + "/final.pt", 37.0, 0.6, 2.0, 5.0, 0.2, 0.95, float(c0), float(wm))
    x2 = torch.randn(64, 360) * 0.3
    x2[:, 15] = 0.0
    print(nm, "c0", c0, "wmin", wm, "| max diff vs g1 with command 0:", float((m(x2) - g(x2)).abs().max()))
