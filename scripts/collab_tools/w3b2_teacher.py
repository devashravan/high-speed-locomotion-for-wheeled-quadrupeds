"""W3B-2 teacher (26 Nov): LaunchTeacher(front-forward only, boundary xmin, gain kx, cap dxmax) around HipTeacher(rear
0.25 / 0.08 rad = W3B-1 r25) around W3A @528. Usage: w3b2_teacher.py <w3a_jit> <out_jit> <xmin> <kx> <dxmax>"""
import sys

import torch

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from hip_wrap import HipTeacher            # noqa: E402
from launch_teacher import LaunchTeacher   # noqa: E402

src, dst = sys.argv[1], sys.argv[2]
xmin, kx, dxmax = (float(v) for v in sys.argv[3:6])
base = torch.jit.load(src, map_location="cpu")
hip = torch.jit.script(HipTeacher(base, 0.0, 0.0, 0.25, 0.08))
m = torch.jit.script(LaunchTeacher(hip, 1, 0.0, 0.35, 4.0, 0.015, xmin, kx, dxmax))
x = torch.zeros(1, 360)
with torch.no_grad():
    same = bool(torch.allclose(base(x.clone()), m(x.clone())))
torch.jit.save(m, dst)
print(f"saved {dst} rear hip 0.25/0.08 + front-forward xmin {xmin} kx {kx} dxmax {dxmax} | standing identical: {same}")
