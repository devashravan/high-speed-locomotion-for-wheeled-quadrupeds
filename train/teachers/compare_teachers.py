"""Compare two policy / teacher TorchScript files on the same inputs: largest action difference.
Inputs: random observations around the nominal stance plus command sweeps over the declared range (vx -1..7, vy +-1,
wz +-1), 6-frame histories with gyro shake. Prints PASS when every action agrees within 1e-5.
Usage: python compare_teachers.py <a.pt> <b.pt>"""
import sys

import torch

a = torch.jit.load(sys.argv[1], map_location="cpu").eval()
b = torch.jit.load(sys.argv[2], map_location="cpu").eval()
g = torch.Generator().manual_seed(0)
n = 20000
x = torch.randn(n, 360, generator=g) * 0.3
h = 6
cmd = torch.stack([torch.rand(n, generator=g) * 8.0 - 1.0, (torch.rand(n, generator=g) * 2 - 1) * (torch.rand(n, generator=g) < 0.4),
                   (torch.rand(n, generator=g) * 2 - 1) * (torch.rand(n, generator=g) < 0.4)], 1)
for k in range(h):                                   # term-major: command frames first (3 x 6)
    x[:, 3 * k:3 * k + 3] = cmd
x[:, 6 * h:9 * h] = 0.0                              # projected gravity, frames
x[:, 6 * h + 2::3][:, :h] = -1.0
x[:, 25 * h:41 * h] *= 40.0                          # joint velocities incl. wheels (rad/s scale)
with torch.no_grad():
    d = (a(x) - b(x)).abs()
print(f"{n} inputs: largest action difference {float(d.max()):.3g}, mean {float(d.mean()):.3g}")
print("PASS" if float(d.max()) < 1e-5 else "FAIL")
sys.exit(0 if float(d.max()) < 1e-5 else 1)
