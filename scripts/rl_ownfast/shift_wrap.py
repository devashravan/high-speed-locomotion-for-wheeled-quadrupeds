"""Measurement tool: a policy jit that acts on the observation of one policy step ago (every term's history shifted by
one frame, the oldest frame repeated), optionally only on a straight sprint command. Tests, without training, whether
the faster build-up and top speed seen WITH actuator delay (0 ms: 6.12 m/s held, 5 -> 6 m/s in 2.4 s; 20 ms: 6.28 and
1.1 s) can be had at 0 ms by timing alone.
usage: shift_wrap.py <base_jit> <out_jit> [cmin: only where the newest forward command >= cmin, default 0 = always]"""
import sys

import torch

base, out = sys.argv[1], sys.argv[2]
cmin = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
SIZES = [3, 3, 3, 16, 16, 16, 3]          # command, ang vel, gravity, joint pos, joint vel, last action, pose command
H = 6
idx, o = [], 0
for d in SIZES:
    frames = [list(range(o + f * d, o + (f + 1) * d)) for f in range(H)]
    for f in [0, 0, 1, 2, 3, 4]:
        idx += frames[f]
    o += d * H


class Wrap(torch.nn.Module):
    def __init__(self, base, idx, cmin: float):
        super().__init__()
        self.base, self.cmin = base, cmin
        self.register_buffer("idx", torch.tensor(idx, dtype=torch.long))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xs = x[:, self.idx]
        xs[:, 0:18] = x[:, 0:18]                               # the command history stays current
        y_old, y_new = self.base(xs), self.base(x)
        on = ((x[:, 15] >= self.cmin) & (x[:, 16].abs() < 0.05) & (x[:, 17].abs() < 0.1)).to(y_new.dtype).unsqueeze(1)
        return y_new + on * (y_old - y_new)


torch.jit.script(Wrap(torch.jit.load(base, map_location="cpu"), idx, cmin)).save(out)
print("saved", out)
