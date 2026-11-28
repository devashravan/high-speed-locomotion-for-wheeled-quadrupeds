"""Static (memoryless) forward-command calibration wrapper around an exported Arm20g-style policy, 25 Nov experiment
(ChatGPT Round 85: a no-state baseline before trusting the PI wrapper).

Same contract as the wrapped file: x [B, 360] (6 frames x 60, term-major oldest-first) -> [B, 16]. Every history frame's
forward command (columns 0, 3, 6, 9, 12, 15) is replaced by f^-1(c), a piecewise-linear inverse of the measured
command -> held-speed curve of @395 (flat, judge-style evaluator, measured law, IND from standing, 3 noise seeds, plus
the xTerra eval_hs sweep for 1-2 m/s). Commands below 0.5 m/s and backward commands pass through; lateral / yaw
untouched. No state. Usage: cal_wrap.py <in_jit> <out_jit>"""
import sys
from typing import List

import torch

# desired actual speed -> internal command (inverse of @395's measured response)
DESIRED: List[float] = [0.0, 0.5, 1.0, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0]
INTERNAL: List[float] = [0.0, 0.5, 0.94, 1.74, 2.16, 2.61, 3.01, 3.35, 3.65, 4.06, 4.48, 5.24]


class CalMap(torch.nn.Module):
    def __init__(self, base: torch.jit.ScriptModule):
        super().__init__()
        self.base = base
        self.xs: List[float] = DESIRED
        self.ys: List[float] = INTERNAL
        self.vx_cols: List[int] = [0, 3, 6, 9, 12, 15]

    def f_inv(self, c: torch.Tensor) -> torch.Tensor:
        out = c.clone()
        n = len(self.xs)
        for k in range(n - 1):
            x0, x1, y0, y1 = self.xs[k], self.xs[k + 1], self.ys[k], self.ys[k + 1]
            m = (c >= x0) & (c < x1)
            out = torch.where(m, y0 + (c - x0) * (y1 - y0) / (x1 - x0), out)
        out = torch.where(c >= self.xs[n - 1], torch.full_like(c, self.ys[n - 1]), out)
        return torch.where(c < 0.5, c, out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.clone()
        for col in self.vx_cols:
            y[:, col] = self.f_inv(x[:, col])
        return self.base(y)


if __name__ == "__main__":
    base = torch.jit.load(sys.argv[1], map_location="cpu")
    m = torch.jit.script(CalMap(base))
    x = torch.zeros(1, 360)
    with torch.no_grad():
        same = bool(torch.allclose(base(x.clone()), m(x.clone())))
        probe = torch.tensor([0.3, 1.0, 2.5, 4.0, 5.5, 6.5])
        mapped = m.f_inv(probe)
    print("standing input identical output:", same, "| f_inv", [f"{a:.2f}->{b:.2f}" for a, b in zip(probe.tolist(), mapped.tolist())])
    torch.jit.save(m, sys.argv[2])
    print("saved", sys.argv[2])
