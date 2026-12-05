"""Probe wrapper (no training), plan 46: pitch feedback on the leg targets of a policy JIT.

When the newest forward command is above `cx` and the observed nose-down pitch (asin of projected gravity x, newest
frame, obs index 51) exceeds `thr_deg`, add k * (pitch - thr) [action units per rad] times a per-group direction to the
thigh / calf outputs: dirs = (front thigh, front calf, rear thigh, rear calf), each in {-1, 0, +1}. The correction is a
function of the actor observation only, so a student can learn it exactly (a label-offset teacher).
Usage: launch_wrap.py <in_jit> <out_jit> <k> <fthigh> <fcalf> <rthigh> <rcalf> [thr_deg] [cx]"""
import math
import sys

import torch

PG_X = 51          # projected gravity x, newest frame (command 0-17, ang vel 18-35, gravity 36-53 term-major)
CMD_X = 15         # forward command, newest frame


class LaunchWrap(torch.nn.Module):
    def __init__(self, base, k: float, dirs: list[float], thr_deg: float, cx: float):
        super().__init__()
        self.base = base
        self.k = k
        self.thr_rad = math.radians(thr_deg)
        self.cx = cx
        d = torch.zeros(1, 16)
        for j, v in zip(((1, 5), (2, 6), (9, 13), (10, 14)), dirs):
            for c in j:
                d[0, c] = v
        self.register_buffer("dirs", d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.base(x)
        g = x[:, 51:52].clamp(-1.0, 1.0)
        exc = (torch.asin(g) - self.thr_rad).clamp(min=0.0)
        on = (x[:, 15:16] > self.cx).to(x.dtype)
        return a + on * self.k * exc * self.dirs


if __name__ == "__main__":
    base = torch.jit.load(sys.argv[1], map_location="cpu")
    dirs = [float(v) for v in sys.argv[4:8]]
    thr = float(sys.argv[8]) if len(sys.argv) > 8 else 0.5
    cx = float(sys.argv[9]) if len(sys.argv) > 9 else 5.0
    m = torch.jit.script(LaunchWrap(base, float(sys.argv[3]), dirs, thr, cx))
    x = torch.zeros(2, 360)
    assert torch.allclose(m(x), base(x))
    torch.jit.save(m, sys.argv[2])
    print("saved", sys.argv[2], "k", sys.argv[3], "dirs", dirs, "thr", thr, "cx", cx)
