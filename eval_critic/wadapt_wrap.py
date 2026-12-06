"""Adaptive wheel-observation offset (plan 49, 6 Dec 2026).

m38a-line policies key their sprint to the observed wheel speed. A constant offset (wvel_wrap.py) helps where the wheels
turn slowly (payload, turf) but overshoots on firm unloaded ground (wv3 / wv4 / wv6 added falls in plan 47). Here the
offset closes only the shortfall: offset = clamp(gain * (w_ref - w_mean), 0, o_max), with w_mean the mean observed
speed of the four wheels over the 6 history frames (smooths the offset over 0.1 s), applied to all 6 frames' wheel entries while the newest forward command
is above cx. Observation only (joint_vel_rel starts at 150, 16 per frame, scale 0.05).
Usage: wadapt_wrap.py <in_jit> <out_jit> <w_ref> <gain> <o_max> [cx=5]
"""
import sys

import torch


class WAdapt(torch.nn.Module):
    def __init__(self, base, w_ref: float, gain: float, o_max: float, cx: float):
        super().__init__()
        self.base = base
        self.w_ref = w_ref
        self.gain = gain
        self.o_max = o_max
        self.cx = cx
        m = torch.zeros(1, 360)
        for f in range(6):
            for c in (3, 7, 11, 15):
                m[0, 150 + 16 * f + c] = 0.05
        self.register_buffer("mask", m)
        self.register_buffer("ind", m / 0.05 / 24.0 / 0.05)   # mean wheel speed in rad/s = sum(x * ind)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = (x * self.ind).sum(dim=1)
        off = (self.gain * (self.w_ref - w)).clamp(0.0, self.o_max)
        g = (x[:, 15] > self.cx).to(x.dtype)
        return self.base(x + (g * off).unsqueeze(1) * self.mask)


if __name__ == "__main__":
    base = torch.jit.load(sys.argv[1], map_location="cpu")
    a = [float(v) for v in sys.argv[3:]]
    m = torch.jit.script(WAdapt(base, a[0], a[1], a[2], a[3] if len(a) > 3 else 5.0))
    x = torch.zeros(2, 360)
    assert torch.allclose(m(x), base(x))      # command 0: below the gate
    torch.jit.save(m, sys.argv[2])
    print("saved", sys.argv[2], "w_ref", a[0], "gain", a[1], "o_max", a[2])
