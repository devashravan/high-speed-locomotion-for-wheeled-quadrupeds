"""Probe / teacher wrapper (plan 47, Codex): a bounded residual of a donor policy on a base policy's thigh / calf outputs.

    a = base(x) + alpha * g(x) * mask * (donor(x) - base(x))        mask = thigh + calf outputs; hips and wheels = base
    g(x) = clip((cmd_x - c0) / (c1 - c0), 0, 1) on straight commands (|cmd_y| < 0.05, |cmd_wz| < 0.1), newest frame
Both actors see the same live history. alpha 0 returns the base bit for bit.
Usage: blend_wrap.py <base_jit> <donor_jit> <out_jit> <alpha> [c0] [c1]"""
import sys

import torch

TK = [1, 2, 5, 6, 9, 10, 13, 14]


class Blend(torch.nn.Module):
    def __init__(self, base, donor, alpha: float, c0: float, c1: float):
        super().__init__()
        self.base = base
        self.donor = donor
        self.alpha = alpha
        self.c0 = c0
        self.c1 = c1
        m = torch.zeros(1, 16)
        for c in TK:
            m[0, c] = 1.0
        self.register_buffer("mask", m)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.base(x)
        d = self.donor(x)
        g = ((x[:, 15:16] - self.c0) / (self.c1 - self.c0)).clamp(0.0, 1.0)
        g = g * ((x[:, 16:17].abs() < 0.05) & (x[:, 17:18].abs() < 0.1)).to(x.dtype)
        return a + self.alpha * g * self.mask * (d - a)


if __name__ == "__main__":
    base = torch.jit.load(sys.argv[1], map_location="cpu")
    donor = torch.jit.load(sys.argv[2], map_location="cpu")
    c0 = float(sys.argv[5]) if len(sys.argv) > 5 else 5.5
    c1 = float(sys.argv[6]) if len(sys.argv) > 6 else 6.5
    m = torch.jit.script(Blend(base, donor, float(sys.argv[4]), c0, c1))
    x = torch.zeros(2, 360)
    m(x)
    torch.jit.save(m, sys.argv[3])
    print("saved", sys.argv[3], "alpha", sys.argv[4], "gate", c0, c1)
