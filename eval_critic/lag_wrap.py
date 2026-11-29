"""Probe wrapper (no training): first-order lag on the LEG targets of a policy jit, gated by the forward command.

    out_legs = (1 - a) * policy(x) + a * previous action        (previous action = newest last_action frame of x)
    a = alpha * clip((cx - 5) / 1, 0, 1); wheels untouched.

Why: under the flipped law the base runs FASTER with 15-20 ms of actuator delay than with none (r3a @89: 6.14 / 6.16
against 6.02 m/s held). If leg timing, not wheel overspeed, is what the delay changes, a small lag at 0 ms should show
it. Measurement tool only. Usage: lag_wrap.py <in_jit> <out_jit> <alpha>"""
import sys

import torch


class Lag(torch.nn.Module):
    def __init__(self, base, alpha: float):
        super().__init__()
        self.base = base
        self.alpha = alpha
        m = torch.ones(1, 16)
        m[0, 3::4] = 0.0                      # wheels (FL FR RL RR x hip thigh calf wheel)
        self.register_buffer("legs", m)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        prev = x[:, 326:342]                  # last_action, newest of 6 frames (term-major, oldest first)
        g = ((x[:, 15] - 5.0) / 1.0).clamp(0.0, 1.0).unsqueeze(1) * self.alpha * self.legs
        return y + g * (prev - y)


if __name__ == "__main__":
    base = torch.jit.load(sys.argv[1], map_location="cpu")
    m = torch.jit.script(Lag(base, float(sys.argv[3])))
    x = torch.zeros(2, 360)
    assert torch.allclose(m(x), base(x))
    torch.jit.save(m, sys.argv[2])
    print("saved", sys.argv[2], "alpha", sys.argv[3])
