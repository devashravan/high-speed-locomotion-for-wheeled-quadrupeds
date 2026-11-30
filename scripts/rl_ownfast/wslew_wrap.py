"""Measurement tool: a policy jit whose WHEEL speed targets may rise by at most <acc> m/s^2 of rim speed per policy
step above the previous action (read from the newest last-action frame of the observation). Stateless. Used to test,
without training, whether limiting wheel spin-up removes the low-friction launch crouch (plan 14).
usage: wslew_wrap.py <base_jit> <out_jit> <acc m/s^2>"""
import sys

import torch

base, out, acc = sys.argv[1], sys.argv[2], float(sys.argv[3])
DELTA = acc * 0.02 / 0.086 / 5.0          # action units per 20 ms step (wheel radius 0.086 m, action scale 5 rad/s)


class Wrap(torch.nn.Module):
    def __init__(self, base, delta: float):
        super().__init__()
        self.base = base
        self.delta = delta
        m = torch.zeros(1, 16)
        m[0, 3::4] = 1.0
        self.register_buffer("wm", m)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        last = x[:, 326:342]                                  # newest last-action frame
        cap = torch.maximum(last, torch.zeros_like(last)) + self.delta
        return torch.where((self.wm > 0) & (y > cap), cap, y)


torch.jit.script(Wrap(torch.jit.load(base, map_location="cpu"), DELTA)).save(out)
print("saved", out, "delta", round(DELTA, 4), "action units / step")
