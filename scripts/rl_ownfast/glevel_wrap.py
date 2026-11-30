"""Measurement tool: a policy jit that sees a LEVEL pitch (projected gravity x = 0, z = -sqrt(1 - y^2)) in every
history frame when the newest forward command is below <vmax> (straight commands only). Tests, without training,
whether the downhill run-away comes from the pitched gravity reading taking the policy out of its rolling behaviour
(30 deg descent at a 1 m/s command: wheels off the ground about 70 % of the time, 2.7 m/s).
usage: glevel_wrap.py <base_jit> <out_jit> [vmax m/s, default 2.5] [gain 0..1 of the levelling, default 1]"""
import sys

import torch

base, out = sys.argv[1], sys.argv[2]
vmax = float(sys.argv[3]) if len(sys.argv) > 3 else 2.5
gain = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0


class Wrap(torch.nn.Module):
    def __init__(self, base, vmax: float, gain: float):
        super().__init__()
        self.base, self.vmax, self.gain = base, vmax, gain

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cx, cy, cw = x[:, 15], x[:, 16], x[:, 17]
        on = ((cx.abs() < self.vmax) & (cy.abs() < 0.05) & (cw.abs() < 0.1)).to(x.dtype).unsqueeze(1)
        g = x[:, 36:54].reshape(-1, 6, 3)                          # projected gravity, six frames
        gx = g[:, :, 0] * (1.0 - self.gain)
        gz = -torch.sqrt((1.0 - gx * gx - g[:, :, 1] * g[:, :, 1]).clamp(min=0.0))
        lev = torch.stack((gx, g[:, :, 1], gz), dim=2).reshape(-1, 18)
        xs = torch.cat((x[:, :36], x[:, 36:54] + on * (lev - x[:, 36:54]), x[:, 54:]), dim=1)
        return self.base(xs)


torch.jit.script(Wrap(torch.jit.load(base, map_location="cpu"), vmax, gain)).save(out)
print("saved", out)
