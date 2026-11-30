"""Measurement tool: a policy jit with a wheel overspeed brake. On a straight forward command 0.2 < cx < vmax, a wheel
turning faster than the command needs (cx / 0.086 rad/s) by more than <band> rad/s gets its speed target lowered by
k * (excess - band), at most <cap> rad/s. Stateless (newest joint-velocity frame). Tests, without training, whether
the downhill run-away (plan 17, run 2: a 1 m/s command descends 25 / 30 deg at 2.1 / 2.7 m/s) is a missing reaction
to the wheel speed the policy already observes.
usage: wbrake_wrap.py <base_jit> <out_jit> <k> <band rad/s> <cap rad/s> [vmax m/s, default 3.0]"""
import sys

import torch

base, out = sys.argv[1], sys.argv[2]
k, band, cap = float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
vmax = float(sys.argv[6]) if len(sys.argv) > 6 else 3.0


class Wrap(torch.nn.Module):
    def __init__(self, base, k: float, band: float, cap: float, vmax: float):
        super().__init__()
        self.base, self.k, self.band, self.cap, self.vmax = base, k, band, cap, vmax
        m = torch.zeros(1, 16)
        m[0, 3::4] = 1.0
        self.register_buffer("wm", m)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        cx, cy, cw = x[:, 15], x[:, 16], x[:, 17]                     # newest command frame
        on = ((cx > 0.2) & (cx < self.vmax) & (cy.abs() < 0.05) & (cw.abs() < 0.1)).to(y.dtype).unsqueeze(1)
        w = x[:, 230:246] / 0.05                                      # newest joint velocities, rad/s
        ex = (w - (cx / 0.086).unsqueeze(1) - self.band).clamp(0.0, self.cap / max(self.k, 1e-6))
        return y - on * self.wm * self.k * ex / 5.0


torch.jit.script(Wrap(torch.jit.load(base, map_location="cpu"), k, band, cap, vmax)).save(out)
print("saved", out)
