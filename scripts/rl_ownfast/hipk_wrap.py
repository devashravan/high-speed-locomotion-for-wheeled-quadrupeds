"""Measurement tool: a policy jit with extra hip stiffness outside a dead band: hip target -= k * dead(q_hip, band),
q_hip = measured hip angle (newest joint-position frame of the observation; hip default 0). Stateless. Tests, without
training, whether the low-friction launch crouch is the legs sliding apart against the hip PD (plan 14).
usage: hipk_wrap.py <base_jit> <out_jit> <k> <band rad>"""
import sys

import torch

base, out, k, band = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])


class Wrap(torch.nn.Module):
    def __init__(self, base, k: float, band: float):
        super().__init__()
        self.base = base
        self.k = k
        self.band = band
        m = torch.zeros(1, 16)
        m[0, 0::4] = 1.0
        self.register_buffer("hm", m)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        q = x[:, 134:150]                                     # newest joint_pos_rel frame
        d = q - q.clamp(-self.band, self.band)
        return y - self.hm * self.k * d / 0.125


torch.jit.script(Wrap(torch.jit.load(base, map_location="cpu"), k, band)).save(out)
print("saved", out)
