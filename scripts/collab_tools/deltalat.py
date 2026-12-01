"""Borrowed command reaction (1 Dec probe). TEACHER / measurement tool, stateless.

Inside the trot (forward command above ~3.6 m/s) m13 hardly moves sideways (5, 0.5, 0 -> 0.13 m/s) and my hip rules
gave at most 0.20. Other policies with the same 360 -> 16 interface do have that skill. This wrapper keeps m13's own
gait and posture and adds only what the DONOR changes when it is shown the sideways (and / or yaw) command:
    action = m13(x with the gated share of vy / yaw hidden) + K x g x [ DONOR(x) - DONOR(x with vy / yaw hidden) ] x mask
    g = clamp((cx - C0) / (C1 - C0)) on the newest frame; mask = hips only (j=hip), legs (j=leg) or all joints (j=all)
The donor's stance never enters: both donor calls see the same joint state, only the command differs.
y=Y0:Y1 fades the rule in with the size of the sideways command; ycap=C: the donor is shown at most C m/s sideways
(p4_track2 at (5, 1, 0) rolls the trunk 17 deg; at 0.5 it is clean).
Usage: deltalat.py <m13_jit> <donor_jit> <out_jit> "c=3.6:4.2,k=1,j=hip,ax=y,y=0.1:0.2,ycap=0.6" (ax: y, w or yw) """
import sys

import torch


class DeltaLat(torch.nn.Module):
    def __init__(self, base, donor):
        super().__init__()
        self.base, self.donor = base, donor
        self.c0, self.c1 = 3.6, 4.2
        self.k = 1.0
        self.hy, self.hw = 1.0, 0.0
        self.y0, self.y1 = 0.0, 0.0
        self.ycap = 10.0
        self.register_buffer("mask", torch.ones(1, 16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.shape[0]
        h = x.shape[-1] // 60
        cmd = x[:, 0:3 * h].reshape(n, h, 3)
        cx, cy, cw = cmd[:, :, 0], cmd[:, :, 1], cmd[:, :, 2]
        g = ((cx - self.c0) / (self.c1 - self.c0)).clamp(0.0, 1.0)
        if self.y1 > self.y0:
            g = g * ((cy.abs() - self.y0) / (self.y1 - self.y0)).clamp(0.0, 1.0)
        cmd_s = torch.stack([cx, cy * (1.0 - g * self.hy), cw * (1.0 - g * self.hw)], dim=2).reshape(n, 3 * h)
        xs = torch.cat([cmd_s, x[:, 3 * h:]], dim=1)
        cyd = cy * (1.0 - g * self.hy) + g * self.hy * cy.clamp(-self.ycap, self.ycap)   # gated: the donor never sees more than YCAP sideways
        xd = torch.cat([torch.stack([cx, cyd, cw], dim=2).reshape(n, 3 * h), x[:, 3 * h:]], dim=1)
        d = self.donor(xd) - self.donor(xs)
        return self.base(xs) + self.k * d * self.mask


if __name__ == "__main__":
    kv = dict(p.split("=", 1) for p in sys.argv[4].split(",") if p)
    m = DeltaLat(torch.jit.load(sys.argv[1], map_location="cpu"), torch.jit.load(sys.argv[2], map_location="cpu"))
    m.c0, m.c1 = (float(v) for v in kv.get("c", "3.6:4.2").split(":"))
    m.k = float(kv.get("k", 1.0))
    m.y0, m.y1 = (float(v) for v in kv.get("y", "0:0").split(":"))
    m.ycap = float(kv.get("ycap", 10.0))
    ax = kv.get("ax", "y")
    m.hy, m.hw = (1.0 if "y" in ax else 0.0), (1.0 if "w" in ax else 0.0)
    j = kv.get("j", "hip")
    mk = torch.zeros(1, 16)
    if j == "hip":
        mk[0, 0::4] = 1.0
    elif j == "leg":
        mk[0, 0::4], mk[0, 1::4], mk[0, 2::4] = 1.0, 1.0, 1.0
    else:
        mk[:] = 1.0
    m.mask.copy_(mk)
    sm = torch.jit.script(m)
    x = torch.randn(4, 360) * 0.1
    x[:, 0:18:3] = torch.tensor([0.0, m.c0 - 0.05, 5.0, 7.0]).unsqueeze(1)
    x[:, 1:18:3] = 0.0
    x[:, 2:18:3] = 0.0
    assert torch.allclose(sm(x), m.base(x), atol=1e-5)                   # no sideways / yaw command: m13 exactly
    x[:, 1:18:3] = 0.5
    assert torch.allclose(sm(x[:2]), m.base(x[:2]), atol=1e-5)           # below C0: m13 exactly
    torch.jit.save(sm, sys.argv[3])
    print("saved", sys.argv[3], kv)
