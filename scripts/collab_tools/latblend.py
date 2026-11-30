"""Sideways teacher (1 Dec, the team lead: "it doesnt track pure vy ... we need to track vy in commanded range of -1 to 1").
TEACHER / measurement tool, stateless.

m12 (and every policy of its line) answers a pure lateral command with 0.00 m/s up to 0.5 and 0.37 at 1.0: the wheels
cannot roll sideways and the line has no side-stepping gait. Our own Phase4 tracker p4_track2 @6998 has one and the same
360 -> 16 interface (tools/vy_scan.py: -1.0 -> -0.96, -0.5 -> -0.46, 0.25 -> 0.12, 0.5 -> 0.46, 0.75 -> 0.70,
1.0 -> 0.99, no fall, no self-contact).
    action = (1 - b) x BASE(x) + b x LAT(x_shown)
    b = clamp((|vy cmd| - Y0) / (Y1 - Y0), 0, 1) x (1 - clamp((|vx cmd| - X0) / (X1 - X0), 0, 1))     newest command frame
so with no lateral command the output is BASE's exactly, and a lateral command only takes over at low forward commands.
ymap=<file> (optional): "command speed" pairs of LAT's own lateral map; LAT is then shown the lateral command at which
it delivers the asked speed (all frames), as tools/cmdmap3.py does for the forward command.
Usage: latblend.py <base_jit> <lat_jit> <out_jit> "y=0.05:0.15,x=0.5:1.0[,ymap=<file>]" """
import sys
from typing import List

import torch


class LatBlend(torch.nn.Module):
    def __init__(self, base, lat, xs: List[float], ys: List[float]):
        super().__init__()
        self.base, self.lat = base, lat
        self.y0, self.y1 = 0.05, 0.15
        self.x0, self.x1 = 0.5, 1.0
        self.register_buffer("xs", torch.tensor(xs))            # asked |lateral speed| (ascending from 0)
        self.register_buffer("ys", torch.tensor(ys))            # |lateral command| to show
        self.use_map = len(xs) > 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.shape[-1] // 60
        cx = x[:, 3 * (h - 1)].abs()
        cy = x[:, 3 * (h - 1) + 1].abs()
        b = ((cy - self.y0) / (self.y1 - self.y0)).clamp(0.0, 1.0) * (1.0 - ((cx - self.x0) / (self.x1 - self.x0)).clamp(0.0, 1.0))
        xl = x
        if self.use_map:
            c = x[:, 1:3 * h:3]
            ca = c.abs().clamp(max=float(self.xs[-1]))
            idx = torch.bucketize(ca.contiguous(), self.xs[1:-1].contiguous(), right=False)
            g = self.ys[idx] + (ca - self.xs[idx]) / (self.xs[idx + 1] - self.xs[idx]) * (self.ys[idx + 1] - self.ys[idx])
            g = torch.where(c.abs() > self.xs[-1], c.abs(), g)
            cn = torch.sign(c) * g
            xl = torch.cat([torch.stack([x[:, 0:3 * h:3], cn, x[:, 2:3 * h:3]], dim=2).reshape(x.shape[0], 3 * h), x[:, 3 * h:]], dim=1)
        bb = b.unsqueeze(1)
        return (1.0 - bb) * self.base(x) + bb * self.lat(xl)


if __name__ == "__main__":
    kv = dict(p.split("=", 1) for p in sys.argv[4].split(",") if p)
    xs, ys = [0.0, 1.0], [0.0, 1.0]
    if "ymap" in kv:
        pts = sorted((abs(float(a)), abs(float(b))) for a, b in (l.split() for l in open(kv["ymap"]) if l.strip()))
        pts = [(c, v) for c, v in pts if v > 0.02]
        top = float(kv.get("ytop", 1.0))
        xs = [0.0] + [v for c, v in pts if v < top - 0.02] + [top]
        ys = [float(kv.get("ymin", 0.0))] + [c for c, v in pts if v < top - 0.02] + [max(top, max(c for c, v in pts))]
        assert all(b > a for a, b in zip(xs[:-1], xs[1:])) and all(b >= a for a, b in zip(ys[:-1], ys[1:])), (xs, ys)
    m = LatBlend(torch.jit.load(sys.argv[1], map_location="cpu"), torch.jit.load(sys.argv[2], map_location="cpu"), xs, ys)
    m.y0, m.y1 = (float(v) for v in kv.get("y", "0.05:0.15").split(":"))
    m.x0, m.x1 = (float(v) for v in kv.get("x", "0.5:1.0").split(":"))
    assert 0.0 <= m.y0 < m.y1 and 0.0 <= m.x0 < m.x1
    sm = torch.jit.script(m)
    x = torch.randn(5, 360) * 0.1
    x[:, 1:18:3] = 0.0                                           # no lateral command: BASE exactly
    x[:, 0:18:3] = torch.tensor([0.0, 1.0, 4.0, 7.0, -1.0]).unsqueeze(1)
    assert torch.allclose(sm(x), m.base(x), atol=1e-6)
    x[:, 1:18:3] = 0.5
    assert torch.allclose(sm(x), m(x), atol=1e-5)
    assert torch.allclose(sm(x[2:4]), m.base(x[2:4]), atol=1e-6)  # fast forward commands: BASE even with a lateral command
    if m.use_map:
        print("asked |vy| -> shown:", ", ".join(f"{a:.2f}->{b:.2f}" for a, b in zip(xs, ys)))
    torch.jit.save(sm, sys.argv[3])
    print("saved", sys.argv[3], kv)
