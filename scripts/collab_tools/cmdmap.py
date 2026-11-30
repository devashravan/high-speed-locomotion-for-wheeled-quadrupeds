"""Command correction (30 Nov evening, the team lead: "low speed tracking"). TEACHER / measurement tool around a policy jit,
stateless: the policy is shown a corrected forward command in every history frame, chosen so that the speed it then
runs is the speed that was asked for.

Measured map of m8 @2450 (tools/track_map.py, flat, speed over seconds 3-8): 0.5 -> 0.31, 1.0 -> 0.78, 1.5 -> 1.32,
3.5 -> 2.97, 4.0 -> 3.38, -1.0 -> -0.39 (about 0.2 m/s short from 0.3 to 1.25 m/s, 0.5-0.6 short at 3.5-4).
    seen command = G(given command),  G = the inverse of the measured map, piecewise linear through the measured points
    (read from a "command speed" text file written by track_map.py); identity at and above `top` (default 5.0), and
    below the slowest measured reverse speed the seen command stays at the lowest measured command (-1).
Usage: cmdmap.py <in_jit> <out_jit> <track_map file> ["top=5.0,gain=1.0"]
  gain   share of the correction applied (1 = full; 0.5 = half way between the given and the corrected command) """
import sys
from typing import List

import torch


class CmdMap(torch.nn.Module):
    def __init__(self, base, xs: List[float], ys: List[float], gain: float):
        super().__init__()
        self.base = base
        self.register_buffer("xs", torch.tensor(xs))            # asked speed (ascending)
        self.register_buffer("ys", torch.tensor(ys))            # command to show
        self.gain = gain

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.shape[-1] // 60
        c = x[:, 0:3 * h:3]                                      # forward command, all frames [N, h]
        cc = c.clamp(float(self.xs[0]), float(self.xs[-1]))
        idx = torch.bucketize(cc.contiguous(), self.xs[1:-1].contiguous(), right=False)
        x0, x1 = self.xs[idx], self.xs[idx + 1]
        y0, y1 = self.ys[idx], self.ys[idx + 1]
        g = y0 + (cc - x0) / (x1 - x0) * (y1 - y0)
        inside = ((c >= self.xs[0]) & (c <= self.xs[-1])).to(x.dtype)
        g = inside * g + (1.0 - inside) * torch.where(c < self.xs[0], torch.full_like(c, float(self.ys[0])), c)
        cn = c + self.gain * (g - c)
        xn = torch.cat([torch.stack([cn, x[:, 1:3 * h:3], x[:, 2:3 * h:3]], dim=2).reshape(x.shape[0], 3 * h), x[:, 3 * h:]], dim=1)
        return self.base(xn)


if __name__ == "__main__":
    kv = dict(p.split("=", 1) for p in sys.argv[4].split(",") if p) if len(sys.argv) > 4 else {}
    top, gain = float(kv.get("top", 5.0)), float(kv.get("gain", 1.0))
    pts = sorted((float(a), float(b)) for a, b in (l.split() for l in open(sys.argv[3]) if l.strip()))
    pts = [(c, v) for c, v in pts if c < top]
    pts.append((0.0, 0.0))
    pts = sorted(pts, key=lambda p: p[1])
    xs, ys = [p[1] for p in pts], [p[0] for p in pts]            # asked speed -> command to show
    assert all(b > a for a, b in zip(xs[:-1], xs[1:])), "measured map is not monotone"
    xs.append(top)                                               # identity from `top` up
    ys.append(top)
    assert xs[-1] > xs[-2] and ys[-1] >= ys[-2]
    m = CmdMap(torch.jit.load(sys.argv[1], map_location="cpu"), xs, ys, gain)
    sm = torch.jit.script(m)
    x = torch.randn(5, 360) * 0.1
    for k, c in enumerate((-1.0, 0.0, 0.5, 4.0, 7.0)):
        x[k, 0:18:3] = c
    assert torch.allclose(sm(x), m(x), atol=1e-5)
    assert torch.allclose(sm(x[4:5]), m.base(x[4:5]), atol=1e-6) and torch.allclose(sm(x[1:2]), m.base(x[1:2]), atol=1e-6)   # 7 and 0 unchanged
    print("asked -> shown:", ", ".join(f"{a:+.2f}->{b:+.2f}" for a, b in zip(xs, ys)))
    torch.jit.save(sm, sys.argv[2])
    print("saved", sys.argv[2], kv)
