"""Command correction, final form (30 Nov evening; xTerra's note on s3d: "the 4 m/s step is low (3.5)", "reverse -1
delivers only -0.36"). TEACHER / measurement tool around a policy jit, stateless. The policy is shown, in every history
frame, a corrected FORWARD command, chosen so that the speed it then runs is the speed that was asked for.

    shown = asked + gain(asked) x fade(|yaw command|) x (G(asked) - asked)
  G        inverse of the measured command -> speed map of the stack this wraps (track_map.py file "command speed",
           straight driving, flat, no delay), piecewise linear; identity from `top` up (default 5.0)
  gain     g=V0:V1:K (default 2.5:2.9:0.75): full correction up to asked speed V0, K x correction from V1 up. The
           3-4.5 m/s error depends on the action delay (command 4 gives 3.4 at 0 ms and 3.9 at 30 ms), so only a part
           of it is taken there
  fade     wf=W0:W1 (default 0.1:0.4): the correction fades out as the |yaw command| goes W0 -> W1 rad/s (measured:
           with a yaw command of 0.5 the forward speed is already right without any correction: 0.5 -> 0.52)
  reverse  the shown command is never below `rmin` (default -3.0; the stack is stable there on flat: -3 gives -0.99)
The yaw and lateral commands are not changed.
Usage: cmdmap3.py <in_jit> <out_jit> <track_map file> ["top=5.0,g=2.5:2.9:0.75,wf=0.1:0.4,rmin=-3.0"] """
import sys
from typing import List

import torch


class CmdMap3(torch.nn.Module):
    def __init__(self, base, xs: List[float], ys: List[float], w0: float, w1: float):
        super().__init__()
        self.base = base
        self.register_buffer("xs", torch.tensor(xs))            # asked speed (ascending)
        self.register_buffer("ys", torch.tensor(ys))            # command to show (gain already applied)
        self.w0, self.w1 = w0, w1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.shape[-1] // 60
        c = x[:, 0:3 * h:3]                                      # forward command, all frames [N, h]
        w = x[:, 2:3 * h:3].abs()                                # |yaw command|
        cc = c.clamp(float(self.xs[0]), float(self.xs[-1]))
        idx = torch.bucketize(cc.contiguous(), self.xs[1:-1].contiguous(), right=False)
        x0, x1 = self.xs[idx], self.xs[idx + 1]
        y0, y1 = self.ys[idx], self.ys[idx + 1]
        g = y0 + (cc - x0) / (x1 - x0) * (y1 - y0)
        g = torch.where(c < self.xs[0], torch.minimum(c, torch.full_like(c, float(self.ys[0]))), torch.where(c > self.xs[-1], c, g))
        fade = ((self.w1 - w) / (self.w1 - self.w0)).clamp(0.0, 1.0)
        cn = c + fade * (g - c)
        xn = torch.cat([torch.stack([cn, x[:, 1:3 * h:3], x[:, 2:3 * h:3]], dim=2).reshape(x.shape[0], 3 * h), x[:, 3 * h:]], dim=1)
        return self.base(xn)


if __name__ == "__main__":
    kv = dict(p.split("=", 1) for p in sys.argv[4].split(",") if p) if len(sys.argv) > 4 else {}
    top = float(kv.get("top", 5.0))
    g0, g1, gk = (float(v) for v in kv.get("g", "2.5:2.9:0.75").split(":"))
    w0, w1 = (float(v) for v in kv.get("wf", "0.1:0.4").split(":"))
    rmin = float(kv.get("rmin", -3.0))
    pts = sorted((float(a), float(b)) for a, b in (l.split() for l in open(sys.argv[3]) if l.strip()))
    pts = [(c, v) for c, v in pts if rmin - 1e-9 <= c < top] + [(0.0, 0.0)]
    pts = sorted(pts, key=lambda p: p[1])
    assert all(b[1] > a[1] for a, b in zip(pts[:-1], pts[1:])), "measured map is not monotone"

    def gain(v):
        v = abs(v)
        return 1.0 if v <= g0 else (gk if v >= g1 else 1.0 + (gk - 1.0) * (v - g0) / (g1 - g0))

    xs = [v for c, v in pts] + [top]                             # asked speed
    ys = [v + gain(v) * (c - v) for c, v in pts] + [top]         # command to show; identity from `top` up
    assert all(b > a for a, b in zip(xs[:-1], xs[1:])) and all(b >= a for a, b in zip(ys[:-1], ys[1:])), "shown command is not monotone"
    m = CmdMap3(torch.jit.load(sys.argv[1], map_location="cpu"), xs, ys, w0, w1)
    sm = torch.jit.script(m)
    x = torch.randn(7, 360) * 0.1
    for k, (c, w) in enumerate(((-1.0, 0.0), (0.0, 0.0), (0.5, 0.0), (4.0, 0.0), (7.0, 0.0), (0.5, 0.6), (0.0, 1.0))):
        x[k, 0:18:3] = c
        x[k, 2:18:3] = w
    assert torch.allclose(sm(x), m(x), atol=1e-5)
    for k in (1, 4, 5, 6):                                       # stand, top command, driving with a yaw command, turn on the spot: unchanged
        assert torch.allclose(sm(x[k:k + 1]), m.base(x[k:k + 1]), atol=1e-6), k
    print("asked -> shown:", ", ".join(f"{a:+.2f}->{b:+.2f}" for a, b in zip(xs, ys)))
    torch.jit.save(sm, sys.argv[2])
    print("saved", sys.argv[2], kv)
