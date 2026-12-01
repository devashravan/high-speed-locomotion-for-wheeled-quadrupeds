"""Top-command map (1 Dec, team lead: "the peak velocity that we are hitting right now on commanded as close to the peak
as possible, like if 6.5 commanded can give the peak i would love it, but if not please not more than 6.75").
TEACHER / measurement tool around a policy jit, stateless.

m13 holds its forward command up to about 6 m/s and gives its peak at command 7 (6.42 m/s; 6.33 at 6.5, 6.14 at 6.0).
Above 7 the line gets slower (s3d: 8 -> 6.09, 9 -> 5.85). The map is applied to the forward command of all six frames,
each frame from its own command, and nothing else is touched (lateral / yaw commands, joint state, last actions):
    shown = asked                                   asked <= C0   (6.0)
    shown = C0 + (CT - C0) x (asked - C0) / (C1 - C0)   C0 < asked < C1   (C1 = 6.5: slope 2)
    shown = CT (7.0)                                asked >= C1   (so a command above the declared top cannot slow it)
With asked 6.5 the wrapped policy is the base at command 7 exactly, with the same yaw and lateral command.
Usage: topmap.py <in_jit> <out_jit> "c0=6.0,c1=6.5,ct=7.0" """
import sys

import torch


class TopMap(torch.nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.c0, self.c1, self.ct = 6.0, 6.5, 7.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.shape[-1] // 60
        c = x[:, 0:3 * h:3]
        up = self.c0 + (self.ct - self.c0) * (c - self.c0) / (self.c1 - self.c0)
        cn = torch.where(c > self.c0, up.clamp(max=self.ct), c)
        cmd = torch.stack([cn, x[:, 1:3 * h:3], x[:, 2:3 * h:3]], dim=2).reshape(x.shape[0], 3 * h)
        return self.base(torch.cat([cmd, x[:, 3 * h:]], dim=1))


if __name__ == "__main__":
    kv = dict(p.split("=", 1) for p in sys.argv[3].split(",") if p)
    m = TopMap(torch.jit.load(sys.argv[1], map_location="cpu"))
    m.c0, m.c1, m.ct = float(kv.get("c0", 6.0)), float(kv.get("c1", 6.5)), float(kv.get("ct", 7.0))
    assert m.c0 < m.c1 <= m.ct
    sm = torch.jit.script(m)
    x = torch.randn(7, 360) * 0.1
    x[:, 0:18:3] = torch.tensor([-1.0, 0.0, 3.0, 6.0, m.c1, 7.0, 9.0]).unsqueeze(1)
    y = sm(x)
    assert torch.allclose(y[:4], m.base(x[:4]), atol=1e-6)               # up to C0: the base exactly
    xt = x.clone()
    xt[:, 0:18:3] = m.ct
    assert torch.allclose(y[4:], m.base(xt[4:]), atol=1e-6)              # from C1 up: the base at CT, same yaw / lateral / state
    xm = x[4:5].clone()
    xm[:, 0:18:3] = torch.tensor([5.0, 5.5, 6.0, 6.25, 6.5, 6.5])        # a command step inside the history: frame by frame
    xs = xm.clone()
    xs[:, 0:18:3] = torch.tensor([5.0, 5.5, 6.0, 6.5, 7.0, 7.0])
    assert torch.allclose(sm(xm), m.base(xs), atol=1e-6)
    torch.jit.save(sm, sys.argv[2])
    print("saved", sys.argv[2], kv)
