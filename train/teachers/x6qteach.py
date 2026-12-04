"""X6Q (4 Dec): X6 command feedback + the team lead's proportional shake rule, applied AFTER X6's feedback and saturation
(design review 254: an outer drop would be pushed straight back up by the feedback).
  v      = calib(m22 estimator)                     (same speed estimate X6 uses)
  cs     = clamp(c + k (c - v), 0, 7)               (X6, where c > 0)
  Q      = max over the 6 frames of |roll rate| + |pitch rate|   (rad/s)
  excess = max(0, Q - Qref(v))                      Qref = flat-ground 95th percentile shake at that speed (qref_vhat.py,
                                                    teacher gait family rt03 / rt3x / m34, made non-decreasing)
  c'     = min(cs, max(cf, cs - kq * excess))       only where the raw command c > cmin
So: no change while the shake is what flat ground gives at this speed; the drop grows with the excess shake; never
below cf. kq = 0 gives X6 exactly.
Optional qs (4 Dec): the base is shown at most qs x Qref(v) of roll + pitch shake, so its own distilled slowdown stays
quiet and the proportional drop alone slows it on rough ground (qs 0 = off).
Usage: python x6qteach.py <pol jit> <m22 wrapper jit (pk/id)> <out jit> k kq [cmin cf [qs]]"""
import sys
import torch
from t4teach import KNOTS

# Qref(v): flat-ground p95 shake (rad/s) vs calibrated speed estimate, teacher family (rt03 / rt3x / m34 @6399), 0 / 20 ms,
# W33-35, command 7 (launch + sprint), monotone envelope. Bins (p95): 0-2.5 <= 0.97, 2.5-3 1.04-1.09, 3-3.5 1.07-1.26,
# 3.5-4 1.33-1.43, 4-4.5 1.91-2.06, 4.5-5 2.46-2.69, 5-5.5 3.02-3.19, >= 5.5 3.11-3.32.
QREF = [(0.0, 1.0), (2.5, 1.0), (3.0, 1.1), (3.5, 1.3), (4.0, 1.45), (4.5, 2.05), (5.0, 2.7), (5.5, 3.2), (6.0, 3.3),
        (7.5, 3.3)]


class X6Q(torch.nn.Module):
    def __init__(self, pol, est, k: float, kq: float, cmin: float, cf: float, qs: float = 0.0):
        super().__init__()
        self.pol, self.est, self.k, self.kq, self.cmin, self.cf = pol, est, k, kq, cmin, cf
        # qs > 0 (4 Dec, "the rule alone decides the slowdown"): the base is shown at most qs x Qref(v) of roll + pitch
        # shake (its own learned slowdown on shake stays quiet); the command drop above is computed from the TRUE shake.
        self.qs = qs
        self.register_buffer("kx", torch.tensor([p[0] for p in KNOTS]))
        self.register_buffer("ky", torch.tensor([p[1] for p in KNOTS]))
        self.register_buffer("qx", torch.tensor([p[0] for p in QREF]))
        self.register_buffer("qy", torch.tensor([p[1] for p in QREF]))

    def calib(self, v):
        out = v + (self.ky[-1] - self.kx[-1])
        for i in range(int(self.kx.shape[0]) - 1, 0, -1):
            x0, x1, y0, y1 = self.kx[i - 1], self.kx[i], self.ky[i - 1], self.ky[i]
            seg = y0 + (v - x0) * (y1 - y0) / (x1 - x0)
            out = torch.where(v <= x1, seg, out)
        return torch.where(v <= self.kx[0], v, out)

    def qref(self, v):
        out = torch.zeros_like(v) + self.qy[-1]
        for i in range(int(self.qx.shape[0]) - 1, 0, -1):
            x0, x1, y0, y1 = self.qx[i - 1], self.qx[i], self.qy[i - 1], self.qy[i]
            seg = y0 + (v - x0) * (y1 - y0) / (x1 - x0)
            out = torch.where(v <= x1, seg, out)
        return torch.where(v <= self.qx[0], torch.zeros_like(v) + self.qy[0], out)

    def command(self, x: torch.Tensor) -> torch.Tensor:
        """the forward command delivered to the base (all frames), for offline logging"""
        h = x.shape[-1] // 60
        n = x.shape[0]
        vfb = self.calib(self.est(x[:, 18:342])[:, 0])
        c = x[:, 3 * (h - 1)]
        cs = torch.clamp(c + self.k * (c - vfb), 0.0, 7.0)
        cs = torch.where(c > 0.0, cs, c)
        if self.kq > 0.0:
            av = x[:, 3 * h:6 * h].reshape(n, h, 3) / 0.25
            q = torch.amax(av[:, :, 0].abs() + av[:, :, 1].abs(), dim=1)
            ex = (q - self.qref(vfb)).clamp(min=0.0)
            cd = torch.minimum(cs, torch.clamp(cs - self.kq * ex, min=self.cf))
            cs = torch.where(c > self.cmin, cd, cs)
        return cs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.shape[-1] // 60
        if self.k <= 0.0 and self.kq <= 0.0 and self.qs <= 0.0:
            return self.pol(x)
        cs = self.command(x)
        xc = x.clone()
        for f in range(h):
            xc[:, 3 * f] = cs
        if self.qs > 0.0:
            n = x.shape[0]
            av = x[:, 3 * h:6 * h].reshape(n, h, 3) / 0.25
            q = torch.amax(av[:, :, 0].abs() + av[:, :, 1].abs(), dim=1)
            cap = self.qs * self.qref(self.calib(self.est(x[:, 18:342])[:, 0]))
            r = torch.clamp(cap / q.clamp(min=1e-6), max=1.0).view(n, 1)
            avn = av.clone()
            avn[:, :, 0] = av[:, :, 0] * r
            avn[:, :, 1] = av[:, :, 1] * r
            xc[:, 3 * h:6 * h] = (avn * 0.25).reshape(n, 3 * h)
        return self.pol(xc)


if __name__ == "__main__":
    from x6teach import X6
    pol = torch.jit.load(sys.argv[1], map_location="cpu")
    est = torch.jit.load(sys.argv[2], map_location="cpu").base.estimator
    k, kq = float(sys.argv[4]), float(sys.argv[5])
    cmin = float(sys.argv[6]) if len(sys.argv) > 6 else 3.0
    cf = float(sys.argv[7]) if len(sys.argv) > 7 else 2.0
    qs = float(sys.argv[8]) if len(sys.argv) > 8 else 0.0
    m = torch.jit.script(X6Q(pol, est, k, kq, cmin, cf, qs))
    torch.manual_seed(0)
    x = torch.randn(64, 360) * 0.3
    x[:, 0:18:3] = 7.0
    ref = X6(pol, est, k)
    print("kq=0 parity vs X6:", float((X6Q(pol, est, k, 0.0, cmin, cf)(x) - ref(x)).abs().max()))
    xq = x.clone(); xq[:, 3 * 6:6 * 6] = 0.0
    print("quiet input (Q = 0) parity vs X6:", float((m(xq) - ref(xq)).abs().max()))
    torch.jit.save(m, sys.argv[3])
    print("saved", sys.argv[3], dict(k=k, kq=kq, cmin=cmin, cf=cf, qs=qs))
