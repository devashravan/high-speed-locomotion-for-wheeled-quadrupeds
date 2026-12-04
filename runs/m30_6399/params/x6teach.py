"""X6 teacher (4 Dec, objective 5): model_5500 (pk/x5500, folds 0 / 12 under the flipped braking law where T6 folds
1-4 / 12) + T6's continuous command feedback only, to fix model_5500's low-speed undershoot (cmd 2-4 at W 34:
1.74 / 2.59 / 3.40). No wheel view change, no command threshold, no knowledge of W.
  c' = clamp(c + k (c - calib(v_hat)), 0, 7) on every history frame, only where c > 0 (stand / reverse untouched);
  v_hat = m22's estimator (pk/id .base.estimator) on the same input, calibrated with t4teach.KNOTS (pooled over m26 /
  model_5500 / g1 dashes, vhat_calib.py).
Usage: python x6teach.py <x5500 jit> <m22 wrapper jit (pk/id)> <out jit> k"""
import sys
import torch
from t4teach import KNOTS


class X6(torch.nn.Module):
    def __init__(self, pol, est, k: float):
        super().__init__()
        self.pol, self.est, self.k = pol, est, k
        self.register_buffer("kx", torch.tensor([p[0] for p in KNOTS]))
        self.register_buffer("ky", torch.tensor([p[1] for p in KNOTS]))

    def calib(self, v):
        out = v + (self.ky[-1] - self.kx[-1])
        for i in range(int(self.kx.shape[0]) - 1, 0, -1):
            x0, x1, y0, y1 = self.kx[i - 1], self.kx[i], self.ky[i - 1], self.ky[i]
            seg = y0 + (v - x0) * (y1 - y0) / (x1 - x0)
            out = torch.where(v <= x1, seg, out)
        return torch.where(v <= self.kx[0], v, out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.shape[-1] // 60
        if self.k <= 0.0:
            return self.pol(x)
        vfb = self.calib(self.est(x[:, 18:342])[:, 0])
        c = x[:, 3 * (h - 1)]
        cs = torch.clamp(c + self.k * (c - vfb), 0.0, 7.0)
        cs = torch.where(c > 0.0, cs, c)
        xc = x.clone()
        for f in range(h):
            xc[:, 3 * f] = cs
        return self.pol(xc)


if __name__ == "__main__":
    pol = torch.jit.load(sys.argv[1], map_location="cpu")
    est = torch.jit.load(sys.argv[2], map_location="cpu").base.estimator
    m = torch.jit.script(X6(pol, est, float(sys.argv[4])))
    torch.jit.save(m, sys.argv[3])
    x = torch.zeros(4, 360)
    print("saved", sys.argv[3], "k", sys.argv[4], "identity check at k=0 path:",
          float((X6(pol, est, 0.0)(x) - pol(x)).abs().max()))
