"""Proportional quiet-ground rule (4 Dec; team lead: "this rule should not drop the speed to a fixed 3.5 command, the
larger the magnitude of vibration the larger command drop can be tried"). Stateless wrapper around a policy jit whose
lineage carries the distilled qcalm rule (m17a -> ... -> m26 / model_5500 / X6): above shake Q ~1.1-2.0 rad/s at low
speed estimates it behaves as if commanded ~3-3.5 m/s, whatever the real command.

Two parts:
  1. de-trigger: the roll / pitch rates the base sees (angular velocity block, all 6 frames) are scaled by
         r = min(1, qs / Q)        (Q = largest |roll rate| + |pitch rate| over the frames, rad/s)
     so the shake the base perceives never exceeds qs (default 1.0, under qcalm's lowest threshold 1.1); yaw rate is
     untouched. The base's learned cap then does not fire.
  2. proportional drop: the forward command it sees (all frames, only when the command is above `cmin`) becomes
         c' = max(cf, c - k x max(0, Q - q0))
     i.e. no change on quiet ground, a drop that grows with the shake, never below cf.
Defaults: qs 1.0, q0 1.5, k 1.0 (1 m/s per rad/s of shake above 1.5), cf 3.0, cmin 3.0.
Usage: python qprop.py <in_jit> <out_jit> "qs=1.0,q0=1.5,k=1.0,cf=3.0,cmin=3.0" """
import sys
import torch


class QProp(torch.nn.Module):
    def __init__(self, base, qs: float, q0: float, k: float, cf: float, cmin: float):
        super().__init__()
        self.base = base
        self.qs, self.q0, self.k, self.cf, self.cmin = qs, q0, k, cf, cmin

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.shape[-1] // 60
        n = x.shape[0]
        av = x[:, 3 * h:6 * h].reshape(n, h, 3) / 0.25          # angular velocity frames (rad/s): roll, pitch, yaw
        q = torch.amax(av[:, :, 0].abs() + av[:, :, 1].abs(), dim=1)
        xn = x.clone()
        if self.qs > 0.0:
            r = torch.clamp(self.qs / q.clamp(min=1e-6), max=1.0).view(n, 1)
            avn = av.clone()
            avn[:, :, 0] = av[:, :, 0] * r
            avn[:, :, 1] = av[:, :, 1] * r
            xn[:, 3 * h:6 * h] = (avn * 0.25).reshape(n, 3 * h)
        if self.k > 0.0:
            c = x[:, 0:3 * h:3]
            drop = (self.k * (q - self.q0).clamp(min=0.0)).view(n, 1)
            cn = torch.maximum(torch.full_like(c, self.cf), c - drop)
            cn = torch.where(c > self.cmin, torch.minimum(cn, c), c)
            xn[:, 0:3 * h:3] = cn
        return self.base(xn)


if __name__ == "__main__":
    kv = dict(p.split("=", 1) for p in sys.argv[3].split(",") if p)
    p = dict(qs=1.0, q0=1.5, k=1.0, cf=3.0, cmin=3.0)
    p.update({k: float(v) for k, v in kv.items()})
    base = torch.jit.load(sys.argv[1], map_location="cpu")
    m = torch.jit.script(QProp(base, p["qs"], p["q0"], p["k"], p["cf"], p["cmin"]))
    x = torch.randn(8, 360) * 0.02
    x[:, 0:18:3] = 7.0
    print("quiet input (Q small): max change", float((m(x) - base(x)).abs().max()), "(0 expected)")
    torch.jit.save(m, sys.argv[2])
    print("saved", sys.argv[2], p)
