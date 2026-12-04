"""Wheel governor around a policy jit (4 Dec, for the team lead's model_5500: its wheels sit at >= 95 % of the torque
limit 90 % of the dash; rule: < 35 %). Stateless TorchScript wrapper; legs pass through unchanged.

  wheel torque request = kd (target - w), kd = 0.5, so with the DC limit L(w) = 14 (1 - w / 45) the forward drive is
  capped at alpha x L(w):  target <= w + alpha L(w) / kd   (only while the observed wheel speed w > wthr rad/s;
  wthr default 5 = the original version)
  optional wheel target ceiling wmax (rad/s): target <= wmax  (the motor no longer drives the wheel above wmax)
  wthr > 5 = NEAR-LIMIT governor (4 Dec deep check, wheel_physics.py): near its top speed the slower wheel's losses use
  77-89 % of the motor limit (W 34, w = 0.93-0.97 W), so drive there is >= 95 % of the limit while it adds only
  0.2-0.8 N m of traction; 70-78 % of the saturated wheel ticks of m26 / g1 / model_5500 are at w >= 0.9 W. Capping only
  above wthr keeps full drive at launch (low wheel speed, large headroom). wthr is an absolute wheel speed, so the
  governor needs no knowledge of W (deployable).

Usage: python wcap.py <parent_jit> <out_jit> alpha [wmax] [wthr]   (wmax 0 = none, wthr default 5)"""
import sys
import torch


class WCap(torch.nn.Module):
    def __init__(self, base, alpha: float, wmax: float, wthr: float):
        super().__init__()
        self.base = base
        self.alpha, self.wmax, self.wthr = alpha, wmax, wthr
        self.register_buffer("wh", torch.tensor([3, 7, 11, 15], dtype=torch.long))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.shape[-1] // 60
        n = x.shape[0]
        out = self.base(x)
        wn = x[:, 25 * h:41 * h].reshape(n, h, 16)[:, h - 1].index_select(1, self.wh) * 20.0   # newest wheel speeds
        tgt = 5.0 * out.index_select(1, self.wh)
        lim = self.alpha * 14.0 * torch.clamp(1.0 - wn / 45.0, 0.0, 2.0)
        tgt = torch.where(wn > self.wthr, torch.minimum(tgt, wn + lim / 0.5), tgt)
        if self.wmax > 0.0:
            tgt = torch.clamp(tgt, max=self.wmax)
        out2 = out.clone()
        out2[:, self.wh] = torch.clamp(tgt, -45.0, 45.0) / 5.0
        return out2


def build(parent, out, alpha, wmax=0.0, wthr=5.0):
    m = torch.jit.script(WCap(torch.jit.load(parent, map_location="cpu"), alpha, wmax, wthr))
    torch.jit.save(m, out)
    return m


if __name__ == "__main__":
    a = [float(v) for v in sys.argv[3:]]
    build(sys.argv[1], sys.argv[2], *a)
    print("saved", sys.argv[2], a)
