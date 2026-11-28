"""Self-test for gov95.py: random states and wild actions -> predicted PD torque inside 95 % of the DC-motor limits."""
import sys

import torch

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import gov95 as g  # noqa: E402


class Wild(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 20.0 * torch.sin(x[:, :16] * 37.0)


torch.manual_seed(0)
for h in (6, 12):
    m = torch.jit.script(g.Gov95(Wild(), 0.05))
    n = 4096
    x = torch.randn(n, 60 * h)
    jp0 = h * 9 + 16 * (h - 1)
    jv0 = h * 25 + 16 * (h - 1)
    x[:, jp0:jp0 + 16] = 0.4 * torch.randn(n, 16)
    x[:, jv0:jv0 + 16] = 0.05 * 25.0 * torch.randn(n, 16)       # dq up to ~ +-60 rad/s
    a = m(x)
    q, dq = x[:, jp0:jp0 + 16], x[:, jv0:jv0 + 16] / 0.05
    kp, kd, s = (torch.tensor(v) for v in (g.KP, g.KD, g.SCALE))
    pos = torch.tensor(g.POS).bool()
    tau = torch.where(pos, kp * (s * a - q) - kd * dq, kd * (s * a - dq))
    sat, eff, vnl = (torch.tensor(v) for v in (g.SAT, g.EFF, g.VNL))
    vc = vnl * (1 + eff / sat)
    v = dq.clamp(-vc, vc)
    hi = torch.minimum(sat * (1 - v / vnl), eff)
    lo = torch.maximum(sat * (-1 - v / vnl), -eff)
    ok_hi = tau <= hi - 0.05 * hi.abs() + 1e-3
    ok_lo = tau >= lo + 0.05 * lo.abs() - 1e-3
    u = torch.where(tau >= 0, tau / hi.clamp(min=1e-6), tau / lo.clamp(max=-1e-6))
    valid = (lo + 0.05 * lo.abs()) <= (hi - 0.05 * hi.abs())          # band not inverted (|dq| below ~2 v_nl)
    real = valid & (dq.abs() <= vnl * 1.2)
    print(f"H={h}: inside 95 % band, valid states {float((ok_hi & ok_lo)[valid].float().mean()):.4f} "
          f"(valid share {float(valid.float().mean()):.3f}); max usage with |dq| <= 1.2 v_nl "
          f"{float(u[real & ((tau >= 0) & (hi > 0) | (tau < 0) & (lo < 0))].max()):.3f}")
