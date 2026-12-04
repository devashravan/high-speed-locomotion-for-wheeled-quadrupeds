"""Objective 5 step 1, version 2 (4 Dec): EARLY late-swing retraction for the 20 ms delay case (stateless TorchScript
around g1). Why v2: g1 traces at 20 ms (rt_trace.py) show the rear wheel lands exactly at the forward peak of the
hip-axle angle, one tick after the policy already commands a strong retraction (thigh target - position ~ +1 rad, i.e.
the thigh PD request is at its torque limit); the reversal is late because the command acts 20 ms later. Adding a
small extra rate (v1, rtr.py: +1 rad/s, 20 mm cap, ~0.04 rad) cannot help a saturated joint, and the knee load cue v1
used was no better than chance (rt_cue_check.py). v2 starts the retraction EARLIER instead:
  trigger (per rear leg, from the observed joint angles): hip-axle angle phi (planar FK, + = axle ahead of the hip) above
           PHI_ON and still rising (phi newest > phi previous frame)  = late forward swing, before the peak
  offset   rearward hub shift DX at constant hub height, mapped through J(q)^-1, each joint capped at DQ_MAX, added to
           the rear thigh / knee actions (dq / 0.25); hips, front legs and wheels untouched; command gate ramp 2.5-3.0
DX = 0 gives g1 exactly. Usage: python rtr2.py <parent_jit> <out_jit> DX PHI_ON [DQ_MAX]"""
import sys
import torch


class RTR2(torch.nn.Module):
    def __init__(self, base, dx: float, phi_on: float, dq_max: float):
        super().__init__()
        self.base = base
        self.dx, self.phi_on, self.dq_max = dx, phi_on, dq_max

    def phi(self, th: torch.Tensor, kn: torch.Tensor) -> torch.Tensor:
        x = -0.250 * torch.sin(th) - 0.2209 * torch.sin(th + kn)
        z = -0.250 * torch.cos(th) - 0.2209 * torch.cos(th + kn)
        return torch.atan2(x, -z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.dx == 0.0:
            return out
        n = x.shape[0]
        jp = x[:, 54:150].reshape(n, 6, 16)
        g = torch.clamp((x[:, 15] - 2.5) / 0.5, 0.0, 1.0)
        out2 = out.clone()
        for ti, ki in ((9, 10), (13, 14)):
            th = jp[:, 5, ti] + 0.87
            kn = jp[:, 5, ki] - 1.37528
            p_now = self.phi(th, kn)
            p_prev = self.phi(jp[:, 4, ti] + 0.87, jp[:, 4, ki] - 1.37528)
            s = ((p_now > self.phi_on) & (p_now > p_prev)).float() * g
            a11 = -0.250 * torch.cos(th) - 0.2209 * torch.cos(th + kn)
            a12 = -0.2209 * torch.cos(th + kn)
            a21 = 0.250 * torch.sin(th) + 0.2209 * torch.sin(th + kn)
            a22 = 0.2209 * torch.sin(th + kn)
            det = a11 * a22 - a12 * a21
            det = torch.where(det.abs() < 1e-6, torch.full_like(det, 1e-6), det)
            dxv = -self.dx * s
            dth = torch.clamp(a22 * dxv / det, -self.dq_max, self.dq_max)
            dkn = torch.clamp(-a21 * dxv / det, -self.dq_max, self.dq_max)
            out2[:, ti] = out[:, ti] + dth / 0.25
            out2[:, ki] = out[:, ki] + dkn / 0.25
        return out2


def build(parent, out, dx, phi_on, dq_max=0.15):
    m = torch.jit.script(RTR2(torch.jit.load(parent, map_location="cpu"), float(dx), float(phi_on), float(dq_max)))
    torch.jit.save(m, out)
    return m


if __name__ == "__main__":
    a = sys.argv
    build(a[1], a[2], float(a[3]), float(a[4]), float(a[5]) if len(a) > 5 else 0.15)
    print("saved", a[2])
