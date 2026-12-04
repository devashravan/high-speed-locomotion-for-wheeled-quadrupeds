"""Objective 5 step 1 follow-up, Codex 242 probe #1 (4 Dec): advance the rear-thigh retraction TORQUE by one tick.
Stateless TorchScript around g1. Per rear leg, from the observed frames (newest = 5, previous = 4):
  phi = hip-axle angle (planar FK, + = axle ahead of hip), phidot = (phi5 - phi4) / 0.02
  cue  = rising crossing of phi + 0.02 phidot through PHI_C (now >= PHI_C, previous frame < PHI_C) while
         PHI_LO < phi < PHI_C   (late forward swing, one tick before the natural reversal)
  at the cue: request retraction torque tau = K x L(|qdot|) on the rear thigh (L = measured-curve bound, mirrored
         braking: min(38.71, 53.34 - 0.9759 w - 0.04997 w^2), zero above 24.33 rad/s), aimed at the predicted position
         q_hat = q + 0.02 qdot:  q_target = q_hat + (tau + kd qdot) / kp, kp 40, kd 1; the thigh target may only move
         toward retraction from g1's and by at most DQ (rad). Everything else = g1.
K = 0 gives g1 exactly. Usage: python adv.py <parent_jit> <out_jit> K [PHI_C PHI_LO DQ]"""
import sys
import torch


class Adv(torch.nn.Module):
    def __init__(self, base, k: float, phi_c: float, phi_lo: float, dq: float):
        super().__init__()
        self.base = base
        self.k, self.phi_c, self.phi_lo, self.dq = k, phi_c, phi_lo, dq

    def phi(self, th: torch.Tensor, kn: torch.Tensor) -> torch.Tensor:
        x = -0.250 * torch.sin(th) - 0.2209 * torch.sin(th + kn)
        z = -0.250 * torch.cos(th) - 0.2209 * torch.cos(th + kn)
        return torch.atan2(x, -z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.k == 0.0:
            return out
        n = x.shape[0]
        jp = x[:, 54:150].reshape(n, 6, 16)
        jv = x[:, 150:246].reshape(n, 6, 16) / 0.05
        g = torch.clamp((x[:, 15] - 2.5) / 0.5, 0.0, 1.0)
        out2 = out.clone()
        for ti, ki in ((9, 10), (13, 14)):
            p5 = self.phi(jp[:, 5, ti] + 0.87, jp[:, 5, ki] - 1.37528)
            p4 = self.phi(jp[:, 4, ti] + 0.87, jp[:, 4, ki] - 1.37528)
            p3 = self.phi(jp[:, 3, ti] + 0.87, jp[:, 3, ki] - 1.37528)
            pd5 = (p5 - p4) / 0.02
            pd4 = (p4 - p3) / 0.02
            cue = (p5 + 0.02 * pd5 >= self.phi_c) & (p4 + 0.02 * pd4 < self.phi_c) & (p5 > self.phi_lo) & (p5 < self.phi_c)
            q = jp[:, 5, ti] + 0.87
            qd = jv[:, 5, ti]
            w = qd.abs()
            lim = torch.clamp(torch.minimum(torch.full_like(w, 38.71), 53.34 - 0.9759 * w - 0.04997 * w * w), min=0.0)
            lim = torch.where(w >= 24.33, torch.zeros_like(lim), lim)
            tau = self.k * lim
            q_t = q + 0.02 * qd + (tau + 1.0 * qd) / 40.0
            g1_t = 0.87 + 0.25 * out[:, ti]
            new_t = torch.maximum(g1_t, torch.minimum(q_t, g1_t + self.dq))
            on = cue.float() * g
            out2[:, ti] = out[:, ti] + on * (new_t - g1_t) / 0.25
        return out2


def build(parent, out, k, phi_c=-0.35, phi_lo=-0.60, dq=0.15):
    m = torch.jit.script(Adv(torch.jit.load(parent, map_location="cpu"), float(k), float(phi_c), float(phi_lo), float(dq)))
    torch.jit.save(m, out)
    return m


if __name__ == "__main__":
    a = sys.argv
    build(a[1], a[2], *[float(v) for v in a[3:]])
    print("saved", a[2])
