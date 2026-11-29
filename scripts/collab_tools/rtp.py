"""Rear-thigh push wrapper (26 Nov, the team lead: "extract power from the thighs"; ChatGPT Round 102 item 7.1), a no-training
speed test, NOT a deployable policy. Wraps a policy jit (TQ line, flying trot).

Sign: planar wheel-centre x relative to the hip = -L1 sin(t1) - L2 sin(t1 + t2), so a RISING thigh angle moves the wheel
backward (retraction = the stance sweep). The audit shows the rear thighs barely drive (+1.5 W) and brake ~55 W.

For each rear thigh (RL / RR = action cols 9 / 13): while the thigh retracts (w = joint_vel / 0.05 from the newest obs
frame > W_ON rad/s) and the command is a straight sprint (newest command vx >= 5.5, |vy| < 0.2, |wz| < 0.3), add a
torque request DTAU N m in the retraction direction (action += DTAU / (kp s) = DTAU / 10), ramped in over W_ON..W_ON+1
rad/s. The resulting PD request is then clamped to (1 - MARGIN) x the judge's measured curve at the current thigh speed
(motoring) / plateau (braking), so the push never pushes the thigh past the 95 % rule.
Usage: rtp.py <in_jit> <out_jit> <dtau_Nm> [w_on=1.0] [margin=0.08]"""
import sys
from typing import List

import torch


class RearThighPush(torch.nn.Module):
    def __init__(self, base, dtau: float, w_on: float, margin: float):
        super().__init__()
        self.base = base
        self.dtau, self.w_on, self.margin = dtau, w_on, margin
        self.cols: List[int] = [9, 13]
        self.offs: List[int] = [0, 3, 6, 9, 25, 41, 57, 60]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.base(x)
        out = a.clone()
        h = x.shape[-1] // 60
        c0 = 3 * (h - 1)
        cx, cy, cw = x[:, c0], x[:, c0 + 1], x[:, c0 + 2]
        sprint = ((cx >= 5.5) & (cy.abs() < 0.2) & (cw.abs() < 0.3)).float()
        jp0 = h * self.offs[3] + 16 * (h - 1)
        jv0 = h * self.offs[4] + 16 * (h - 1)
        for c in self.cols:
            q = x[:, jp0 + c]
            w = x[:, jv0 + c] / 0.05
            g = sprint * torch.clamp(w - self.w_on, 0.0, 1.0)
            ap = a[:, c] + g * self.dtau / 10.0
            # clamp the PD request to (1 - margin) of the measured curve (gear 1 for the thigh)
            wm = w.abs()
            t = torch.clamp(torch.min(torch.full_like(wm, 38.71), 53.34 - 0.9759 * wm - 0.04997 * wm * wm), min=0.0)
            t = torch.where(wm >= 24.33, torch.zeros_like(t), t)
            hi = torch.where(w >= 0.0, t, torch.full_like(t, 38.71)) * (1.0 - self.margin)
            lo = -torch.where(w >= 0.0, torch.full_like(t, 38.71), t) * (1.0 - self.margin)
            a_hi = ((hi + w) / 40.0 + q) / 0.25
            a_lo = ((lo + w) / 40.0 + q) / 0.25
            out[:, c] = torch.max(torch.min(ap, a_hi), a_lo)
        return out


if __name__ == "__main__":
    base = torch.jit.load(sys.argv[1], map_location="cpu")
    w_on = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
    margin = float(sys.argv[5]) if len(sys.argv) > 5 else 0.08
    m = torch.jit.script(RearThighPush(base, float(sys.argv[3]), w_on, margin))
    torch.jit.save(m, sys.argv[2])
    print("saved", sys.argv[2])
