"""Stepping-turn teacher B (26 Nov, ChatGPT Round 93 B0 / B1 / B2): kinematic stepping reference for pure-yaw commands.
NOT a deployable policy: a no-training demonstrator for distillation. Same 360 -> 16 contract.

First sweep (turn_teacher.py: W3B + additive offsets) stepped on all four legs with 0 falls but turned 0-10 %: W3B's
stand controller (heading-hold trained) cancels the yaw. Here, under the gate G (newest command cols 15-17):
  q_target = q_default + IK(foot offsets) + gamma * clip(W3B_zero-cmd action, +-delta / scale)     (B0: gamma = 0)
  foot offsets per leg (base frame), clock phi (period T, reset when off; amplitude ramp 0.4 s):
    gait 0 = diagonal trot (offsets FL 0, FR .5, RL .5, RR 0), gait 1 = crawl (RL 0, FL .25, RR .5, FR .75)
    swing fraction of the cycle = 1 - duty; swing progress s, stance progress r
    yaw sweep psi: swing -D/2 -> +D/2 (min-jerk), stance +D/2 -> -D/2 linear, D = k wz T duty
    dx = -psi y_nom, dy = psi x_nom, dz = h sin(pi s) in swing (v2: the 64 s^3 (1-s)^3 bump was too narrow for the
      kp 40 / kd 1 joints: calf lagged, wheels never cleared 15 mm)
    crawl COM shift: every foot moves by +shift * p_lift / |p_lift| (body moves away from the lifting corner) with a
      smooth bump around that leg's swing (window from 0.12 T before lift-off to touchdown)
    attitude (stance legs): dz = clip(-(kr (y_i gy / 0.1976 + x_i gx / 0.27) + kd (y_i wx/0.1976 - x_i wy/0.27)) * 0.35,
      +-0.015)  (roll / pitch from projected gravity 51-53, rates from base_ang_vel 33-35 / 0.25; high side retracts)
  joints: hip dq = dy / 0.35, thigh / calf by the planar Jacobian at the default pose (verified vs MuJoCo FK);
  action = dq / scale (hip 0.125, thigh / calf 0.25); wheels: action 0 under G.
Usage: turn_teacher2.py <in_jit> <out_jit> gait T duty h k kr kd gamma delta shift"""
import math
import sys
from typing import List

import torch

XN = [0.229, 0.229, -0.308, -0.308]
YN = [0.1976, -0.1976, 0.1976, -0.1976]
DEF = [(0.65, -1.44), (0.65, -1.44), (0.87, -1.37528), (0.87, -1.37528)]
L1, L2 = 0.25, 0.2209


def leg_jinv(t1, t2):
    s1, c1, s12, c12 = math.sin(t1), math.cos(t1), math.sin(t1 + t2), math.cos(t1 + t2)
    x = -L1 * s1 - L2 * s12
    z = -L1 * c1 - L2 * c12
    a, b, c, d = z, -L2 * c12, -x, L2 * s12
    det = a * d - b * c
    return [d / det, -b / det, -c / det, a / det]


class TurnTeacher2(torch.nn.Module):
    def __init__(self, base, gait: int, T: float, duty: float, h: float, k: float, kr: float, kd: float,
                 gamma: float, delta: float, shift: float):
        super().__init__()
        self.base = base
        self.T, self.duty, self.h, self.k, self.kr, self.kd = T, duty, h, k, kr, kd
        self.gamma, self.delta, self.shift = gamma, delta, shift
        self.crawl = gait == 1
        self.off: List[float] = [0.25, 0.75, 0.0, 0.5] if gait == 1 else [0.0, 0.5, 0.5, 0.0]
        self.dt, self.ramp = 0.02, 0.4
        self.xn: List[float] = XN
        self.yn: List[float] = YN
        self.ji: List[List[float]] = [leg_jinv(t1, t2) for t1, t2 in DEF]
        self.register_buffer("phi", torch.zeros(1))
        self.register_buffer("amp", torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = x[0, 15:18]
        v = torch.sqrt(c[0] * c[0] + c[1] * c[1])
        g = torch.clamp((0.15 - v) / 0.10, 0.0, 1.0) * torch.clamp((torch.abs(c[2]) - 0.15) / 0.15, 0.0, 1.0)
        on = bool((g > 0.5).item())
        if not on:
            self.phi.zero_()
            self.amp.zero_()
            return self.base(x)
        xb = x.clone()
        xb[:, 0:18] = x[:, 0:18] * 0.0
        a = self.base(xb)
        self.phi.copy_(torch.remainder(self.phi + self.dt / self.T, 1.0))
        self.amp.copy_(torch.clamp(self.amp + self.dt / self.ramp, 0.0, 1.0))
        am = self.amp[0]
        wz = c[2]
        sw = 1.0 - self.duty
        D = self.k * wz * self.T * self.duty
        gx, gy = x[0, 51], x[0, 52]
        wx, wy = x[0, 33] * 4.0, x[0, 34] * 4.0
        # crawl COM shift: sum of bumps around each leg's swing
        sx = torch.zeros(1)[0]
        sy = torch.zeros(1)[0]
        if self.crawl and self.shift > 0.0:
            for n in range(4):
                u = torch.remainder(self.phi + self.off[n] + 0.12, 1.0)[0]       # window starts 0.12 T before lift-off
                win = sw + 0.12
                if bool((u < win).item()):
                    b = torch.sin(math.pi * u / win)
                    nrm = math.sqrt(self.xn[n] ** 2 + self.yn[n] ** 2)
                    sx = sx + self.shift * b * self.xn[n] / nrm
                    sy = sy + self.shift * b * self.yn[n] / nrm
        out = a * 0.0
        for n in range(4):
            u = torch.remainder(self.phi + self.off[n], 1.0)[0]
            swing = bool((u < sw).item())
            if swing:
                s = u / sw
                mj = s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)
                psi = -0.5 * D + D * mj
                dz = self.h * torch.sin(math.pi * s)
            else:
                r = (u - sw) / (1.0 - sw)
                psi = 0.5 * D - D * r
                lean = self.kr * (self.yn[n] * gy / 0.1976 + self.xn[n] * gx / 0.27) \
                    + self.kd * (self.yn[n] * wx / 0.1976 - self.xn[n] * wy / 0.27)
                dz = torch.clamp(-lean * 0.35, -0.015, 0.015)
            dxf = (-psi * self.yn[n] + sx) * am
            dyf = (psi * self.xn[n] + sy) * am
            dz = dz * am
            ji = self.ji[n]
            dt1 = ji[0] * dxf + ji[1] * dz
            dt2 = ji[2] * dxf + ji[3] * dz
            h0, t0, c0 = 4 * n, 4 * n + 1, 4 * n + 2
            lim_h, lim_tc = self.delta / 0.125, self.delta / 0.25
            out[0, h0] = (dyf / 0.35) / 0.125 + self.gamma * torch.clamp(a[0, h0], -lim_h, lim_h)
            out[0, t0] = dt1 / 0.25 + self.gamma * torch.clamp(a[0, t0], -lim_tc, lim_tc)
            out[0, c0] = dt2 / 0.25 + self.gamma * torch.clamp(a[0, c0], -lim_tc, lim_tc)
            out[0, 4 * n + 3] = a[0, 4 * n + 3] * 0.0
        # blend with W3B for partial gates
        return g * out + (1.0 - g) * a


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    vals = [float(s) for s in sys.argv[3:14]]
    gait = int(vals[0])
    base = torch.jit.load(src, map_location="cpu")
    m = torch.jit.script(TurnTeacher2(base, gait, *vals[1:]))
    x = torch.zeros(1, 360)
    with torch.no_grad():
        same = bool(torch.allclose(base(x.clone()), m(x.clone())))
    torch.jit.save(m, dst)
    print(f"saved {dst} params {sys.argv[3:14]} | zero-command identical: {same}")
