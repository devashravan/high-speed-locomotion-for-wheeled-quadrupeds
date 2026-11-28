"""S1-X stride-amplitude teacher (26 Nov, ChatGPT Round 95 3.2), a no-training speed test, NOT a deployable policy.
Wraps a policy jit (YS3-620): wheel velocity targets limited to +-GOV rad/s (target governor, 0 = off), and in settled
straight cruise each leg's commanded wheel fore-aft position (planar FK of the thigh / calf targets, relative to the thigh
pivot) is stretched about its running mean:
    x* = xbar + (1 + alpha) (x_pi - xbar),   dx = clip(alpha (x_pi - xbar), +-XCAP)
    joint correction = damped-LS Jacobian (lambda 0.03) at the target angles for (dx, dz = 0), clipped +-JCAP rad
xbar = 0.5 s EMA of x_pi while v_hat > 3 m/s. Gate: forward command >= 6.0, |vy|, |wz| commands small, v_hat (the policy's
own estimator) from 4.5 -> 5.0 m/s, ramped in / out over 0.2 s. Hips untouched.
Usage: stride_teacher.py <in_jit> <out_jit> alpha_front alpha_rear gov [xcap_mm jcap_rad]"""
import math
import sys
from typing import List

import torch

DEF = [(0.65, -1.44), (0.65, -1.44), (0.87, -1.37528), (0.87, -1.37528)]
L1, L2, LAM2 = 0.25, 0.2209, 0.03 * 0.03


class StrideTeacher(torch.nn.Module):
    def __init__(self, base, af: float, ar: float, gov: float, xcap: float, jcap: float):
        super().__init__()
        self.base = base
        self.alpha: List[float] = [af, af, ar, ar]
        self.gov, self.xcap, self.jcap = gov, xcap, jcap
        self.l1, self.l2, self.lam2 = L1, L2, LAM2
        self.t1d: List[float] = [d[0] for d in DEF]
        self.t2d: List[float] = [d[1] for d in DEF]
        self.slices: List[List[int]] = [[int(a), int(b)] for a, b in base.slices]
        self.register_buffer("xbar", torch.zeros(4))
        self.register_buffer("seeded", torch.zeros(1))
        self.register_buffer("g", torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.base(x)
        out = a.clone()
        if self.gov > 0.0:
            for n in range(4):
                out[0, 4 * n + 3] = torch.clamp(a[0, 4 * n + 3], -self.gov / 5.0, self.gov / 5.0)
        parts: List[torch.Tensor] = []
        for ab in self.slices:
            parts.append(x[:, ab[0]:ab[1]])
        v = self.base.estimator(torch.cat(parts, -1))[0, 0]
        c = x[0, 15:18]
        gt = torch.clamp((v - 4.5) / 0.5, 0.0, 1.0) * (c[0] >= 6.0).float() \
            * torch.clamp(1.0 - torch.abs(c[1]) / 0.2, 0.0, 1.0) * torch.clamp(1.0 - torch.abs(c[2]) / 0.3, 0.0, 1.0)
        self.g.add_(torch.clamp(gt - self.g, -0.1, 0.1))                      # 0.2 s ramp at 50 Hz
        g = self.g[0]
        fast = bool((v > 3.0).item())
        for n in range(4):
            t1 = self.t1d[n] + 0.25 * a[0, 4 * n + 1]
            t2 = self.t2d[n] + 0.25 * a[0, 4 * n + 2]
            s1, c1, s12, c12 = torch.sin(t1), torch.cos(t1), torch.sin(t1 + t2), torch.cos(t1 + t2)
            xp = -self.l1 * s1 - self.l2 * s12
            if fast:
                if bool((self.seeded[0] > 0.5).item()):
                    self.xbar[n] = self.xbar[n] + 0.0392 * (xp - self.xbar[n])     # k = 1 - exp(-0.02 / 0.5)
                else:
                    self.xbar[n] = xp
            if self.alpha[n] == 0.0 or not bool((g > 0.0).item()):
                continue
            dx = torch.clamp(self.alpha[n] * (xp - self.xbar[n]), -self.xcap, self.xcap) * g
            j11, j12 = -self.l1 * c1 - self.l2 * c12, -self.l2 * c12
            j21, j22 = self.l1 * s1 + self.l2 * s12, self.l2 * s12
            p, b, d = j11 * j11 + j12 * j12 + self.lam2, j11 * j21 + j12 * j22, j21 * j21 + j22 * j22 + self.lam2
            det = p * d - b * b
            y1, y2 = d * dx / det, -b * dx / det
            dq1 = torch.clamp(j11 * y1 + j21 * y2, -self.jcap, self.jcap)
            dq2 = torch.clamp(j12 * y1 + j22 * y2, -self.jcap, self.jcap)
            out[0, 4 * n + 1] = out[0, 4 * n + 1] + dq1 / 0.25
            out[0, 4 * n + 2] = out[0, 4 * n + 2] + dq2 / 0.25
        if fast:
            self.seeded.fill_(1.0)
        else:
            self.seeded.zero_()
        return out


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    af, ar, gov = float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
    xcap = float(sys.argv[6]) / 1000.0 if len(sys.argv) > 6 else 0.020
    jcap = float(sys.argv[7]) if len(sys.argv) > 7 else 0.08
    base = torch.jit.load(src, map_location="cpu")
    m = torch.jit.script(StrideTeacher(base, af, ar, gov, xcap, jcap))
    torch.jit.save(m, dst)
    print(f"saved {dst} alpha front {af} rear {ar} gov {gov} xcap {xcap} jcap {jcap}")
