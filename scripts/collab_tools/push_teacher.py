"""S1-P thigh-driven directed propulsion teacher (26 Nov, ChatGPT Round 95 3.3 / Round 96), a no-training speed test,
NOT a deployable policy. Wraps a policy jit (YS3-620): wheel targets governed at +-GOV rad/s; in settled straight cruise
each selected leg gets a REARWARD foot push during its estimated loaded stance, so the thighs (audit: ~-200 W, never
saturated) do positive work instead of braking.
Stance estimate per leg from the MEASURED joint positions (newest obs frame, joint_pos term = cols 54-149, relative to
default): extension e = -z of the planar wheel-centre FK relative to the thigh pivot; stance while e > emax - 15 mm, emax =
running max decaying 0.15 m/s; stance clock t_st counts from stance onset, u = t_st / T_ST (T_ST = 0.14 s, the audited
stance), pulse b = sin^2(pi (u - 0.35) / 0.55) for u in [0.35, 0.90].
  dx = -AX b g   (rearward), realised by
    mode 0: thigh only, dq_thigh = dx / (dx/dthigh)       mode 1: damped-LS Jacobian (thigh + calf), dz = 0
  clipped +-JCAP rad. Gate g: command >= 6.0, small vy / wz commands, v_hat 4.5 -> 5.0, ramped over 0.2 s.
Usage: push_teacher.py <in_jit> <out_jit> ax_mm mode legs(1111 = FL FR RL RR) gov [jcap az_mm u0 u1]
  az > 0 lifts the wheel (early unloading; use mode 1, the Jacobian, for any az)"""
import sys
from typing import List

import torch

DEF = [(0.65, -1.44), (0.65, -1.44), (0.87, -1.37528), (0.87, -1.37528)]
L1, L2, LAM2 = 0.25, 0.2209, 0.03 * 0.03


class PushTeacher(torch.nn.Module):
    def __init__(self, base, ax: float, mode: int, legs: List[float], gov: float, jcap: float, az: float = 0.0,
                 u0: float = 0.35, u1: float = 0.90):
        super().__init__()
        self.base = base
        self.ax, self.mode, self.gov, self.jcap = ax, mode, gov, jcap
        self.az, self.u0, self.u1 = az, u0, u1
        self.legs: List[float] = legs
        self.l1, self.l2, self.lam2 = L1, L2, LAM2
        self.t1d: List[float] = [d[0] for d in DEF]
        self.t2d: List[float] = [d[1] for d in DEF]
        self.tst, self.dt = 0.14, 0.02
        self.slices: List[List[int]] = [[int(a), int(b)] for a, b in base.slices]
        self.register_buffer("emax", torch.zeros(4))
        self.register_buffer("tc", torch.zeros(4))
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
        self.g.add_(torch.clamp(gt - self.g, -0.1, 0.1))
        g = self.g[0]
        for n in range(4):
            # measured stance estimate (newest joint_pos frame: cols 134-149)
            q1 = self.t1d[n] + x[0, 134 + 4 * n + 1]
            q2 = self.t2d[n] + x[0, 134 + 4 * n + 2]
            e = self.l1 * torch.cos(q1) + self.l2 * torch.cos(q1 + q2)
            self.emax[n] = torch.maximum(e, self.emax[n] - 0.15 * self.dt)
            if bool((e > self.emax[n] - 0.015).item()):
                self.tc[n] = self.tc[n] + self.dt
            else:
                self.tc[n] = 0.0
            if self.legs[n] == 0.0 or not bool((g > 0.0).item()):
                continue
            u = self.tc[n] / self.tst
            if not bool(((u >= self.u0) & (u <= self.u1)).item()):
                continue
            b = torch.sin(3.14159265 * (u - self.u0) / (self.u1 - self.u0)) ** 2
            dx = -self.ax * b * g
            dz = self.az * b * g
            # target angles of the policy
            t1 = self.t1d[n] + 0.25 * a[0, 4 * n + 1]
            t2 = self.t2d[n] + 0.25 * a[0, 4 * n + 2]
            s1, c1, s12, c12 = torch.sin(t1), torch.cos(t1), torch.sin(t1 + t2), torch.cos(t1 + t2)
            j11, j12 = -self.l1 * c1 - self.l2 * c12, -self.l2 * c12
            j21, j22 = self.l1 * s1 + self.l2 * s12, self.l2 * s12
            if self.mode == 0:
                dq1 = torch.clamp(dx / j11, -self.jcap, self.jcap)
                dq2 = torch.zeros(1)[0]
            else:
                p, bb, d = j11 * j11 + j12 * j12 + self.lam2, j11 * j21 + j12 * j22, j21 * j21 + j22 * j22 + self.lam2
                det = p * d - bb * bb
                y1, y2 = (d * dx - bb * dz) / det, (-bb * dx + p * dz) / det
                dq1 = torch.clamp(j11 * y1 + j21 * y2, -self.jcap, self.jcap)
                dq2 = torch.clamp(j12 * y1 + j22 * y2, -self.jcap, self.jcap)
            out[0, 4 * n + 1] = out[0, 4 * n + 1] + dq1 / 0.25
            out[0, 4 * n + 2] = out[0, 4 * n + 2] + dq2 / 0.25
        return out


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    ax, mode = float(sys.argv[3]) / 1000.0, int(sys.argv[4])
    legs = [float(ch) for ch in sys.argv[5]]
    gov = float(sys.argv[6])
    jcap = float(sys.argv[7]) if len(sys.argv) > 7 else 0.12
    base = torch.jit.load(src, map_location="cpu")
    az = float(sys.argv[8]) / 1000.0 if len(sys.argv) > 8 else 0.0
    u0 = float(sys.argv[9]) if len(sys.argv) > 9 else 0.35
    u1 = float(sys.argv[10]) if len(sys.argv) > 10 else 0.90
    m = torch.jit.script(PushTeacher(base, ax, mode, legs, gov, jcap, az, u0, u1))
    torch.jit.save(m, dst)
    print(f"saved {dst} ax {ax} mode {mode} legs {legs} gov {gov} jcap {jcap}")
