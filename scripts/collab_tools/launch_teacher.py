"""Launch posture teachers (25 Nov, ChatGPT Round 88 P2-P4) on W2A. NOT deployable; no-training diagnostics of the
launch nose dip. Same 360 -> 16 contract. Modes (one at a time):
  fwd   P2: front wheels forward in task space during the launch. Planar leg FK (thigh 0.25 m, calf 0.2209 m, pitch
        joints about y): x = -l1 sin t1 - l2 sin(t1 + t2), z = -l1 cos t1 - l2 cos(t1 + t2), relative to the thigh pivot,
        from the TARGET angles q = default + 0.25 a. dx = clip(0.4 max(0, -0.05 - x), 0, 0.03 m), dz = 0;
        dq = J^T (J J^T + 0.03^2 I)^-1 [dx, dz], each joint capped at 0.10 rad.
  pitch P3: nose-down pitch from the newest projected gravity (asin g_x), rate from base_ang_vel y (/0.25);
        e = max(0, pitch - 4.2 deg); dth = clip(0.35 e + 0.04 rate, 0, 4 deg); wheel height change dz_i = -dth x_hip_i
        (x_hip = +-0.2235 m: front wheel lower, rear higher), capped 15 mm, through the same damped Jacobian.
  ramp  P4: the forward command seen by the network ramps 0 -> c over T seconds after the onset (all 6 history frames
        from the wrapper's own buffer); actions untouched.
Gate for fwd / pitch: forward command >= 4.5 m/s and launch time t in [0, 2] s (full to 1.5 s, fading to 0 at 2.0 s),
t = time since the command rose above 0.1 m/s. Corrections are low-passed (80 ms).
Usage: launch_teacher.py <in_jit> <out_jit> <mode> [T]"""
import math
import sys
from typing import List

import torch

L1, L2 = 0.25, 0.2209
LEGS: List[List[int]] = [[1, 2], [5, 6], [9, 10], [13, 14]]      # (thigh, calf) action columns FL FR RL RR
DEF = [[0.65, -1.44], [0.65, -1.44], [0.87, -1.37528], [0.87, -1.37528]]
XHIP = [0.2235, 0.2235, -0.2235, -0.2235]


class LaunchTeacher(torch.nn.Module):
    def __init__(self, base, mode: int, ramp_t: float, kp: float = 0.35, cap_deg: float = 4.0, zcap: float = 0.015, xmin: float = -0.05, kx: float = 0.4, dxmax: float = 0.03):
        super().__init__()
        self.base = base
        self.mode = mode                       # 0 none, 1 fwd, 2 pitch, 3 ramp
        self.ramp_t = ramp_t
        self.kp, self.cap, self.zcap = kp, math.radians(cap_deg), zcap
        self.xmin, self.kx, self.dxmax = xmin, kx, dxmax
        self.legs = LEGS
        self.defs = DEF
        self.xhip = XHIP
        self.dt, self.scale, self.lam2 = 0.02, 0.25, 0.03 * 0.03
        self.l1, self.l2 = L1, L2
        self.register_buffer("t_on", torch.zeros(1))
        self.register_buffer("dq", torch.zeros(8))
        self.register_buffer("hist", torch.zeros(6))

    def gate(self, cx: torch.Tensor) -> torch.Tensor:
        t = self.t_on[0]
        g = torch.clamp((2.0 - t) / 0.5, 0.0, 1.0) * (t > 0.0).float()
        return g * (cx >= 4.5).float()

    def jac_step(self, t1: torch.Tensor, t2: torch.Tensor, dx: torch.Tensor, dz: torch.Tensor) -> List[torch.Tensor]:
        c1, s1, c12, s12 = torch.cos(t1), torch.sin(t1), torch.cos(t1 + t2), torch.sin(t1 + t2)
        j11, j12 = -self.l1 * c1 - self.l2 * c12, -self.l2 * c12          # dx/dt1, dx/dt2
        j21, j22 = self.l1 * s1 + self.l2 * s12, self.l2 * s12            # dz/dt1, dz/dt2
        a, b, d = j11 * j11 + j12 * j12 + self.lam2, j11 * j21 + j12 * j22, j21 * j21 + j22 * j22 + self.lam2
        det = a * d - b * b
        y1 = (d * dx - b * dz) / det
        y2 = (-b * dx + a * dz) / det
        q1 = torch.clamp(j11 * y1 + j21 * y2, -0.10, 0.10)
        q2 = torch.clamp(j12 * y1 + j22 * y2, -0.10, 0.10)
        return [q1, q2]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = x[0, 15]
        if bool((raw > 0.1).item()):
            self.t_on.add_(self.dt)
        else:
            self.t_on.zero_()
        y = x
        if self.mode == 3:
            c = raw * torch.clamp(self.t_on[0] / self.ramp_t, 0.0, 1.0) if self.ramp_t > 0 else raw
            self.hist.copy_(torch.cat([self.hist[1:], c.reshape(1)]))
            y = x.clone()
            for k in range(6):
                y[0, 3 * k] = self.hist[k]
        a = self.base(y)
        if self.mode == 0 or self.mode == 3:
            return a
        g = self.gate(raw)
        target = torch.zeros(8)
        if self.mode == 2 or self.mode == 4:
            pitch = torch.asin(torch.clamp(x[0, 51], -1.0, 1.0))
            rate = x[0, 34] / 0.25
            e = torch.clamp(pitch - math.radians(4.2), min=0.0)
            dth = torch.clamp(self.kp * e + 0.04 * rate, 0.0, self.cap)
        else:
            dth = torch.zeros(1)[0]
        for n in range(4):
            i1, i2 = self.legs[n][0], self.legs[n][1]
            t1 = self.defs[n][0] + self.scale * a[0, i1]
            t2 = self.defs[n][1] + self.scale * a[0, i2]
            dx = torch.zeros(1)[0]
            dz = torch.zeros(1)[0]
            if (self.mode == 1 or self.mode == 4) and n < 2:
                xw = -self.l1 * torch.sin(t1) - self.l2 * torch.sin(t1 + t2)
                dx = torch.clamp(self.kx * torch.clamp(self.xmin - xw, min=0.0), 0.0, self.dxmax)
            if self.mode == 2 or self.mode == 4:
                dz = torch.clamp(-dth * self.xhip[n], -self.zcap, self.zcap)
            st = self.jac_step(t1, t2, dx, dz)
            target[2 * n] = g * st[0]
            target[2 * n + 1] = g * st[1]
        self.dq.add_((target - self.dq) * (self.dt / 0.08))
        out = a.clone()
        for n in range(4):
            out[0, self.legs[n][0]] = a[0, self.legs[n][0]] + self.dq[2 * n] / self.scale
            out[0, self.legs[n][1]] = a[0, self.legs[n][1]] + self.dq[2 * n + 1] / self.scale
        return out


if __name__ == "__main__":
    src, dst, mode = sys.argv[1], sys.argv[2], sys.argv[3]
    T = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
    kp, cap, zc = (float(v) for v in (sys.argv[5:8] if len(sys.argv) > 7 else (0.35, 4.0, 0.015)))
    base = torch.jit.load(src, map_location="cpu")
    m = torch.jit.script(LaunchTeacher(base, {"none": 0, "fwd": 1, "pitch": 2, "ramp": 3, "both": 4}[mode], T, kp, cap, zc))
    x = torch.zeros(1, 360)
    with torch.no_grad():
        same = bool(torch.allclose(base(x.clone()), m(x.clone())))
    torch.jit.save(m, dst)
    print(f"saved {dst} mode {mode} T {T} kp {kp} cap {cap} zcap {zc} | standing input identical: {same}")
