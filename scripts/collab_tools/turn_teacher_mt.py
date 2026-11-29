"""Stepping-turn teacher ST (26 Nov, Route B): W3B + a scripted trot-in-place with yaw for pure-yaw commands.
NOT a deployable policy: a no-training demonstrator for distillation. Same 360 -> 16 contract.

Gate G = clip((0.15 - |v_cmd|) / 0.10, 0, 1) clip((|wz| - 0.15) / 0.15, 0, 1) on the newest command (cols 15-17).
Under G, W3B sees its command columns (0-17, all frames) scaled by (1 - G): it stands and balances. On top:
  phase clock phi += dt / T while G > 0.5 (reset when off); amplitude ramps 0 -> 1 over T_RAMP.
  diagonal pairs FL+RR (offset 0) and FR+RL (offset 0.5); leg phase u = (phi + off) mod 1;
  swing while u < sw / 2 (s = u / (sw/2)), stance otherwise (r = (u - sw/2) / (1 - sw/2)).
  yaw offset of the foot around the trunk centre: swing psi = -D/2 + D (1 - cos(pi s)) / 2, stance psi = D/2 - D r,
  D = k wz T (1 - sw/2) (stance duration x yaw rate x gain k).
  foot offset (base frame): dx = -psi y_nom, dy = psi x_nom, dz = h sin(pi s) in swing (+ roll / pitch feedback).
  joints: hip dq = dy / 0.35 (MuJoCo: +0.05 rad -> +17.5 mm y on every leg); thigh / calf from the planar Jacobian
  at the default pose (dx/dt1 = z, dx/dt2 = -l2 cos12, dz/dt1 = -x, dz/dt2 = l2 sin12; verified vs MuJoCo).
  balance (kb > 0): roll -> extend the low side's stance legs, pitch -> front / rear, dz_bal = kb * L * angle (capped).
  wheels: action x (1 - G * wheel_damp).
Usage: turn_teacher.py <in_jit> <out_jit> T sw h k kb wheel_damp [wc] [kv]
  kv: drift feedback, W3B is told (-kv vx_f, -kv vy_f) from its own estimator (0.2 s EMA)
  wc: share of the real command W3B sees under G (0: zero command, it stands and holds heading; 1: the real
  command, its own skid-turn supplies the yaw torque while the offsets lift and replace the wheels)"""
import math
import sys
from typing import List

import torch

HIP: List[int] = [0, 4, 8, 12]
THIGH: List[int] = [1, 5, 9, 13]
CALF: List[int] = [2, 6, 10, 14]
WHEEL: List[int] = [3, 7, 11, 15]
XN = [0.229, 0.229, -0.308, -0.308]          # FL, FR, RL, RR wheel centre, base frame
YN = [0.1976, -0.1976, 0.1976, -0.1976]
OFF = [0.0, 0.5, 0.5, 0.0]
DEF = [(0.65, -1.44), (0.65, -1.44), (0.87, -1.37528), (0.87, -1.37528)]
L1, L2 = 0.25, 0.2209


def leg_jinv(t1, t2):
    s1, c1, s12, c12 = math.sin(t1), math.cos(t1), math.sin(t1 + t2), math.cos(t1 + t2)
    x = -L1 * s1 - L2 * s12
    z = -L1 * c1 - L2 * c12
    a, b, c, d = z, -L2 * c12, -x, L2 * s12          # [dx, dz] = [[a, b], [c, d]] [dt1, dt2]
    det = a * d - b * c
    return [d / det, -b / det, -c / det, a / det]     # inverse, row-major


class TurnTeacher(torch.nn.Module):
    def __init__(self, base, T: float, sw: float, h: float, k: float, kb: float, wd: float, wc: float = 0.0, kv: float = 0.0,
                 vmax: float = 0.5, ir: float = 1.0, mv: float = 0.0, mvel: float = 4.0, hm: float = 0.05,
                 km: float = 1.0, wcm: float = 1.0, mv0: float = 3.0, vxm: float = 1.0):
        super().__init__()
        # The team lead 26 Nov: full steps up to |vx| = mv0 (3.0), step + slide fading linearly to pure sliding at mv (4.5):
        # lift and yaw sweep x clip((mv - |vx|) / (mv - mv0), 0, 1). vxm: W3B's forward command multiplier in moving turns.
        self.mv0, self.vxm = mv0, vxm
        # moving turns (26 Nov, the team lead): commands (vx, 0, wz) with 0.1 < |vx| < mv and |wz| > 0.3: same trot pattern
        # (lift hm, yaw sweep km) on top of W3B driving its real vx (wheels untouched), W3B's yaw x wcm, its vy command
        # replaced by -kv * its own lateral velocity; engages once the trunk is below mvel. mv = 0 disables.
        self.mv, self.mvel, self.hm, self.km, self.wcm = mv, mvel, hm, km, wcm
        self.base = base
        self.T, self.sw, self.h, self.k, self.kb, self.wd, self.wc = T, sw, h, k, kb, wd, wc
        self.dt, self.ramp = 0.02, 0.4
        self.kv = kv
        self.slices: List[List[int]] = [[int(a), int(b)] for a, b in base.slices]
        self.register_buffer("vf", torch.zeros(2))
        self.register_buffer("eng", torch.zeros(2))        # [engaged, filter seeded]
        self.vmax = vmax
        self.ir = ir                                        # lift multiplier of the INNER rear leg (RL for wz > 0)
        self.xn: List[float] = XN
        self.yn: List[float] = YN
        self.off: List[float] = OFF
        self.hip: List[int] = HIP
        self.thigh: List[int] = THIGH
        self.calf: List[int] = CALF
        self.wheel: List[int] = WHEEL
        self.ji: List[List[float]] = [leg_jinv(t1, t2) for t1, t2 in DEF]
        self.register_buffer("phi", torch.zeros(1))
        self.register_buffer("amp", torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = x[0, 15:18]
        v = torch.sqrt(c[0] * c[0] + c[1] * c[1])
        gy_ = torch.clamp((0.15 - v) / 0.10, 0.0, 1.0) * torch.clamp((torch.abs(c[2]) - 0.15) / 0.15, 0.0, 1.0)
        gm_ = torch.zeros(1)[0]
        fm = torch.zeros(1)[0]
        if self.mv > 0.0:
            ax_ = torch.abs(c[0])
            gm_ = torch.clamp((torch.abs(c[2]) - 0.3) / 0.2, 0.0, 1.0) * torch.clamp((self.mv - ax_) / 0.1, 0.0, 1.0) \
                * torch.clamp((0.15 - torch.abs(c[1])) / 0.10, 0.0, 1.0) * torch.clamp((ax_ - 0.1) / 0.1, 0.0, 1.0)
            fm = torch.clamp((self.mv - ax_) / (self.mv - self.mv0), 0.0, 1.0)
        pure = bool((gy_ >= gm_).item())
        g = torch.maximum(gy_, gm_)
        gate = bool((g > 0.5).item())
        vlim = self.vmax if pure else self.mvel
        # engage only once the trunk has slowed below VMAX (latched while the pure-yaw command lasts); before that W3B
        # runs untouched and brakes. vf = 0.2 s EMA of W3B's own velocity estimate, seeded on the first gated step.
        if gate:
            parts: List[torch.Tensor] = []
            for ab in self.slices:
                parts.append(x[:, ab[0]:ab[1]])
            vh = self.base.estimator(torch.cat(parts, -1))[0, 0:2]
            if bool((self.eng[1] > 0.5).item()):
                self.vf.add_(0.0952 * (vh - self.vf))
            else:
                self.vf.copy_(vh)
                self.eng[1] = 1.0
            if bool((torch.sqrt(self.vf[0] * self.vf[0] + self.vf[1] * self.vf[1]) < vlim).item()):
                self.eng[0] = 1.0
        else:
            self.vf.zero_()
            self.eng.zero_()
        on = gate and bool((self.eng[0] > 0.5).item())
        xb = x.clone()
        if on and pure:
            xb[:, 0:18] = x[:, 0:18] * (1.0 - g + g * self.wc)
            if self.kv > 0.0:
                for f in range(6):
                    xb[0, 3 * f] = -self.kv * self.vf[0]
                    xb[0, 3 * f + 1] = -self.kv * self.vf[1]
        elif on:
            for f in range(6):
                xb[0, 3 * f] = x[0, 3 * f] * self.vxm
                xb[0, 3 * f + 1] = -self.kv * self.vf[1]
                xb[0, 3 * f + 2] = x[0, 3 * f + 2] * self.wcm
        a = self.base(xb)
        if on:
            self.phi.add_(self.dt / self.T)
            self.phi.copy_(torch.remainder(self.phi, 1.0))
            self.amp.copy_(torch.clamp(self.amp + self.dt / self.ramp, 0.0, 1.0))
        else:
            self.phi.zero_()
            self.amp.zero_()
        out = a.clone()
        if not on:
            return out
        wz = c[2]
        half = self.sw * 0.5
        D = (self.k if pure else self.km * fm) * wz * self.T * (1.0 - half)
        hh = self.h if pure else self.hm * fm
        wdd = self.wd if pure else 0.0
        # newest projected gravity cols 51-53 -> roll (g_y) / pitch (g_x)
        gx, gy = x[0, 51], x[0, 52]
        for n in range(4):
            u = torch.remainder(self.phi + self.off[n], 1.0)[0]
            swing = bool((u < half).item())
            if swing:
                s = u / half
                psi = -0.5 * D + D * (1.0 - torch.cos(math.pi * s)) * 0.5
                inner = 2 if bool((wz > 0.0).item()) else 3
                hn = hh * self.ir if n == inner else hh
                dz = hn * torch.sin(math.pi * s)
            else:
                r = (u - half) / (1.0 - half)
                psi = 0.5 * D - D * r
                # balance: lower side / end of the trunk -> extend this stance leg (dz < 0 = foot down)
                lean = self.yn[n] * gy / 0.1976 + self.xn[n] * gx / 0.27
                dz = torch.clamp(-self.kb * 0.35 * lean, -0.03, 0.03)
            dz = dz * self.amp[0]
            dxf = -psi * self.yn[n] * self.amp[0]
            dyf = psi * self.xn[n] * self.amp[0]
            ji = self.ji[n]
            dt1 = ji[0] * dxf + ji[1] * dz
            dt2 = ji[2] * dxf + ji[3] * dz
            out[0, self.hip[n]] = a[0, self.hip[n]] + g * (dyf / 0.35) / 0.125
            out[0, self.thigh[n]] = a[0, self.thigh[n]] + g * dt1 / 0.25
            out[0, self.calf[n]] = a[0, self.calf[n]] + g * dt2 / 0.25
            out[0, self.wheel[n]] = a[0, self.wheel[n]] * (1.0 - g * wdd)
        return out


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    T, sw, h, k, kb, wd = (float(s) for s in sys.argv[3:9])
    wc = float(sys.argv[9]) if len(sys.argv) > 9 else 0.0
    kv = float(sys.argv[10]) if len(sys.argv) > 10 else 0.0
    vmax = float(sys.argv[11]) if len(sys.argv) > 11 else 0.5
    ir = float(sys.argv[12]) if len(sys.argv) > 12 else 1.0
    mv, mvel, hm, km, wcm = (float(s) for s in (sys.argv[13:18] if len(sys.argv) > 17 else ["0", "4", "0.05", "1", "1"]))
    mv0 = float(sys.argv[18]) if len(sys.argv) > 18 else 3.0
    vxm = float(sys.argv[19]) if len(sys.argv) > 19 else 1.0
    base = torch.jit.load(src, map_location="cpu")
    m = torch.jit.script(TurnTeacher(base, T, sw, h, k, kb, wd, wc, kv, vmax, ir, mv, mvel, hm, km, wcm, mv0, vxm))
    x = torch.zeros(1, 360)
    with torch.no_grad():
        same = bool(torch.allclose(base(x.clone()), m(x.clone())))
    torch.jit.save(m, dst)
    print(f"saved {dst} T {T} sw {sw} h {h} k {k} kb {kb} wd {wd} | zero-command identical: {same}")
