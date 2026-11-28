"""P1 posture teacher (25 Nov, ChatGPT Round 88): W2A + a rear (optionally front) hip correction toward neutral.
NOT a deployable policy: a no-training test of whether a wider stance keeps the gait. Same 360 -> 16 contract.

Per call (one robot, 50 Hz):
  hip target q = 0.125 * a_hip (default hip 0); u = sigma q, sigma = +1 left (FL, RL), -1 right (FR, RR): + = outward
  e = max(0, -3 deg - u)                         only inward beyond 3 deg is corrected
  d_raw = G * clip(k e, 0, dmax)                 k, dmax per leg (front, rear)
  d <- d + clip((d_raw - d) dt / 0.10, +-0.6 dt) 100 ms low-pass, 0.6 rad/s slew
  a_hip += sigma d / 0.125                       wheels, thighs, calves unchanged
Gate G = Gv * Gstraight * Gcalm * Gsettled:
  Gv = clip(v_hat - 3, 0, 1) (the policy's own speed estimate); Gstraight = clip(1 - |c_vy|/0.2) clip(1 - |c_wz|/0.3);
  Gcalm = clip((12 - |roll deg|) / 7, 0, 1), roll = asin(|g_y|) from the newest projected-gravity frame;
  Gsettled = clip((t - 2) / 0.5, 0, 1), t = time since the forward command rose above 0.1 m/s (reset when it drops).
Observation columns (term-major, 6 frames oldest-first): newest command 15-17, newest projected gravity 51-53.
Usage: hip_wrap.py <in_jit> <out_jit> <k_front> <dmax_front> <k_rear> <dmax_rear>"""
import math
import sys
from typing import List

import torch

HIP = [0, 4, 8, 12]                 # FL, FR, RL, RR hip action columns
SIGMA = [1.0, -1.0, 1.0, -1.0]
SCALE = 0.125


class HipTeacher(torch.nn.Module):
    def __init__(self, base, kf: float, df: float, kr: float, dr: float):
        super().__init__()
        self.base = base
        self.slices: List[List[int]] = [[int(a), int(b)] for a, b in base.slices]
        self.k = torch.tensor([kf, kf, kr, kr])
        self.dmax = torch.tensor([df, df, dr, dr])
        self.sigma = torch.tensor(SIGMA)
        self.hip: List[int] = [0, 4, 8, 12]
        self.scale = SCALE
        self.dt, self.tau, self.rate, self.free = 0.02, 0.10, 0.6, math.radians(3.0)
        self.register_buffer("d", torch.zeros(4))
        self.register_buffer("t_on", torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.base(x)
        parts: List[torch.Tensor] = []
        for ab in self.slices:
            parts.append(x[:, ab[0]:ab[1]])
        v = self.base.estimator(torch.cat(parts, -1))[0, 0]
        cx, cy, cw = x[0, 15], x[0, 16], x[0, 17]
        if bool((cx > 0.1).item()):
            self.t_on.add_(self.dt)
        else:
            self.t_on.zero_()
        roll = torch.rad2deg(torch.asin(torch.clamp(torch.abs(x[0, 52]), 0.0, 1.0)))
        g = torch.clamp(v - 3.0, 0.0, 1.0) \
            * torch.clamp(1.0 - torch.abs(cy) / 0.2, 0.0, 1.0) * torch.clamp(1.0 - torch.abs(cw) / 0.3, 0.0, 1.0) \
            * torch.clamp((12.0 - roll) / 7.0, 0.0, 1.0) * torch.clamp((self.t_on[0] - 2.0) / 0.5, 0.0, 1.0)
        q = torch.stack([a[0, j] for j in self.hip]) * self.scale
        u = self.sigma * q
        e = torch.clamp(-self.free - u, min=0.0)
        d_raw = g * torch.minimum(self.k * e, self.dmax)
        step = torch.clamp((d_raw - self.d) * self.dt / self.tau, -self.rate * self.dt, self.rate * self.dt)
        self.d.add_(step)
        out = a.clone()
        for n in range(4):
            out[0, self.hip[n]] = a[0, self.hip[n]] + self.sigma[n] * self.d[n] / self.scale
        return out


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    kf, df, kr, dr = (float(s) for s in sys.argv[3:7])
    base = torch.jit.load(src, map_location="cpu")
    m = torch.jit.script(HipTeacher(base, kf, df, kr, dr))
    x = torch.zeros(1, 360)
    with torch.no_grad():
        same = bool(torch.allclose(base(x.clone()), m(x.clone())))
    torch.jit.save(m, dst)
    print(f"saved {dst}  front k {kf} dmax {df}  rear k {kr} dmax {dr}  | standing input identical: {same}")
