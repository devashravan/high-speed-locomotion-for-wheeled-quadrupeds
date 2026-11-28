"""Speed PI wrapper around an exported Arm20g-style policy (_ExportEstimatorModel), 25 Nov experiment.

Same contract as the wrapped file: input x [B, 360] = 6 frames x 60 terms, term-major oldest-first; output [B, 16].
The forward command of every history frame sits at columns 0, 3, 6, 9, 12, 15 (15 = newest). Each call:
  c      = raw forward command (newest frame), v = the policy's own forward-speed estimate (its estimator head)
  off when c < C_MIN (standing / slow): I = 0, timer = 0, commands passed through
  timer counts seconds since the command last changed by more than D_RESET; for the first HOLD s (the launch) nothing
  is integrated and the command passes through
  e  = c - v;  I += KI * e * dt (anti-windup: not while the output is clamped in the same direction), I in [I_LO, I_HI]
  c' = clamp(c + KP * e + I, C_MIN, C_MAX)
  the network sees c' in all 6 history frames' forward-command slots (its own buffer, oldest-first), lateral / yaw
  untouched. State is per wrapper instance (one robot).
Usage: pid_wrap.py <in_jit> <out_jit> [KP KI HOLD C_MAX]"""
import sys
from typing import List

import torch

DT = 0.02


class SpeedPI(torch.nn.Module):
    def __init__(self, base: torch.jit.ScriptModule, kp: float, ki: float, hold: float, c_max: float):
        super().__init__()
        self.base = base
        self.kp, self.ki, self.hold, self.c_max, self.dt = kp, ki, hold, c_max, DT
        self.c_min, self.d_reset, self.i_lo, self.i_hi, self.ramp = 1.5, 0.3, -1.5, 0.3, 0.5
        self.slices: List[List[int]] = [[int(a), int(b)] for a, b in base.slices]
        self.vx_cols: List[int] = [0, 3, 6, 9, 12, 15]
        self.register_buffer("integ", torch.zeros(1))
        self.register_buffer("timer", torch.zeros(1))
        self.register_buffer("c_prev", torch.zeros(1))
        self.register_buffer("hist", torch.zeros(6))
        self.register_buffer("primed", torch.zeros(1))

    def v_hat(self, x: torch.Tensor) -> torch.Tensor:
        parts: List[torch.Tensor] = []
        for ab in self.slices:
            parts.append(x[:, ab[0]:ab[1]])
        return self.base.estimator(torch.cat(parts, -1))[:, 0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = x[0, 15].reshape(1)
        v = self.v_hat(x)[0].reshape(1)
        if bool((torch.abs(c - self.c_prev) > self.d_reset).item()):
            self.timer.zero_()
            self.integ.zero_()
        self.c_prev.copy_(c)
        self.timer.add_(self.dt)
        c_out = c.clone()
        if bool((c >= self.c_min).item()):
            e = c - v
            if bool((self.timer > self.hold).item()):
                raw = c + self.kp * e + self.integ
                sat_hi = bool((raw >= self.c_max).item()) and bool((e > 0).item())
                sat_lo = bool((raw <= self.c_min).item()) and bool((e < 0).item())
                if not (sat_hi or sat_lo):
                    self.integ.add_(self.ki * e * self.dt)
                    self.integ.clamp_(self.i_lo, self.i_hi)
                w = torch.clamp((self.timer - self.hold) / self.ramp, 0.0, 1.0)   # 0.5 s fade-in after the hold
                c_out = torch.clamp(c + w * (self.kp * e + self.integ), self.c_min, self.c_max)
        else:
            self.integ.zero_()
            self.timer.zero_()
        if not bool((self.primed > 0).item()):
            self.hist.fill_(float(c_out.item()))
            self.primed.fill_(1.0)
        else:
            self.hist.copy_(torch.cat([self.hist[1:], c_out]))
        y = x.clone()
        for k in range(6):
            y[:, self.vx_cols[k]] = self.hist[k]
        return self.base(y)


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    kp, ki, hold, cmax = (float(a) for a in (sys.argv[3:7] if len(sys.argv) >= 7 else (0.3, 0.6, 2.0, 5.5)))
    base = torch.jit.load(src, map_location="cpu")
    m = torch.jit.script(SpeedPI(base, kp, ki, hold, cmax))
    x = torch.zeros(1, 360)
    with torch.no_grad():
        y0 = base(x.clone())
        y1 = m(x.clone())
    print("standing input identical output:", bool(torch.allclose(y0, y1)), "out", tuple(y1.shape))
    torch.jit.save(m, dst)
    print(f"saved {dst}  KP {kp} KI {ki} HOLD {hold} C_MAX {cmax}")
