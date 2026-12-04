"""Objective 2, SSD step 2 (3 Dec): the smoothing rule. Stateless TorchScript wrapper around a policy jit.
Everything it needs is in the policy's own input (term-major, oldest frame first, h frames of 60):
  command vx      newest frame at 3 (h-1)
  joint_pos_rel   term starts at 9 h, newest frame at 9 h + 16 (h-1)   (rad, relative to default, wheels zeroed)
  last_action     term starts at 41 h, newest frame at 41 h + 16 (h-1)  (= previous raw action)
Leg target = default + 0.25 x action for thigh / calf. Joints: FL FR RL RR x (hip thigh calf wheel).

Knobs (radians of joint target, per 20 ms policy step):
  alpha  C  blend:   a = alpha x new + (1 - alpha) x last          (thighs + calves)
  r_fc   A  rate:    front calf  |a - last| x 0.25 <= r_fc
  r_rc   A  rate:    rear calf
  r_th   A  rate:    all four thighs
  e_ca   B  gap:     calf target within (joint now +- e_ca)
  e_th   B  gap:     thigh target within (joint now +- e_th)
  g      gate: 0 = always on; 1 = on only at high commands, weight ramps 0 -> 1 between command vx 4.5 and 5.5
  jr, jw release (3 Dec, after the obstacle failure): the limits fade out when the largest |roll rate| or |pitch rate|
         in the policy's own gyro history (h frames, 0.12 s) exceeds jr deg/s, fully off at jr + jw. Off: jr 1e6.
Order C -> A -> B (gap last, so it always holds). Off = alpha 1, r and e 1000; then the output equals the policy.
Usage: python smooth.py <in_jit> <out_jit> alpha r_fc r_rc r_th e_ca e_th g [jr jw]"""
import sys
import torch


class Smooth(torch.nn.Module):
    def __init__(self, base, alpha: float, r_fc: float, r_rc: float, r_th: float, e_ca: float, e_th: float, g: float,
                 jr: float = 1e6, jw: float = 50.0):
        super().__init__()
        self.base = base
        self.alpha = alpha
        self.g = g
        self.jr = jr
        self.jw = jw
        self.register_buffer("ix", torch.tensor([1, 2, 5, 6, 9, 10, 13, 14], dtype=torch.long))  # thigh, calf per leg
        r = [r_th, r_fc, r_th, r_fc, r_th, r_rc, r_th, r_rc]
        e = [e_th, e_ca, e_th, e_ca, e_th, e_ca, e_th, e_ca]
        self.register_buffer("r", torch.tensor(r, dtype=torch.float32) / 0.25)   # action units
        self.register_buffer("e", torch.tensor(e, dtype=torch.float32))          # rad

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.shape[-1] // 60
        out = self.base(x)
        last = x[:, 41 * h + 16 * (h - 1):41 * h + 16 * h].index_select(1, self.ix)
        q = x[:, 9 * h + 16 * (h - 1):9 * h + 16 * h].index_select(1, self.ix)
        a0 = out.index_select(1, self.ix)
        a = self.alpha * a0 + (1.0 - self.alpha) * last                                    # C
        a = torch.maximum(torch.minimum(a, last + self.r), last - self.r)                  # A
        a = torch.maximum(torch.minimum(a, (q + self.e) / 0.25), (q - self.e) / 0.25)     # B
        if self.g > 0.0:
            w = torch.clamp(x[:, 3 * (h - 1):3 * (h - 1) + 1] - 4.5, 0.0, 1.0)
            a = a0 + w * (a - a0)
        if self.jr < 1e5:
            gy = x[:, 3 * h:6 * h].reshape(x.shape[0], 3, h)          # term-major: (x, y, z) each over h frames
            rate = torch.amax(torch.abs(gy[:, 0:2, :]), dim=(1, 2)) / 0.25 * 57.29578   # deg/s, roll / pitch
            rel = torch.clamp((rate - self.jr) / self.jw, 0.0, 1.0).unsqueeze(1)
            a = a + rel * (a0 - a)
        out = out.clone()
        out[:, self.ix] = a
        return out


if __name__ == "__main__":
    base = torch.jit.load(sys.argv[1], map_location="cpu")
    k = [float(v) for v in sys.argv[3:12]]
    m = torch.jit.script(Smooth(base, *k))
    torch.jit.save(m, sys.argv[2])
    print("saved", sys.argv[2], dict(zip("alpha r_fc r_rc r_th e_ca e_th g jr jw".split(), k)))
