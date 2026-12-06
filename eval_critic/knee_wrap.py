"""Rear-knee stop teacher (plan 48, 6 Dec 2026): keeps the rear calf out of the zone where a driver's stop protection
could derate it.

The rear knee reaches its extended stop (−0.86 rad) on momentum at 17-19 rad/s, while its target has already turned
back, and the speed-limited motor can only brake it at about −10 N m. So capping the target at the stop does little:
the knee has to brake earlier. Two corrections on the rear calf action (columns 10, 14), from the deployed observation
only (newest frame: joint_pos_rel at 54 + 80 + c, joint_vel_rel at 150 + 80 + c, scale 0.05):
  - cap:   target <= CAP (rad);
  - brake: while the knee is past QB and extending faster than VB rad/s, target <= QT (start folding early).
Usage: knee_wrap.py <in_jit> <out_jit> <cap> <qb> <vb> <qt>   (cap 0 = off; qb 0 = brake off)
"""
import sys

import torch

D_RC = -1.3752800226211548          # rear calf default joint position
SCALE = 0.25                         # calf action scale


class KneeBrake(torch.nn.Module):
    def __init__(self, base, cap: float, qb: float, vb: float, qt: float):
        super().__init__()
        self.base = base
        self.a_cap = (cap - D_RC) / SCALE if cap != 0.0 else 1e9
        self.qb = qb if qb != 0.0 else 1e9
        self.vb = vb
        self.d = D_RC
        self.a_brk = (qt - D_RC) / SCALE

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.base(x).clone()
        ql = x[:, 144] + self.d
        qr = x[:, 148] + self.d
        vl = x[:, 240] / 0.05
        vr = x[:, 244] / 0.05
        cap = torch.full_like(ql, self.a_cap)
        bl = torch.where((ql > self.qb) & (vl > self.vb), torch.full_like(ql, self.a_brk), cap)
        br = torch.where((qr > self.qb) & (vr > self.vb), torch.full_like(qr, self.a_brk), cap)
        a[:, 10] = torch.minimum(a[:, 10], torch.minimum(bl, cap))
        a[:, 14] = torch.minimum(a[:, 14], torch.minimum(br, cap))
        return a


if __name__ == "__main__":
    base = torch.jit.load(sys.argv[1], map_location="cpu")
    cap, qb, vb, qt = (float(v) for v in sys.argv[3:7])
    m = torch.jit.script(KneeBrake(base, cap, qb, vb, qt))
    x = torch.zeros(2, 360)
    if cap == 0.0 and qb == 0.0:
        assert torch.allclose(m(x), base(x))
    torch.jit.save(m, sys.argv[2])
    print("saved", sys.argv[2], "cap", cap, "brake", qb, vb, qt)
