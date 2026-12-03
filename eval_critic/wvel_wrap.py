"""Probe wrapper (no training): add a constant offset to the WHEEL velocities a policy jit observes.

Plan 39: on the 33-35 rad/s wheel, m22 drops out of its sprint at cmd 6 while r14d keeps it. Hypothesis: m22's sprint
is keyed to the wheel speeds it sees (the m-line sprint teacher showed wheel speeds +4 rad/s above 5 m/s). If adding
`offset` rad/s to the observed wheel speeds (all 6 history frames, obs scale 0.05) brings the sprint back on the slow
plant, the hypothesis holds. Optional gate: only when the forward command (newest frame) is above `cx`.
Usage: wvel_wrap.py <in_jit> <out_jit> <offset rad/s> [cx]"""
import sys

import torch

H, JV0, JV_SCALE = 6, 150, 0.05        # 6 frames, term-major; joint_vel_rel starts at 150 (3+3+3+16 per frame before it)


class WVel(torch.nn.Module):
    def __init__(self, base, offset: float, cx: float):
        super().__init__()
        self.base = base
        self.cx = cx
        m = torch.zeros(1, 360)
        for f in range(H):
            for c in (3, 7, 11, 15):
                m[0, JV0 + 16 * f + c] = offset * JV_SCALE
        self.register_buffer("add", m)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = (x[:, 15] > self.cx).to(x.dtype).unsqueeze(1)
        return self.base(x + g * self.add)


if __name__ == "__main__":
    base = torch.jit.load(sys.argv[1], map_location="cpu")
    m = torch.jit.script(WVel(base, float(sys.argv[3]), float(sys.argv[4]) if len(sys.argv) > 4 else -1e9))
    x = torch.zeros(2, 360)
    if float(sys.argv[3]) == 0.0:
        assert torch.allclose(m(x), base(x))
    torch.jit.save(m, sys.argv[2])
    print("saved", sys.argv[2], "offset", sys.argv[3])
