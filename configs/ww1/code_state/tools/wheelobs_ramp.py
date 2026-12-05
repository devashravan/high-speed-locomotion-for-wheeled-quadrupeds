"""Teacher wheel view that leaves slow wheels alone (4 Dec launch test).

wheelobs.py scales every wheel reading by k = 40 / W, also at launch when the wheel is far below its limit and turns
exactly as it would on the 40 rad/s wheel at the same body speed. This variant scales a wheel reading only as it
nears the limit:
    frac = clamp((|w| - a W) / ((b - a) W), 0, 1),   k = 1 + frac (40 / W - 1)
so below a W the teacher sees the true wheel (same view m22 has at the same speed on the 40 wheel), and from b W
upward it sees the full 40 / W view (the stride trigger). Per wheel, per stored frame. joint_vel is stored x 0.05.

Usage: python wheelobs_ramp.py <in_jit> <out_jit> <W> [a=0.80] [b=0.95]
"""
import sys

import torch


class WheelObsRamp(torch.nn.Module):
    def __init__(self, base, W: float, a: float = 0.80, b: float = 0.95):
        super().__init__()
        self.base = base
        self.W = W
        self.a = a
        self.b = b

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.shape[-1] // 60
        y = x.clone()
        kmax = 40.0 / self.W
        for f in range(h):
            for w in (3, 7, 11, 15):
                i = 25 * h + 16 * f + w
                sp = torch.abs(x[:, i]) / 0.05
                frac = torch.clamp((sp - self.a * self.W) / ((self.b - self.a) * self.W), 0.0, 1.0)
                y[:, i] = x[:, i] * (1.0 + frac * (kmax - 1.0))
        return self.base(y)


if __name__ == "__main__":
    base = torch.jit.load(sys.argv[1], map_location="cpu")
    W = float(sys.argv[3])
    a = float(sys.argv[4]) if len(sys.argv) > 4 else 0.80
    b = float(sys.argv[5]) if len(sys.argv) > 5 else 0.95
    m = torch.jit.script(WheelObsRamp(base, W, a, b))
    m.save(sys.argv[2])
    x = torch.zeros(1, 360)
    print("saved", sys.argv[2], dict(W=W, a=a, b=b), "zero input identical:", torch.allclose(m(x), base(x)))
