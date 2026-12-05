"""Teacher wheel view as a jit (4 Dec): scale the wheel entries of the joint_vel term the policy sees by k = 40 / W
(term-major, h frames), as WheelTrackBCPPO does in training. Usage: python wheelobs.py <in_jit> <out_jit> <k>"""
import sys, torch
class WheelObs(torch.nn.Module):
    def __init__(self, base, k: float):
        super().__init__(); self.base = base; self.k = k
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.shape[-1] // 60
        y = x.clone()
        for f in range(h):
            for w in (3, 7, 11, 15):
                i = 25 * h + 16 * f + w
                y[:, i] = y[:, i] * self.k
        return self.base(y)
base = torch.jit.load(sys.argv[1]); m = torch.jit.script(WheelObs(base, float(sys.argv[3]))); m.save(sys.argv[2])
x = torch.zeros(1, 360); print("check k=1 identical:", torch.allclose(torch.jit.script(WheelObs(base, 1.0))(x), base(x)))
