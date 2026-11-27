"""Wrap A10's JIT so wheel actions (dims 3,7,11,15) are clipped to +-lim (8 = 40 rad/s; DISTIL_PROGRESS.md §3.1).

    python scripts/distil/make_clip_jit.py runs/a10_200/a10_200/model_200_jit.pt <out_jit.pt> 8
"""
import sys, torch
src, dst, lim = sys.argv[1], sys.argv[2], float(sys.argv[3])
class Clip(torch.nn.Module):
    def __init__(self, m, lim):
        super().__init__(); self.m = m; self.lim = lim
        mask = torch.zeros(16); mask[[3, 7, 11, 15]] = 1.0
        self.register_buffer("mask", mask)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.m(x)
        return a * (1 - self.mask) + torch.clamp(a, -self.lim, self.lim) * self.mask
m = torch.jit.load(src, map_location="cpu")
w = torch.jit.script(Clip(m, lim)); w.save(dst)
x = torch.randn(4, 3000)
print("max |diff| legs", (w(x) - m(x))[:, [0,1,2,4,5,6,8,9,10,12,13,14]].abs().max().item())
