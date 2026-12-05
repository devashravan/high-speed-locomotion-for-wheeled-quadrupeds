"""Speed-gated constant joint-target offset around a policy jit (5 Dec, sim2real; teacher for a self-distillation stage).
offset(c) = off x clip((c - c0) / (c1 - c0), 0, 1), c = newest-frame forward command x[:, 15] (term-major history:
command term first, 6 frames x 3, oldest first). Added to the chosen joints' position targets (action += offset / scale).
Below c0 the output equals the parent exactly. Mirror-safe for joint pairs that swap with sign +1 (thighs 1 / 5, 9 / 13).
Usage: python gjoff.py <parent_jit> <out_jit> "<col>:<off rad>,..." c0 c1"""
import sys
from typing import List
import torch

SCALE = [0.125, 0.25, 0.25, 5.0] * 4


class GJOff(torch.nn.Module):
    def __init__(self, base, cols: List[int], offs: List[float], c0: float, c1: float):
        super().__init__()
        self.base = base
        self.register_buffer("cols", torch.tensor(cols, dtype=torch.long))
        self.register_buffer("da", torch.tensor([o / SCALE[c] for c, o in zip(cols, offs)], dtype=torch.float))
        self.c0, self.c1 = float(c0), float(c1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        g = torch.clamp((x[:, 15] - self.c0) / (self.c1 - self.c0), 0.0, 1.0)
        out = out.clone()
        out[:, self.cols] = out[:, self.cols] + g[:, None] * self.da[None, :]
        return out


if __name__ == "__main__":
    src, dst, spec, c0, c1 = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), float(sys.argv[5])
    pairs = [(int(p.split(":")[0]), float(p.split(":")[1])) for p in spec.split(",")]
    base = torch.jit.load(src, map_location="cpu")
    m = torch.jit.script(GJOff(base, [c for c, _ in pairs], [o for _, o in pairs], c0, c1))
    torch.jit.save(m, dst)
    x = torch.zeros(4, 360)
    x[:, 15] = torch.tensor([0.0, c0, 0.5 * (c0 + c1), c1 + 1.0])
    with torch.no_grad():
        d = torch.jit.load(dst)(x) - base(x)
    print("saved", dst, pairs, "gate", c0, c1, "offset (action units) at cmd 0 / c0 / mid / >c1:",
          [round(float(v), 4) for v in d[:, pairs[0][0]]])
