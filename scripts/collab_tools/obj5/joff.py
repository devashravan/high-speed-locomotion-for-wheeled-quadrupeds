"""Constant joint-target offsets around a policy jit (stateless). Adds `off` rad to the position targets of the chosen
joints (action += off / scale; scale 0.25 thigh / calf, 0.125 hip). Used to shift the rear legs' working range back
(the motor-rule caps move it ~0.05 rad forward and the same-side wheel gap shrinks ~10 mm).
Usage: python joff.py <parent_jit> <out_jit> "<joint col>:<off rad>,..."   e.g. "9:0.03,13:0.03" (RL / RR thigh)"""
import sys
from typing import List
import torch

SCALE = [0.125, 0.25, 0.25, 5.0] * 4


class JOff(torch.nn.Module):
    def __init__(self, base, cols: List[int], offs: List[float]):
        super().__init__()
        self.base = base
        self.register_buffer("cols", torch.tensor(cols, dtype=torch.long))
        self.register_buffer("da", torch.tensor([o / SCALE[c] for c, o in zip(cols, offs)], dtype=torch.float))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        out2 = out.clone()
        out2[:, self.cols] = out.index_select(1, self.cols) + self.da
        return out2


if __name__ == "__main__":
    pairs = [p.split(":") for p in sys.argv[3].split(",")]
    cols = [int(c) for c, _ in pairs]; offs = [float(o) for _, o in pairs]
    m = torch.jit.script(JOff(torch.jit.load(sys.argv[1], map_location="cpu"), cols, offs))
    torch.jit.save(m, sys.argv[2])
    print("saved", sys.argv[2], list(zip(cols, offs)))
