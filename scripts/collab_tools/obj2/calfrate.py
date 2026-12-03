"""Objective 2 probe (3 Dec): does smoothing the sprint's calf targets cost speed?
Wrapper around a policy jit (stateless): calf action limited to (last calf action +- r) per 20 ms step; last action is
read from the newest frame of the policy's own last-action input. r in action units (target = default + 0.25 x a).
Usage: python calfrate.py <in_jit> <out_jit> <r>"""
import sys
import torch


class CalfRate(torch.nn.Module):
    def __init__(self, base, r: float):
        super().__init__()
        self.base = base
        self.r = r
        self.register_buffer("cal", torch.tensor([2, 6, 10, 14], dtype=torch.long))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.shape[-1] // 60
        out = self.base(x)
        last = x[:, 41 * h + 16 * (h - 1):41 * h + 16 * h]
        lo = last.index_select(1, self.cal) - self.r
        hi = last.index_select(1, self.cal) + self.r
        c = out.index_select(1, self.cal)
        c = torch.maximum(torch.minimum(c, hi), lo)
        out = out.clone()
        out[:, 2] = c[:, 0]; out[:, 6] = c[:, 1]; out[:, 10] = c[:, 2]; out[:, 14] = c[:, 3]
        return out


if __name__ == "__main__":
    base = torch.jit.load(sys.argv[1], map_location="cpu")
    m = torch.jit.script(CalfRate(base, float(sys.argv[3])))
    torch.jit.save(m, sys.argv[2])
    print("saved", sys.argv[2], "r =", sys.argv[3])
