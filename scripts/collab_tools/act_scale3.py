"""Selective action scaling wrapper (26 Nov, ChatGPT Round 99 sweep), NOT a deployable policy: hip x a, thigh / calf x b,
wheel x c on the jit's output. Usage: act_scale3.py <in_jit> <out_jit> <hip> <thigh_calf> <wheel>"""
import sys

import torch


class Scale3(torch.nn.Module):
    def __init__(self, base, a: float, b: float, c: float):
        super().__init__()
        self.base = base
        k = [a if i % 4 == 0 else (c if i % 4 == 3 else b) for i in range(16)]
        self.register_buffer("k", torch.tensor(k).unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) * self.k


if __name__ == "__main__":
    base = torch.jit.load(sys.argv[1], map_location="cpu")
    m = torch.jit.script(Scale3(base, float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])))
    torch.jit.save(m, sys.argv[2])
    print("saved", sys.argv[2])
