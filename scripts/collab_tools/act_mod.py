"""Action-modifying wrapper (26 Nov, ChatGPT Round 98 diagnostics), NOT a deployable policy.
  noise <std>     : add N(0, std^2) to every action (PPO-style rollout noise on the deterministic mean)
  scale <f>       : multiply every action by f
  legscale <f>    : multiply the 12 leg actions by f (wheels unchanged)
Works for any obs width (the base jit is called on x as given). Usage: act_mod.py <in_jit> <out_jit> <mode> <value>"""
import sys
from typing import List

import torch


class ActMod(torch.nn.Module):
    def __init__(self, base, mode: int, v: float):
        super().__init__()
        self.base = base
        self.mode, self.v = mode, v
        self.legs: List[int] = [i for i in range(16) if i % 4 != 3]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.base(x)
        if self.mode == 0:
            return a + self.v * torch.randn_like(a)
        if self.mode == 1:
            return a * self.v
        out = a.clone()
        for i in self.legs:
            out[:, i] = a[:, i] * self.v
        return out


if __name__ == "__main__":
    src, dst, mode, v = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
    base = torch.jit.load(src, map_location="cpu")
    m = torch.jit.script(ActMod(base, {"noise": 0, "scale": 1, "legscale": 2}[mode], v))
    torch.jit.save(m, dst)
    print(f"saved {dst} {mode} {v}")
