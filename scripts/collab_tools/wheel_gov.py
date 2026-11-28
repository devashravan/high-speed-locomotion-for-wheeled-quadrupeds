"""Wheel-target wrapper (26 Nov, ChatGPT Round 92), a no-training diagnostic, NOT a deployable policy.
Wheel action columns 3 / 7 / 11 / 15, target = 5.0 x action (rad/s).
  mode clip  v: wheel targets limited to +-v rad/s (S0-40 governor: action clamped to +-v / 5)
  mode scale v: wheel actions multiplied by v (wheel-lock ablation at pure yaw: 1.0 / 0.5 / 0.0)
Legs untouched. Usage: wheel_gov.py <in_jit> <out_jit> clip|scale <v>"""
import sys
from typing import List

import torch


class WheelGov(torch.nn.Module):
    def __init__(self, base, clip: float, scale: float):
        super().__init__()
        self.base = base
        self.cols: List[int] = [3, 7, 11, 15]
        self.clip = clip
        self.scale = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.base(x)
        out = a.clone()
        for c in self.cols:
            w = a[:, c] * self.scale
            if self.clip > 0.0:
                w = torch.clamp(w, -self.clip / 5.0, self.clip / 5.0)
            out[:, c] = w
        return out


if __name__ == "__main__":
    src, dst, mode, v = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
    base = torch.jit.load(src, map_location="cpu")
    m = torch.jit.script(WheelGov(base, v if mode == "clip" else 0.0, v if mode == "scale" else 1.0))
    torch.jit.save(m, dst)
    print(f"saved {dst}  {mode} {v}")
