"""Measurement tool: a policy jit whose forward command (all history frames) goes through a fixed command map before
the base policy. Used to test, without training, what one delay-independent map can give (r5t plan, Codex review).
usage: cmdmap_wrap.py <base_jit> <out_jit> <cal.json> <lag_key or 'mean'> [lo hi taper]
'mean' = inverse commands averaged over the delays with the training weights 0.1/0.15/0.25/0.3/0.2."""
import json
import sys

import numpy as np
import torch

base, out, cal, key = sys.argv[1:5]
lo, hi, taper = (float(v) for v in (sys.argv[5:8] if len(sys.argv) > 7 else (2.0, 5.5, 0.25)))
raw = json.load(open(cal))["lags"]
grid = np.arange(lo, hi + 1e-9, 0.05)
inv = {k: np.interp(grid, v["speed"], v["cmd"]) for k, v in raw.items()}
if key == "mean":
    w = {"0": 0.1, "2": 0.15, "3": 0.25, "4": 0.3, "6": 0.2}
    cmd = sum(w[k] * inv[k] for k in w)
else:
    cmd = inv[key]
tw = np.clip((grid - lo) / taper, 0, 1) * np.clip((hi - grid) / taper, 0, 1)
cmd = grid + tw * (cmd - grid)


class Wrap(torch.nn.Module):
    def __init__(self, base, grid, cmd):
        super().__init__()
        self.base = base
        self.register_buffer("g", torch.tensor(grid, dtype=torch.float32))
        self.register_buffer("c", torch.tensor(cmd, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.clone()
        v = x[:, 0:18:3]
        n = self.g.shape[0]
        vc = v.clamp(float(self.g[0]), float(self.g[n - 1]))
        i = torch.searchsorted(self.g, vc.contiguous()).clamp(1, n - 1)
        y = self.c[i - 1] + (vc - self.g[i - 1]) * (self.c[i] - self.c[i - 1]) / (self.g[i] - self.g[i - 1])
        inside = (v > self.g[0]) & (v < self.g[n - 1])
        x[:, 0:18:3] = torch.where(inside, y, v)
        return self.base(x)


m = torch.jit.script(Wrap(torch.jit.load(base, map_location="cpu"), grid, cmd))
m.save(out)
print("saved", out, "map", " ".join(f"{g:.1f}->{c:.2f}" for g, c in zip(grid[::10], cmd[::10])))
