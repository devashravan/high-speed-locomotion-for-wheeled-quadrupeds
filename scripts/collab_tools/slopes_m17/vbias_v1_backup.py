"""Slope screen (3 Dec): does m17a switch to its legged gait uphill if its own speed estimate reads higher?
m17a and its whole lineage since m5 roll uphill on wheels only (thigh rate ~0.07 rad/s on 15 deg at command 7, 2.26 m/s),
while s3d / T2 stride uphill (thigh rate 1.6-2.0, 3.3-3.4 m/s). Training since Phase 4 has no slope tiles.

Rule: the forward speed estimate v_hat[0] that the actor reads is raised by
    b x clip((sin_incline - s0) / (s1 - s0), 0, 1) x clip((cmd_x - c0) / (c1 - c0), 0, 1)
where sin_incline = -(projected gravity x) of the newest frame (positive when the nose points uphill). Everything else
(mirror averaging, normaliser, MLP) as in the exported policy. Screening tool only.

Usage: python vbias.py <policy_jit> <out_jit> "b=1.5,s=0.10:0.20,c=2.5:3.5"
"""
import sys
from typing import List, Tuple

import torch


class VBias(torch.nn.Module):
    def __init__(self, p):
        super().__init__()
        self.est, self.norm, self.mlp = p.estimator, p.obs_normalizer, p.mlp
        self.slices: List[Tuple[int, int]] = [(int(a), int(b)) for a, b in p.slices]
        self.register_buffer("midx", p.mirror_obs_idx.clone().to(torch.long))
        self.register_buffer("msgn", p.mirror_obs_sgn.clone().to(torch.float32))
        self.register_buffer("aidx", p.mirror_act_idx.clone().to(torch.long))
        self.register_buffer("asgn", p.mirror_act_sgn.clone().to(torch.float32))
        self.b = 1.5
        self.s0, self.s1 = 0.10, 0.20
        self.c0, self.c1 = 2.5, 3.5
        self.wm = 0.0

    def _mean(self, x: torch.Tensor, add: torch.Tensor) -> torch.Tensor:
        parts: List[torch.Tensor] = []
        for ab in self.slices:
            parts.append(x[:, ab[0]:ab[1]])
        v = self.est(torch.cat(parts, -1))
        v = torch.cat([v[:, 0:1] + add.unsqueeze(1), v[:, 1:]], dim=1)
        return self.mlp(torch.cat([self.norm(x), v], -1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.shape[-1] // 60
        gx = x[:, 6 * h + 3 * (h - 1)]
        cx = x[:, 3 * (h - 1)]
        g = ((-gx - self.s0) / (self.s1 - self.s0)).clamp(0.0, 1.0) * ((cx - self.c0) / (self.c1 - self.c0)).clamp(0.0, 1.0)
        add = self.b * g
        xm = x.index_select(1, self.midx) * self.msgn
        n = x.shape[0]
        both = self._mean(torch.cat([x, xm]), torch.cat([add, add]))
        out = 0.5 * (both[:n] + both[n:].index_select(1, self.aidx) * self.asgn)
        if self.wm > 0.0:
            # wm = share of the WHEEL actions taken from the unbiased pass (1 = wheels as m17a, legs from the biased pass)
            zero = torch.zeros_like(add)
            tb = self._mean(torch.cat([x, xm]), torch.cat([zero, zero]))
            true = 0.5 * (tb[:n] + tb[n:].index_select(1, self.aidx) * self.asgn)
            wt = out[:, 3::4] + self.wm * (true[:, 3::4] - out[:, 3::4])
            out = torch.stack([out[:, 0::4], out[:, 1::4], out[:, 2::4], wt], dim=2).reshape(n, 16)
        return out


if __name__ == "__main__":
    kv = dict(p.split("=", 1) for p in sys.argv[3].split(",") if p)
    p = torch.jit.load(sys.argv[1], map_location="cpu")
    m = VBias(p)
    m.b = float(kv.get("b", 1.5))
    if "s" in kv:
        m.s0, m.s1 = (float(v) for v in kv["s"].split(":"))
    if "c" in kv:
        m.c0, m.c1 = (float(v) for v in kv["c"].split(":"))
    m.wm = float(kv.get("wm", 0.0))
    assert m.s0 < m.s1 and m.c0 < m.c1 and 0.0 <= m.wm <= 1.0 and 0.0 <= m.b <= 6.0
    sm = torch.jit.script(m)
    x = torch.randn(32, 360) * 0.1
    x[:, 36:54] = 0.0
    x[:, 38:54:3] = -1.0          # level: projected gravity (0, 0, -1) in every frame
    assert torch.allclose(sm(x), p(x), atol=1e-5), "changes level ground"
    x[:, 36:54:3] = -0.26         # 15 deg nose-up
    x[:, 0:18:3] = 7.0
    print("max action change at 15 deg, command 7:", float((sm(x) - p(x)).abs().max()))
    torch.jit.save(sm, sys.argv[2])
    print("saved", sys.argv[2], kv)
