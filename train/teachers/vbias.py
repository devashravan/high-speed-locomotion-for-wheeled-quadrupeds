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
        self.ih = 0          # 1 = incline from the SMALLEST nose-up tilt over the whole history (ignores block-edge pitch)
        self.hk = 1          # frames used for that minimum (newest hk frames); ih=1 sets hk = 6
        self.wcap = 0.0      # > 0: wheel speed target limited to wcap rad/s inside the gate (wheel target = 5 x action)
        self.wsym = 0        # 1: inside the gate, left / right wheel targets of each axle set to their mean
        self.yf0, self.yf1 = 0.0, 0.0   # yaw guard: bias fades out between these yaw-rate errors (rad/s); 0 = off
        self.b25 = 0.0       # > 0: bias at a 25 deg incline, linear from b at the ramp end (0 = b everywhere)
        self.ys = 0.0        # counter-steer gain on the shown yaw command (0 = off)
        self.wdk, self.wdl = 0.0, 0.0   # wheel differential gain (rad/s per rad/s) and limit (rad/s); 0 = off

    def _mean(self, x: torch.Tensor, add: torch.Tensor) -> torch.Tensor:
        parts: List[torch.Tensor] = []
        for ab in self.slices:
            parts.append(x[:, ab[0]:ab[1]])
        v = self.est(torch.cat(parts, -1))
        v = torch.cat([v[:, 0:1] + add.unsqueeze(1), v[:, 1:]], dim=1)
        return self.mlp(torch.cat([self.norm(x), v], -1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.shape[-1] // 60
        if self.hk > 1:
            gx = torch.amax(x[:, 6 * h + 3 * (h - self.hk):9 * h:3], dim=1)   # largest gx = smallest nose-up incline
        else:
            gx = x[:, 6 * h + 3 * (h - 1)]
        cx = x[:, 3 * (h - 1)]
        g = ((-gx - self.s0) / (self.s1 - self.s0)).clamp(0.0, 1.0) * ((cx - self.c0) / (self.c1 - self.c0)).clamp(0.0, 1.0)
        bb = torch.full_like(gx, self.b)
        if self.b25 > 0.0:
            f25 = ((-gx - self.s1) / (0.4226 - self.s1)).clamp(0.0, 1.0)
            bb = self.b + f25 * (self.b25 - self.b)
        if self.yf1 > 0.0:
            wb = 3 * h
            wzm = (x[:, wb + 3 * (h - 3) + 2] + x[:, wb + 3 * (h - 2) + 2] + x[:, wb + 3 * (h - 1) + 2]) / (3.0 * 0.25)
            err = (wzm - x[:, 3 * (h - 1) + 2]).abs()
            g = g * ((self.yf1 - err) / (self.yf1 - self.yf0)).clamp(0.0, 1.0)
        add = bb * g
        wbs = 3 * h
        wz3 = (x[:, wbs + 3 * (h - 3) + 2] + x[:, wbs + 3 * (h - 2) + 2] + x[:, wbs + 3 * (h - 1) + 2]) / (3.0 * 0.25)
        e_w = wz3 - x[:, 3 * (h - 1) + 2]
        if self.ys > 0.0:
            cwz = x[:, 2:3 * h:3] - (self.ys * e_w * g).unsqueeze(1)
            x = torch.cat([torch.stack([x[:, 0:3 * h:3], x[:, 1:3 * h:3], cwz], dim=2).reshape(x.shape[0], 3 * h),
                           x[:, 3 * h:]], dim=1)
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
        if self.wdk > 0.0:
            dlt = (self.wdk * e_w).clamp(-self.wdl, self.wdl) * g / 5.0       # action units (target = 5 x action)
            sgn = torch.tensor([0.5, -0.5, 0.5, -0.5], device=x.device, dtype=x.dtype)   # FL, FR, RL, RR
            w3 = out[:, 3::4] + dlt.unsqueeze(1) * sgn.unsqueeze(0)
            out = torch.stack([out[:, 0::4], out[:, 1::4], out[:, 2::4], w3], dim=2).reshape(n, 16)
        if self.wsym == 1:
            wl = out[:, 3::4]
            fm = 0.5 * (wl[:, 0] + wl[:, 1])
            rm = 0.5 * (wl[:, 2] + wl[:, 3])
            ws = torch.stack([fm, fm, rm, rm], dim=1)
            w2 = wl + g.unsqueeze(1) * (ws - wl)
            out = torch.stack([out[:, 0::4], out[:, 1::4], out[:, 2::4], w2], dim=2).reshape(n, 16)
        if self.wcap > 0.0:
            lim = self.wcap / 5.0
            w0 = out[:, 3::4]
            w1 = w0 + g.unsqueeze(1) * (w0.clamp(-lim, lim) - w0)
            out = torch.stack([out[:, 0::4], out[:, 1::4], out[:, 2::4], w1], dim=2).reshape(n, 16)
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
    m.ih = int(float(kv.get("ih", 0)))
    m.hk = 6 if m.ih == 1 else int(float(kv.get("hk", 1)))
    assert 1 <= m.hk <= 6
    m.wcap = float(kv.get("wcap", 0.0))
    m.wsym = int(float(kv.get("wsym", 0)))
    if "yf" in kv:
        m.yf0, m.yf1 = (float(v) for v in kv["yf"].split(":"))
        assert 0.0 <= m.yf0 < m.yf1
    m.b25 = float(kv.get("b25", 0.0))
    m.ys = float(kv.get("ys", 0.0))
    if "wd" in kv:
        m.wdk, m.wdl = (float(v) for v in kv["wd"].split(":"))
    assert m.ih in (0, 1) and (m.wcap == 0.0 or 30.0 <= m.wcap <= 45.0)
    assert m.s0 < m.s1 and m.c0 < m.c1 and 0.0 <= m.wm <= 1.0 and 0.0 <= m.b <= 6.0
    sm = torch.jit.script(m)
    x = torch.randn(32, 360) * 0.1
    x[:, 36:54] = 0.0
    x[:, 38:54:3] = -1.0          # level: projected gravity (0, 0, -1) in every frame
    assert torch.allclose(sm(x), p(x), atol=1e-5), "changes level ground"
    x[:, 36:54:3] = -0.26         # 15 deg nose-up
    x[:, 0:18:3] = 7.0
    print("max action change at 15 deg, command 7:", float((sm(x) - p(x)).abs().max()))
    if m.hk > 1:
        x2 = x.clone()
        x2[:, 36:51:3] = 0.0          # nose-up in the newest frame only (a block edge)
        print("  nose-up in the newest frame only: max change", float((sm(x2) - p(x2)).abs().max()), "(0 expected)")
    torch.jit.save(sm, sys.argv[2])
    print("saved", sys.argv[2], kv)
