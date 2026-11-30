"""Command correction in two dimensions (30 Nov evening, the team lead: "low speed tracking"). TEACHER / measurement tool around
a policy jit, stateless. Replaces cmdmap.py, which corrected the forward command only and over-shot as soon as a yaw
command was present (m8 at yaw command 0.5: 0.5 -> 0.52 without any correction, 0.70 with the forward-only one).

Measured on m8 @2450 (tools/track_map.py on a grid of forward x yaw commands, flat, 8 s per pair, seconds 3-8):
  forward speed is ~0.19 m/s short from 0.4 to 1.25 m/s with no yaw command, right at yaw command ~0.45 and ~0.15 m/s
  over at yaw command 1.0; small yaw commands are almost ignored (0.1 -> 0.00-0.05, 0.3 -> 0.04-0.15 rad/s).
The policy is shown, in every history frame, the pair (forward, yaw) at which the measured response equals the pair
that was asked for:
  1. the measured response surface F(cx, |cw|) -> (speed, |yaw rate|) is inverted by search on a fine mesh (shown yaw
     <= `wmax`, so no command outside the trained range is shown; shown forward within the measured grid);
  2. the yaw part is faded in with the asked yaw rate (`wramp`, default 0.15 rad/s) so that a tiny yaw command (noise
     of a heading controller) is not turned into a jump across the dead band;
  3. the forward part is then solved again for the yaw command actually shown;
  4. forward gain `g=V0:V1:G` (default 2.5:2.9:0.5): full correction up to V0, G x correction from V1 (the mid-speed
     error depends on the action delay, so only half of it is taken); everything is identity from `top` (default 5.0);
     yaw correction fades out between `ytop=Y0:Y1` (default 3.0:4.0 m/s asked forward speed).
  Reverse (asked forward < 0): the one-dimensional reverse map (file `rev`), shown command not below `rmin`
  (default -2.0), faded out with the asked yaw rate (`rfade`, default 0.3 rad/s); yaw command unchanged.
Usage: cmdmap2.py <in_jit> <out_jit> "grid=<prefix>,levels=0:0.1:...,fwd=<1-D map file>[,key=value...]"
  grid     track_map log files <prefix><level>.log (the printed table, last column = yaw rate), one per yaw level > 0
  fwd      track_map file "command speed" for yaw command 0 (also holds the reverse points)
"""
import re
import sys
from typing import List

import numpy as np
import torch
from scipy.interpolate import RegularGridInterpolator


def read_log(path):
    rows = {}
    for l in open(path, encoding="utf-8", errors="replace"):
        m = re.match(r"\s+([+-]\d+\.\d+)\s+([+-]\d+\.\d+)\s", l)
        if m:
            rows[float(m.group(1))] = (float(m.group(2)), float(l.split()[-1]))
    return rows


class CmdMap2(torch.nn.Module):
    def __init__(self, base, vg: List[float], wg: List[float], cx, cw, rx: List[float], ry: List[float], rfade: float):
        super().__init__()
        self.base = base
        self.register_buffer("vg", torch.tensor(vg))             # asked forward speed grid (>= 0, ascending, last = top)
        self.register_buffer("wg", torch.tensor(wg))             # asked |yaw rate| grid (ascending from 0)
        self.register_buffer("cx", torch.tensor(cx, dtype=torch.float32))   # [nv, nw] forward command to show
        self.register_buffer("cw", torch.tensor(cw, dtype=torch.float32))   # [nv, nw] |yaw command| to show
        self.register_buffer("rx", torch.tensor(rx))             # asked reverse speed (ascending, last = 0)
        self.register_buffer("ry", torch.tensor(ry))             # reverse command to show
        self.rfade = rfade

    def lut(self, t: torch.Tensor, v: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        nv, nw = t.shape[0], t.shape[1]
        vc = v.clamp(float(self.vg[0]), float(self.vg[-1]))
        wc = w.clamp(float(self.wg[0]), float(self.wg[-1]))
        i = torch.bucketize(vc.contiguous(), self.vg[1:-1].contiguous(), right=False)
        j = torch.bucketize(wc.contiguous(), self.wg[1:-1].contiguous(), right=False)
        a = (vc - self.vg[i]) / (self.vg[i + 1] - self.vg[i])
        b = (wc - self.wg[j]) / (self.wg[j + 1] - self.wg[j])
        f = t.reshape(-1)
        t00, t01 = f[i * nw + j], f[i * nw + j + 1]
        t10, t11 = f[(i + 1) * nw + j], f[(i + 1) * nw + j + 1]
        return (1.0 - a) * ((1.0 - b) * t00 + b * t01) + a * ((1.0 - b) * t10 + b * t11)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.shape[-1] // 60
        c = x[:, 0:3 * h:3]                                      # forward command, all frames [N, h]
        w = x[:, 2:3 * h:3]                                      # yaw command
        wa = w.abs()
        top = float(self.vg[-1])
        wtop = float(self.wg[-1])
        # forward side (asked >= 0, below `top`; above the yaw grid the correction of the last yaw level is kept)
        gx = self.lut(self.cx, c, wa)
        gw = self.lut(self.cw, c, wa) + (wa - wtop).clamp(min=0.0)
        # reverse side
        rc = c.clamp(float(self.rx[0]), 0.0)
        k = torch.bucketize(rc.contiguous(), self.rx[1:-1].contiguous(), right=False)
        r = self.ry[k] + (rc - self.rx[k]) / (self.rx[k + 1] - self.rx[k]) * (self.ry[k + 1] - self.ry[k])
        r = torch.where(c < self.rx[0], torch.minimum(c, torch.full_like(c, float(self.ry[0]))), r)
        r = c + (1.0 - wa / self.rfade).clamp(0.0, 1.0) * (r - c)
        fwd = (c >= 0.0) & (c < top)
        cn = torch.where(fwd, gx, torch.where(c < 0.0, r, c))
        wn = torch.where(fwd, torch.sign(w) * gw, w)
        xn = torch.cat([torch.stack([cn, x[:, 1:3 * h:3], wn], dim=2).reshape(x.shape[0], 3 * h), x[:, 3 * h:]], dim=1)
        return self.base(xn)


def build(kv):
    levels = [float(v) for v in kv["levels"].split(":")]
    assert levels[0] == 0.0 and all(b > a for a, b in zip(levels[:-1], levels[1:]))
    top = float(kv.get("top", 5.0))
    wmax = float(kv.get("wmax", 1.0))
    wramp = float(kv.get("wramp", 0.15))
    g0, g1, gg = (float(v) for v in kv.get("g", "2.5:2.9:0.5").split(":"))
    y0, y1 = (float(v) for v in kv.get("ytop", "3.0:4.0").split(":"))
    ygain = float(kv.get("ygain", 1.0))
    rmin = float(kv.get("rmin", -2.0))
    f0 = sorted((float(a), float(b)) for a, b in (l.split() for l in open(kv["fwd"]) if l.strip()))
    fc = [0.0] + [c for c, v in f0 if c > 0]
    fs = [0.0] + [v for c, v in f0 if c > 0]
    rows = {lv: read_log(f"{kv['grid']}{lv:g}.log") for lv in levels[1:]}
    cxs = sorted(c for c in set.intersection(*[set(r) for r in rows.values()]) if c >= 0.0)   # forward commands measured at every yaw level
    assert cxs[0] == 0.0
    FV = np.array([[float(np.interp(c, fc, fs))] + [rows[lv][c][0] for lv in levels[1:]] for c in cxs])    # [n_cx, n_lv] speed
    FW = np.array([[0.0] + [abs(rows[lv][c][1]) for lv in levels[1:]] for c in cxs])                       # [n_cx, n_lv] |yaw rate|
    cmax, lmax = cxs[-1], min(wmax, levels[-1])
    cf = np.arange(0.0, cmax + 1e-9, 0.01)                         # fine mesh of shown commands
    wf = np.arange(0.0, lmax + 1e-9, 0.005)
    mc, mw = np.meshgrid(cf, wf, indexing="ij")
    pts = np.stack([mc.ravel(), mw.ravel()], axis=1)
    FVf = RegularGridInterpolator((cxs, levels), FV)(pts).reshape(mc.shape)
    FWf = RegularGridInterpolator((cxs, levels), FW)(pts).reshape(mc.shape)
    # one-dimensional forward map at yaw 0 (finer than the grid): asked speed -> command, used for the first column
    p0 = sorted([(0.0, 0.0)] + [(v, c) for c, v in f0 if 0.0 < c < top] + [(top, top)])
    assert all(b[0] > a[0] for a, b in zip(p0[:-1], p0[1:])), "yaw-0 map is not monotone"

    def inv0(v):
        return float(np.interp(v, [p[0] for p in p0], [p[1] for p in p0]))

    def gain(v):
        return 1.0 if v <= g0 else (gg if v >= g1 else 1.0 + (gg - 1.0) * (v - g0) / (g1 - g0))

    vg = [v for v in sorted({0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75, 4.0, 4.25,
                             4.5, 4.75, top}) if v <= top]
    wg = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    CX, CW = np.zeros((len(vg), len(wg))), np.zeros((len(vg), len(wg)))
    for i, v in enumerate(vg):
        for j, w in enumerate(wg):
            if v >= top:
                CX[i, j], CW[i, j] = v, w
                continue
            if w == 0.0:
                cw_s = 0.0
            else:
                yfade = ygain * float(np.clip((y1 - v) / (y1 - y0), 0.0, 1.0))
                vq = min(v, float(FVf[-1, 0]))
                k = int(np.argmin((FVf - vq) ** 2 + 4.0 * (FWf - w) ** 2 + 1e-4 * (mw - w) ** 2))      # full inverse, bounded by the mesh
                cw_s = w + yfade * min(w / wramp, 1.0) * (float(mw.ravel()[k]) - w)
                cw_s = min(max(cw_s, 0.0), max(lmax, w))
            if v == 0.0:
                cx_s = 0.0
            elif w == 0.0:
                cx_s = inv0(v)
            else:                                                 # forward command for the yaw command actually shown
                jw = int(np.argmin(np.abs(wf - min(cw_s, lmax))))
                col = FVf[:, jw]
                cx_s = inv0(v) if v > col.max() - 1e-6 else float(cf[int(np.argmin(np.abs(col - v)))])
            CX[i, j] = v + gain(v) * (cx_s - v)
            CW[i, j] = cw_s
    rev = sorted((v, c) for c, v in f0 if c < 0 and c >= rmin - 1e-9) + [(0.0, 0.0)]
    return vg, wg, CX, CW, [p[0] for p in rev], [p[1] for p in rev], cxs, levels, FV, FW


if __name__ == "__main__":
    kv = dict(p.split("=", 1) for p in sys.argv[3].split(",") if p)
    vg, wg, CX, CW, rx, ry, cxs, levels, FV, FW = build(kv)
    np.set_printoptions(precision=2, suppress=True, linewidth=220)
    print("measured speed [forward command x yaw command]\n", np.array(cxs), "\n", FV)
    print("measured |yaw rate|\n", FW)
    print("asked yaw grid", wg)
    for i, v in enumerate(vg):
        print(f"asked {v:4.2f}: forward shown " + " ".join(f"{a:5.2f}" for a in CX[i]) + "   | yaw shown " + " ".join(f"{a:4.2f}" for a in CW[i]))
    print("reverse asked -> shown:", ", ".join(f"{a:+.2f}->{b:+.2f}" for a, b in zip(rx, ry)))
    m = CmdMap2(torch.jit.load(sys.argv[1], map_location="cpu"), vg, wg, CX.tolist(), CW.tolist(), rx, ry, float(kv.get("rfade", 0.3)))
    sm = torch.jit.script(m)
    x = torch.randn(8, 360) * 0.1
    for k, (c, w) in enumerate(((-1.0, 0.0), (0.0, 0.0), (0.5, 0.0), (0.5, 0.5), (1.0, -0.3), (4.0, 0.2), (7.0, 0.0), (7.0, 0.4))):
        x[k, 0:18:3] = c
        x[k, 2:18:3] = w
    assert torch.allclose(sm(x), m(x), atol=1e-5)
    assert torch.allclose(sm(x[6:8]), m.base(x[6:8]), atol=1e-6) and torch.allclose(sm(x[1:2]), m.base(x[1:2]), atol=1e-6)   # 7 and 0 unchanged
    xm = x[4:5].clone()                                           # mirror check: the yaw sign only flips the shown yaw command
    c1 = m.lut(m.cw, xm[:, 0:18:3], xm[:, 2:18:3].abs())
    assert bool((c1 >= 0).all())
    torch.jit.save(sm, sys.argv[2])
    print("saved", sys.argv[2], kv)
