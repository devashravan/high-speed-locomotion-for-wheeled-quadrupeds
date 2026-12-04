"""Rough-ground speed-estimate bias (4 Dec; design review 256 screen 2; team lead: 10 cm blocks mean >= 3 m/s).
Same mechanism as the slope rule VBias (slope_tools/vbias.py), which made the m-line switch from rolling (2.3 m/s) to
striding (3.4-3.7) uphill: the forward speed estimate the actor reads is raised, so the base believes it is faster and
keeps its stride. Here the gate is ROUGH ground instead of incline:
    add = b_slope x g_slope (as VBias)  +  rb x g_rough
    g_rough = clip((Q - Qref(v)) / qw, 0, 1) x clip((cx - c0) / (c1 - c0), 0, 1)
Q = largest |roll rate| + |pitch rate| over the 6 stored frames (rad/s), v = the base's own forward estimate calibrated
with t4teach.KNOTS, Qref = flat-ground p95 shake at that speed (x6qteach.QREF). On calm ground Q <= Qref -> no change.
Usage: python rbias.py <x5500 jit> <out jit> "b=3.5,s=0.10:0.24,c=3.0:4.0,ih=1,rb=1.5,qw=1.0" """
import sys
from typing import List, Tuple

import torch
from t4teach import KNOTS
from x6qteach import QREF


class RBias(torch.nn.Module):
    def __init__(self, p):
        super().__init__()
        self.est, self.norm, self.mlp = p.estimator, p.obs_normalizer, p.mlp
        self.slices: List[Tuple[int, int]] = [(int(a), int(b)) for a, b in p.slices]
        self.register_buffer("midx", p.mirror_obs_idx.clone().to(torch.long))
        self.register_buffer("msgn", p.mirror_obs_sgn.clone().to(torch.float32))
        self.register_buffer("aidx", p.mirror_act_idx.clone().to(torch.long))
        self.register_buffer("asgn", p.mirror_act_sgn.clone().to(torch.float32))
        self.register_buffer("kx", torch.tensor([q[0] for q in KNOTS]))
        self.register_buffer("ky", torch.tensor([q[1] for q in KNOTS]))
        self.register_buffer("qx", torch.tensor([q[0] for q in QREF]))
        self.register_buffer("qy", torch.tensor([q[1] for q in QREF]))
        self.b, self.s0, self.s1, self.c0, self.c1, self.hk = 3.5, 0.10, 0.24, 3.0, 4.0, 6
        self.rb, self.qw = 0.0, 1.0

    def calib(self, v):
        out = v + (self.ky[-1] - self.kx[-1])
        for i in range(int(self.kx.shape[0]) - 1, 0, -1):
            x0, x1, y0, y1 = self.kx[i - 1], self.kx[i], self.ky[i - 1], self.ky[i]
            out = torch.where(v <= x1, y0 + (v - x0) * (y1 - y0) / (x1 - x0), out)
        return torch.where(v <= self.kx[0], v, out)

    def qref(self, v):
        out = torch.zeros_like(v) + self.qy[-1]
        for i in range(int(self.qx.shape[0]) - 1, 0, -1):
            x0, x1, y0, y1 = self.qx[i - 1], self.qx[i], self.qy[i - 1], self.qy[i]
            out = torch.where(v <= x1, y0 + (v - x0) * (y1 - y0) / (x1 - x0), out)
        return torch.where(v <= self.qx[0], torch.zeros_like(v) + self.qy[0], out)

    def _est(self, x: torch.Tensor) -> torch.Tensor:
        parts: List[torch.Tensor] = []
        for ab in self.slices:
            parts.append(x[:, ab[0]:ab[1]])
        return self.est(torch.cat(parts, -1))

    def _mean(self, x: torch.Tensor, add: torch.Tensor) -> torch.Tensor:
        v = self._est(x)
        v = torch.cat([v[:, 0:1] + add.unsqueeze(1), v[:, 1:]], dim=1)
        return self.mlp(torch.cat([self.norm(x), v], -1))

    def gates(self, x: torch.Tensor):
        h = x.shape[-1] // 60
        n = x.shape[0]
        gx = torch.amax(x[:, 6 * h + 3 * (h - self.hk):9 * h:3], dim=1)
        cx = x[:, 3 * (h - 1)]
        cg = ((cx - self.c0) / (self.c1 - self.c0)).clamp(0.0, 1.0)
        gs = ((-gx - self.s0) / (self.s1 - self.s0)).clamp(0.0, 1.0) * cg
        av = x[:, 3 * h:6 * h].reshape(n, h, 3) / 0.25
        q = torch.amax(av[:, :, 0].abs() + av[:, :, 1].abs(), dim=1)
        v = self.calib(self._est(x)[:, 0])
        gr = ((q - self.qref(v)) / self.qw).clamp(0.0, 1.0) * cg
        return gs, gr

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gs, gr = self.gates(x)
        add = self.b * gs + self.rb * gr
        xm = x.index_select(1, self.midx) * self.msgn
        n = x.shape[0]
        both = self._mean(torch.cat([x, xm]), torch.cat([add, add]))
        return 0.5 * (both[:n] + both[n:].index_select(1, self.aidx) * self.asgn)


if __name__ == "__main__":
    sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__file__), "slope_tools"))
    from vbias import VBias
    kv = dict(q.split("=", 1) for q in sys.argv[3].split(",") if q)
    p = torch.jit.load(sys.argv[1], map_location="cpu")
    m = RBias(p)
    m.b = float(kv.get("b", 3.5))
    m.s0, m.s1 = (float(v) for v in kv.get("s", "0.10:0.24").split(":"))
    m.c0, m.c1 = (float(v) for v in kv.get("c", "3.0:4.0").split(":"))
    m.rb, m.qw = float(kv.get("rb", 0.0)), float(kv.get("qw", 1.0))
    sm = torch.jit.script(m)
    ref = VBias(p); ref.b, ref.s0, ref.s1, ref.c0, ref.c1, ref.ih, ref.hk = m.b, m.s0, m.s1, m.c0, m.c1, 1, 6
    torch.manual_seed(0)
    x = torch.randn(64, 360) * 0.1
    x[:, 36:54] = 0.0; x[:, 38:54:3] = -1.0; x[:, 0:18:3] = 7.0
    x[:, 18:36] = 0.0                                                     # calm: no roll / pitch rate
    print("calm level input: max |RBias - VBias(slope)|", float((sm(x) - ref(x)).abs().max()), "(0 expected)")
    xs = x.clone(); xs[:, 18:36] = torch.randn(64, 18) * 1.5             # shaken
    print("shaken input: max change vs slope-only", float((sm(xs) - ref(xs)).abs().max()))
    torch.jit.save(sm, sys.argv[2])
    print("saved", sys.argv[2], kv)
