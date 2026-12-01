"""Calmer-trunk rule (1 Dec; the team lead: "we need at least 5.8+ m/s here also" on the football pitch). TEACHER /
measurement tool around a policy jit, stateless.

Measured (tools/football_dash.py, _fb_shake.py): on a natural football pitch (20 mm under a 3 m straightedge) m14
rolls at 3.4-3.8 m/s for the whole 100 m and never starts its running gait. Its quiet-ground rule (qcalm
q=1.1:2.0, copied into the network through m10-m12) holds the command at 3.5 while the trunk shake
Q = largest |roll rate| + |pitch rate| over the six stored frames is above 1.1 (below 2.9 m/s) to 2.0 (at 3.5 m/s);
on the pitch Q is 1.0-1.1 on average and 1.5-1.8 at the 90th percentile while rolling (flat track: <= 0.7), on the
10 cm blocks course its median is 2.3-2.4.
This rule shows the policy roll / pitch RATES scaled by K (all six frames) while the forward command is in the sprint
gate and the policy's own speed estimate is below V0 (fading out to V1, above which nothing is changed), so the
learned threshold sits at 1.1 / K ... 2.0 / K instead. Everything else of the observation is untouched.
  kq=Q0:Q1 (optional): the scaling fades out again between shake Q0 and Q1, so hard hits (blocks) are shown as they are.
Usage: gquiet.py <in_jit> <policy jit with the estimator> <out_jit> "k=0.6,v=4.4:5.0,gate=5:6[,kq=2.2:3.0]" """
import sys

import torch


class GQuiet(torch.nn.Module):
    def __init__(self, base, est, sl, midx, msgn):
        super().__init__()
        self.base, self.est = base, est
        self.register_buffer("ev_slice", sl)
        self.register_buffer("ev_midx", midx)
        self.register_buffer("ev_msgn", msgn)
        self.k = 0.6
        self.v0, self.v1 = 4.4, 5.0
        self.c0, self.c1 = 5.0, 6.0
        self.q0, self.q1 = 100.0, 101.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.shape[-1] // 60
        xm = x.index_select(1, self.ev_midx) * self.ev_msgn
        vh = 0.5 * (self.est(x.index_select(1, self.ev_slice))[:, 0] + self.est(xm.index_select(1, self.ev_slice))[:, 0])
        g = x[:, 3 * h:6 * h]
        av = g / 0.25
        q = torch.amax(av[:, 0::3].abs() + av[:, 1::3].abs(), dim=1)
        s = (1.0 - ((vh - self.v0) / (self.v1 - self.v0)).clamp(0.0, 1.0))
        s = s * ((x[:, 3 * (h - 1)] - self.c0) / (self.c1 - self.c0)).clamp(0.0, 1.0)
        s = s * (1.0 - ((q - self.q0) / (self.q1 - self.q0)).clamp(0.0, 1.0))
        f = (1.0 - s * (1.0 - self.k)).unsqueeze(1)                       # 1 = untouched, k = fully calmed
        gn = torch.stack([g[:, 0::3] * f, g[:, 1::3] * f, g[:, 2::3]], dim=2).reshape(x.shape[0], 3 * h)
        return self.base(torch.cat([x[:, :3 * h], gn, x[:, 6 * h:]], dim=1))


if __name__ == "__main__":
    kv = dict(p.split("=", 1) for p in sys.argv[4].split(",") if p)
    eb = torch.jit.load(sys.argv[2], map_location="cpu")
    for _ in range(8):
        if hasattr(eb, "estimator"):
            break
        eb = eb.base
    sl = torch.cat([torch.arange(int(i), int(j)) for i, j in eb.slices])
    m = GQuiet(torch.jit.load(sys.argv[1], map_location="cpu"), eb.estimator, sl, eb.mirror_obs_idx.clone().to(torch.long),
               eb.mirror_obs_sgn.clone().to(torch.float32))
    m.k = float(kv.get("k", 0.6))
    m.v0, m.v1 = (float(v) for v in kv.get("v", "4.4:5.0").split(":"))
    m.c0, m.c1 = (float(v) for v in kv.get("gate", "5:6").split(":"))
    if "kq" in kv:
        m.q0, m.q1 = (float(v) for v in kv["kq"].split(":"))
    assert 0.2 <= m.k <= 1.0 and m.v0 < m.v1 and m.c0 < m.c1 and m.q0 < m.q1
    sm = torch.jit.script(m)
    x = torch.randn(4, 360) * 0.1
    x[:, 0:18:3] = 7.0
    assert torch.allclose(sm(x), m(x), atol=1e-5)
    x[:, 0:18:3] = 4.0                                             # below the command gate: unchanged
    assert torch.allclose(sm(x), m.base(x), atol=1e-6)
    torch.jit.save(sm, sys.argv[3])
    print("saved", sys.argv[3], kv)
