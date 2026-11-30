"""Quiet-ground rule, gated by the trunk speed (30 Nov night; the team lead: "more robust on obstacles ... the 10 cm blocks
course"). TEACHER / measurement tool around a policy jit, stateless.

Measured (tools/blocks_diag.py, recordings out/q_*): on the blocks course the robot rolls at ~2.7 m/s, but in every
short open stretch it speeds up to 4.1-4.8 m/s and starts the running gait; there a block stops a front wheel and the
same-side rear wheel swings into it. A command of 3.0 passes every obstacle run (36 of 36, measured in the morning).
Shake Q = largest |roll rate| + |pitch rate| (rad/s) over the six stored frames:
    flat launch, 0-3 m/s      <= 0.7 (friction 0.3: <= 1.5)      blocks course: median 2.3-2.4, below 1.2 only ~10 %
    flat hand-over 3-5 m/s    1.2-2.0 (30 ms delay: up to 2.7)   of the time
    flat sprint               3.1-3.9
The morning's version of this rule (pwrap gq / cql) switched on the wheel speed, leaked into the sprint and cost top
speed. Here the switch is the policy's own speed estimate vhat:
    the forward command the policy SEES (all frames) is pulled down to CF while Q is above a threshold,
        threshold = Q0 below vhat VA, rising to Q1 at vhat VB          (strict while rolling, loose in the hand-over)
        factor    = clamp((Q - thr) / (0.25 thr), 0, 1) x (1 - clamp((vhat - V0) / (V1 - V0), 0, 1)) x gate(command)
    so the robot may only leave its rolling gait over quiet ground, and above V1 (the sprint) nothing is changed.
  dd=D (added 20:30): the command is pulled to max(CF, vhat - D) instead of CF. Without it a shake during the flat
  hand-over with 30 ms delay (Q up to 2.7 there) drops the command from 7 to 3 at 3.5-4 m/s and the re-launch costs
  wheel distance (36 delayed dashes: 188.7 mm without the rule, 165.9 with q=1.3:2.2, self-contacts 2 -> 4).
Usage: qcalm.py <in_jit> <policy jit with the estimator> <out_jit> "q=1.7:3.0,vq=2.9:3.3,v=4.0:4.6,cf=3.0,gate=5:6" """
import sys

import torch


class QCalm(torch.nn.Module):
    def __init__(self, base, est, sl, midx, msgn):
        super().__init__()
        self.base, self.est = base, est
        self.register_buffer("ev_slice", sl)
        self.register_buffer("ev_midx", midx)
        self.register_buffer("ev_msgn", msgn)
        self.q0, self.q1 = 1.7, 3.0
        self.va, self.vb = 2.9, 3.3
        self.v0, self.v1 = 4.0, 4.6
        self.cf = 3.0
        self.c0, self.c1 = 5.0, 6.0
        self.dd = 100.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.shape[-1] // 60
        xm = x.index_select(1, self.ev_midx) * self.ev_msgn
        vh = 0.5 * (self.est(x.index_select(1, self.ev_slice))[:, 0] + self.est(xm.index_select(1, self.ev_slice))[:, 0])
        av = x[:, 3 * h:6 * h] / 0.25
        q = torch.amax(av[:, 0::3].abs() + av[:, 1::3].abs(), dim=1)
        thr = self.q0 + (self.q1 - self.q0) * ((vh - self.va) / (self.vb - self.va)).clamp(0.0, 1.0)
        s = ((q - thr) / (0.25 * thr)).clamp(0.0, 1.0)
        s = s * (1.0 - ((vh - self.v0) / (self.v1 - self.v0)).clamp(0.0, 1.0))
        s = s * ((x[:, 3 * (h - 1)] - self.c0) / (self.c1 - self.c0)).clamp(0.0, 1.0)
        c = x[:, 0:3 * h:3]
        cfe = (vh - self.dd).clamp(min=self.cf).unsqueeze(1)         # dd: never pull the command more than dd below the speed
        cn = c - s.unsqueeze(1) * (c - cfe).clamp(min=0.0)
        xn = torch.cat([torch.stack([cn, x[:, 1:3 * h:3], x[:, 2:3 * h:3]], dim=2).reshape(x.shape[0], 3 * h), x[:, 3 * h:]], dim=1)
        return self.base(xn)


if __name__ == "__main__":
    kv = dict(p.split("=", 1) for p in sys.argv[4].split(",") if p)
    eb = torch.jit.load(sys.argv[2], map_location="cpu")
    for _ in range(6):
        if hasattr(eb, "estimator"):
            break
        eb = eb.base
    sl = torch.cat([torch.arange(int(i), int(j)) for i, j in eb.slices])
    m = QCalm(torch.jit.load(sys.argv[1], map_location="cpu"), eb.estimator, sl, eb.mirror_obs_idx.clone().to(torch.long), eb.mirror_obs_sgn.clone().to(torch.float32))
    m.q0, m.q1 = (float(v) for v in kv.get("q", "1.7:3.0").split(":"))
    m.va, m.vb = (float(v) for v in kv.get("vq", "2.9:3.3").split(":"))
    m.v0, m.v1 = (float(v) for v in kv.get("v", "4.0:4.6").split(":"))
    m.cf = float(kv.get("cf", 3.0))
    m.c0, m.c1 = (float(v) for v in kv.get("gate", "5:6").split(":"))
    m.dd = float(kv.get("dd", 100.0))
    assert 0.3 <= m.q0 <= m.q1 <= 10.0 and m.va < m.vb and m.v0 < m.v1 and 1.0 <= m.cf <= 4.5 and m.c0 < m.c1
    sm = torch.jit.script(m)
    x = torch.randn(4, 360) * 0.1
    x[:, 0:18:3] = 7.0
    assert torch.allclose(sm(x), m(x), atol=1e-5)
    x[:, 0:18:3] = 4.0                                             # below the command gate: unchanged
    assert torch.allclose(sm(x), m.base(x), atol=1e-6)
    torch.jit.save(sm, sys.argv[3])
    print("saved", sys.argv[3], kv)
