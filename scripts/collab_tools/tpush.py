"""Thigh push rule (1 Dec; the team lead: m14 "barely uses its thighs", Robust3 over-uses them, "we need a middle ground"
worth +0.2-0.3 m/s). TEACHER / measurement tool around a policy jit, stateless.

Measured (tools/thigh_study.py, thigh_study.txt): in the sprint m14's thighs sweep the wheel back at only 2.5 m/s while it
is on the ground (Robust3 3.5-4.9), use about half of their torque limit there (front 51 %, rear 49 %) and put no net
power into the ground (-9 / -16 W; Robust3 +91 / +98 W). The motor has its full 38.7 N m up to 9.9 rad/s and m14's thigh
turns at 5-6 rad/s on the ground, so there is room without going near the limit curve.
This rule adds to each THIGH target, while that thigh is sweeping backwards (joint speed > 0 in the newest frame; the
backward sweep is the ground phase plus the retraction just before touch-down):
    delta action = K x min(thigh speed, WMAX) / WMAX,   capped at K      (K in action units, 1 unit = 0.25 rad)
so the leg is pulled back harder and a little further. Nothing is added while the leg swings forward.
Gates: forward command (gate, 5 -> 6), straight commands only (|vy| < 0.05, |wz| < 0.1), and the policy's own speed
estimate (v = V0:V1, default 5.0:5.6), so the launch, the hand-over and every other command are untouched.
Usage: tpush.py <in_jit> <policy jit with the estimator> <out_jit> "kf=0.3,kr=0.3,wmax=6,v=5.0:5.6,gate=5:6" """
import sys

import torch


class TPush(torch.nn.Module):
    def __init__(self, base, est, sl, midx, msgn):
        super().__init__()
        self.base, self.est = base, est
        self.register_buffer("ev_slice", sl)
        self.register_buffer("ev_midx", midx)
        self.register_buffer("ev_msgn", msgn)
        self.kf, self.kr, self.wmax = 0.3, 0.3, 6.0
        self.v0, self.v1 = 5.0, 5.6
        self.c0, self.c1 = 5.0, 6.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.base(x)
        h = x.shape[-1] // 60
        xm = x.index_select(1, self.ev_midx) * self.ev_msgn
        vh = 0.5 * (self.est(x.index_select(1, self.ev_slice))[:, 0] + self.est(xm.index_select(1, self.ev_slice))[:, 0])
        c0 = 3 * (h - 1)
        s = ((x[:, c0] - self.c0) / (self.c1 - self.c0)).clamp(0.0, 1.0)
        s = s * ((vh - self.v0) / (self.v1 - self.v0)).clamp(0.0, 1.0)
        s = s * (x[:, c0 + 1].abs() < 0.05).to(a.dtype) * (x[:, c0 + 2].abs() < 0.1).to(a.dtype)
        jv0 = 25 * h + 16 * (h - 1)                                        # newest joint-velocity frame (x 0.05)
        w = x[:, jv0:jv0 + 16] / 0.05
        d = torch.zeros_like(a)
        for j, k in ((1, self.kf), (5, self.kf), (9, self.kr), (13, self.kr)):
            d[:, j] = k * (w[:, j].clamp(0.0, self.wmax) / self.wmax)
        return a + s.unsqueeze(1) * d


if __name__ == "__main__":
    kv = dict(p.split("=", 1) for p in sys.argv[4].split(",") if p)
    eb = torch.jit.load(sys.argv[2], map_location="cpu")
    for _ in range(8):
        if hasattr(eb, "estimator"):
            break
        eb = eb.base
    sl = torch.cat([torch.arange(int(i), int(j)) for i, j in eb.slices])
    m = TPush(torch.jit.load(sys.argv[1], map_location="cpu"), eb.estimator, sl, eb.mirror_obs_idx.clone().to(torch.long),
              eb.mirror_obs_sgn.clone().to(torch.float32))
    m.kf, m.kr, m.wmax = float(kv.get("kf", 0.3)), float(kv.get("kr", 0.3)), float(kv.get("wmax", 6.0))
    m.v0, m.v1 = (float(v) for v in kv.get("v", "5.0:5.6").split(":"))
    m.c0, m.c1 = (float(v) for v in kv.get("gate", "5:6").split(":"))
    assert -1.0 <= m.kf <= 1.5 and -1.0 <= m.kr <= 1.5 and m.wmax > 0 and m.v0 < m.v1 and m.c0 < m.c1
    sm = torch.jit.script(m)
    x = torch.randn(4, 360) * 0.1
    x[:, 0:18:3] = 7.0
    assert torch.allclose(sm(x), m(x), atol=1e-5)
    x[:, 0:18:3] = 4.0                                             # below the command gate: unchanged
    assert torch.allclose(sm(x), m.base(x), atol=1e-6)
    torch.jit.save(sm, sys.argv[3])
    print("saved", sys.argv[3], kv)
