"""Wheel-speed offset rule, SPRINT ONLY (1 Dec). TEACHER / measurement tool around a policy jit, stateless.

Mars screen of the first version (tools/wshow.py a=4,t=37:39 = "w4", 36 seeds): 100 m 16.83 / 16.71 / 16.98 s at
0 / 10 / 20 ms against m14's 17.31 / 17.02 / 17.36; peak 6.62 (+0.15), held 6.51 (+0.15), wheel gap 303 mm (m14 288).
But it also acts while the wheels spin up in the launch: launch dip 5.2 deg (m14 3.8, rule <= 4), the step and bars of
the team battery 3 / 18 and 12 / 18 (m14 18 / 18), top-speed push recoveries 88 / 102 (m14 96).
This version shows the policy its wheels A rad/s faster ONLY in the sprint: gated by the policy's own speed estimate
(v = V0:V1, default 5.0:5.6), the forward command (gate 5:6) and straight commands (|vy| < 0.05, |wz| < 0.1), so the
launch, the hand-over, obstacle entry and every other command are m14's own.
Usage: wshow2.py <in_jit> <policy jit with the estimator> <out_jit> "a=4,v=5.0:5.6,gate=5:6" """
import sys

import torch


class WShow2(torch.nn.Module):
    def __init__(self, base, est, sl, midx, msgn):
        super().__init__()
        self.base, self.est = base, est
        self.register_buffer("ev_slice", sl)
        self.register_buffer("ev_midx", midx)
        self.register_buffer("ev_msgn", msgn)
        self.a = 4.0
        self.v0, self.v1 = 5.0, 5.6
        self.c0, self.c1 = 5.0, 6.0
        self.w0, self.w1 = 0.0999, 0.1                 # yaw command gate: full below w0, off above w1 (rad/s)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.shape[-1] // 60
        xm = x.index_select(1, self.ev_midx) * self.ev_msgn
        vh = 0.5 * (self.est(x.index_select(1, self.ev_slice))[:, 0] + self.est(xm.index_select(1, self.ev_slice))[:, 0])
        c0 = 3 * (h - 1)
        s = ((x[:, c0] - self.c0) / (self.c1 - self.c0)).clamp(0.0, 1.0)
        s = s * ((vh - self.v0) / (self.v1 - self.v0)).clamp(0.0, 1.0)
        s = s * (x[:, c0 + 1].abs() < 0.05).to(x.dtype) * ((self.w1 - x[:, c0 + 2].abs()) / (self.w1 - self.w0)).clamp(0.0, 1.0)
        jv = x[:, 25 * h:41 * h].reshape(x.shape[0], h, 16)
        add = torch.zeros_like(jv)
        add[:, :, 3::4] = (self.a * 0.05) * s.view(-1, 1, 1)
        jn = (jv + add * torch.sign(jv + 1e-9)).reshape(x.shape[0], 16 * h)
        return self.base(torch.cat([x[:, :25 * h], jn, x[:, 41 * h:]], dim=1))


if __name__ == "__main__":
    kv = dict(p.split("=", 1) for p in sys.argv[4].split(",") if p)
    eb = torch.jit.load(sys.argv[2], map_location="cpu")
    for _ in range(8):
        if hasattr(eb, "estimator"):
            break
        eb = eb.base
    sl = torch.cat([torch.arange(int(i), int(j)) for i, j in eb.slices])
    m = WShow2(torch.jit.load(sys.argv[1], map_location="cpu"), eb.estimator, sl, eb.mirror_obs_idx.clone().to(torch.long),
               eb.mirror_obs_sgn.clone().to(torch.float32))
    m.a = float(kv.get("a", 4.0))
    m.v0, m.v1 = (float(v) for v in kv.get("v", "5.0:5.6").split(":"))
    m.c0, m.c1 = (float(v) for v in kv.get("gate", "5:6").split(":"))
    if "w" in kv:                                      # soft yaw gate, e.g. w=0.3:0.6 (line-hold corrections after a push)
        m.w0, m.w1 = (float(v) for v in kv["w"].split(":"))
    assert m.w0 < m.w1 and 0.0 <= m.a <= 10.0 and m.v0 < m.v1 and m.c0 < m.c1
    sm = torch.jit.script(m)
    x = torch.randn(4, 360) * 0.1
    x[:, 0:18:3] = 7.0
    assert torch.allclose(sm(x), m(x), atol=1e-5)
    x[:, 0:18:3] = 4.0
    assert torch.allclose(sm(x), m.base(x), atol=1e-6)
    torch.jit.save(sm, sys.argv[3])
    print("saved", sys.argv[3], kv)
