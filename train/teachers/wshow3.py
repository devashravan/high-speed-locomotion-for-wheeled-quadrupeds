"""Wheel-speed offset rule for the LEGS only (1 Dec; the team lead: "keep the wheels under their limits; touching the
limit periodically is fine, sustained is not"). TEACHER / measurement tool around a policy jit, stateless.

Measured (torque study on the training machine, command 7): the sprint rule rky3 (tools/wshow2.py a=4 + rear knee +10 %) holds its wheel
motors at >= 95 % of their limit 81 % of the time (m14 27 %), longest run 220 ms (m14 100 ms), wheel joint speed up to
42.7 rad/s (m14 41.2). Cause: the policy is shown wheels 4 rad/s faster than they are, so it also asks its wheel
motors for a speed target that much higher.
Here the network is run twice in the sprint: once on the shown wheel speeds (as wshow2) and once on the true ones. The
leg actions come from the shown pass (the longer stride), the wheel actions from
    true + WK x (shown - true)          WK = 0: m14's own wheel commands, WK = 1: wshow2
and, optionally, the wheel speed target is limited to WC rad/s inside the same sprint gate (wheel target = 5 x action).
Usage: wshow3.py <in_jit> <policy jit with the estimator> <out_jit> "a=4,v=5.0:5.6,gate=5:6,w=0.3:0.6,wk=0,wc=0" """
import sys

import torch


class WShow3(torch.nn.Module):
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
        self.wk = 0.0                                  # share of the shown pass kept in the wheel actions
        self.wc = 0.0                                  # wheel speed target limit in the sprint gate, rad/s (0 = off)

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
        shown = self.base(torch.cat([x[:, :25 * h], jn, x[:, 41 * h:]], dim=1))
        true = self.base(x)
        out = shown.clone()
        wt = true[:, 3::4] + self.wk * (shown[:, 3::4] - true[:, 3::4])
        if self.wc > 0.0:
            lim = self.wc / 5.0
            wt = wt + s.unsqueeze(1) * (wt.clamp(-lim, lim) - wt)
        out[:, 3::4] = wt
        return out


if __name__ == "__main__":
    kv = dict(p.split("=", 1) for p in sys.argv[4].split(",") if p)
    eb = torch.jit.load(sys.argv[2], map_location="cpu")
    for _ in range(8):
        if hasattr(eb, "estimator"):
            break
        eb = eb.base
    sl = torch.cat([torch.arange(int(i), int(j)) for i, j in eb.slices])
    m = WShow3(torch.jit.load(sys.argv[1], map_location="cpu"), eb.estimator, sl, eb.mirror_obs_idx.clone().to(torch.long),
               eb.mirror_obs_sgn.clone().to(torch.float32))
    m.a = float(kv.get("a", 4.0))
    m.v0, m.v1 = (float(v) for v in kv.get("v", "5.0:5.6").split(":"))
    m.c0, m.c1 = (float(v) for v in kv.get("gate", "5:6").split(":"))
    if "w" in kv:
        m.w0, m.w1 = (float(v) for v in kv["w"].split(":"))
    m.wk = float(kv.get("wk", 0.0))
    m.wc = float(kv.get("wc", 0.0))
    assert m.w0 < m.w1 and 0.0 <= m.a <= 10.0 and m.v0 < m.v1 and m.c0 < m.c1 and 0.0 <= m.wk <= 1.0
    assert m.wc == 0.0 or 30.0 <= m.wc <= 60.0
    sm = torch.jit.script(m)
    x = torch.randn(4, 360) * 0.1
    x[:, 0:18:3] = 7.0
    assert torch.allclose(sm(x), m(x), atol=1e-5)
    x[:, 0:18:3] = 4.0
    assert torch.allclose(sm(x), m.base(x), atol=1e-6)
    torch.jit.save(sm, sys.argv[3])
    print("saved", sys.argv[3], kv)
