"""Braking ramp (1 Dec; the team lead: "fix the pushes"). TEACHER / measurement tool around a policy jit, stateless.

Measured (tools/push_abs.py, the battery's brake_front case: dash at the top command, command 0 at 8 s, 250 N push from
the front at 8.3 s): the sprint rule teacher "rk" (wshow2 a=4 + rear knee +10 %, both only above 5 m/s) enters the stop
0.3 m/s faster than m14 (6.67 vs 6.37), both lock the wheels at once (wheel speed 37 -> 6 rad/s in 0.1 s), and after the
push the trunk pitches nose-up to 70 deg and falls (m14 on the same seed: 14 deg, recovered in 0.46 s).
This rule shows the policy a forward command that comes down gradually: when the asked forward command is below the
policy's own speed estimate vhat by more than D, the policy sees vhat - D instead (D in m/s; the policy then brakes,
the estimate falls, the seen command follows it down). Only while vhat > V0 (fading in to V1), so braking from low and
mid speed, turning, reverse and standing are untouched; only the forward component of the command is changed.
Usage: bramp.py <in_jit> <policy jit with the estimator> <out_jit> "d=2.0,v=4.5:5.0" """
import sys

import torch


class BRamp(torch.nn.Module):
    def __init__(self, base, est, sl, midx, msgn):
        super().__init__()
        self.base, self.est = base, est
        self.register_buffer("ev_slice", sl)
        self.register_buffer("ev_midx", midx)
        self.register_buffer("ev_msgn", msgn)
        self.d = 2.0
        self.v0, self.v1 = 4.5, 5.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.shape[-1] // 60
        xm = x.index_select(1, self.ev_midx) * self.ev_msgn
        vh = 0.5 * (self.est(x.index_select(1, self.ev_slice))[:, 0] + self.est(xm.index_select(1, self.ev_slice))[:, 0])
        s = ((vh - self.v0) / (self.v1 - self.v0)).clamp(0.0, 1.0).unsqueeze(1)
        c = x[:, 0:3 * h:3]                                          # forward command, all frames
        floor = (vh - self.d).unsqueeze(1)
        cn = c + s * (floor - c).clamp(min=0.0)                      # raised to vhat - D only where it is lower
        xn = torch.cat([torch.stack([cn, x[:, 1:3 * h:3], x[:, 2:3 * h:3]], dim=2).reshape(x.shape[0], 3 * h), x[:, 3 * h:]], dim=1)
        return self.base(xn)


if __name__ == "__main__":
    kv = dict(p.split("=", 1) for p in sys.argv[4].split(",") if p)
    eb = torch.jit.load(sys.argv[2], map_location="cpu")
    for _ in range(8):
        if hasattr(eb, "estimator"):
            break
        eb = eb.base
    sl = torch.cat([torch.arange(int(i), int(j)) for i, j in eb.slices])
    m = BRamp(torch.jit.load(sys.argv[1], map_location="cpu"), eb.estimator, sl, eb.mirror_obs_idx.clone().to(torch.long),
              eb.mirror_obs_sgn.clone().to(torch.float32))
    m.d = float(kv.get("d", 2.0))
    m.v0, m.v1 = (float(v) for v in kv.get("v", "4.5:5.0").split(":"))
    assert 0.3 <= m.d <= 7.0 and m.v0 < m.v1
    sm = torch.jit.script(m)
    x = torch.randn(4, 360) * 0.1
    assert torch.allclose(sm(x), m(x), atol=1e-5)
    torch.jit.save(sm, sys.argv[3])
    print("saved", sys.argv[3], kv)
