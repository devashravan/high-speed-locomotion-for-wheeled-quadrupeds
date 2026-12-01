"""Wheel-speed offset rule (1 Dec; football pitch). TEACHER / measurement tool around a policy jit, stateless.

Measured (tools/_fb_gate.py): on the football pitch m14 does start its running gait, but at reduced stride (thigh swing
6-7.5 deg instead of 10 deg) and it holds 3.5-3.8 m/s. Its wheels turn at 33.3 rad/s on average with dips to 29-30
(flat track: 36-37); the gait of this lineage is tied to the wheel speed (calm start: stride fades in between 30 and
36 rad/s, sprint rules from 34 rad/s), so on bumpy ground the stride stays half open and the robot settles there.
This rule shows the policy wheel speeds raised by A rad/s (every wheel, all six frames) while the forward command is
in the sprint gate and the mean wheel speed (newest frame) is above W0 (fading in to W1), fading out again between
mean wheel speed T0 and T1 so that the sprint itself (36-37 rad/s) is shown as it is.
Usage: wshow.py <in_jit> <out_jit> "a=3,w=26:30,t=35.5:37,gate=5:6" """
import sys

import torch


class WShow(torch.nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.a = 3.0
        self.w0, self.w1 = 26.0, 30.0
        self.t0, self.t1 = 35.5, 37.0
        self.c0, self.c1 = 5.0, 6.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.shape[-1] // 60
        jv = x[:, 25 * h:41 * h].reshape(x.shape[0], h, 16)            # joint velocities x 0.05, oldest frame first
        wm = jv[:, h - 1, 3::4].abs().mean(dim=1) / 0.05               # mean wheel speed, newest frame (rad/s)
        s = ((wm - self.w0) / (self.w1 - self.w0)).clamp(0.0, 1.0)
        s = s * (1.0 - ((wm - self.t0) / (self.t1 - self.t0)).clamp(0.0, 1.0))
        s = s * ((x[:, 3 * (h - 1)] - self.c0) / (self.c1 - self.c0)).clamp(0.0, 1.0)
        add = torch.zeros_like(jv)
        add[:, :, 3::4] = (self.a * 0.05) * s.view(-1, 1, 1)
        jn = (jv + add * torch.sign(jv + 1e-9)).reshape(x.shape[0], 16 * h)
        return self.base(torch.cat([x[:, :25 * h], jn, x[:, 41 * h:]], dim=1))


if __name__ == "__main__":
    kv = dict(p.split("=", 1) for p in sys.argv[3].split(",") if p)
    m = WShow(torch.jit.load(sys.argv[1], map_location="cpu"))
    m.a = float(kv.get("a", 3.0))
    m.w0, m.w1 = (float(v) for v in kv.get("w", "26:30").split(":"))
    m.t0, m.t1 = (float(v) for v in kv.get("t", "35.5:37").split(":"))
    m.c0, m.c1 = (float(v) for v in kv.get("gate", "5:6").split(":"))
    assert 0.0 <= m.a <= 8.0 and m.w0 < m.w1 and m.t0 < m.t1 and m.c0 < m.c1
    sm = torch.jit.script(m)
    x = torch.randn(4, 360) * 0.1
    x[:, 0:18:3] = 7.0
    assert torch.allclose(sm(x), m(x), atol=1e-5)
    x[:, 0:18:3] = 4.0                                             # below the command gate: unchanged
    assert torch.allclose(sm(x), m.base(x), atol=1e-6)
    torch.jit.save(sm, sys.argv[2])
    print("saved", sys.argv[2], kv)
