"""Launch boost (30 Nov evening, the team lead: "increase acceleration"). TEACHER / measurement tool around a policy jit,
stateless.

Measured (tools/launch_prof.py): from standing at the top command m5 / m8 take 1.3 s to 3 m/s (2.3 m/s2) and the wheel
motors are at >= 90 % of what they can give only 11-14 % of that time: the launch is soft by the policy's choice, not
by the motors. A larger "calm" margin (pwrap ga) buys only 0.1 s over 100 m.

Rule: while the wheels are slow and the forward command is high, every wheel's speed target is raised:
    target += B x clamp((W1 - mean wheel speed) / (W1 - W0), 0, 1)        (0.5 N m of wheel torque per rad/s)
  bf / br   boost of the front / rear wheels at standstill, rad/s
  w=W0:W1   full below W0 rad/s mean wheel speed, zero above W1 (default 10:25)
  gate=C0:C1  fades in with the newest forward command (default 5:6)
  q=Q0:Q1   fades OUT with the trunk shake (largest |roll rate| + |pitch rate| over the six frames, rad/s; default
            1.2:2.0; q=0:0 = no shake gate), so a hit on an obstacle does not start a boosted re-launch
  p=P0:P1   (30 Nov night) the boost acts only while the trunk is nose-up by P0..P1 deg (mean observed gravity), i.e.
            on a slope. On flat ground the boost makes the robot meet the first obstacle (4 m after the start) in
            its running gait: bars 12 of 18 and step 3 of 6 instead of 18 and 6.
The wheel is speed controlled, so a slipping wheel runs into its target and loses its torque by itself.
Usage: lboost.py <in_jit> <out_jit> "bf=2,br=4,w=10:25" """
import sys

import torch


class LBoost(torch.nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.register_buffer("b", torch.zeros(1, 16))
        self.w0, self.w1 = 10.0, 25.0
        self.c0, self.c1 = 5.0, 6.0
        self.q0, self.q1 = 1.2, 2.0
        self.q_on = True
        self.p0, self.p1 = 0.0, 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.base(x)
        h = x.shape[-1] // 60
        jv = h * 25 + 16 * (h - 1)
        dq = x[:, jv:jv + 16] / 0.05
        wv = (dq[:, 3] + dq[:, 7] + dq[:, 11] + dq[:, 15]) / 4.0
        g = ((self.w1 - wv) / (self.w1 - self.w0)).clamp(0.0, 1.0) * ((x[:, 3 * (h - 1)] - self.c0) / (self.c1 - self.c0)).clamp(0.0, 1.0)
        if self.q_on:
            av = x[:, 3 * h:6 * h] / 0.25
            qq = torch.amax(av[:, 0::3].abs() + av[:, 1::3].abs(), dim=1)
            g = g * ((self.q1 - qq) / (self.q1 - self.q0)).clamp(0.0, 1.0)
        if self.p1 > self.p0:                                          # p=P0:P1: only on an incline (nose up by P0..P1 deg)
            gx = x[:, 6 * h:9 * h:3].mean(dim=1)
            up = torch.rad2deg(torch.asin((-gx).clamp(-1.0, 1.0)))
            g = g * ((up - self.p0) / (self.p1 - self.p0)).clamp(0.0, 1.0)
        return a + g.unsqueeze(1) * self.b / 5.0                       # wheel action scale 5 rad/s per unit


if __name__ == "__main__":
    kv = dict(p.split("=", 1) for p in sys.argv[3].split(",") if p)
    m = LBoost(torch.jit.load(sys.argv[1], map_location="cpu"))
    b = torch.zeros(1, 16)
    b[0, 3] = b[0, 7] = float(kv.get("bf", 0.0))
    b[0, 11] = b[0, 15] = float(kv.get("br", 0.0))
    assert float(b.abs().max()) <= 30.0
    m.b = b
    m.w0, m.w1 = (float(v) for v in kv.get("w", "10:25").split(":"))
    m.c0, m.c1 = (float(v) for v in kv.get("gate", "5:6").split(":"))
    q0, q1 = (float(v) for v in kv.get("q", "1.2:2.0").split(":"))
    if q0 == 0.0 and q1 == 0.0:
        m.q_on = False
    else:
        m.q0, m.q1 = q0, q1
    if "p" in kv:
        m.p0, m.p1 = (float(v) for v in kv["p"].split(":"))
    assert m.w0 < m.w1 and m.c0 < m.c1
    sm = torch.jit.script(m)
    x = torch.randn(4, 360) * 0.1
    assert torch.allclose(sm(x), m(x), atol=1e-5)
    x[:, 15] = 3.0                                                     # below the command gate: unchanged
    assert bool((sm(x) == m.base(x)).all())
    torch.jit.save(sm, sys.argv[2])
    print("saved", sys.argv[2], kv)
