"""Hip preload cap (30 Nov, the team lead's friction 0.4 video: the feet spread out at the start). TEACHER / measurement tool
around a policy jit, stateless.

Cause measured on m5 and s3d (tools/mu_start.py): while standing the policy asks every hip 6-7 deg OUTWARD of where it
is and pushes with 4-4.6 N m. On the default floor (friction 0.8) the tyres hold and nothing shows; at 0.4 the wheels
slide sideways until the legs stand 4-7 deg out (track 395 -> 447 / 485 mm), and s3d's launch then throws the front
track to 655 mm.

Rule: while the wheels are slow, the hip target may be at most `cap` deg outward (hip angle 0 = legs straight down):
    target_out = min(policy's target_out, cap)        faded out as the mean |wheel speed| goes W0 -> W1 rad/s.
Inward targets are never touched.
k=K (added after the 0.2-1.0 sweep): the plain cap holds from friction 0.4 up, but at 0.2 the robot's own weight
pushes each leg out with ~5.5 N m at the hip and the tyre can resist only ~4.7, so the legs still slide (464 / 483 mm).
With k the limit follows the leg: limit = cap - K x (measured hip angle outward - cap) once the leg is outside the cap,
i.e. the hip pulls back with (1 + K) times its stiffness, and does nothing while the leg is where it should be (a
constant inward target of 5-7 deg also holds at 0.2 but narrows the rear track to 325-354 mm at walking speed).
y=Y0:Y1 (added 30 Nov evening): the rule fades OUT as the newest |yaw command| or 2 x |lateral command| goes Y0 -> Y1.
Without it the rule halves the turn on the spot (m8: yaw command 1.0 gives 0.46 rad/s, m5 0.96): the stepping turn
needs its outward hip targets (one front hip swings to +15 deg). The fade-out only applies at low forward commands
(full below |vx command| 1.5, none from 2.5: key yf=F0:F1), so a steering correction during a dash start cannot
switch the rule off.
Usage: hipcap.py <in_jit> <out_jit> "cap=1.0,w=10:20[,y=0.1:0.3]"   (cap in deg; w=0:0 = at every speed) """
import math
import sys

import torch


class HipCap(torch.nn.Module):
    def __init__(self, base, cap_deg: float, w0: float, w1: float, k: float = 0.0, y0: float = 0.0, y1: float = 0.0):
        super().__init__()
        self.base = base
        sgn = torch.zeros(1, 16)
        for j, s in ((0, 1.0), (4, -1.0), (8, 1.0), (12, -1.0)):      # + hip joint = outward on the left legs
            sgn[0, j] = s
        self.register_buffer("sgn", sgn)
        self.cap = math.radians(cap_deg) / 0.125                       # action units (hip scale 0.125 rad)
        self.w0, self.w1 = w0, w1
        self.k = k
        self.y0, self.y1 = y0, y1
        self.f0, self.f1 = 1.5, 2.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.base(x)
        h = x.shape[-1] // 60
        jv = h * 25 + 16 * (h - 1)
        dq = x[:, jv:jv + 16] / 0.05
        wv = (dq[:, 3].abs() + dq[:, 7].abs() + dq[:, 11].abs() + dq[:, 15].abs()) / 4.0
        g = torch.ones_like(wv)
        if self.w1 > self.w0:
            g = ((self.w1 - wv) / (self.w1 - self.w0)).clamp(0.0, 1.0)
        if self.y1 > self.y0:
            yc = torch.maximum(x[:, 3 * (h - 1) + 2].abs(), 2.0 * x[:, 3 * (h - 1) + 1].abs())
            slow = ((self.f1 - x[:, 3 * (h - 1)].abs()) / (self.f1 - self.f0)).clamp(0.0, 1.0)   # 1 at low forward commands
            g = g * (1.0 - slow * (1.0 - ((self.y1 - yc) / (self.y1 - self.y0)).clamp(0.0, 1.0)))
        out = a * self.sgn                                             # outward part of the four hip actions
        jp = h * 9 + 16 * (h - 1)
        qo = x[:, jp:jp + 16] * self.sgn / 0.125                       # measured hip angle outward, action units
        lim = self.cap - self.k * (qo - self.cap).clamp(min=0.0)
        exc = (out - lim).clamp(min=0.0) * self.sgn.abs()
        return a - g.unsqueeze(1) * exc * self.sgn


if __name__ == "__main__":
    kv = dict(p.split("=", 1) for p in sys.argv[3].split(",") if p)
    w0, w1 = (float(v) for v in kv.get("w", "10:20").split(":"))
    y0, y1 = (float(v) for v in kv.get("y", "0:0").split(":"))
    m = HipCap(torch.jit.load(sys.argv[1], map_location="cpu"), float(kv.get("cap", "1.0")), w0, w1, float(kv.get("k", "0")), y0, y1)
    m.f0, m.f1 = (float(v) for v in kv.get("yf", "1.5:2.5").split(":"))
    sm = torch.jit.script(m)
    x = torch.randn(4, 360) * 0.1
    assert torch.allclose(sm(x), m(x), atol=1e-5)
    y = sm(x) - m.base(x)
    assert float(y[:, [1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15]].abs().max()) == 0.0   # only the hips move
    torch.jit.save(sm, sys.argv[2])
    print("saved", sys.argv[2], kv)
