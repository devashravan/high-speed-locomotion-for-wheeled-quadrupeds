"""Frame-shift teacher probe (1 Dec, team lead: "lift its feet slightly more ... a middle ground", full-vector tracking).
TEACHER / measurement tool around a policy jit, stateless (a function of the 360 inputs only).

Idea. Below the wheel ceiling the base policy answers "forward + yaw" and "forward + sideways" by rolling and dragging
the tyres (m13 at (3, 0, 0.5): 2.64 m/s, 0.29 rad/s, no wheel ever lifts; at (3, 0.5, 0): 0.07 m/s sideways), but on
the spot it has both skills: the stepping turn (0.90 of a 1.0 command) and the side step (0.97 of 1.0).
A wheeled robot on flat ground is the same machine in a frame that moves forward with it, if every wheel turns faster
by v / R. So:
    the base is shown the command with the forward part REMOVED  (cx_shown = cx - b x s,  s = clamp(cx, 0, VMAX))
    its wheel-speed inputs and its last wheel actions are shown with the shift taken out (it believes it stands)
    the wheel targets it returns get the shift added back       (wheel action += b x s / R / 5)
and it steps on the spot while the wheels carry the trunk forward.
    b = clamp((yc - Y0) / (Y1 - Y0)) x clamp((cx - X0) / (X1 - X0)) x clamp((X3 - cx) / (X3 - X2)),
    yc = max(|yaw command|, 2 x |lateral command|)             per frame, from that frame's own command
With no yaw / lateral command, at low forward commands and above the wheel ceiling the output is the base's exactly.
Launch limiter: the shift that is added to the action is at most ACC rad/s above the measured mean wheel speed
(0.5 N m s/rad wheel gain: 3.5 rad/s = 1.75 N m per wheel = about 3.5 m/s2), and the input repair uses
min(shift, measured mean wheel speed), so the base does not see wheels that are still spinning up as running backwards.
dw=K: adds the turn's own left / right wheel-speed difference (-K x yaw command x y_wheel / R) to the wheel targets.

FIRST VERSION FAILED (G1, tools/vec_scan_G1.txt): yaw and sideways came out exact (0.52 of 0.5, 1.01 of 1.0, 0.50 of
0.5) but the trunk did not follow the forward command (3 -> -0.13 with a sideways command, 1.5 with yaw): the base
holds its own place, so it took the added wheel speed out again.
cres=C (> 0) = SELF-CARRIED FRAME: the frame speed is the MEASURED mean wheel speed (taken out of the wheel inputs and
added back to the wheel targets, so the base always believes its wheels stand on average), and the base is shown the
forward command that is still missing, gr x (cx - R x mean wheel speed) limited to +-C m/s. Its own creep then speeds
the frame up until the real forward speed is the commanded one (an integrator: no steady forward error).
kb=K: bank. All four hip targets -K x atan(v x w / g) (v = measured rolling speed, w = measured yaw rate): the feet go
to the outside of the turn; taken out of the hip inputs and last hip actions again (the base believes its legs are
straight). Without it the turns slide outward (G3: (3, 0, 0.5) -> vy -0.30).
Usage: gshift.py <in_jit> <out_jit> "y=0.1:0.3,x=0.3:0.8,xo=3.0:3.6,vmax=3.1,cres=0.4,gr=1.0,dw=0,kb=1" """
import sys

import torch

R_WHEEL = 0.086
HALF_TRACK = 0.1975


class GShift(torch.nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.y0, self.y1 = 0.1, 0.3
        self.x0, self.x1 = 0.3, 0.8
        self.x2, self.x3 = 3.0, 3.6
        self.vmax = 3.1
        self.acc = 3.5
        self.dw = 0.0
        self.cres = 0.0
        self.gr = 1.0
        self.rw = R_WHEEL
        self.ht = HALF_TRACK
        ysgn = torch.zeros(1, 16)
        for j, s in ((3, 1.0), (7, -1.0), (11, 1.0), (15, -1.0)):      # left wheels at +y
            ysgn[0, j] = s
        self.register_buffer("ysgn", ysgn)
        wmask = torch.zeros(1, 1, 16)
        wmask[0, 0, 3::4] = 1.0
        self.register_buffer("wmask", wmask)
        hmask = torch.zeros(1, 1, 16)
        hmask[0, 0, 0::4] = 1.0
        self.register_buffer("hmask", hmask)
        self.kb = 0.0
        self.kcw, self.kcy = 1.0, 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.shape[0]
        h = x.shape[-1] // 60
        cmd = x[:, 0:3 * h].reshape(n, h, 3)
        cx, cy, cw = cmd[:, :, 0], cmd[:, :, 1], cmd[:, :, 2]
        yc = torch.maximum(cw.abs(), 2.0 * cy.abs())
        b = ((yc - self.y0) / (self.y1 - self.y0)).clamp(0.0, 1.0) * ((cx - self.x0) / (self.x1 - self.x0)).clamp(0.0, 1.0) \
            * ((self.x3 - cx) / (self.x3 - self.x2)).clamp(0.0, 1.0)
        jv = x[:, 25 * h:41 * h].reshape(n, h, 16)
        wm = (jv[:, :, 3] + jv[:, :, 7] + jv[:, :, 11] + jv[:, :, 15]) / (4.0 * 0.05)   # measured mean wheel speed, rad/s
        if self.cres > 0.0:
            # self-carried frame: the frame speed IS the measured mean wheel speed; the base is shown the small forward
            # command that is still missing, so it speeds the frame up (or slows it) with its own creep behaviour
            ffa = b * wm.clamp(0.0, self.vmax / self.rw)
            rep = ffa
            res = (self.gr * (cx - self.rw * wm)).clamp(-self.cres, self.cres)
            cxs = (1.0 - b) * cx + b * res
        else:
            s = b * cx.clamp(0.0, self.vmax)                             # (n, h) forward speed carried by the shift, m/s
            ffw = s / self.rw                                            # rad/s
            rep = torch.minimum(ffw, wm.clamp(min=0.0))                  # what the base is not shown
            ffa = torch.minimum(ffw, wm.clamp(min=0.0) + self.acc)       # what is added to the wheel targets
            cxs = cx - s
        act = ffa.unsqueeze(2) / 5.0 * self.wmask                         # (n, h, 16) what the rule adds to the action, per frame
        if self.dw != 0.0:
            act = act - self.dw * (b * cw).unsqueeze(2) * self.ht / self.rw / 5.0 * self.ysgn.unsqueeze(0)
        jp = x[:, 9 * h:25 * h].reshape(n, h, 16)
        if self.kb != 0.0:
            # bank: feet to the outside of the turn so that the legs line up with gravity + centrifugal force
            # (v = the measured rolling speed, w = the measured yaw rate, never beyond the command and never against it)
            wmeas = x[:, 3 * h:6 * h].reshape(n, h, 3)[:, :, 2] / 0.25
            wb = torch.sign(cw) * torch.minimum((wmeas * torch.sign(cw)).clamp(min=0.0), cw.abs())
            hip = (-self.kb * b * torch.atan(self.rw * wm.clamp(min=0.0) * wb / 9.81)).unsqueeze(2) * self.hmask   # rad
            act = act + hip / 0.125
            jp = jp - hip
        act_prev = torch.cat([act[:, :1], act[:, :-1]], dim=1)           # the rule's part of each frame's "last action"
        # carried, the base turns / side-steps 10-25 % more than on the spot: it is shown that much less
        cmd_s = torch.stack([cxs, cy * (1.0 - b * (1.0 - self.kcy)), cw * (1.0 - b * (1.0 - self.kcw))], dim=2).reshape(n, 3 * h)
        jv_s = (jv - rep.unsqueeze(2) * 0.05 * self.wmask).reshape(n, 16 * h)
        la = x[:, 41 * h:57 * h].reshape(n, h, 16)
        la_s = (la - act_prev).reshape(n, 16 * h)
        xs = torch.cat([cmd_s, x[:, 3 * h:9 * h], jp.reshape(n, 16 * h), jv_s, la_s, x[:, 57 * h:]], dim=1)
        return self.base(xs) + act[:, h - 1]


if __name__ == "__main__":
    kv = dict(p.split("=", 1) for p in sys.argv[3].split(",") if p)
    m = GShift(torch.jit.load(sys.argv[1], map_location="cpu"))
    m.y0, m.y1 = (float(v) for v in kv.get("y", "0.1:0.3").split(":"))
    m.x0, m.x1 = (float(v) for v in kv.get("x", "0.3:0.8").split(":"))
    m.x2, m.x3 = (float(v) for v in kv.get("xo", "3.0:3.6").split(":"))
    m.vmax = float(kv.get("vmax", 3.1))
    m.acc = float(kv.get("acc", 3.5))
    m.dw = float(kv.get("dw", 0.0))
    m.cres = float(kv.get("cres", 0.0))
    m.gr = float(kv.get("gr", 1.0))
    m.kb = float(kv.get("kb", 0.0))
    m.kcw = float(kv.get("kcw", 1.0))
    m.kcy = float(kv.get("kcy", 1.0))
    sm = torch.jit.script(m)
    x = torch.randn(6, 360) * 0.1
    x[:, 0:18:3] = torch.tensor([0.0, 2.0, 5.0, 7.0, -1.0, 2.0]).unsqueeze(1)
    x[:, 1:18:3] = 0.0
    x[:, 2:18:3] = 0.0
    assert torch.allclose(sm(x), m.base(x), atol=1e-6)                   # no yaw / lateral command: the base exactly
    x[:, 2:18:3] = 0.5
    assert torch.allclose(sm(x[[0, 2, 3, 4]]), m.base(x[[0, 2, 3, 4]]), atol=1e-6)   # standing, fast, reverse: the base exactly
    assert not torch.allclose(sm(x[[1]]), m.base(x[[1]]), atol=1e-3)
    torch.jit.save(sm, sys.argv[2])
    print("saved", sys.argv[2], kv)
