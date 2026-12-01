"""Banked-turn teacher probe for the trot (1 Dec, team lead: turn with the normal dash gait, feet lifting a bit more than
m13's turn, not a teammate's flying trot). TEACHER / measurement tool around a policy jit, stateless.

m13 at (5, 0, 0.5) leaves its trot (4.02 m/s, 0.36 rad/s, rear wheels mostly on the ground and dragged); its straight
trot at 5 m/s lifts 60 / 40 mm and holds 4.96. The rule keeps the straight trot and turns the frame it runs in:
  hide    the base is shown the yaw command x (1 - g x KH)              g = clamp((cx - C0) / (C1 - C0)), per frame
  gyro    its yaw-rate input is shown minus KS x target                  target = g x sign(cw) x min(|cw|, A / vx)
          (so it holds "no yaw" at the target yaw rate with its own heading reflex)
  wheels  left / right wheel targets -+ KW x target x 0.1975 / R         (the turn's own wheel-speed difference),
          taken out of the wheel-speed inputs and the last wheel actions again
  bank    all four hip targets -KB x atan(v x w / g): the feet go to the outside of the turn so that the legs line up
          with gravity + centrifugal force (v = 0.97 x forward command; w = the MEASURED yaw rate with bm=1, else the
          target); taken out of the hip inputs and the last hip actions again, so the base believes its legs are straight
  yaw     front hips -KY x (target - measured yaw rate), rear hips +KY x (...): a yaw moment while the turn builds up
A (m/s2) caps the lateral acceleration v x w that is asked for.
cc0 / cc1 / w0 / w1: the forward command shown to the base is at most CC0 -> CC1 as the yaw command goes W0 -> W1.
y=Y0:Y1: the whole rule fades in with the size of the yaw command (|cw| Y0 -> Y1), so the small steering corrections of
a dash (line driver: peaks 0.13-0.17 rad/s) stay those of the base.
  stride  thigh and knee targets of the left legs -KT x target x joint speed, right legs + (less damping = longer
          sweep on the outside of the turn)
  posture m13's own way of yawing inside the trot (measured at yaw commands 0.1 / 0.2, tools: per-joint action means):
          inner front leg back and shorter, outer front leg forward and longer, rear knees likewise; KP x target x
          (front thigh +-2.3, front knee -+2.0, rear knee -+1.0 action units per rad/s), taken out of the inputs again
  slant   SL: each hip target follows its own hub's fore-aft position (from the thigh / knee angles, + TL s of its
          speed as lead): hub sideways = SL x ry x (x_hub - x_mid) / D, D = 0.97 cx - 3.1 (the stance sweep speed),
          ry = g x (HY x lateral command + KC x v x target yaw); taken out of the hip inputs again. HY also hides
          that share of the lateral command from the base. KC cancels the outward slide of a turn.
  ksy     the base is shown an extra SIDEWAYS command KSY x v x target yaw (towards the inside of the turn): for a base
          that can travel sideways inside the trot (tools/deltalat.py) this cancels the outward slide of the turn
Usage: bturn.py <in_jit> <out_jit> "c=3.6:4.2,kh=1,ks=1,kw=1,kb=1,bm=1,ky=0,kt=0,kp=0,sl=0,tl=0,hy=0,kc=0,ksy=0,a=3.0" """
import sys

import torch


class BTurn(torch.nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.c0, self.c1 = 3.6, 4.2
        self.kh, self.ks, self.kw, self.kb, self.ky = 1.0, 1.0, 1.0, 1.0, 0.0
        self.bm = 1.0
        self.a = 3.0
        self.rw = 0.086
        self.ht = 0.1975
        ysgn = torch.zeros(1, 1, 16)
        for j, s in ((3, 1.0), (7, -1.0), (11, 1.0), (15, -1.0)):      # left wheels at +y
            ysgn[0, 0, j] = s
        self.register_buffer("ysgn", ysgn)
        hmask = torch.zeros(1, 1, 16)
        hmask[0, 0, 0::4] = 1.0
        self.register_buffer("hmask", hmask)
        fr = torch.zeros(1, 1, 16)
        fr[0, 0, 0], fr[0, 0, 4], fr[0, 0, 8], fr[0, 0, 12] = -1.0, -1.0, 1.0, 1.0   # front hips -, rear hips +
        self.register_buffer("fr", fr)
        side = torch.zeros(1, 1, 16)
        for leg, sg in ((0, 1.0), (1, -1.0), (2, 1.0), (3, -1.0)):       # left legs +1 (inner in a left turn)
            side[0, 0, 4 * leg + 1] = sg
            side[0, 0, 4 * leg + 2] = sg
        self.register_buffer("side", side)
        self.kt = 0.0
        self.kp = 0.0
        self.ksy = 0.0
        self.y0, self.y1 = 0.0, 0.0
        self.ge = 0.0
        self.cc0, self.cc1, self.w0, self.w1 = 100.0, 100.0, 0.2, 0.45
        self.sl, self.tl, self.hy, self.kc, self.hmax = 0.0, 0.0, 0.0, 0.0, 0.35
        self.register_buffer("dth", torch.tensor([0.65, 0.65, 0.87, 0.87]).reshape(1, 1, 4))
        self.register_buffer("dkn", torch.tensor([-1.44, -1.44, -1.37528, -1.37528]).reshape(1, 1, 4))
        self.register_buffer("xmid", torch.tensor([-0.04, -0.04, -0.105, -0.105]).reshape(1, 1, 4))
        post = torch.zeros(1, 1, 16)                                     # action units per rad/s of yaw (left turn +)
        post[0, 0, 1], post[0, 0, 2] = 2.3, -2.0                         # FL thigh, knee (inner leg back and shorter)
        post[0, 0, 5], post[0, 0, 6] = -2.3, 2.0                         # FR
        post[0, 0, 10], post[0, 0, 14] = -1.0, 1.0                       # RL / RR knee
        self.register_buffer("post", post)
        scl = torch.tensor([0.125, 0.25, 0.25, 0.0] * 4).reshape(1, 1, 16)
        self.register_buffer("scl", scl)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.shape[0]
        h = x.shape[-1] // 60
        cmd = x[:, 0:3 * h].reshape(n, h, 3)
        cx, cy, cw = cmd[:, :, 0], cmd[:, :, 1], cmd[:, :, 2]
        g = ((cx - self.c0) / (self.c1 - self.c0)).clamp(0.0, 1.0)
        if self.y1 > self.y0:
            g = g * ((cw.abs() - self.y0) / (self.y1 - self.y0)).clamp(0.0, 1.0)
        # forward cap inside a hard turn: the sprint gait cannot turn (X4: (6.5, 0, 0.5) -> 3.44 m/s, 0.58 rad/s), the
        # 5 m/s trot can (4.24, 0.52); so the base is shown at most CC1 m/s once the yaw command reaches W1
        cxs = torch.minimum(cx, self.cc0 - (self.cc0 - self.cc1) * g * ((cw.abs() - self.w0) / (self.w1 - self.w0)).clamp(0.0, 1.0))
        v = 0.97 * cxs.clamp(min=1.0)
        wt = g * torch.sign(cw) * torch.minimum(cw.abs(), self.a / v)    # (n, h) target yaw rate of the frame
        gy = x[:, 3 * h:6 * h].reshape(n, h, 3)
        wmeas = gy[:, :, 2] / 0.25                                       # measured yaw rate, rad/s
        wb = self.bm * wmeas + (1.0 - self.bm) * wt
        wb = torch.sign(wt) * torch.minimum((wb * torch.sign(wt)).clamp(min=0.0), wt.abs())   # never bank against / beyond the target
        bank = -self.kb * torch.atan(v * wb / 9.81)                      # (n, h) hip angle offset, rad
        yawp = self.ky * (wt - wmeas) * (wt.abs() > 1e-4).to(x.dtype)    # (n, h)
        hip = bank.unsqueeze(2) * self.hmask + yawp.unsqueeze(2) * self.fr           # (n, h, 16) rad
        dwh = -self.kw * wt.unsqueeze(2) * self.ht / self.rw * self.ysgn             # (n, h, 16) rad/s
        act = hip / 0.125 + dwh / 5.0                                    # what the rule adds to the action, per frame
        pos = self.kp * wt.unsqueeze(2) * self.post                      # (n, h, 16) action units: m13's own small-yaw posture, scaled
        act = act + pos
        jv = x[:, 25 * h:41 * h].reshape(n, h, 16)
        jp = x[:, 9 * h:25 * h].reshape(n, h, 16)
        if self.sl != 0.0:
            # slanted stance: each hub moves sideways in proportion to its own fore-aft position, so the trunk travels
            # sideways over the planted wheels (ry m/s) while the foot sweeps back at D m/s
            th = jp[:, :, 1::4] + self.dth
            kn = jp[:, :, 2::4] + self.dkn
            c1, c12 = torch.cos(th), torch.cos(th + kn)
            xr = -0.25 * torch.sin(th) - 0.2209 * torch.sin(th + kn)
            zr = -0.25 * c1 - 0.2209 * c12
            xd = -(0.25 * c1 + 0.2209 * c12) * jv[:, :, 1::4] / 0.05 - 0.2209 * c12 * jv[:, :, 2::4] / 0.05
            xi = (xr - self.xmid + self.tl * xd).clamp(-0.12, 0.12)
            dsw = (0.97 * cx - 3.1).clamp(min=0.8)
            ry = g * (self.hy * cy + self.kc * v * wt)
            dhip = ((self.sl * ry / dsw).unsqueeze(2) * xi / (-zr).clamp(min=0.28)).clamp(-self.hmax, self.hmax)
            slant = torch.zeros_like(jp)
            slant[:, :, 0::4] = dhip
            hip = hip + slant
            act = act + slant / 0.125

            # stride difference: the outer legs sweep with less damping, the inner legs with more (thigh and knee targets
            # +- KT x target x measured joint speed); not taken out of the inputs
            act = act - self.kt * wt.unsqueeze(2) * (jv / 0.05) * self.side
        act_prev = torch.cat([act[:, :1], act[:, :-1]], dim=1)
        cmd_s = torch.stack([cxs, cy * (1.0 - g * self.hy) + self.ksy * v * wt, cw * (1.0 - g * self.kh)], dim=2).reshape(n, 3 * h)
        sh = wt
        if self.ge > 0.0:
            # the base is shown at most GE rad/s of yaw-rate error (a step in the yaw command made it react to the whole
            # target at once: 13-17 deg roll in the first 0.1 s)
            sh = wmeas + (wt - wmeas).clamp(-self.ge, self.ge)
            sh = torch.where(wt.abs() > 1e-6, sh, torch.zeros_like(sh))
        gy_s = torch.stack([gy[:, :, 0], gy[:, :, 1], gy[:, :, 2] - 0.25 * self.ks * sh], dim=2).reshape(n, 3 * h)
        la = x[:, 41 * h:57 * h].reshape(n, h, 16)
        jp_s = (jp - hip - pos * self.scl).reshape(n, 16 * h)
        jv_s = (jv - 0.05 * dwh).reshape(n, 16 * h)
        la_s = (la - act_prev).reshape(n, 16 * h)
        xs = torch.cat([cmd_s, gy_s, x[:, 6 * h:9 * h], jp_s, jv_s, la_s, x[:, 57 * h:]], dim=1)
        return self.base(xs) + act[:, h - 1]


if __name__ == "__main__":
    kv = dict(p.split("=", 1) for p in sys.argv[3].split(",") if p)
    m = BTurn(torch.jit.load(sys.argv[1], map_location="cpu"))
    m.c0, m.c1 = (float(v) for v in kv.get("c", "3.6:4.2").split(":"))
    m.y0, m.y1 = (float(v) for v in kv.get("y", "0:0").split(":"))
    for k in ("kh", "ks", "kw", "kb", "ky", "bm", "a", "kt", "kp", "sl", "tl", "hy", "kc", "hmax", "ksy", "cc0", "cc1", "w0", "w1", "ge"):
        if k in kv:
            setattr(m, k, float(kv[k]))
    sm = torch.jit.script(m)
    x = torch.randn(5, 360) * 0.1
    x[:, 0:18:3] = torch.tensor([0.0, 2.0, 5.0, 7.0, 3.0]).unsqueeze(1)
    x[:, 2:18:3] = 0.0
    x[:, 1:18:3] = 0.0
    assert torch.allclose(sm(x), m.base(x), atol=1e-6)                   # no yaw / lateral command: the base exactly
    x[:, 2:18:3] = 0.5
    assert torch.allclose(sm(x[[0, 1, 4]]), m.base(x[[0, 1, 4]]), atol=1e-6)         # below C0: the base exactly
    torch.jit.save(sm, sys.argv[2])
    print("saved", sys.argv[2], kv)
