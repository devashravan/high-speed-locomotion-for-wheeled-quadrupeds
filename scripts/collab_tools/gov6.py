"""Motor-limit governor (30 Nov, the team lead: "fix the knee 51 % and the wheel 40.5 while you add speed"). A TEACHER /
measurement tool around any policy jit (also around a pwrap.py output): stateless, a function of the 360 inputs only.

Why (tools/knee_prof2.py on m5): the rear knee is asked for >= 95 % of its limit 51 % of the sprint, and 28 of those
points are the swing FOLD: the policy puts the knee target ~1.1 rad ahead of the joint, the motor rides the falling
part of its torque-speed curve at 11.4 rad/s (limit ~11 N m) while the PD asks for 20-35 N m. Another 16 points are
the knee above its no-load speed (12.2 rad/s) after push-off, where the limit is zero and any request counts.

  kr=G kf=G   rear / front KNEE request governor. At every policy step the PD request of the knee
                  r = kp (target - q) - kd dq          (kp 40, kd 1; q, dq = newest observed joint angle / speed)
              is computed from the policy's own target; a request that pushes WITH the motion (motoring) is cut to
                  G x limit(|dq| + km),   limit(w) = 2 min(38.71, 53.34 - 0.9759 (2w) - 0.04997 (2w)^2)  (>= 0)
              and the target is moved to the angle that gives exactly that request. Within the 20 ms step the joint
              runs towards the target, so the request only falls. Requests against the motion are left alone.
  km=M        speed margin, rad/s (default 0.3; joint-speed noise is +-0.5 rad/s)
  ka=1        FOLD ASSIST (the policy's own target follows its last action with a gain of ~0.35-0.55, so a plain cap
              makes it ask for less and less: m5 lost 0.4 m/s). While a governed knee is flexing faster than
              kv=V0:V1 rad/s (default 5:8) and the policy's target is still more than kd=D0:D1 rad (default
              0.10:0.25) beyond the joint in the flexing direction, the request is set TO the cap (not only cut to
              it): the knee folds on the largest request the motor can answer, as it does now on the saturated one.
  kq=Q0:Q1    the fold assist fades out as the knee ANGLE (absolute, rad; straight stop -0.86, m5 folds to -1.88)
              goes from Q0 to Q1, e.g. -1.60:-1.75 (first test without it: the assist kept folding to -2.2 and the
              whole leg cycle moved to a tucked range, 5.5 m/s). Default off.
  kx=flex|ext the cap acts only while the knee is FLEXING (the swing fold) / only while it is EXTENDING
              (default both). Attribution test: which side costs the speed.
  kb=1        also cut BRAKING requests to G x limit(|dq| + km) - 0.8 |dq| (they grow by 0.8 |dq| N m in a step)
  wf=F0:F1 wr=F0:F1   front / rear wheel: no positive torque request above F1 rad/s, faded in from F0 (as pwrap wcap)
  gate=C0:C1  everything fades in with the newest forward command (default 5:6);  wg=W0:W1 and with the mean newest
              wheel speed (default 30:36). gate=0:0 = always on.
Usage: gov6.py <in_jit> <out_jit> "k=v,k=v,..."       e.g. "kr=0.9,km=0.3" """
import sys

import torch

SCALE = [0.125, 0.25, 0.25, 5.0] * 4


class Gov6(torch.nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.register_buffer("s", torch.tensor(SCALE).unsqueeze(0))
        self.register_buffer("kg", torch.zeros(1, 16))        # governor factor per output (knees only)
        self.register_buffer("kmask", torch.zeros(1, 16))
        self.register_buffer("wc0", torch.zeros(1, 16))
        self.register_buffer("wc1", torch.full((1, 16), 40.0))
        self.register_buffer("wmask", torch.zeros(1, 16))
        self.km = 0.3
        self.kb = False
        self.ka = False
        self.av0, self.av1 = 5.0, 8.0
        self.ad0, self.ad1 = 0.10, 0.25
        self.aq_on = False
        self.kx = 0                                            # 0 both, 1 flexion only, 2 extension only
        self.aq0, self.aq1 = -1.60, -1.75
        self.register_buffer("qdef", torch.tensor([0.0, 0.65, -1.44, 0.0, 0.0, 0.65, -1.44, 0.0,
                                                   0.0, 0.87, -1.37528, 0.0, 0.0, 0.87, -1.37528, 0.0]).unsqueeze(0))
        self.c0, self.c1 = 5.0, 6.0
        self.w0, self.w1 = 30.0, 36.0
        self.gate_on = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.base(x)
        h = x.shape[-1] // 60
        jp = h * 9 + 16 * (h - 1)
        jv = h * 25 + 16 * (h - 1)
        q = x[:, jp:jp + 16]                                    # joint angle minus default, rad (wheels zeroed)
        dq = x[:, jv:jv + 16] / 0.05                            # joint speed, rad/s
        res = a
        # ---- knee request governor
        r = 40.0 * (a * self.s - q) - dq
        wm = 2.0 * (dq.abs() + self.km)
        lim = 2.0 * torch.clamp(torch.clamp(53.34 - 0.9759 * wm - 0.04997 * wm * wm, max=38.71), min=0.0)
        cap = self.kg * lim
        mot = ((r * dq) > 0.0).to(a.dtype)
        if self.kx == 1:
            mot = mot * (dq < 0.0).to(a.dtype)
        if self.kx == 2:
            mot = mot * (dq > 0.0).to(a.dtype)
        rc = torch.max(torch.min(r, cap), -cap)
        rn = r + mot * (rc - r)
        if self.kb:
            capb = (cap - 0.8 * dq.abs()).clamp(min=0.0)
            rb = torch.max(torch.min(r, capb), -capb)
            rn = rn + (1.0 - mot) * (rb - r)
        if self.ka:
            flex = ((-dq - self.av0) / (self.av1 - self.av0)).clamp(0.0, 1.0)
            want = ((q - a * self.s - self.ad0) / (self.ad1 - self.ad0)).clamp(0.0, 1.0)
            ride = flex * want
            if self.aq_on:
                ride = ride * ((q + self.qdef - self.aq1) / (self.aq0 - self.aq1)).clamp(0.0, 1.0)
            rn = rn + ride * (-cap - rn)
        an = (q + (rn + dq) / 40.0) / self.s
        res = res + self.kmask * (an - res)
        # ---- wheel cap (velocity joints: torque request = 0.5 (target - speed))
        hi = torch.clamp(14.0 * (1.0 - dq / 45.0), min=0.0, max=14.0)
        gg = ((self.wc1 - dq.abs()) / (self.wc1 - self.wc0 + 1e-6)).clamp(0.0, 1.0)
        whi = (hi * gg / 0.5 + dq) / self.s
        res = res + self.wmask * (torch.min(res, whi) - res)
        if self.gate_on:
            cx = x[:, 3 * (h - 1)]
            wv = (dq[:, 3] + dq[:, 7] + dq[:, 11] + dq[:, 15]) / 4.0
            g = ((cx - self.c0) / (self.c1 - self.c0)).clamp(0.0, 1.0) * ((wv - self.w0) / (self.w1 - self.w0)).clamp(0.0, 1.0)
            res = a + g.unsqueeze(1) * (res - a)
        return res


if __name__ == "__main__":
    m = Gov6(torch.jit.load(sys.argv[1], map_location="cpu"))
    kv = dict(p.split("=", 1) for p in sys.argv[3].split(",") if p) if len(sys.argv) > 3 else {}
    known = {"kr", "kf", "km", "kb", "ka", "kv", "kd", "kq", "kx", "wf", "wr", "gate", "wg"}
    assert set(kv) <= known, set(kv) - known
    kg, kmask = torch.zeros(1, 16), torch.zeros(1, 16)
    for key, cols in (("kf", (2, 6)), ("kr", (10, 14))):
        g = float(kv.get(key, 0.0))
        assert 0.0 <= g <= 1.0
        if g > 0.0:
            for j in cols:
                kg[0, j], kmask[0, j] = g, 1.0
    m.kg, m.kmask = kg, kmask
    m.km = float(kv.get("km", 0.3))
    assert 0.0 <= m.km <= 2.0
    m.kb = kv.get("kb", "0") == "1"
    m.ka = kv.get("ka", "0") == "1"
    if "kv" in kv:
        m.av0, m.av1 = (float(v) for v in kv["kv"].split(":"))
        assert 0.0 <= m.av0 < m.av1 <= 12.0
    m.kx = {"both": 0, "flex": 1, "ext": 2}[kv.get("kx", "both")]
    if "kq" in kv:
        m.aq0, m.aq1 = (float(v) for v in kv["kq"].split(":"))
        assert -2.6 <= m.aq1 < m.aq0 <= -0.9
        m.aq_on = True
    if "kd" in kv:
        m.ad0, m.ad1 = (float(v) for v in kv["kd"].split(":"))
        assert 0.0 <= m.ad0 < m.ad1 <= 1.0
    w0, w1, wmask = torch.zeros(1, 16), torch.full((1, 16), 40.0), torch.zeros(1, 16)
    for key, cols in (("wf", (3, 7)), ("wr", (11, 15))):
        if key in kv:
            f0, f1 = (float(v) for v in kv[key].split(":"))
            assert 30.0 <= f0 < f1 <= 45.0
            for j in cols:
                w0[0, j], w1[0, j], wmask[0, j] = f0, f1, 1.0
    m.wc0, m.wc1, m.wmask = w0, w1, wmask
    if "gate" in kv:
        c0, c1 = (float(v) for v in kv["gate"].split(":"))
        if c0 == 0.0 and c1 == 0.0:
            m.gate_on = False
        else:
            assert 0.0 <= c0 < c1 <= 8.0
            m.c0, m.c1 = c0, c1
    if "wg" in kv:
        a0, a1 = (float(v) for v in kv["wg"].split(":"))
        assert 0.0 <= a0 < a1 <= 45.0
        m.w0, m.w1 = a0, a1
    xs = [torch.zeros(1, 360), torch.randn(3, 360)]
    if not (kmask.any() or wmask.any()):
        for xx in xs:
            assert torch.allclose(m(xx), m.base(xx))
    sm = torch.jit.script(m)
    for xx in xs:
        assert torch.allclose(sm(xx), m(xx), atol=1e-5)
    torch.jit.save(sm, sys.argv[2])
    print("saved", sys.argv[2], kv)
