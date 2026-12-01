"""Hidden knee-request governor (30 Nov, second design; gov6.py = the first tries). TEACHER / measurement tool around
any policy jit, stateless (a function of the 360 inputs only).

Facts behind it (laptop, m5 @2420, physics-rate logs):
  * rear knee asked for >= 95 % of its limit 51 % of the sprint = 28 points swing fold on the falling torque curve
    (target ~1.1 rad ahead, knee at 11.4 rad/s, limit ~11 N m) + 16 points knee above no-load after push-off + 7.
  * gov6 (cut the knee target so that the request stays inside the curve): 51 -> 21-27 % but -0.3 to -0.45 m/s. The
    policy's knee output follows ITS OWN LAST ACTION with a gain of 0.35 (newest frame) to 0.55 (all frames): once the
    issued target is pulled back it asks for less and less (lead 1.1 -> 0.5 rad, a third of the allowed torque).
  * the same frozen policy with a knee MOTOR that is 5 / 10 % slower than the organiser's curve loses only
    0.10 / 0.16 m/s: it tolerates a slower fold as long as its own targets look the same to it.
So: govern the issued target, and show the policy the last actions it WOULD have issued.

  kr=G kf=G   rear / front knee: the PD request r = 40 (target - q) - dq that pushes WITH the motion is squashed to
                  r_out = cap * y(|r| / cap),  cap = G * limit(|dq| + km),
                  y(x) = x for x <= x0, x0 + (1 - x0)(1 - exp(-(x - x0) / (1 - x0))) above   (-> 1, strictly rising)
              and the target moved to the angle that gives r_out. limit(w) = organiser's knee curve, zero at 12.2.
  km=M        speed margin rad/s (default 0.2);   ks=X0  (default 0.6)
  kx=flex|ext only while the knee flexes / extends (default both)
  kh=1        HIDE: before the base policy runs, the last-action entries of the governed knees in the five newest
              history frames are replaced by the raw action recovered by inverting y with that step's own q, dq
              (they are in the history), so the base policy sees its own ungoverned outputs. kh=0 = plain squash.
  wf=F0:F1    FRONT wheels only: no positive torque request above F1 rad/s, faded in from F0 (pwrap's wcap acts on all
              four; the rear wheels stay under 39.5 rad/s on their own). Added 13:25 after the first review started.
  gate=C0:C1 wg=W0:W1   fade-in with the newest forward command (5:6) and the mean wheel speed (30:36); 0:0 = always
Usage: gov7.py <in_jit> <out_jit> "k=v,..."      e.g. "kr=0.93,km=0.2,kh=1" """
import sys
from typing import List

import torch

SCALE = [0.125, 0.25, 0.25, 5.0] * 4


class Gov7(torch.nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.register_buffer("s", torch.tensor(SCALE).unsqueeze(0))
        self.register_buffer("kg", torch.zeros(1, 16))
        self.register_buffer("kmask", torch.zeros(1, 16))
        self.register_buffer("wmask", torch.zeros(1, 16))
        self.wf0, self.wf1 = 39.2, 40.0
        self.km = 0.2
        self.x0 = 0.6
        self.ymax = 0.9995
        self.kx = 0
        self.hide = False
        self.c0, self.c1 = 5.0, 6.0
        self.w0, self.w1 = 30.0, 36.0
        self.gate_on = True

    def cap_of(self, dq: torch.Tensor) -> torch.Tensor:
        wm = 2.0 * (dq.abs() + self.km)
        lim = 2.0 * torch.clamp(torch.clamp(53.34 - 0.9759 * wm - 0.04997 * wm * wm, max=38.71), min=0.0)
        return self.kg * lim

    def mot_of(self, r: torch.Tensor, dq: torch.Tensor) -> torch.Tensor:
        mot = ((r * dq) > 0.0).to(r.dtype)
        if self.kx == 1:
            mot = mot * (dq < 0.0).to(r.dtype)
        if self.kx == 2:
            mot = mot * (dq > 0.0).to(r.dtype)
        return mot * self.kmask

    def gate_of(self, cx: torch.Tensor, dq: torch.Tensor) -> torch.Tensor:
        if not self.gate_on:
            return torch.ones_like(cx)
        wv = (dq[:, 3] + dq[:, 7] + dq[:, 11] + dq[:, 15]) / 4.0
        return ((cx - self.c0) / (self.c1 - self.c0)).clamp(0.0, 1.0) * ((wv - self.w0) / (self.w1 - self.w0)).clamp(0.0, 1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.shape[-1] // 60
        jp0, jv0, la0 = h * 9, h * 25, h * 41
        xb = x
        if self.hide:
            la: List[torch.Tensor] = [x[:, la0:la0 + 16]]                      # oldest frame: its step is not in the history
            for i in range(1, h):
                qp = x[:, jp0 + 16 * (i - 1):jp0 + 16 * i]
                dqp = x[:, jv0 + 16 * (i - 1):jv0 + 16 * i] / 0.05
                ai = x[:, la0 + 16 * i:la0 + 16 * (i + 1)]
                gp = self.gate_of(x[:, 3 * (i - 1)], dqp)
                capp = self.cap_of(dqp)
                rp = 40.0 * (ai * self.s - qp) - dqp
                y = rp.abs() / capp.clamp(min=1e-3)
                on = self.mot_of(rp, dqp) * (y > self.x0).to(x.dtype) * (capp > 0.5).to(x.dtype) * (gp > 0.99).to(x.dtype).unsqueeze(1)
                yc = (y.clamp(max=self.ymax) - self.x0).clamp(min=0.0)
                xe = self.x0 - (1.0 - self.x0) * torch.log(1.0 - yc / (1.0 - self.x0))
                ae = (qp + (torch.sign(rp) * capp * xe + dqp) / 40.0) / self.s
                la.append(ai + on * (ae - ai))
            xb = torch.cat([x[:, :la0]] + la + [x[:, la0 + 16 * h:]], dim=1)
        a = self.base(xb)
        q = x[:, jp0 + 16 * (h - 1):jp0 + 16 * h]
        dq = x[:, jv0 + 16 * (h - 1):jv0 + 16 * h] / 0.05
        r = 40.0 * (a * self.s - q) - dq
        cap = self.cap_of(dq)
        xr = r.abs() / cap.clamp(min=1e-3)
        ys = torch.where(xr > self.x0, self.x0 + (1.0 - self.x0) * (1.0 - torch.exp(-(xr - self.x0) / (1.0 - self.x0))), xr)
        rn = r + self.mot_of(r, dq) * (torch.sign(r) * cap * ys - r)
        res = (q + (rn + dq) / 40.0) / self.s
        res = a + self.kmask * (res - a)
        hi = torch.clamp(14.0 * (1.0 - dq / 45.0), min=0.0, max=14.0)
        gg = ((self.wf1 - dq.abs()) / (self.wf1 - self.wf0)).clamp(0.0, 1.0)
        res = res + self.wmask * (torch.min(res, (hi * gg / 0.5 + dq) / self.s) - res)
        g = self.gate_of(x[:, 3 * (h - 1)], dq).unsqueeze(1)
        return a + g * (res - a)


if __name__ == "__main__":
    m = Gov7(torch.jit.load(sys.argv[1], map_location="cpu"))
    kv = dict(p.split("=", 1) for p in sys.argv[3].split(",") if p) if len(sys.argv) > 3 else {}
    known = {"kr", "kf", "km", "ks", "kx", "kh", "wf", "gate", "wg"}
    assert set(kv) <= known, set(kv) - known
    kg, kmask = torch.zeros(1, 16), torch.zeros(1, 16)
    for key, cols in (("kf", (2, 6)), ("kr", (10, 14))):
        g = float(kv.get(key, 0.0))
        assert 0.0 <= g <= 1.0
        if g > 0.0:
            for j in cols:
                kg[0, j], kmask[0, j] = g, 1.0
    m.kg, m.kmask = kg, kmask
    m.km = float(kv.get("km", 0.2))
    m.x0 = float(kv.get("ks", 0.6))
    assert 0.0 <= m.km <= 2.0 and 0.2 <= m.x0 <= 0.95
    m.kx = {"both": 0, "flex": 1, "ext": 2}[kv.get("kx", "both")]
    m.hide = kv.get("kh", "0") == "1"
    if "wf" in kv:
        m.wf0, m.wf1 = (float(v) for v in kv["wf"].split(":"))
        assert 30.0 <= m.wf0 < m.wf1 <= 45.0
        wm_ = torch.zeros(1, 16)
        wm_[0, 3] = wm_[0, 7] = 1.0
        m.wmask = wm_
    if "gate" in kv:
        c0, c1 = (float(v) for v in kv["gate"].split(":"))
        if c0 == 0.0 and c1 == 0.0:
            m.gate_on = False
        else:
            assert 0.0 <= c0 < c1 <= 8.0
            m.c0, m.c1 = c0, c1
    if "wg" in kv:
        m.w0, m.w1 = (float(v) for v in kv["wg"].split(":"))
        assert 0.0 <= m.w0 < m.w1 <= 45.0
    sm = torch.jit.script(m)
    # ---- self-test: a step issued through the governor is recovered by the next step's input repair
    torch.manual_seed(0)
    x = torch.randn(64, 360) * 0.2
    for i in range(6):
        x[:, 3 * i] = 7.0
        x[:, 150 + 16 * i + 3:150 + 16 * (i + 1):4] = 38.0 * 0.05
    x[:, 150 + 16 * 4 + 10] = -11.0 * 0.05                       # RL knee flexing fast at the previous step
    x[:, 150 + 16 * 4 + 14] = 9.0 * 0.05                         # RR knee extending
    raw = torch.randn(64, 16) * 2.0
    q4, dq4 = x[:, 54 + 64:54 + 80], x[:, 150 + 64:150 + 80] / 0.05
    r = 40.0 * (raw * m.s - q4) - dq4
    cap = m.cap_of(dq4)
    xr = r.abs() / cap.clamp(min=1e-3)
    ys = torch.where(xr > m.x0, m.x0 + (1.0 - m.x0) * (1.0 - torch.exp(-(xr - m.x0) / (1.0 - m.x0))), xr)
    rn = r + m.mot_of(r, dq4) * (torch.sign(r) * cap * ys - r)
    issued = raw + m.kmask * ((q4 + (rn + dq4) / 40.0) / m.s - raw)
    x[:, 246 + 80:246 + 96] = issued
    if m.hide and kmask.any():
        m2 = Gov7(torch.nn.Identity())
        m2.kg, m2.kmask, m2.km, m2.x0, m2.kx, m2.hide, m2.gate_on = m.kg, m.kmask, m.km, m.x0, m.kx, True, m.gate_on
        m2.c0, m2.c1, m2.w0, m2.w1 = m.c0, m.c1, m.w0, m.w1

        class Peek(torch.nn.Module):
            def forward(self, z):
                self.z = z
                return torch.zeros(z.shape[0], 16)
        pk = Peek()
        m2.base = pk
        m2(x)
        rec = pk.z[:, 246 + 80:246 + 96]
        ok = (xr < 3.0) | (m.mot_of(r, dq4) < 0.5) | (cap < 0.5)
        err = ((rec - raw).abs() * ok.to(raw.dtype) * (cap > 0.5).to(raw.dtype)).max()
        print(f"repair self-test: largest error on recoverable entries {float(err):.2e} action units "
              f"(issued differed from raw by up to {float((issued - raw).abs().max()):.2f})")
        assert err < 2e-2, float(err)
    for xx in (torch.zeros(1, 360), x[:3]):
        assert torch.allclose(sm(xx), m(xx), atol=1e-4)
    torch.jit.save(sm, sys.argv[2])
    print("saved", sys.argv[2], kv)
