"""Hidden knee-request governor, third version (30 Nov ~14:00). TEACHER / measurement tool around a pwrap.py jit
(or any policy jit): stateless, a function of the 360 inputs only. gov7.py = the second version (screens gg / gh / gi
were run with it and it is left as it was).

What changed against gov7, and why (reviewers' reports in collab/brawl193/review195):
  1. GATES. gov7 was gated by the forward command and a wheel-speed band only, so it acted on obstacle courses
     (g10b against m3 on six noise seeds: 77 = 77 of 96 runs but 9 lost / 9 gained, falls 3 against 1). Now the
     governor is also behind
       ev=V0:V1   the ESTIMATOR VETO of the inner pwrap jit (its frozen speed estimator on the input and on the
                  left-right mirror, averaged; factor clamp((vhat - V0) / (V1 - V0), 0, 1)); needs an inner jit
                  that was built with pwrap's ev key (its est / ev_slice / ev_midx / ev_msgn are reused), and
       qg=Q       the SHAKE GATE (largest |roll rate| + |pitch rate| over the six frames; fades out from Q to 1.25 Q).
     The wheel band default is 24:30 (was 30:36): in the sprint the mean wheel joint speed dips to 33-36 rad/s
     in every stance, which put gov7's gate in its fade band on 24-39 % of the sprint steps.
  2. DECODE INSTEAD OF INVERSE (kn=X). In training the teacher is evaluated on the student's observation, whose
     last-action entries are SAMPLED actions (rear-knee std 0.18 action units = 1.8 N m against a median cap of
     7.6 N m): the exact inverse of the squash (slope 267 at the median) then returns noise. With kn=X an issued
     motoring request above x0 x cap is read as "the base asked for X x cap" (X = 2.8 = the median of m5's fold),
     which depends on the sampled value only through one threshold. kn=0 keeps gov7's exact inverse.
  kr kf km ks kx kh wf gate wg: as gov7 (kh=1 switches the input repair on; with kn > 0 it is the decode).
Usage: gov9.py <in_jit> <out_jit> "k=v,..."   e.g. "kr=0.95,km=0.1,kh=1,kx=flex,kn=2.8,ev=4.8:5.5,qg=4.0" """
import sys
from typing import List

import torch

SCALE = [0.125, 0.25, 0.25, 5.0] * 4


class Gov9(torch.nn.Module):
    def __init__(self, base, est, ev_slice, ev_midx, ev_msgn):
        super().__init__()
        self.base = base
        self.est = est
        self.register_buffer("ev_slice", ev_slice)
        self.register_buffer("ev_midx", ev_midx)
        self.register_buffer("ev_msgn", ev_msgn)
        self.ev_on = False
        self.ev0, self.ev1 = 4.8, 5.5
        self.qg = 0.0
        self.register_buffer("s", torch.tensor(SCALE).unsqueeze(0))
        self.register_buffer("kg", torch.zeros(1, 16))
        self.register_buffer("kmask", torch.zeros(1, 16))
        self.register_buffer("wmask", torch.zeros(1, 16))
        self.wf0, self.wf1 = 39.2, 40.0
        self.km = 0.2
        self.x0 = 0.6
        self.ymax = 0.9995
        self.kx = 0
        self.kn = 0.0
        self.hide = False
        self.c0, self.c1 = 5.0, 6.0
        self.w0, self.w1 = 24.0, 30.0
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

    def slow_gate(self, x: torch.Tensor) -> torch.Tensor:
        """Veto x shake gate: both read the whole history, so their value of the present step is also used for the
        five earlier steps of the input repair (they move slowly against 20 ms)."""
        h = x.shape[-1] // 60
        g = torch.ones_like(x[:, 0])
        if self.ev_on:
            xm = x.index_select(1, self.ev_midx) * self.ev_msgn
            vh = 0.5 * (self.est(x.index_select(1, self.ev_slice))[:, 0] + self.est(xm.index_select(1, self.ev_slice))[:, 0])
            g = g * ((vh - self.ev0) / (self.ev1 - self.ev0)).clamp(0.0, 1.0)
        if self.qg > 0.0:
            av = x[:, 3 * h:6 * h] / 0.25
            qq = torch.amax(av[:, 0::3].abs() + av[:, 1::3].abs(), dim=1)
            g = g * ((1.25 * self.qg - qq) / (0.25 * self.qg)).clamp(0.0, 1.0)
        return g

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.shape[-1] // 60
        jp0, jv0, la0 = h * 9, h * 25, h * 41
        gs = self.slow_gate(x)
        xb = x
        if self.hide:
            la: List[torch.Tensor] = [x[:, la0:la0 + 16]]                      # oldest frame: its step is not in the history
            for i in range(1, h):
                qp = x[:, jp0 + 16 * (i - 1):jp0 + 16 * i]
                dqp = x[:, jv0 + 16 * (i - 1):jv0 + 16 * i] / 0.05
                ai = x[:, la0 + 16 * i:la0 + 16 * (i + 1)]
                gp = (self.gate_of(x[:, 3 * (i - 1)], dqp) * gs).unsqueeze(1)
                capp = self.cap_of(dqp)
                rp = 40.0 * (ai * self.s - qp) - dqp
                y = rp.abs() / capp.clamp(min=1e-3)
                on = self.mot_of(rp, dqp) * (y > self.x0).to(x.dtype) * (capp > 0.5).to(x.dtype)
                if self.kn > 0.0:
                    xe = torch.clamp(y, min=self.kn)                           # decode: "the base asked for kn x cap"
                    on = on * (gp > 0.5).to(x.dtype)
                else:
                    yc = (y.clamp(max=self.ymax) - self.x0).clamp(min=0.0)
                    xe = self.x0 - (1.0 - self.x0) * torch.log(1.0 - yc / (1.0 - self.x0))
                    on = on * (gp > 0.99).to(x.dtype)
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
        g = (self.gate_of(x[:, 3 * (h - 1)], dq) * gs).unsqueeze(1)
        return a + g * (res - a)


def build(src, spec):
    base = torch.jit.load(src, map_location="cpu")
    kv = dict(p.split("=", 1) for p in spec.split(",") if p)
    known = {"kr", "kf", "km", "ks", "kx", "kh", "kn", "wf", "gate", "wg", "ev", "qg"}
    assert set(kv) <= known, set(kv) - known
    if "ev" in kv:
        assert hasattr(base, "est") and bool(base.ev_on), "ev needs an inner pwrap jit built with its ev key"
        m = Gov9(base, base.est, base.ev_slice.clone(), base.ev_midx.clone(), base.ev_msgn.clone())
        m.ev0, m.ev1 = (float(v) for v in kv["ev"].split(":"))
        assert 0.0 <= m.ev0 < m.ev1 <= 8.0
        m.ev_on = True
    else:
        m = Gov9(base, torch.nn.Identity(), torch.arange(1), torch.arange(360), torch.ones(360))
    m.qg = float(kv.get("qg", 0.0))
    assert m.qg == 0.0 or 1.0 <= m.qg <= 20.0
    kg, kmask = torch.zeros(1, 16), torch.zeros(1, 16)
    for key, cols in (("kf", (2, 6)), ("kr", (10, 14))):
        g = float(kv.get(key, 0.0))
        assert 0.0 <= g <= 1.6
        if g > 0.0:
            for j in cols:
                kg[0, j], kmask[0, j] = g, 1.0
    m.kg, m.kmask = kg, kmask
    m.km = float(kv.get("km", 0.2))
    m.x0 = float(kv.get("ks", 0.6))
    m.kn = float(kv.get("kn", 0.0))
    assert 0.0 <= m.km <= 2.0 and 0.2 <= m.x0 <= 0.95 and (m.kn == 0.0 or 1.0 <= m.kn <= 6.0)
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
    return m, kv


if __name__ == "__main__":
    m, kv = build(sys.argv[1], sys.argv[3] if len(sys.argv) > 3 else "")
    sm = torch.jit.script(m)
    torch.manual_seed(0)
    x = torch.randn(64, 360) * 0.2
    for i in range(6):
        x[:, 3 * i] = 7.0
        x[:, 150 + 16 * i + 3:150 + 16 * (i + 1):4] = 38.0 * 0.05
    x[:, 150 + 16 * 4 + 10] = -11.0 * 0.05
    x[:, 150 + 16 * 5 + 10] = -11.0 * 0.05
    for xx in (torch.zeros(1, 360), x[:5]):
        assert torch.allclose(sm(xx), m(xx), atol=1e-4)
    # below the command gate the output is the inner policy's own, bit for bit
    xl = x.clone()
    for i in range(6):
        xl[:, 3 * i] = 3.0
    assert bool((sm(xl) == m.base(xl)).all()), "not transparent below the command gate"
    torch.jit.save(sm, sys.argv[2])
    print("saved", sys.argv[2], kv)
