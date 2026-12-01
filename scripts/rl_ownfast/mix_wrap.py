"""rl_ownfast copy of scripts/collab_tools/mars_mixwrap.py (1 Dec 2026) with a partial blend a=ALPHA (g scaled by
ALPHA, default 1 = the original). Mars: hand-over wrapper between two policies with the same 360 -> 16 contract (no training).
out = base(x) + g(x) * (donor(x) - base(x)),  g = product of gates that use only observed quantities:
  gate=lo:hi   forward command (newest frame), 0 below lo, 1 above hi
  st=cy:cw     straight commands only: fades to 0 as |lateral command| -> cy, |yaw command| -> cw (default 0.05:0.1)
  wg=lo:hi     mean wheel speed in rad/s (newest frame): "the wheels have spun up" (0 = off)
  qg=L         trunk shake: max over the history of |roll rate| + |pitch rate| in rad/s; g fades to 0 between L and
               1.25 L (0 = off)
  a=ALPHA      blend fraction (rl_ownfast addition)
usage: mix_wrap.py <base_jit> <donor_jit> <out_jit> "gate=5:6,wg=30:36,qg=0"
"""
import sys

import torch


class Mix(torch.nn.Module):
    def __init__(self, base, donor):
        super().__init__()
        self.base = base
        self.donor = donor
        self.gate_lo = 5.0
        self.gate_hi = 6.0
        self.st_cy = 0.05
        self.st_cw = 0.1
        self.wg_lo = 0.0
        self.wg_hi = 0.0
        self.qg = 0.0
        self.alpha = 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.shape[-1] // 60
        a = self.base(x)
        d = self.donor(x)
        c0 = 3 * (h - 1)
        cx, cy, cw = x[:, c0], x[:, c0 + 1], x[:, c0 + 2]
        g = ((cx - self.gate_lo) / (self.gate_hi - self.gate_lo)).clamp(0.0, 1.0)
        g = g * (2.0 - 2.0 * cy.abs() / self.st_cy).clamp(0.0, 1.0) * (2.0 - 2.0 * cw.abs() / self.st_cw).clamp(0.0, 1.0)
        if self.wg_hi > 0.0:
            jvw = h * 25 + 16 * (h - 1)
            wm = (x[:, jvw + 3] + x[:, jvw + 7] + x[:, jvw + 11] + x[:, jvw + 15]) / (4.0 * 0.05)
            g = g * ((wm - self.wg_lo) / (self.wg_hi - self.wg_lo)).clamp(0.0, 1.0)
        if self.qg > 0.0:
            av = x[:, 3 * h:6 * h] / 0.25
            qq = torch.amax(av[:, 0::3].abs() + av[:, 1::3].abs(), dim=1)
            g = g * ((1.25 * self.qg - qq) / (0.25 * self.qg)).clamp(0.0, 1.0)
        return a + self.alpha * g.unsqueeze(1) * (d - a)


if __name__ == "__main__":
    m = Mix(torch.jit.load(sys.argv[1], map_location="cpu").eval(), torch.jit.load(sys.argv[2], map_location="cpu").eval())
    kv = dict(p.split("=", 1) for p in sys.argv[4].split(",") if "=" in p) if len(sys.argv) > 4 else {}
    if "gate" in kv:
        m.gate_lo, m.gate_hi = (float(v) for v in kv["gate"].split(":"))
    if "st" in kv:
        m.st_cy, m.st_cw = (float(v) for v in kv["st"].split(":"))
    if "wg" in kv:
        m.wg_lo, m.wg_hi = (float(v) for v in kv["wg"].split(":"))
    m.qg = float(kv.get("qg", 0.0))
    m.alpha = float(kv.get("a", 1.0))
    assert 0.0 <= m.alpha <= 1.0
    s = torch.jit.script(m.eval())
    x = torch.zeros(4, 360)
    x[1, 15] = 7.0                                   # top forward command, wheels at rest
    x[2, 15] = 7.0
    x[2, 16] = 0.0
    x[2, 17] = 0.5                                   # top command with a yaw command
    x[3, 15] = 3.0
    with torch.no_grad():
        o, b, dn = s(x), m.base(x), m.donor(x)
    print("checks (rows: rest, top command, top + yaw, command 3): |out - base| max per row",
          [round(float(v), 4) for v in (o - b).abs().amax(dim=1)], "| |donor - base| max per row",
          [round(float(v), 4) for v in (dn - b).abs().amax(dim=1)])
    torch.jit.save(s, sys.argv[3])
    print("saved", sys.argv[3], kv)
