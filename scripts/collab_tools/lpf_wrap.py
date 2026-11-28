"""Objective B check (c) (27 Nov, Codex 114): a stateless action filter around a frozen JIT, to see whether the 30 ms
failure is a phase-lag oscillation. Uses the newest last_action frame of the observation (the action issued one tick
ago; layout as in gov95.py: 60 per frame, term-major, newest frame last).
  lp   k : out = k a + (1 - k) a_prev          (low-pass, adds lag; k = 1 is the raw policy)
  lead k : out = a + k (a - a_prev)            (phase lead, removes lag; k = 0 is the raw policy)
Usage: lpf_wrap.py <in_jit> <out_jit> <lp|lead> <k>"""
import sys

import torch


class ActFilter(torch.nn.Module):
    def __init__(self, base, lead: bool, k: float):
        super().__init__()
        self.base = base
        self.lead = lead
        self.k = k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.base(x)
        h = x.shape[-1] // 60
        la0 = h * 41 + 16 * (h - 1)
        prev = x[:, la0:la0 + 16]
        if self.lead:
            return a + self.k * (a - prev)
        return self.k * a + (1.0 - self.k) * prev


if __name__ == "__main__":
    k = float(sys.argv[4])
    assert sys.argv[3] in ("lp", "lead") and 0.0 <= k <= 1.0
    base = torch.jit.load(sys.argv[1], map_location="cpu")
    m = torch.jit.script(ActFilter(base, sys.argv[3] == "lead", k))
    # self-check: prev frame really is what the wrapper reads (k = 1 low-pass must equal the base)
    x = torch.randn(4, 360)
    ref = base(x)
    out = m(x)
    prev = x[:, 6 * 41 + 16 * 5:6 * 41 + 16 * 6]
    exp = ref + k * (ref - prev) if sys.argv[3] == "lead" else k * ref + (1 - k) * prev
    assert torch.allclose(out, exp, atol=1e-5), "filter self-check failed"
    torch.jit.save(m, sys.argv[2])
    print("saved", sys.argv[2])
