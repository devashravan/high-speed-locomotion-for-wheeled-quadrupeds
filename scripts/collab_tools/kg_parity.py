"""Parity check (Mars): knee_labels(base(x), x) from rl/relabel_bc.py must equal the gov95.py wrapper jit on the same
observations. Usage (from ~/claude_stab, PYTHONPATH=$PWD): kg_parity.py <base_jit> <wrapper_jit> <guard> <offs> <gate>"""
import sys

import torch

from xterra_loco.mjlab.rl.relabel_bc import knee_labels

base, wrap = torch.jit.load(sys.argv[1]), torch.jit.load(sys.argv[2])
guard = tuple(float(v) for v in sys.argv[3].split(","))
offs = tuple(float(v) for v in sys.argv[4].split(","))
gate = tuple(float(v) for v in sys.argv[5].split(","))
torch.manual_seed(0)
N, H = 4096, 6
x = torch.randn(N, 60 * H) * 0.3
x[:, 3 * (H - 1)] = torch.rand(N) * 8.0 - 0.5                      # newest forward command -0.5 .. 7.5
jp0, jv0 = 9 * H + 16 * (H - 1), 25 * H + 16 * (H - 1)
cdef = (-1.440000057220459, -1.440000057220459, -1.3752800226211548, -1.3752800226211548)
for k, j in enumerate((2, 6, 10, 14)):                             # calves from deep flexion to past the stop
    x[:, jp0 + j] = (torch.rand(N) * 0.9 - 1.7) - cdef[k]
    x[:, jv0 + j] = (torch.rand(N) * 30.0 - 15.0) * 0.05
with torch.no_grad():
    a = base(x)
    ref = wrap(x)
    lab = knee_labels(a, x, guard, offs, gate)
d = (lab - ref).abs()
print(f"max |label - wrapper| = {float(d.max()):.2e}   mean = {float(d.mean()):.2e}   changed vs base: "
      f"{100 * float(((ref - a).abs() > 1e-6).any(1).float().mean()):.1f} % of samples")
assert float(d.max()) < 1e-4, "PARITY FAILED"
print("PARITY OK")
