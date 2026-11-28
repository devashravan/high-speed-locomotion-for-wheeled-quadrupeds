"""Parity (26 Nov): batched StepTurnBCPPO labels (rl/relabel_bc.py) vs the evaluator wrapper turn_teacher.py, both on the
W3B jit, over 60 steps of synthetic observations (pure-yaw command, then a few non-yaw steps). Usage (Mars):
PYTHONPATH=~/claude_stab st_parity.py <w3b_jit> "T,sw,h,k,kb,wd,wc,kv" """
import os
import sys
import types

import torch
from tensordict import TensorDict

sys.path.insert(0, os.path.dirname(__file__))
from turn_teacher import TurnTeacher  # noqa: E402

from xterra_loco.mjlab.rl.relabel_bc import StepTurnBCPPO  # noqa: E402

jit = torch.jit.load(sys.argv[1], map_location="cpu")
spec = sys.argv[2]
vals = [float(v) for v in spec.split(",")]
wrap = TurnTeacher(jit, *vals)
VMAX = float(sys.argv[3]) if len(sys.argv) > 3 else 0.3
wrap.vmax = VMAX
IR = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
wrap.ir = IR
slices = [[int(a), int(b)] for a, b in jit.slices]


class FakeTeacher:
    def __call__(self, obs, stochastic_output=True):
        a = obs["actor"]
        self.output_distribution_params = (jit(a), torch.full((a.shape[0], 16), 0.2))
        return self.output_distribution_params[0]

    def estimate(self, a):
        return jit.estimator(torch.cat([a[:, x:y] for x, y in slices], -1))


me = types.SimpleNamespace(_w2a_teacher=FakeTeacher(), _st_phi=None, _st_amp=None, _st_vf=None, _st_vmax=VMAX, _st_ir=IR)
(me._st_T, me._st_sw, me._st_h, me._st_k, me._st_kb, me._st_wd, me._st_wc, me._st_kv) = vals
torch.manual_seed(0)
worst = 0.0
for step in range(60):
    x = 0.3 * torch.randn(1, 360)
    wz = 1.0 if step < 50 else 0.0
    vx = 0.0 if step < 50 else 1.0
    for f in range(6):
        x[0, 3 * f], x[0, 3 * f + 1], x[0, 3 * f + 2] = vx, 0.0, wz
    x[0, 51], x[0, 52], x[0, 53] = 0.03, -0.02, -0.99
    with torch.no_grad():
        ref = wrap(x.clone())
        lab, _, on = StepTurnBCPPO._posture_labels(me, TensorDict({"actor": x.clone()}, batch_size=[1]))
    d = float((ref - lab).abs().max())
    worst = max(worst, d)
    if step % 10 == 0 or d > 1e-4:
        print(f"step {step:2d} on {float(on[0]):.0f} max|wrapper - batched| {d:.2e}")
print("WORST", worst)
