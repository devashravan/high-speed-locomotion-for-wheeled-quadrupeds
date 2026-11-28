"""Parity (25 Nov): PostureBCPPO's batched teacher labels vs the evaluator-tested combo wrapper (collab/tools/
combo_teacher.py: LaunchTeacher('both', kp 0.7, cap 6, zcap 0.025) around HipTeacher(F 0.25/0.08, R 0.5/0.08)) on the
same synthetic observation sequence: forward command 6 from step 10, a nose-down pitch bump during the launch, a later
roll excursion, and lateral command / yaw blips. The speed estimate is forced to 5 m/s in both (a fake base), so the
hip gate opens after 2 s. Run on Mars with PYTHONPATH=~/claude_stab."""
import math
import os
import sys

import torch
from tensordict import TensorDict

sys.path.insert(0, os.path.expanduser("~/claude_stab/tools"))
from hip_wrap import HipTeacher                       # noqa: E402
from launch_teacher import LaunchTeacher              # noqa: E402

from xterra_loco.mjlab.rl.relabel_bc import PostureBCPPO  # noqa: E402

J = torch.jit.load(os.path.expanduser("~/claude_stab/ckpt/pkg_w2a_469_c60/model_469_jit.pt"), map_location="cpu")


class FixedEst(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.full((x.shape[0], 3), 5.0)


class FakeBase(torch.nn.Module):
    def __init__(self, j):
        super().__init__()
        self.j = j
        self.slices = [[int(a), int(b)] for a, b in j.slices]
        self.estimator = FixedEst()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.j(x).clone()
        y[0, 0] = y[0, 0] - 0.9      # inject a ~6.4 deg inward hip on every leg (left -, right +)
        y[0, 4] = y[0, 4] + 0.9
        y[0, 8] = y[0, 8] - 1.4      # ~10 deg on the rear
        y[0, 12] = y[0, 12] + 1.4
        return y


combo = torch.jit.script(LaunchTeacher(torch.jit.script(HipTeacher(FakeBase(J), 0.25, 0.08, 0.5, 0.08)), 4, 0.0, 0.7, 6.0, 0.025))


class Shim:                                           # stands in for the frozen W2A actor inside PostureBCPPO
    output_distribution_params = None

    def __call__(self, obs, stochastic_output=True):
        mu = J(obs["actor"]).clone()
        mu[0, 0] -= 0.9
        mu[0, 4] += 0.9
        mu[0, 8] -= 1.4
        mu[0, 12] += 1.4
        self.output_distribution_params = (mu, torch.full_like(mu, 0.1))
        return mu

    def estimate(self, a):
        return torch.full((a.shape[0], 3), 5.0)


alg = object.__new__(PostureBCPPO)
os.environ["XT_W3A_K"] = "0.25,0.08,0.5,0.08"
alg._pk = torch.tensor([0.25, 0.25, 0.5, 0.5])
alg._pd = torch.tensor([0.08, 0.08, 0.08, 0.08])
alg._ps = torch.tensor([1.0, -1.0, 1.0, -1.0])
alg._p_d = alg._p_t = alg._l_dq = None
alg._launch = (0.7, 6.0, 0.025)
alg._w2a_teacher = Shim()

torch.manual_seed(0)
base_x = torch.randn(1, 360) * 0.05
worst, worst_hip, worst_tc, seen_l, seen_h = 0.0, 0.0, 0.0, 0, 0
for k in range(400):
    x = base_x.clone()
    t = k * 0.02
    c = 6.0 if k >= 10 else 0.0
    x[0, 0:18:3] = c
    x[0, 16] = 0.15 if 250 <= k < 270 else 0.0                     # lateral blip
    x[0, 17] = 0.4 if 300 <= k < 310 else 0.0                      # yaw blip
    pitch = math.radians(12.0) * math.exp(-((t - 0.9) / 0.35) ** 2) if k >= 10 else 0.0
    roll = math.radians(9.0) if 330 <= k < 350 else 0.0
    x[0, 51], x[0, 52], x[0, 53] = math.sin(pitch), math.sin(roll), -math.cos(pitch)
    x[0, 34] = 0.25 * (pitch - (getattr(sys.modules[__name__], "_pp", 0.0))) / 0.02
    sys.modules[__name__]._pp = pitch
    with torch.no_grad():
        y = combo(x.clone())
        lab, _, g = alg._posture_labels(TensorDict({"actor": x.clone()}, batch_size=[1]))
    d = (y - lab).abs()
    worst = max(worst, float(d.max()))
    worst_hip = max(worst_hip, float(d[0, [0, 4, 8, 12]].max()))
    worst_tc = max(worst_tc, float(d[0, [1, 2, 5, 6, 9, 10, 13, 14]].max()))
    base = J(x.clone()).clone()
    base[0, 0] -= 0.9
    base[0, 4] += 0.9
    base[0, 8] -= 1.4
    base[0, 12] += 1.4
    seen_h += int(float((y - base)[0, [0, 4, 8, 12]].abs().max()) > 1e-3)
    seen_l += int(float((y - base)[0, [1, 2, 5, 6]].abs().max()) > 1e-3)
print(f"max |combo - batched| over 400 steps: all {worst:.2e}  hips {worst_hip:.2e}  thigh/calf {worst_tc:.2e}")
print(f"steps with an active correction: hip {seen_h}, launch {seen_l}")
