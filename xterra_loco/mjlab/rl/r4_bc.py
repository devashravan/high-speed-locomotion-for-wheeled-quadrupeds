"""rl_ownfast stage r4s (30 Nov 2026): R3BCPPO plus a sprint teacher (the team's rear-knee fold, s3a spec).

Owner: raise the peak speed without degrading the gait. The teacher is ``scripts/collab_tools/pwrap.py`` on the base
policy with ``kff=0,gate=5:6,wg=30:36,kfr=0.12,fc=-0.025`` (rear knee folded 0.12 rad more while the rear thigh swings
forward, front knee 0.025 rad shorter; fades in between commands 5 and 6 and wheel speed 30-36 rad/s). In the repo
this spec was the one sprint teacher whose student passed the full gate (s3a @2240: +0.05 m/s peak, delayed wheel
distance kept, battery 86 / 87 / 87; CHANGES.md 29 Nov). It is used here ONLY after the wrapped policy itself passed
the flipped-law probe (dash 0-30 ms, Kp, obstacles, pushes) against its base.

Labels: all 16 outputs, weight 1, blended in over XT_R1_RAMP actor updates, on flat, unloaded rows whose six history
frames all carry a straight forward command above XT_R4_CX (5.0). Rough / loaded / turning rows keep the anchor's
labels, so obstacle and payload behaviour is not asked to change. Training target only; nothing is exported.
"""

from __future__ import annotations

import os

import torch

from xterra_loco.mjlab.rl.estimator import ONE_STEP_WIDTH
from xterra_loco.mjlab.rl.r3_bc import R3BCPPO


class R4BCPPO(R3BCPPO):
    def __init__(self, actor, critic, storage, **kw) -> None:
        super().__init__(actor, critic, storage, **kw)
        self._s_path = os.environ.get("XT_R4_SPRINT_JIT", "")
        assert self._s_path and os.path.isfile(self._s_path), f"r4s needs XT_R4_SPRINT_JIT, got {self._s_path!r}"
        self._s_jit = None
        self._s_cx = float(os.environ.get("XT_R4_CX", "5.0"))
        self._s_checked = False
        print(f"[INFO] R4BCPPO: sprint teacher {self._s_path} on flat unloaded straight rows commanded above {self._s_cx}")

    def _sprint_teacher(self, x):
        if self._s_jit is None:
            self._s_jit = torch.jit.load(self._s_path, map_location=x.device)
            self._s_jit.eval()
        return self._s_jit(x)

    def _r1_weights(self, obs):
        W, tgt, sets = super()._r1_weights(obs)
        a = obs["actor"]
        h = a.shape[-1] // ONE_STEP_WIDTH
        idx = torch.arange(h, device=a.device) * 3
        cx_all, cy_all, cw_all = a[:, idx], a[:, idx + 1], a[:, idx + 2]
        straight = (cy_all.abs().amax(dim=1) < 0.05) & (cw_all.abs().amax(dim=1) < 0.1)
        clean = ~sets["r1_obst"] & ~sets["r1_loaded"]
        rows = clean & straight & (cx_all.amin(dim=1) > self._s_cx) & ~sets["r1_stop"]
        if not self._s_checked:
            low = (cx_all.amax(dim=1) < self._s_cx) & (cx_all.amin(dim=1) > -0.05)
            if bool(low.any()):                                   # once: below its gate the teacher is the anchor
                self._s_checked = True
                k = low.nonzero().squeeze(1)[:4096]
                ref = self._ref()
                ref(obs[k], stochastic_output=True)
                d = (self._sprint_teacher(a[k]).to(tgt.dtype) - ref.output_distribution_params[0].detach()).abs()
                print(f"[INFO] R4BCPPO: sprint teacher vs anchor below the gate: max |diff| {float(d.max()):.5f}")
        if bool(rows.any()):
            s = self._ramp()
            lab = self._sprint_teacher(a[rows]).to(tgt.dtype)
            tgt = tgt.clone()
            tgt[rows] = tgt[rows] + s * (lab - tgt[rows])
            W[rows] = 1.0
        sets = dict(sets)
        sets["r4_sprint_teach"] = rows
        return W, tgt, sets
