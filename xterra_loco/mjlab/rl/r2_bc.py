"""rl_ownfast stage r2a (30 Nov 2026): R1BCPPO plus the r2a BC releases.

Agreed plan ``plans/rl_ownfast/08_agreed_plan_r2.md``. On top of ``R1BCPPO._r1_weights`` (whose standing rule now
reads the r2 stance blend from feature 3, see ``phase4_r2_env_cfg._r2_feat_term``):
  stance    flat, unloaded stance rows (stance blend > 0, zero command, not in a moving stop): leg outputs' BC weight
            ramps 1 -> XT_R2_STANCE_LEG_W (0.1), so the measured-pose stance reward can move the legs; wheel labels
            stay 0 (R1 rule). Loaded / rough stance rows keep the leg hold.
  low       clean (flat, unloaded) straight rows with XT_R2_LOW_LO <= |vx command| < XT_R2_LOW_HI, not stopping: wheel
            outputs' BC weight ramps to XT_R2_LOW_WHEEL_W (0.1); legs keep their row weight.
Ramp over XT_R1_RAMP actor updates after the critic warm-up, as in r1.
"""

from __future__ import annotations

import os

import torch

from xterra_loco.mjlab.rl.estimator import ONE_STEP_WIDTH
from xterra_loco.mjlab.rl.r1_bc import N_FEAT, WHEELS, R1BCPPO

LEGS = [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14]


class R2BCPPO(R1BCPPO):
    def __init__(self, actor, critic, storage, **kw) -> None:
        super().__init__(actor, critic, storage, **kw)
        g = lambda k, d: float(os.environ.get(k, d))  # noqa: E731
        self._r2_stance_leg_w = g("XT_R2_STANCE_LEG_W", "0.1")
        self._r2_low_wheel_w = g("XT_R2_LOW_WHEEL_W", "0.1")
        self._r2_low = (g("XT_R2_LOW_LO", "0.20"), g("XT_R2_LOW_HI", "2.0"))
        print(f"[INFO] R2BCPPO: stance leg weight -> {self._r2_stance_leg_w}, low-speed wheel weight -> "
              f"{self._r2_low_wheel_w} on {self._r2_low[0]} <= |cx| < {self._r2_low[1]}")

    def _r1_weights(self, obs):
        W, tgt, sets = super()._r1_weights(obs)
        a = obs["actor"]
        n = a.shape[0]
        feat = obs["xt_r1"].reshape(n, N_FEAT).float() if "xt_r1" in obs.keys() else None
        if feat is None:
            return W, tgt, sets
        s = self._ramp()
        clean = ~sets["r1_obst"] & ~sets["r1_loaded"]
        stance = (feat[:, 3] > 0) & sets["stand"] & ~sets["r1_stop"] & clean
        wl = 1.0 - s * (1.0 - self._r2_stance_leg_w)
        W[:, LEGS] = torch.where(stance.unsqueeze(1), torch.full_like(W[:, LEGS], wl), W[:, LEGS])
        h = a.shape[-1] // ONE_STEP_WIDTH
        cx, cy, cw = a[:, 3 * (h - 1)], a[:, 3 * (h - 1) + 1], a[:, 3 * (h - 1) + 2]
        low = (clean & ~sets["r1_stop"] & (cy.abs() < 0.05) & (cw.abs() < 0.1)
               & (cx.abs() >= self._r2_low[0]) & (cx.abs() < self._r2_low[1]))
        ww = 1.0 - s * (1.0 - self._r2_low_wheel_w)
        W[:, WHEELS] = torch.where(low.unsqueeze(1), torch.minimum(W[:, WHEELS], torch.full_like(W[:, WHEELS], ww)),
                                   W[:, WHEELS])
        sets = dict(sets)
        sets["r2_stance"] = stance
        sets["r2_low"] = low
        return W, tgt, sets
