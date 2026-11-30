"""rl_ownfast stage r8l (1 Dec 2026): R6bBCPPO with separate BC scales for legs and wheels on moving slope rows.

Agreed plan (plans/rl_ownfast/28_slope_legs_discussion.md): on moving slope rows the wheels keep XT_R6B_BC (0.25) of
their BC weight and the leg joints get XT_R8L_BC_LEG (leg arm 0.05; default = XT_R6B_BC, i.e. the r6b behaviour).
Held hips (hip-hold teacher active) keep their weight, as in r6b. Everything else is R6bBCPPO.
The leg / wheel BC errors on these rows are logged by the parent (d2_rmse_r6b_slope_move_legs / _wheels); the mean weights here as r8l_bc_w_*.
"""

from __future__ import annotations

import os

import torch

from xterra_loco.mjlab.rl.r6b_bc import R6bBCPPO

WHEELS = [3, 7, 11, 15]
LEGS = [i for i in range(16) if i not in WHEELS]


class R8lBCPPO(R6bBCPPO):
    def __init__(self, actor, critic, storage, **kw) -> None:
        super().__init__(actor, critic, storage, **kw)
        self._leg_scale = float(os.environ.get("XT_R8L_BC_LEG", str(self._sb_scale)))
        print(f"[INFO] R8lBCPPO: on moving slope rows BC legs x {self._leg_scale}, wheels x {self._sb_scale}")

    def _r1_weights(self, obs):
        W, tgt, sets = super()._r1_weights(obs)          # moving slope rows already x XT_R6B_BC (held hips kept)
        rows = sets.get("r6b_slope_move")
        if rows is None or not bool(rows.any()):
            return W, tgt, sets
        if self._leg_scale == self._sb_scale:
            self._r8l_w = (float(W[rows][:, LEGS].mean()), float(W[rows][:, WHEELS].mean()))
            return W, tgt, sets
        f = self._leg_scale / max(self._sb_scale, 1e-9)
        legs = torch.zeros(W.shape[1], dtype=torch.bool, device=W.device)
        legs[LEGS] = True
        sel = rows.unsqueeze(1) & legs.unsqueeze(0)
        held = sets.get("r6_hip_hold")
        if held is not None:
            hips = torch.zeros_like(legs)
            hips[[0, 4, 8, 12]] = True
            sel = sel & ~(held.view(-1, 1) & hips.unsqueeze(0))
        W = torch.where(sel, W * f, W)
        self._r8l_w = (float(W[rows][:, LEGS].mean()), float(W[rows][:, WHEELS].mean()))
        return W, tgt, sets

    def update(self) -> dict[str, float]:
        self._r8l_w = (float("nan"), float("nan"))
        out = super().update()
        out["r8l_bc_w_legs_slope"], out["r8l_bc_w_wheels_slope"] = self._r8l_w     # mean BC weight, last minibatch
        return out
