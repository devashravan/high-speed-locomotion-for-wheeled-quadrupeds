"""rl_ownfast stage r6b (30 Nov 2026): R6BCPPO with a lower BC weight on moving slope rows.

Codex review of the slope stage: the BC labels come from a policy that runs away downhill with its wheels off the
ground about 70 % of the time, so at lambda 100 they hold the slope behaviour where it is. On the slope envs
(``extras["r6b_slope"]``, fixed per env) rows with a moving command get every BC weight multiplied by XT_R6B_BC (0.25),
except the hip weight where the hip-hold teacher is active. Standing rows on the slope keep the anchor (holding still on
a grade already works). Everything else is R6BCPPO.
"""

from __future__ import annotations

import os

import torch

from xterra_loco.mjlab.rl.estimator import ONE_STEP_WIDTH
from xterra_loco.mjlab.rl.r6_bc import HIPS, R6BCPPO


class R6bBCPPO(R6BCPPO):
    def __init__(self, actor, critic, storage, **kw) -> None:
        super().__init__(actor, critic, storage, **kw)
        self._sb_scale = float(os.environ.get("XT_R6B_BC", "0.25"))
        self._sb_env = None                                    # [N] slope flag, constant per env
        self._sb_frac = 0.0
        print(f"[INFO] R6bBCPPO: BC weight x {self._sb_scale} on moving slope rows")

    def process_env_step(self, obs, rewards, dones, extras) -> None:
        f = extras.get("r6b_slope") if extras else None
        if f is not None and self._sb_env is None:
            self._sb_env = f.to(self.device).float().view(-1).clone()
        super().process_env_step(obs, rewards, dones, extras)

    def _r1_weights(self, obs):
        W, tgt, sets = super()._r1_weights(obs)
        if "xt_r6b_slope" not in obs.keys():
            return W, tgt, sets
        a = obs["actor"]
        h = a.shape[-1] // ONE_STEP_WIDTH
        cx = a[:, 3 * (h - 1)]
        rows = (obs["xt_r6b_slope"].reshape(a.shape[0]) > 0.5) & (cx.abs() > 0.3)
        if bool(rows.any()):
            keep = W[:, HIPS].clone()
            W = torch.where(rows.unsqueeze(1), W * self._sb_scale, W)
            hold = (rows & sets["r6_hip_hold"]).unsqueeze(1)
            W[:, HIPS] = torch.where(hold, keep, W[:, HIPS])
        self._sb_frac = float(rows.float().mean())
        sets = dict(sets)
        sets["r6b_slope_move"] = rows
        return W, tgt, sets

    def update(self) -> dict[str, float]:
        assert self._sb_env is not None, "r6b: the env never wrote extras['r6b_slope'] (task must be ...-Phase4-R6b)"
        st = self.storage
        self.storage.observations["xt_r6b_slope"] = self._sb_env.unsqueeze(0).expand(st.num_transitions_per_env, -1).clone()
        try:
            out = super().update()
        finally:
            if "xt_r6b_slope" in self.storage.observations.keys():
                del self.storage.observations["xt_r6b_slope"]
        out["r6b_slope_move_frac"] = self._sb_frac
        return out
