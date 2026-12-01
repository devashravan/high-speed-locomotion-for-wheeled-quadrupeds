"""rl_ownfast stage r13 (1 Dec 2026, night; plans/rl_ownfast/35_*.md, Codex round 2): r9t's trainer with the sprint
teacher's extra weight only where it changes the target.

r12 (V3 on r9tb, weight 3 on every R4 sprint row) kept ~10 % of V3's gain: V3's wheel / estimator gates are closed on
66 % of those rows (the robot is still accelerating), so their label is the anchor. Here the R4 rows keep XT_R9_W (3),
and the ACTIVE rows (max |V3 - anchor| > XT_R13_THR over the 16 outputs, unblended) get that weight times
1 + ramp * (XT_R13_ACT_X - 1), i.e. 3 -> 9 over the XT_R1_RAMP blend. Logs the active share of the sprint rows (all,
newest command < / >= 6.75) and the student's leg / wheel rms error to V3 on the active rows."""

from __future__ import annotations

import os

import torch

from xterra_loco.mjlab.rl.estimator import ONE_STEP_WIDTH
from xterra_loco.mjlab.rl.r9s_bc import R9tBCPPO

LEGS = [i for i in range(16) if i % 4 != 3]
WHEELS = [3, 7, 11, 15]


class R13BCPPO(R9tBCPPO):
    def __init__(self, actor, critic, storage, **kw) -> None:
        super().__init__(actor, critic, storage, **kw)
        self._r13_x = float(os.environ.get("XT_R13_ACT_X", "3.0"))
        self._r13_thr = float(os.environ.get("XT_R13_THR", "0.01"))
        self._r13_last = None
        self._r13_log = {}
        print(f"[INFO] R13BCPPO: active sprint rows (|teacher - anchor| > {self._r13_thr}) weight x {self._r13_x} "
              f"after the blend, other sprint rows x 1")

    def _r13_active(self, obs, rows):
        """(row indices, active mask, teacher labels) for the R4 sprint rows."""
        k = rows.nonzero().squeeze(1)
        lab = self._sprint_teacher(obs["actor"][k]).float()
        ref = self._ref()
        ref(obs[k], stochastic_output=True)
        anc = ref.output_distribution_params[0].detach().float()
        return k, (lab - anc).abs().amax(dim=1) > self._r13_thr, lab

    def _r1_weights(self, obs):
        W, tgt, sets = super()._r1_weights(obs)
        rows = sets.get("r4_sprint_teach")
        self._r13_last = None
        if rows is None or not bool(rows.any()):
            return W, tgt, sets
        k, act, lab = self._r13_active(obs, rows)
        if bool(act.any()):
            f = 1.0 + self._ramp() * (self._r13_x - 1.0)
            W = W.clone()
            W[k[act]] = W[k[act]] * f
        self._r13_last = (k, act, lab)
        sets = dict(sets)
        m = torch.zeros_like(rows)
        m[k[act]] = True
        sets["r13_active"] = m
        return W, tgt, sets

    def update(self) -> dict[str, float]:
        out = super().update()
        with torch.no_grad():
            st = self.storage
            st.observations["xt_r1"] = self._r1_buf.clone()               # R1 reads it in _r1_weights
            try:
                obs_all = st.observations.flatten(0, 1)
                o = obs_all[torch.randperm(obs_all.batch_size[0], device=self.device)[:32768]]
                self._r1_weights(o)
            finally:
                del st.observations["xt_r1"]
            if self._r13_last is not None:
                k, act, lab = self._r13_last
                a = o["actor"][k]
                h = a.shape[-1] // ONE_STEP_WIDTH
                cx_new = a[:, (h - 1) * 3]                              # newest command (R5 layout)
                out["r13_active_share"] = float(act.float().mean())
                for nm, m in (("lo", cx_new < 6.75), ("hi", cx_new >= 6.75)):
                    if bool(m.any()):
                        out[f"r13_active_share_{nm}"] = float(act[m].float().mean())
                if bool(act.any()):
                    self.actor(o[k[act]], stochastic_output=True)
                    d = self.actor.output_distribution_params[0].float() - lab[act]
                    out["r13_active_rmse_legs"] = float(d[:, LEGS].square().mean().sqrt())
                    out["r13_active_rmse_wheels"] = float(d[:, WHEELS].square().mean().sqrt())
        return out
