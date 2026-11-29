"""rl_ownfast round r3 (30 Nov 2026): R2A2BCPPO with an integral stance target and a separate sprint release.

Plan ``plans/rl_ownfast/11_claude_plan_r3.md`` with Codex's review folded in:
  stance   on flat, unloaded stance rows the leg label = the STUDENT's own mean at the start of this update (frozen for
           the whole rollout, so the PPO epochs settle toward a fixed target) + XT_R3_STANCE_GAIN (0.5) x the measured
           pose error, the applied correction capped at +-XT_R3_STANCE_CAP rad (0.05). Each update moves the stance
           further until the measured error is zero (integral action); anchoring it to a fixed policy (r2a2) stalls
           where the correction balances the anchor's own offset (0.113 rad in r2a2).
  sprint   straight sprint rows (command >= 5.5 m/s): thigh / knee BC weight ramps 1 -> XT_R3_SPRINT_RELAX (arm A 0.35 =
           r1's value, arm B 0.1). Obstacle rows keep r1's XT_R1_RELAX, so only the sprint changes between the arms.
"""

from __future__ import annotations

import os

import torch

from xterra_loco.mjlab.rl.estimator import ONE_STEP_WIDTH
from xterra_loco.mjlab.rl.r1_bc import THIGH_KNEE
from xterra_loco.mjlab.rl.r2_bc import LEGS
from xterra_loco.mjlab.rl.r2a2_bc import ACTION_SCALE, R2A2BCPPO


class R3BCPPO(R2A2BCPPO):
    def __init__(self, actor, critic, storage, **kw) -> None:
        super().__init__(actor, critic, storage, **kw)
        g = lambda k, d: float(os.environ.get(k, d))  # noqa: E731
        self._r3_sprint_relax = g("XT_R3_SPRINT_RELAX", "0.35")
        self._r3_gain = g("XT_R3_STANCE_GAIN", "0.5")
        self._r3_cap = g("XT_R3_STANCE_CAP", "0.05")
        print(f"[INFO] R3BCPPO: sprint thigh / knee BC -> {self._r3_sprint_relax}; stance = student + "
              f"{self._r3_gain} x pose error, cap {self._r3_cap} rad")

    def _r1_weights(self, obs):
        W, tgt, sets = super()._r1_weights(obs)
        a = obs["actor"]
        s = self._ramp()
        sp = sets["sprint"]
        r = 1.0 - s * (1.0 - self._r3_sprint_relax)
        W[:, THIGH_KNEE] = torch.where(sp.unsqueeze(1), torch.full_like(W[:, THIGH_KNEE], r), W[:, THIGH_KNEE])
        stance = sets.get("r2_stance")
        if stance is not None and bool(stance.any()) and "xt_stance_base" in obs.keys():
            h = a.shape[-1] // ONE_STEP_WIDTH
            jp0 = h * 9 + 16 * (h - 1)                                         # joint_pos_rel, newest frame
            rows = stance.nonzero().squeeze(1)
            q_rel = a[rows][:, jp0:jp0 + 16]
            corr = (-self._r3_gain * q_rel).clamp(-self._r3_cap, self._r3_cap) / ACTION_SCALE.to(a.device, a.dtype)
            base = obs["xt_stance_base"][rows].to(tgt.dtype)
            legs = torch.tensor(LEGS, device=a.device)
            tgt = tgt.clone()
            tgt[rows[:, None], legs[None, :]] = base[:, LEGS] + corr[:, LEGS]
        return W, tgt, sets

    def update(self) -> dict[str, float]:
        # the student's mean on every stored transition, frozen for this update (the stance label's base)
        obs_all = self.storage.observations
        T, N = obs_all.batch_size[0], obs_all.batch_size[1]
        flat = obs_all.flatten(0, 1)
        base = torch.empty(T * N, 16, device=self.device)
        with torch.no_grad():
            for i in range(0, T * N, 32768):
                self.actor(flat[i:i + 32768], stochastic_output=True)
                base[i:i + 32768] = self.actor.output_distribution_params[0]
        self.storage.observations["xt_stance_base"] = base.view(T, N, 16)
        try:
            out = super().update()
        finally:
            if "xt_stance_base" in self.storage.observations.keys():
                del self.storage.observations["xt_stance_base"]
        return out
