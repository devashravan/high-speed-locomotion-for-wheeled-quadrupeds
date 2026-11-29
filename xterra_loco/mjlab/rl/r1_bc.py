"""rl_ownfast stage r1 (29 Nov 2026): TrackBCPPO with a PER-OUTPUT behaviour-cloning schedule.

Agreed plan item 3 (``plans/rl_ownfast/06_agreed_plan_r1.md``). The anchor stays the ORIGINAL base (``XT_Y_ANCHOR``,
p2 @2160); what changes is how strongly each of the 16 outputs is held on which rows. Rows are classified from the
command in the newest observation frame (as in TrackBCPPO) plus four per-transition features the env writes to
``extras["r1_feat"]`` (``phase4_r1_env_cfg._r1_feat_term``): obstacle tile, loaded, moving stop, standing blend.

Per-output weights W [n, 16], starting from TrackBCPPO's row weight w on every output, later rules win:
  band      clean (flat, unloaded) rows commanded 0.5 < vx < 5.5, not standing   -> all outputs XT_R1_W_BAND (1.0)
            (p2's own stage held exactly these rows at weight 1 through its posture teacher; r1 keeps that hold
            with the parent itself as target)
  relax     straight sprint rows, and moving rows on an obstacle tile            -> thigh / knee x r(s), r: 1 -> XT_R1_RELAX
  manoeuvre loaded rows turning (|wz| >= 0.3), and moving-stop rows               -> hips / wheels max(w, 1), thigh / knee
            r2(s), r2: 1 -> XT_R1_RELAX_MAN
  stand     zero command, not in a moving stop                                    -> WHEEL labels blend from the parent's
            to zero wheel speed by s * stand_blend; leg labels stay the parent's (XT_R1_STAND_ZERO=wheels, default).
            XT_R1_STAND_ZERO=all blends every output to action 0 (the calibrated stance): r1 @50 showed this removes
            the parent's load compensation (10 kg at a rear corner: 19-22 deg roll standing, falls in every loaded
            turn), so it is no longer the default. Weight w (XT_D2_WSTAND).
s = ramp over XT_R1_RAMP actor updates after the critic warm-up. Thigh / knee weights never reach zero.
L_BC = sum_rows mean_j(W_j (mu_j - tgt_j)^2) / number of rows with any weight (TrackBCPPO's normalisation).
Evidence and papers: see the plan file (DAgger, Ross et al. 2011; kickstarting, Schmitt et al. 2018).
"""

from __future__ import annotations

import os

import torch

from xterra_loco.mjlab.rl.estimator import ONE_STEP_WIDTH
from xterra_loco.mjlab.rl.joint_bc import TrackBCPPO

HIPS = [0, 4, 8, 12]
WHEELS = [3, 7, 11, 15]
THIGH_KNEE = [1, 2, 5, 6, 9, 10, 13, 14]
N_FEAT = 4          # obstacle, loaded, stop, stand_blend


class R1BCPPO(TrackBCPPO):
    def __init__(self, actor, critic, storage, **kw) -> None:
        super().__init__(actor, critic, storage, **kw)
        assert not self._p_path, "r1: no posture teacher (XT_D2_P_JIT must be empty); the anchor is the base itself"
        assert self._e_alpha == 0.0, "r1: the wheel bound (XT_D2_E_WPROJ) is not part of r1"
        g = lambda k, d: float(os.environ.get(k, d))  # noqa: E731
        self._r1_w_band = g("XT_R1_W_BAND", "1.0")
        self._r1_relax = g("XT_R1_RELAX", "0.35")
        self._r1_relax_man = g("XT_R1_RELAX_MAN", "0.2")
        self._r1_ramp = max(g("XT_R1_RAMP", "30"), 1.0)
        self._r1_stand = os.environ.get("XT_R1_STAND_ZERO", "wheels")
        assert self._r1_stand in ("wheels", "all", "off"), self._r1_stand
        st = self.storage
        self._r1_buf = torch.zeros(st.num_transitions_per_env, st.num_envs, N_FEAT, device=self.device)
        self._r1_pending = None
        self._r1_seen = False
        print(f"[INFO] R1BCPPO: band {self._r1_w_band} relax {self._r1_relax} manoeuvre {self._r1_relax_man} "
              f"ramp {self._r1_ramp} stand-zero {self._r1_stand}")

    # ---- per-transition features (same carry-over as EstimatorPPO._record_anchor_mask: the env computes them after
    # its step, i.e. for the state the NEXT stored observation comes from) ----
    def process_env_step(self, obs, rewards, dones, extras) -> None:
        row = self._r1_buf[self.storage.step]
        if self._r1_pending is None:
            row.zero_()
            row[:, 3] = 1.0
        else:
            row.copy_(self._r1_pending)
        f = extras.get("r1_feat") if extras else None
        if f is None:
            self._r1_pending = None
        else:
            self._r1_seen = True
            p = f.to(row.device).float().view(-1, N_FEAT).clone()
            d = dones.to(row.device).bool().view(-1)
            p[d] = 0.0
            # r2a2 fix (Codex): the env wrote this feature before the reset, so it describes the OLD episode. Mark
            # the row "loaded, not standing": no release, no stance label (the conservative class) until the next step.
            p[d, 1] = 1.0
            self._r1_pending = p
        super().process_env_step(obs, rewards, dones, extras)

    def _ramp(self) -> float:
        return min(max((self._updates_done - self._actor_freeze) / self._r1_ramp, 0.0), 1.0)

    def _r1_weights(self, obs):
        """(W [n, 16], tgt [n, 16], sets) with the r1 schedule applied on top of TrackBCPPO's targets."""
        w, tgt, sets = super()._d2_target(obs)
        a = obs["actor"]
        n = a.shape[0]
        if "xt_r1" in obs.keys():
            feat = obs["xt_r1"].reshape(n, N_FEAT).float()
        else:
            feat = torch.zeros(n, N_FEAT, device=a.device)
            feat[:, 3] = 1.0
        obstacle, loaded, stop, blend = feat[:, 0] > 0.5, feat[:, 1] > 0.5, feat[:, 2] > 0.5, feat[:, 3]
        h = a.shape[-1] // ONE_STEP_WIDTH
        cx, cy, cw = a[:, 3 * (h - 1)], a[:, 3 * (h - 1) + 1], a[:, 3 * (h - 1) + 2]
        stand_cmd = sets["stand"]
        moving_cmd = ~stand_cmd
        s = self._ramp()
        W = w.unsqueeze(1).expand(n, 16).clone()
        band = ~obstacle & ~loaded & moving_cmd & (cx > 0.5) & (cx < 5.5)
        W[band] = self._r1_w_band
        relax = (sets["sprint"] | (obstacle & moving_cmd))
        r1 = 1.0 - s * (1.0 - self._r1_relax)
        W[:, THIGH_KNEE] = torch.where(relax.unsqueeze(1), W[:, THIGH_KNEE] * r1, W[:, THIGH_KNEE])
        man = (loaded & (cw.abs() >= 0.3)) | stop
        r2 = 1.0 - s * (1.0 - self._r1_relax_man)
        hw = HIPS + WHEELS
        W[:, hw] = torch.where(man.unsqueeze(1), W[:, hw].clamp(min=1.0), W[:, hw])
        W[:, THIGH_KNEE] = torch.where(man.unsqueeze(1), torch.full_like(W[:, THIGH_KNEE], r2), W[:, THIGH_KNEE])
        if self._r1_stand != "off":
            st_rows = stand_cmd & ~stop
            k = (s * blend).clamp(0.0, 1.0).unsqueeze(1)
            cols = list(range(16)) if self._r1_stand == "all" else WHEELS
            tgt = tgt.clone()
            tgt[:, cols] = torch.where(st_rows.unsqueeze(1), tgt[:, cols] * (1.0 - k), tgt[:, cols])   # -> action 0
        sets = dict(sets)
        sets.update({"r1_band": band, "r1_relax": relax, "r1_man": man, "r1_stop": stop, "r1_obst": obstacle,
                     "r1_loaded": loaded})
        return W, tgt, sets

    def _d2_target(self, obs):
        """Row-weight view for TrackBCPPO's own diagnostics (max over outputs)."""
        W, tgt, sets = self._r1_weights(obs)
        return W.amax(dim=1), tgt, sets

    def _bc_loss(self, batch, n):
        if self._updates_done < self._actor_freeze:
            return torch.zeros((), device=self.device)
        mu = self.actor.output_distribution_params[0][:n]
        with torch.no_grad():
            W, tgt, _ = self._r1_weights(batch.observations[:n])
        per = (W * (mu - tgt).square()).mean(dim=-1)
        bc = per.sum() / (W.amax(dim=1) > 0).float().sum().clamp_min(1.0)
        if self._jbc_first:
            self._jbc_first = False
            self._grad_diag(batch, n, bc)
        return bc

    def update(self) -> dict[str, float]:
        assert self._r1_seen, "r1: the env never wrote extras['r1_feat'] (task must be ...-Phase4-R1)"
        self.storage.observations["xt_r1"] = self._r1_buf.clone()
        try:
            out = super().update()
            with torch.no_grad():
                obs_all = self.storage.observations.flatten(0, 1)
                ids = torch.randperm(obs_all.batch_size[0], device=self.device)[:32768]
                o = obs_all[ids]
                W, tgt, sets = self._r1_weights(o)
                self.actor(o, stochastic_output=True)
                d = self.actor.output_distribution_params[0] - tgt
                ref = self._ref()
                ref(o, stochastic_output=True)
                dp = self.actor.output_distribution_params[0] - ref.output_distribution_params[0]
                out["r1_ramp"] = self._ramp()
                for k in ("r1_band", "r1_relax", "r1_man", "r1_stop", "r1_obst", "r1_loaded"):
                    m = sets[k]
                    out[f"{k}_frac"] = float(m.float().mean())
                    if bool(m.any()):
                        out[f"{k}_rmse_tk"] = float(d[m][:, THIGH_KNEE].square().mean().sqrt())
                        out[f"{k}_rmse_hipwheel"] = float(d[m][:, HIPS + WHEELS].square().mean().sqrt())
                        out[f"{k}_dparent_tk"] = float(dp[m][:, THIGH_KNEE].square().mean().sqrt())
                st = sets["stand"] & ~sets["r1_stop"]
                if bool(st.any()):
                    mu_st = self.actor.output_distribution_params[0][st]
                    out["r1_stand_rms_action"] = float(mu_st.square().mean().sqrt())
                    out["r1_stand_rms_wheel"] = float(mu_st[:, WHEELS].square().mean().sqrt())
        finally:
            if "xt_r1" in self.storage.observations.keys():
                del self.storage.observations["xt_r1"]
        return out
