"""Plan 43 (5 Dec 2026): R14BCPPO (d1b's trainer) with two copy-weight options for the next stage on d1b.

  XT_R43_DR_BCW = w    sprint rows (command >= 5.5, straight) of robots whose leg motors are randomised (env flag
                       extras["dr_mask"], recorded per transition like r5's delay) take w x their copy weight, so PPO
                       adapts the gait to soft / weak / sagging robots; every other row of those robots keeps its weight.
  XT_R43_LOAD_BCW = w  sprint rows of loaded robots (r1_loaded, not a stop row) take w x their copy weight (d1b falls with
                       a front payload at full speed; its anchor has no answer there, so PPO decides).
  XT_R43_LAUNCH_BCW = w  rows of robots in the launch window (env flag extras["launch_mask"], same recorder) take
                       w x their copy weight, so the launch hinge can change the launch posture (round 2).
Rows held by r14 (obstacles, loaded stops) are never re-weighted. All default to 1 (= R14BCPPO)."""

from __future__ import annotations

import os

import torch

from xterra_loco.mjlab.rl.r14_bc import R14BCPPO

TK = [1, 2, 5, 6, 9, 10, 13, 14]     # thigh and calf outputs of the 16 actions ([hip, thigh, calf, wheel] x 4 legs)


class R43BCPPO(R14BCPPO):
    def __init__(self, actor, critic, storage, **kw) -> None:
        super().__init__(actor, critic, storage, **kw)
        self._r43_dr_w = float(os.environ.get("XT_R43_DR_BCW", "1"))
        self._r43_load_w = float(os.environ.get("XT_R43_LOAD_BCW", "1"))
        self._r43_dr_on = os.environ.get("XT_R43_DR", "0") == "1"
        self._r43_buf = None
        self._r43_pending = None
        self._r43_launch_w = float(os.environ.get("XT_R43_LAUNCH_BCW", "1"))
        self._r43_launch_on = self._r43_launch_w != 1.0
        self._r43_launch_ramp = int(os.environ.get("XT_R43_LAUNCH_BCW_RAMP", "20"))
        self._r43_lbuf = None
        self._r43_lpending = None
        self._r43_log: dict[str, float] = {}
        print(f"[INFO] R43BCPPO: copy weight x{self._r43_dr_w} on randomised robots' sprint rows (flag "
              f"{'on' if self._r43_dr_on else 'off'}), x{self._r43_load_w} on loaded sprint rows")

    def act(self, obs):
        # plan 44: XT_R43_STD_TK = f scales the thigh / calf action std once (before the first rollout); with
        # XT_STD_KEEP=1 the parent then freezes every std as it is
        f = float(os.environ.get("XT_R43_STD_TK", "1"))
        if f != 1.0 and not getattr(self, "_r43_std_done", False):
            self._r43_std_done = True
            with torch.no_grad():
                for name, p in self._raw_actor.named_parameters():
                    if "std" in name and p.numel() == 16:
                        idx = torch.tensor(TK, device=p.device)
                        flat = p.view(-1)
                        if "log" in name:
                            flat[idx] += float(torch.log(torch.tensor(f)))
                        else:
                            flat[idx] *= f
                        print(f"[INFO] R43BCPPO: thigh / calf std x{f}: {[round(float(v), 4) for v in flat]}")
        return super().act(obs)

    def process_env_step(self, obs, rewards, dones, extras) -> None:
        if self._r43_dr_on:
            st = self.storage
            if self._r43_buf is None:
                self._r43_buf = torch.zeros(st.num_transitions_per_env, st.num_envs, dtype=torch.bool, device=self.device)
            row = self._r43_buf[st.step]
            if self._r43_pending is None:
                row.zero_()
            else:
                row.copy_(self._r43_pending)
            m = extras.get("dr_mask") if extras else None
            # written before the reset: a done row starts a new robot whose draw is unknown here -> unflagged for a step
            self._r43_pending = (None if m is None else
                                 m.to(row.device).bool().view(-1) & ~dones.to(row.device).bool().view(-1))
        if self._r43_launch_on:
            st = self.storage
            if self._r43_lbuf is None:
                self._r43_lbuf = torch.zeros(st.num_transitions_per_env, st.num_envs, dtype=torch.bool, device=self.device)
            row = self._r43_lbuf[st.step]
            if self._r43_lpending is None:
                row.zero_()
            else:
                row.copy_(self._r43_lpending)
            m = extras.get("launch_mask") if extras else None
            self._r43_lpending = (None if m is None else
                                  m.to(row.device).bool().view(-1) & ~dones.to(row.device).bool().view(-1))
        super().process_env_step(obs, rewards, dones, extras)

    def _r1_weights(self, obs):
        """One multiplier per row and output, the MINIMUM of the factors that apply (never stacked; Codex round 2)."""
        W, tgt, sets = super()._r1_weights(obs)
        n = W.shape[0]
        held = sets.get("r14_hold", torch.zeros(n, dtype=torch.bool, device=W.device))
        sprint = sets["sprint"] & ~held
        f = torch.ones_like(W)
        log = {}
        if self._r43_load_w != 1.0:
            lm = sprint & sets["r1_loaded"] & ~sets["r1_stop"]
            f[lm] = torch.clamp(f[lm], max=self._r43_load_w)
            log["r43_load_sprint_rows"] = float(lm.float().mean())
        if self._r43_dr_w != 1.0 and "xt_r43_dr" in obs.keys():
            dm = (obs["xt_r43_dr"].reshape(n) > 0.5) & sprint
            f[dm] = torch.clamp(f[dm], max=self._r43_dr_w)
            log["r43_dr_sprint_rows"] = float(dm.float().mean())
        if self._r43_launch_on and "xt_r43_launch" in obs.keys():
            # thigh / calf outputs only (hips and wheels keep their copy), ramped 1 -> w over XT_R43_LAUNCH_BCW_RAMP updates
            lm = (obs["xt_r43_launch"].reshape(n) > 0.5) & ~held & ~sets["stand"]
            k = min(1.0, max(0.0, getattr(self, "_updates_done", 0) / max(1, self._r43_launch_ramp)))
            lw = 1.0 - k * (1.0 - self._r43_launch_w)
            cols = torch.tensor(TK, device=W.device)
            sub = f[lm][:, cols]
            f[lm.nonzero().squeeze(1).unsqueeze(1), cols.unsqueeze(0)] = torch.clamp(sub, max=lw)
            log["r43_launch_rows"] = float(lm.float().mean())
            log["r43_launch_bcw_now"] = lw
        if bool((f < 1.0).any()):
            W = W * f
        self._r43_log = log
        return W, tgt, sets

    def update(self) -> dict[str, float]:
        on = self._r43_buf is not None
        if on:
            self.storage.observations["xt_r43_dr"] = self._r43_buf.clone().float().unsqueeze(-1)
        lon = self._r43_lbuf is not None
        if lon:
            self.storage.observations["xt_r43_launch"] = self._r43_lbuf.clone().float().unsqueeze(-1)
        try:
            out = super().update()
            out.update(self._r43_log)
            if on:
                out["r43_dr_frac"] = float(self._r43_buf.float().mean())
            if lon:
                out["r43_launch_frac"] = float(self._r43_lbuf.float().mean())
        finally:
            if on and "xt_r43_dr" in self.storage.observations.keys():
                del self.storage.observations["xt_r43_dr"]
            if lon and "xt_r43_launch" in self.storage.observations.keys():
                del self.storage.observations["xt_r43_launch"]
        return out
