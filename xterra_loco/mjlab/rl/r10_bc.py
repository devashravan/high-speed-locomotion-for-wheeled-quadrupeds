"""rl_ownfast stage r10 (1 Dec 2026): football-ground teacher on turf sprint rows (plans/rl_ownfast/31_*, 33_*).

Agreed plan (33): r7t2's trainer (R7BCPPO: r6 lateral + r5 per-delay mid-speed teacher) with the BC anchor = the base
(r9tb @89, set by the launcher), plus a stateless wrapper of the base (XT_R10_JIT, the stroke trim that passed the
no-training probe) as the label on rows that are: in the turf / long field cohort (env flag extras["r10_turf"], kept as
trainer-only rollout metadata like r6b's slope flag, outside obs_groups, so no network input changes), unloaded,
off obstacles, straight, not stopping, and with all six history commands >= XT_R10_CX (6.49, i.e. >= 6.5). Row weight
XT_R10_W, labels blended in over XT_R1_RAMP updates. XT_R10_JIT empty = no teacher (round 2: cohort + penalty only). Logs r10_rows (share of rows), r10_rows_n (count, last minibatch).
"""

from __future__ import annotations

import os

import torch

from xterra_loco.mjlab.rl.estimator import ONE_STEP_WIDTH
from xterra_loco.mjlab.rl.r7_bc import R7BCPPO

KEY = "xt_r10_turf"


class R10BCPPO(R7BCPPO):
    def __init__(self, actor, critic, storage, **kw) -> None:
        super().__init__(actor, critic, storage, **kw)
        self._r10_path = os.environ.get("XT_R10_JIT", "")
        assert not self._r10_path or os.path.isfile(self._r10_path), f"XT_R10_JIT not found: {self._r10_path!r}"
        self._r10_jit = None
        self._r10_cx = float(os.environ.get("XT_R10_CX", "6.49"))
        self._r10_w = float(os.environ.get("XT_R10_W", "1.0"))
        self._r10_turf_env = None
        self._r10_log = (0.0, 0.0)
        self._r10_hold_w = float(os.environ.get("XT_R10_HOLD_W", "0"))       # 0 = off (round 2)
        self._r10_turf_legs = float(os.environ.get("XT_R10_TURF_LEGS", "1"))  # 1 = no release
        cols = os.environ.get("XT_R10_TURF_COLS", "")                         # released outputs ("" = all leg outputs)
        self._r10_turf_cols = [int(c) for c in cols.split(",") if c] or [i for i in range(16) if i % 4 != 3]
        self._r10_hold_frac = 0.0
        self._r10_all = os.environ.get("XT_R10_TEACH_ALL", "0") == "1"           # r11: teacher on all sprint rows
        self._r10_sprint_legs = float(os.environ.get("XT_R10_SPRINT_LEGS", "1"))  # r11 speed arm: leg BC scale
        print(f"[INFO] R10BCPPO: teacher on all sprint rows {self._r10_all}, sprint-row leg BC x {self._r10_sprint_legs}")
        print(f"[INFO] R10BCPPO: sprint hold weight {self._r10_hold_w} on non-turf sprint rows, turf sprint rows leg BC "
              f"x {self._r10_turf_legs} on outputs {self._r10_turf_cols}")
        print(f"[INFO] R10BCPPO: teacher {self._r10_path} on turf cohort rows, straight, all commands >= {self._r10_cx}, "
              f"weight {self._r10_w}")

    def process_env_step(self, obs, rewards, dones, extras) -> None:
        f = extras.get("r10_turf") if extras else None
        if f is not None and self._r10_turf_env is None:
            self._r10_turf_env = f.to(self.device).float().view(-1).clone()
        super().process_env_step(obs, rewards, dones, extras)

    def _r10_legmask(self, W):
        m = torch.zeros(1, W.shape[1], dtype=torch.bool, device=W.device)
        m[0, self._r10_turf_cols] = True                           # round 3 (Codex): front calves only (2, 6)
        return m

    def _r10_teacher(self, x):
        if self._r10_jit is None:
            self._r10_jit = torch.jit.load(self._r10_path, map_location=x.device)
            self._r10_jit.eval()
        return self._r10_jit(x)

    def _r1_weights(self, obs):
        W, tgt, sets = super()._r1_weights(obs)
        if KEY not in obs.keys():
            return W, tgt, sets
        a = obs["actor"]
        h = a.shape[-1] // ONE_STEP_WIDTH
        idx = torch.arange(h, device=a.device) * 3
        cx_all, cy_all, cw_all = a[:, idx], a[:, idx + 1], a[:, idx + 2]
        straight = (cy_all.abs().amax(dim=1) < 0.05) & (cw_all.abs().amax(dim=1) < 0.1)
        clean = ~sets["r1_obst"] & ~sets["r1_loaded"] & ~sets["r1_stop"]
        sprint = clean & straight & (cx_all.amin(dim=1) >= self._r10_cx)
        turf = obs[KEY].reshape(a.shape[0]) > 0.5
        if self._r10_all:                                          # r11 (34): the teacher on every sprint row
            turf = torch.ones_like(turf)
        rows = turf & sprint
        # round 3 (33): hold the anchor's sprint on NON-turf sprint rows (all 16 outputs at XT_R10_HOLD_W; r10 drifted
        # 0.11 s without it), and optionally release the leg BC on the turf sprint rows (XT_R10_TURF_LEGS)
        hold = ~turf & sprint
        if self._r10_hold_w > 0 and bool(hold.any()):
            W = W.clone()
            W[hold] = self._r10_hold_w
        if self._r10_turf_legs != 1.0 and bool(rows.any()):
            W = W.clone()
            W[rows.unsqueeze(1) & self._r10_legmask(W)] *= self._r10_turf_legs
        self._r10_hold_frac = float(hold.float().mean())
        if not self._r10_path:                                     # rounds 2 / 3: no teacher on the turf rows
            self._r10_log = (float(rows.float().mean()), float(rows.sum()))
            return W, tgt, sets
        if bool(rows.any()):
            lab = self._r10_teacher(a[rows]).to(tgt.dtype)
            s = self._ramp()
            tgt = tgt.clone()
            tgt[rows] = tgt[rows] + s * (lab - tgt[rows])
            W = W.clone()
            W[rows] = self._r10_w
            if self._r10_sprint_legs != 1.0:                       # r11 speed arm (34): leg BC relaxed after the blend
                f = 1.0 - s * (1.0 - self._r10_sprint_legs)
                legs = torch.zeros(1, W.shape[1], dtype=torch.bool, device=W.device)
                legs[0, 1::4] = True                               # thighs
                legs[0, 2::4] = True                               # calves (Codex: hips and wheels keep the teacher weight)
                W[rows.unsqueeze(1) & legs] *= f
        self._r10_log = (float(rows.float().mean()), float(rows.sum()))
        sets = dict(sets)
        sets["r10_turf_teach"] = rows
        return W, tgt, sets

    def update(self) -> dict[str, float]:
        assert self._r10_turf_env is not None, "r10: the env never wrote extras['r10_turf'] (task must be ...-Phase4-R10)"
        st = self.storage
        st.observations[KEY] = self._r10_turf_env.unsqueeze(0).expand(st.num_transitions_per_env, -1).clone()
        self._r10_log = (float("nan"), float("nan"))
        try:
            out = super().update()
        finally:
            if KEY in st.observations.keys():
                del st.observations[KEY]
        out["r10_rows"], out["r10_rows_n"] = self._r10_log
        out["r10_hold_rows"] = self._r10_hold_frac
        return out
