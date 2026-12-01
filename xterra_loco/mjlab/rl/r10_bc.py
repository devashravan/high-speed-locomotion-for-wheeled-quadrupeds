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
        print(f"[INFO] R10BCPPO: teacher {self._r10_path} on turf cohort rows, straight, all commands >= {self._r10_cx}, "
              f"weight {self._r10_w}")

    def process_env_step(self, obs, rewards, dones, extras) -> None:
        f = extras.get("r10_turf") if extras else None
        if f is not None and self._r10_turf_env is None:
            self._r10_turf_env = f.to(self.device).float().view(-1).clone()
        super().process_env_step(obs, rewards, dones, extras)

    def _r10_teacher(self, x):
        if self._r10_jit is None:
            self._r10_jit = torch.jit.load(self._r10_path, map_location=x.device)
            self._r10_jit.eval()
        return self._r10_jit(x)

    def _r1_weights(self, obs):
        W, tgt, sets = super()._r1_weights(obs)
        if KEY not in obs.keys() or not self._r10_path:          # round 2 (33): no teacher, the field cohort only
            return W, tgt, sets
        a = obs["actor"]
        h = a.shape[-1] // ONE_STEP_WIDTH
        idx = torch.arange(h, device=a.device) * 3
        cx_all, cy_all, cw_all = a[:, idx], a[:, idx + 1], a[:, idx + 2]
        straight = (cy_all.abs().amax(dim=1) < 0.05) & (cw_all.abs().amax(dim=1) < 0.1)
        clean = ~sets["r1_obst"] & ~sets["r1_loaded"] & ~sets["r1_stop"]
        rows = (obs[KEY].reshape(a.shape[0]) > 0.5) & clean & straight & (cx_all.amin(dim=1) >= self._r10_cx)
        if bool(rows.any()):
            lab = self._r10_teacher(a[rows]).to(tgt.dtype)
            s = self._ramp()
            tgt = tgt.clone()
            tgt[rows] = tgt[rows] + s * (lab - tgt[rows])
            W = W.clone()
            W[rows] = self._r10_w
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
        return out
