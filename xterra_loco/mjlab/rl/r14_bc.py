"""rl_ownfast stage r14 (2 Dec 2026; plans/rl_ownfast/36_*.md): top-speed tracking with a per-delay teacher.

Measured (plan 36): every stage since r7t learned r6a2's top speed (6.28 / 6.39 / 6.33 m/s at 0 / 15 / 20 ms) from the
r5 mid-speed teacher on rows up to command 6.5, so r9tb holds 6.26 / 6.34 / 6.33 at command 6.5 and 6.30 at 0 ms for
any command. The levers that lift the top speed depend on the delay (stroke at 0 ms, rear-thigh lead at 15 / 20 ms),
so the teacher is chosen per episode delay.

r7t2's trainer (R7BCPPO: r6 lateral + r5 per-delay mid-speed teacher, whose band the launcher ends at 6.0) plus, on
clean, straight, settled rows with newest command >= XT_R14_LO (6.0) and a known delay: the label of the teacher for
that delay (XT_R14_JITS = "lag:path,..." in physics steps; a delay without a teacher keeps the anchor label), blended
from the anchor over XT_R14_LO .. XT_R14_FULL (6.0 -> 6.5) and over the XT_R1_RAMP updates, row weight XT_R14_W (3; the
rows of a delay without a teacher get the same weight on the anchor label). Optional per-delay command calibration
(XT_R14_CAL json, the r5 / fit_cal format, measured on the teachers): the teacher sees the command at which it runs
the requested speed, inside the table only and at most XT_R14_CAP (0.15) m/s away from the request. The student sees
the requested command and no delay. Logs the row share per delay and per command bin, and the label shift."""

from __future__ import annotations

import os

import torch

from xterra_loco.mjlab.rl.estimator import ONE_STEP_WIDTH
from xterra_loco.mjlab.rl.r2a2_bc import _interp
from xterra_loco.mjlab.rl.r5_bc import load_cal
from xterra_loco.mjlab.rl.r7_bc import R7BCPPO


def parse_jits(spec: str) -> dict[int, str]:
    out = {}
    for part in spec.split(","):
        if part.strip():
            k, p = part.split(":", 1)
            out[int(k)] = p
    return out


def top_command(c: torch.Tensor, lag: torch.Tensor, cal: dict, cap: float) -> torch.Tensor:
    """Teacher-side command [n, h] for requested speed ``c`` and delay ``lag`` [n]: inverse of the teacher's measured
    speed curve inside its table (outside: the request), the change capped at +-cap."""
    out = c.clone()
    for k, (spd, cmd) in cal.items():
        m = lag == k
        if bool(m.any()):
            x = c[m]
            inside = (x >= spd[0]) & (x <= spd[-1])
            y = _interp(x, spd, cmd)
            out[m] = torch.where(inside, x + (y - x).clamp(-cap, cap), x)
    return out


class R14BCPPO(R7BCPPO):
    def __init__(self, actor, critic, storage, **kw) -> None:
        super().__init__(actor, critic, storage, **kw)
        g = lambda k, d: float(os.environ.get(k, d))  # noqa: E731
        self._r14_paths = parse_jits(os.environ.get("XT_R14_JITS", ""))
        assert self._r14_paths, "r14 needs XT_R14_JITS (lag:path,...)"
        for p in self._r14_paths.values():
            assert os.path.isfile(p), f"r14 teacher not found: {p}"
        self._r14_jits: dict[int, torch.jit.ScriptModule] = {}
        self._r14_lags = [int(x) for x in os.environ.get("XT_R14_LAGS", "0,2,3,4,6").split(",")]
        self._r14_lo, self._r14_full = g("XT_R14_LO", "6.0"), g("XT_R14_FULL", "6.5")
        self._r14_w, self._r14_cap = g("XT_R14_W", "3.0"), g("XT_R14_CAP", "0.15")
        cal = os.environ.get("XT_R14_CAL", "")
        self._r14_cal = load_cal(cal) if cal else {}
        self._r14_log: dict[str, float] = {}
        # r14c (Codex): anchor label at this weight on all 16 outputs of obstacle rows and loaded stop rows, applied
        # after every other teacher / relax (0 = off)
        self._r14_hold_w = g("XT_R14_HOLD_W", "0")
        print(f"[INFO] R14BCPPO: per-delay top teachers {self._r14_paths} on straight settled rows, command >= "
              f"{self._r14_lo} (full at {self._r14_full}), weight {self._r14_w}, delays {self._r14_lags}, calibration "
              f"{cal or 'none'} (cap {self._r14_cap})")

    def _r14_teacher(self, k: int, x):
        if k not in self._r14_jits:
            self._r14_jits[k] = torch.jit.load(self._r14_paths[k], map_location=x.device).eval()
        return self._r14_jits[k](x)

    def _r1_weights(self, obs):
        W, tgt, sets = super()._r1_weights(obs)
        a = obs["actor"]
        if "xt_r5_lag" not in obs.keys():
            return W, tgt, sets
        lag = obs["xt_r5_lag"].reshape(a.shape[0]).round().long()
        h = a.shape[-1] // ONE_STEP_WIDTH
        idx = torch.arange(h, device=a.device) * 3
        cx_all, cy_all, cw_all = a[:, idx], a[:, idx + 1], a[:, idx + 2]
        cx = cx_all[:, -1]
        settled = (cx_all - cx.unsqueeze(1)).abs().amax(dim=1) < 1e-4
        straight = (cy_all.abs().amax(dim=1) < 0.05) & (cw_all.abs().amax(dim=1) < 0.1)
        clean = ~sets["r1_obst"] & ~sets["r1_loaded"] & ~sets["r1_stop"]
        known = torch.zeros_like(clean)
        for k in self._r14_lags:
            known |= lag == k
        rows = clean & settled & straight & known & (cx >= self._r14_lo)
        if "r5_mid_teach" in sets:
            assert not bool((rows & sets["r5_mid_teach"]).any()), "r14 rows overlap the r5 band (XT_R5_HI > XT_R14_LO)"
        s = self._ramp()
        b = ((cx - self._r14_lo) / max(self._r14_full - self._r14_lo, 1e-6)).clamp(0, 1)
        shift, nlab = 0.0, 0
        if bool(rows.any()):
            W = W.clone()
            W[rows] = self._r14_w
            tgt = tgt.clone()
            for k, _ in self._r14_paths.items():
                m = rows & (lag == k)
                if not bool(m.any()):
                    continue
                x = a[m].clone()
                if self._r14_cal:
                    x[:, idx] = top_command(x[:, idx], lag[m], self._r14_cal, self._r14_cap)
                lab = self._r14_teacher(k, x).to(tgt.dtype)
                d = (s * b[m]).unsqueeze(1) * (lab - tgt[m])
                shift += float(d.abs().mean(dim=1).sum())
                nlab += int(m.sum())
                tgt[m] = tgt[m] + d
        if self._r14_hold_w > 0:
            hold = sets["r1_obst"] | (sets["r1_loaded"] & sets["r1_stop"])
            assert not bool((hold & rows).any())
            if bool(hold.any()):
                ref = self._ref()
                k = hold.nonzero().squeeze(1)
                ref(obs[k], stochastic_output=True)
                tgt = tgt.clone()
                W = W.clone()
                tgt[k] = ref.output_distribution_params[0].detach().to(tgt.dtype)
                W[k] = self._r14_hold_w
            sets = dict(sets)
            sets["r14_hold"] = hold
        log = {"r14_rows": float(rows.float().mean()), "r14_label_shift": shift / max(nlab, 1)}
        if "r14_hold" in sets:
            log["r14_hold_rows"] = float(sets["r14_hold"].float().mean())
        for k in self._r14_lags:
            log[f"r14_rows_lag{k}"] = float((rows & (lag == k)).float().mean())
        for nm, lo, hi in (("6.0", 6.0, 6.5), ("6.5", 6.5, 6.75), ("6.75", 6.75, 99.0)):
            log[f"r14_rows_cmd{nm}"] = float((rows & (cx >= lo) & (cx < hi)).float().mean())
        self._r14_log = log
        sets = dict(sets)
        sets["r14_top_teach"] = rows
        return W, tgt, sets

    def update(self) -> dict[str, float]:
        self._r14_log = {}
        out = super().update()
        out.update(self._r14_log)
        return out
