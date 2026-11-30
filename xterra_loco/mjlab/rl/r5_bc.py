"""rl_ownfast stage r5t (30 Nov 2026): R3BCPPO plus a mid-speed tracking teacher calibrated per actuator delay.

Owner: tracking at 3 - 4.5 m/s commands is off by about 0.5 m/s. Measured on r4s @89 (flat, flipped law, noise): a
steady under-speed of 0.26 - 0.63 m/s at 0 ms delay, the same in p2 and r3a (every stage held this band to its parent),
and the speed for one command rises with the delay (cmd 4.5: 4.07 at 0 ms, 4.59 at 20 ms).

Teacher (training target only, as r2a2's low-speed teacher): the frozen base policy (XT_R5_MID_JIT) evaluated on a COPY
of the observation whose forward command in every history frame is replaced by the command at which the base itself
runs the requested speed, read from the base's measured command -> speed table for THIS env's delay (XT_R5_CAL, json
written by scripts/rl_ownfast/fit_cal.py; the delay is a training-side quantity passed as extras["r5_lag"]). The
student observes the requested command and no delay, so it has to tell the delay from its own history.
Rows: flat, unloaded, straight, settled (six equal command frames), not a moving stop, delay known, command inside
[XT_R5_LO, XT_R5_HI] (2.0 - 5.5: below the sprint set, whose release is left alone); the correction is tapered to zero over XT_R5_TAPER m/s at both ends. Weight 1 on all 16 outputs,
blended in over XT_R1_RAMP actor updates.
"""

from __future__ import annotations

import json
import os

import torch

from xterra_loco.mjlab.rl.estimator import ONE_STEP_WIDTH
from xterra_loco.mjlab.rl.r2a2_bc import _interp
from xterra_loco.mjlab.rl.r3_bc import R3BCPPO


def load_cal(path: str) -> dict[int, tuple[list[float], list[float]]]:
    """{delay in physics steps: (speed grid ascending, command that gives it)} from the calibration json."""
    with open(path) as f:
        raw = json.load(f)
    cal = {}
    for k, v in raw["lags"].items():
        spd, cmd = [float(x) for x in v["speed"]], [float(x) for x in v["cmd"]]
        assert len(spd) == len(cmd) >= 2 and all(b > a for a, b in zip(spd, spd[1:])), (k, spd)
        assert all(b > a for a, b in zip(cmd, cmd[1:])), (k, cmd)
        cal[int(k)] = (spd, cmd)
    return cal


def mid_command(c: torch.Tensor, lag: torch.Tensor, cal: dict, lo: float, hi: float, taper: float) -> torch.Tensor:
    """Teacher-side forward command for requested speed ``c`` [n, h] and delay ``lag`` [n] (physics steps; a delay
    that is not in the table keeps the requested command). Identity outside [lo, hi]."""
    out = c.clone()
    w = ((c - lo) / taper).clamp(0, 1) * ((hi - c) / taper).clamp(0, 1)
    for k, (spd, cmd) in cal.items():
        m = lag == k
        if bool(m.any()):
            x = c[m]
            # inside the table: the inverse curve; outside it: the offset of the nearest table end
            y = _interp(x, spd, cmd) + (x - x.clamp(spd[0], spd[-1]))
            out[m] = x + w[m] * (y - x)
    return out


class R5BCPPO(R3BCPPO):
    def __init__(self, actor, critic, storage, **kw) -> None:
        super().__init__(actor, critic, storage, **kw)
        g = lambda k, d: float(os.environ.get(k, d))  # noqa: E731
        self._m_path = os.environ.get("XT_R5_MID_JIT", "")
        assert self._m_path and os.path.isfile(self._m_path), f"r5t needs XT_R5_MID_JIT, got {self._m_path!r}"
        self._m_cal = load_cal(os.environ["XT_R5_CAL"])
        self._m_lo, self._m_hi, self._m_taper = g("XT_R5_LO", "2.0"), g("XT_R5_HI", "5.5"), g("XT_R5_TAPER", "0.25")
        # r7t: BC weight of the teacher rows (r5t 1) and whether sprint-set rows inside the band get the label too (r5t no)
        self._m_w, self._m_sprint = g("XT_R5_W", "1.0"), g("XT_R5_SPRINT", "0") > 0
        self._m_jit = None
        self._m_checked = False
        st = self.storage
        self._r5_buf = torch.full((st.num_transitions_per_env, st.num_envs), -1.0, device=self.device)
        self._r5_pending = None
        self._r5_seen = False
        self._r5_frac, self._r5_shift = 0.0, 0.0
        print(f"[INFO] R5BCPPO: mid-speed teacher {self._m_path}, table delays {sorted(self._m_cal)} steps, band "
              f"{self._m_lo} - {self._m_hi} m/s, taper {self._m_taper}, row weight {self._m_w}, sprint-set rows "
              f"{'included' if self._m_sprint else 'excluded'}")

    def _mid_teacher(self, x):
        if self._m_jit is None:
            self._m_jit = torch.jit.load(self._m_path, map_location=x.device)
            self._m_jit.eval()
        return self._m_jit(x)

    def process_env_step(self, obs, rewards, dones, extras) -> None:
        # same carry-over as the r1 features: the env wrote the delay before its reset, so on a done row it belongs
        # to the old episode -> unknown (-1) for the first stored step of the new one
        row = self._r5_buf[self.storage.step]
        if self._r5_pending is None:
            row.fill_(-1.0)
        else:
            row.copy_(self._r5_pending)
        f = extras.get("r5_lag") if extras else None
        if f is None:
            self._r5_pending = None
        else:
            self._r5_seen = True
            p = f.to(row.device).float().view(-1).clone()
            p[dones.to(row.device).bool().view(-1)] = -1.0
            self._r5_pending = p
        super().process_env_step(obs, rewards, dones, extras)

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
        clean = ~sets["r1_obst"] & ~sets["r1_loaded"]
        known = torch.zeros_like(clean)
        for k in self._m_cal:
            known |= lag == k
        # below the sprint set (command >= 5.5): its thigh / knee release and labels stay as r3 set them (Codex review)
        rows = clean & settled & straight & known & (cx > self._m_lo) & (cx < self._m_hi) & ~sets["r1_stop"]
        if not self._m_sprint:
            rows = rows & ~sets["sprint"]
        if not self._m_checked and a.shape[0] > 0:                 # once: unmapped teacher == anchor
            self._m_checked = True
            k = min(a.shape[0], 4096)
            ref = self._ref()
            ref(obs[:k], stochastic_output=True)
            d = (self._mid_teacher(a[:k]).to(tgt.dtype) - ref.output_distribution_params[0].detach()).abs()
            print(f"[INFO] R5BCPPO: mid teacher vs anchor on unmapped rows: max |diff| {float(d.max()):.5f}")
        self._r5_shift = 0.0
        if bool(rows.any()):
            x = a[rows].clone()
            x[:, idx] = mid_command(x[:, idx], lag[rows], self._m_cal, self._m_lo, self._m_hi, self._m_taper)
            lab = self._mid_teacher(x).to(tgt.dtype)
            s = self._ramp()
            tgt = tgt.clone()
            self._r5_shift = float((lab - tgt[rows]).abs().mean())     # mean |teacher - anchor label|, action units
            tgt[rows] = tgt[rows] + s * (lab - tgt[rows])
            W[rows] = self._m_w
        self._r5_frac = float(rows.float().mean())
        sets = dict(sets)
        sets["r5_mid_teach"] = rows
        return W, tgt, sets

    def update(self) -> dict[str, float]:
        assert self._r5_seen, "r5t: the env never wrote extras['r5_lag'] (task must be ...-Phase4-R5t)"
        self.storage.observations["xt_r5_lag"] = self._r5_buf.clone()
        try:
            out = super().update()
            out["r5_mid_teach_frac"] = self._r5_frac
            out["r5_mid_label_shift"] = self._r5_shift
        finally:
            if "xt_r5_lag" in self.storage.observations.keys():
                del self.storage.observations["xt_r5_lag"]
        return out
