"""rl_ownfast stage r6a (30 Nov 2026): R3BCPPO plus a hip-hold teacher and a lateral teacher (agreed plan 17).

Both are TRAINING targets only; the exported policy is the same network with the same inputs.

  hip hold   Measured (r4s @89, friction 0.2, launch to 7 m/s): the policy asks for hips within about +-6 deg while the
             front legs slide out to +-30 deg against the hip PD and the body drops 10 cm. A restoring correction on
             the wrapped policy (scripts/rl_ownfast/hipk_wrap.py) cut the splay to 13.5 deg with no dash cost.
             Rows by observables only: straight command in all six frames, a moving command, not a stance row, not a
             moving stop. hip label = parent label - clip(XT_R6_HIP_K * dead(q_hip, XT_R6_HIP_BAND), +-XT_R6_HIP_CAP)
             / 0.125 (q_hip = measured hip angle, newest frame); hip weight 1. Zero inside the dead band.
  lateral    The parent runs sideways at less than the command (0.5 -> 0.14 m/s, 1.0 -> 0.51, vx-dependent) and
             saturates near 0.55 m/s. On flat, unloaded, settled rows with a lateral command (the r6 cohort) the label
             is the parent evaluated at the lateral command that gives the requested speed (XT_R6_LAT_CAL, measured
             per forward speed); weight XT_R6_LAT_W (1; r6a2 3) on all 16 outputs. Requests above what the parent reaches get its fastest.
  reverse    (r6a3, optional: XT_R6_REV_JIT + XT_R6_REV_CAL) The base backs up at far less than the command (-1.0 ->
             -0.48 m/s, -3.0 -> -0.99; pure wheel rolling, the same at 0 and 20 ms delay). On flat, unloaded, settled
             straight rows commanded XT_R6_REV_LO .. XT_R6_REV_HI (-1.05 .. -0.3) the label is the base at the
             reverse command that gives the requested speed; weight XT_R6_REV_W. Replaces r2a2's reverse label there.
DO NOT re-apply the hip hold on a base that already learned it (set XT_R6_HIP_K=0): the label is "anchor minus the
correction", so every stage adds the correction again and the hip feedback gain grows. Measured 1 Dec: r6a2 @70 (two
applications) with one more (hipk_wrap, k 2) falls in the 40 ms dash and at kp 1.2 + 30 ms; this is the margin loss
of r6a3, r6b and the first r7t.
Not re-applied: r5t's mid-speed labels (the anchor is r5t itself; stacking the inverse map would overshoot).
"""

from __future__ import annotations

import json
import os

import torch

from xterra_loco.mjlab.rl.estimator import ONE_STEP_WIDTH
from xterra_loco.mjlab.rl.r2a2_bc import _interp
from xterra_loco.mjlab.rl.r3_bc import R3BCPPO

HIPS = [0, 4, 8, 12]
HIP_SCALE = 0.125                                            # deploy.yaml hip action scale, rad per action unit


def hip_hold(q_hip: torch.Tensor, k: float, band: float, cap: float) -> torch.Tensor:
    """Hip label offset in action units for measured hip angles ``q_hip`` [n, 4] (rad, default 0)."""
    dead = q_hip - q_hip.clamp(-band, band)
    return -(k * dead).clamp(-cap, cap) / HIP_SCALE


def load_lat_cal(path: str):
    with open(path) as f:
        raw = json.load(f)
    vx, cmd, spd = raw["vx"], raw["cmd"], raw["speed"]
    assert len(spd) == len(vx) and all(len(s) == len(cmd) for s in spd), "lateral table shape"
    assert all(b > a for a, b in zip(vx, vx[1:])) and all(b > a for a, b in zip(cmd, cmd[1:]))
    assert all(all(b > a for a, b in zip(s, s[1:])) for s in spd), "lateral speeds must rise with the command"
    return [float(v) for v in vx], [float(v) for v in cmd], [[float(v) for v in s] for s in spd]


def lat_command(cy: torch.Tensor, cx: torch.Tensor, cal) -> torch.Tensor:
    """Teacher-side lateral command for requested lateral speed ``cy`` at forward command ``cx`` (same shape).
    Inverse of the table at each tabulated forward speed (end values held), linear in the forward speed between."""
    vx, cmd, spd = cal
    a = cy.abs()
    per = torch.stack([_interp(a, s, cmd) for s in spd], dim=-1)             # [..., len(vx)]
    x = cx.abs().clamp(vx[0], vx[-1])
    out = per[..., 0]
    for i in range(1, len(vx)):
        w = ((x - vx[i - 1]) / (vx[i] - vx[i - 1])).clamp(0, 1)
        out = torch.where(x >= vx[i - 1], per[..., i - 1] + w * (per[..., i] - per[..., i - 1]), out)
    return torch.sign(cy) * out


class R6BCPPO(R3BCPPO):
    def __init__(self, actor, critic, storage, **kw) -> None:
        super().__init__(actor, critic, storage, **kw)
        g = lambda k, d: float(os.environ.get(k, d))  # noqa: E731
        self._hk, self._hband, self._hcap = g("XT_R6_HIP_K", "2.0"), g("XT_R6_HIP_BAND", "0.10"), g("XT_R6_HIP_CAP", "0.15")
        self._l_path = os.environ.get("XT_R6_LAT_JIT", "")
        assert self._l_path and os.path.isfile(self._l_path), f"r6a needs XT_R6_LAT_JIT (the base jit), got {self._l_path!r}"
        self._l_cal = load_lat_cal(os.environ["XT_R6_LAT_CAL"])
        self._l_lo, self._l_hi, self._l_vx = g("XT_R6_LAT_LO", "0.05"), g("XT_R6_LAT_HI", "0.55"), g("XT_R6_LAT_VX", "2.2")
        self._l_w = g("XT_R6_LAT_W", "1.0")                      # BC weight of the lateral teacher rows (r6a2: 3)
        self._l_jit = None
        self._v_path = os.environ.get("XT_R6_REV_JIT", "")
        self._v_jit, self._v_cal = None, None
        if self._v_path:
            assert os.path.isfile(self._v_path), self._v_path
            with open(os.environ["XT_R6_REV_CAL"]) as f:
                raw = json.load(f)
            self._v_cal = ([float(v) for v in raw["speed"]], [float(v) for v in raw["cmd"]])
            assert all(b > a for a, b in zip(self._v_cal[0], self._v_cal[0][1:])), "reverse speeds must rise"
            assert all(b > a for a, b in zip(self._v_cal[1], self._v_cal[1][1:])), "reverse commands must rise"
            self._v_lo, self._v_hi, self._v_w = g("XT_R6_REV_LO", "-1.05"), g("XT_R6_REV_HI", "-0.3"), g("XT_R6_REV_W", "1.0")
            print(f"[INFO] R6BCPPO: reverse teacher {self._v_path} on commands {self._v_lo} .. {self._v_hi}, row "
                  f"weight {self._v_w}")
        self._l_checked = False
        self._r6_log = {}
        print(f"[INFO] R6BCPPO: hip hold k {self._hk} band {self._hband} rad cap {self._hcap} rad; lateral teacher "
              f"{self._l_path}, requested |vy| {self._l_lo} - {self._l_hi} m/s at 0 <= vx <= {self._l_vx}, row weight {self._l_w}")

    def _lat_teacher(self, x):
        if self._l_jit is None:
            self._l_jit = torch.jit.load(self._l_path, map_location=x.device)
            self._l_jit.eval()
        return self._l_jit(x)

    def _r1_weights(self, obs):
        W, tgt, sets = super()._r1_weights(obs)
        a = obs["actor"]
        h = a.shape[-1] // ONE_STEP_WIDTH
        idx = torch.arange(h, device=a.device) * 3
        cx_all, cy_all, cw_all = a[:, idx], a[:, idx + 1], a[:, idx + 2]
        cx, cy = cx_all[:, -1], cy_all[:, -1]
        s = self._ramp()
        clean = ~sets["r1_obst"] & ~sets["r1_loaded"]
        no_turn = cw_all.abs().amax(dim=1) < 0.1
        stance = sets.get("r2_stance", torch.zeros_like(clean))
        tgt = tgt.clone()
        # ---- lateral teacher: flat, unloaded, settled lateral rows ----
        settled = ((cy_all - cy.unsqueeze(1)).abs().amax(dim=1) < 1e-4) & ((cx_all - cx.unsqueeze(1)).abs().amax(dim=1) < 1e-4)
        lat = (clean & settled & no_turn & ~sets["r1_stop"] & (cy.abs() > self._l_lo) & (cy.abs() <= self._l_hi)
               & (cx >= -0.05) & (cx <= self._l_vx))
        if not self._l_checked and a.shape[0] > 0:                 # once: unmapped teacher == anchor
            self._l_checked = True
            k = min(a.shape[0], 4096)
            ref = self._ref()
            ref(obs[:k], stochastic_output=True)
            d = (self._lat_teacher(a[:k]).to(tgt.dtype) - ref.output_distribution_params[0].detach()).abs()
            print(f"[INFO] R6BCPPO: lateral teacher vs anchor on unmapped rows: max |diff| {float(d.max()):.5f}")
        shift = 0.0
        if bool(lat.any()):
            x = a[lat].clone()
            x[:, idx + 1] = lat_command(x[:, idx + 1], x[:, idx], self._l_cal)
            lab = self._lat_teacher(x).to(tgt.dtype)
            shift = float((lab - tgt[lat]).abs().mean())
            tgt[lat] = tgt[lat] + s * (lab - tgt[lat])
            W[lat] = self._l_w
        # ---- reverse teacher: flat, unloaded, settled straight reverse rows ----
        rev = torch.zeros_like(clean)
        if self._v_cal is not None:
            straight6 = (cy_all.abs().amax(dim=1) < 0.05) & no_turn
            cx_set = (cx_all - cx.unsqueeze(1)).abs().amax(dim=1) < 1e-4
            rev = clean & cx_set & straight6 & ~sets["r1_stop"] & (cx >= self._v_lo) & (cx <= self._v_hi)
            if bool(rev.any()):
                if self._v_jit is None:
                    self._v_jit = torch.jit.load(self._v_path, map_location=a.device)
                    self._v_jit.eval()
                x = a[rev].clone()
                x[:, idx] = _interp(x[:, idx], self._v_cal[0], self._v_cal[1])
                lab = self._v_jit(x).to(tgt.dtype)
                tgt[rev] = tgt[rev] + s * (lab - tgt[rev])
                W[rev] = self._v_w
        # ---- hip hold: straight moving rows (not stance, not a moving stop, not lateral / turning) ----
        straight = (cy_all.abs().amax(dim=1) < 0.05) & no_turn
        hold = straight & ~sets["stand"] & ~stance & ~sets["r1_stop"]
        jp0 = h * 9 + 16 * (h - 1)                                 # joint_pos_rel, newest frame
        hips = torch.tensor(HIPS, device=a.device)
        corr = hip_hold(a[:, jp0:jp0 + 16][:, hips], self._hk, self._hband, self._hcap).to(tgt.dtype)
        active = hold & (corr.abs().amax(dim=1) > 0)
        if bool(active.any()):
            rows = active.nonzero().squeeze(1)
            tgt[rows[:, None], hips[None, :]] += s * corr[rows]
            W[rows[:, None], hips[None, :]] = torch.maximum(W[rows[:, None], hips[None, :]], torch.ones((), device=a.device))
        self._r6_log = {"r6_lat_teach_frac": float(lat.float().mean()), "r6_lat_label_shift": shift,
                        "r6_hip_hold_frac": float(active.float().mean()),
                        "r6_rev_teach_frac": float(rev.float().mean()),
                        "r6_hip_hold_corr": float(corr[active].abs().mean()) if bool(active.any()) else 0.0}
        sets = dict(sets)
        sets["r6_lat_teach"] = lat
        sets["r6_hip_hold"] = active
        sets["r6_rev_teach"] = rev
        return W, tgt, sets

    def update(self) -> dict[str, float]:
        out = super().update()
        out.update(self._r6_log)
        return out
