"""rl_ownfast stage r2a2 (30 Nov 2026): R2BCPPO plus a low-speed teacher and a measured-pose stance correction.

Agreed plan ``plans/rl_ownfast/10_agreed_plan_r2a2.md`` (combined version, owner's choice). Everything is a TRAINING
target only: the student always observes the requested command, and nothing of this is exported with the policy.

  low teacher    flat, unloaded, settled (all six history frames carry the same command), straight rows with
                 0.2 <= |vx command| <= 2.0: label = the frozen teacher JIT (XT_R2_TEACHER_JIT, r1b @89) evaluated on a
                 COPY of the observation whose forward command in every history frame is mapped through the inverse
                 of the teacher's measured command -> speed curve (``analysis/calib_r1b``, flat, flipped law, noise).
                 The correction is tapered to zero at the band edges; reverse is limited to the trained -1.0 command.
                 Weight 1 on all 16 outputs, blended in from the parent over XT_R1_RAMP actor updates.
  low reward     other straight low-speed rows (rough tile or payload): wheel BC weight XT_R2A2_LOW_OTHER_WHEEL_W (0:
                 fully released, the tracking reward drives them); legs keep their row weight.
  stance         flat, unloaded stance rows: leg label = parent action + the measured pose error converted to action
                 units, clipped to +-XT_R2A2_STANCE_CAP rad (default 0.15); weight 1; wheel label 0 (r1 rule). With PD
                 control a measured angle needs a target offset of about tau / Kp; correcting by the measured error
                 moves the label toward the target that holds the calibrated angle, which action 0 does not (r1 @50).
"""

from __future__ import annotations

import os

import torch

from xterra_loco.mjlab.rl.estimator import ONE_STEP_WIDTH
from xterra_loco.mjlab.rl.r1_bc import N_FEAT, WHEELS
from xterra_loco.mjlab.rl.r2_bc import LEGS, R2BCPPO

# r1b @89, flat, flipped law, sensor noise; steady mean speed for each command (analysis/calib_r1b, 30 Nov)
CAL_FWD_CMD = [0.3, 0.4, 0.5, 0.6, 0.75, 0.9, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5]
CAL_FWD_SPD = [0.078, 0.153, 0.262, 0.412, 0.575, 0.727, 0.829, 1.054, 1.316, 1.643, 1.919, 2.386]
CAL_REV_CMD = [-0.25, -0.5, -0.75, -1.0]
CAL_REV_SPD = [-0.031, -0.154, -0.278, -0.408]
ACTION_SCALE = torch.tensor([0.125, 0.25, 0.25, 5.0] * 4)        # deploy.yaml (hip, thigh, calf, wheel) x 4


def _interp(x, xp, fp):
    """Piecewise-linear interpolation with end-value extension (torch, any shape)."""
    xp_t = torch.tensor(xp, device=x.device, dtype=x.dtype)
    fp_t = torch.tensor(fp, device=x.device, dtype=x.dtype)
    i = torch.searchsorted(xp_t, x.clamp(xp[0], xp[-1]).contiguous()).clamp(1, len(xp) - 1)
    x0, x1, y0, y1 = xp_t[i - 1], xp_t[i], fp_t[i - 1], fp_t[i]
    return y0 + (x.clamp(xp[0], xp[-1]) - x0) * (y1 - y0) / (x1 - x0)


def calibrated_command(c: torch.Tensor, lo: float = 0.15, hi: float = 2.0, rev_hi: float = 0.6) -> torch.Tensor:
    """Teacher-side forward command for a desired forward speed ``c``. Identity outside the band; the correction is
    tapered over 0.1 m/s at each band edge; reverse is clipped at the trained -1.0."""
    fwd = _interp(c, CAL_FWD_SPD, CAL_FWD_CMD)
    rev = _interp(c, CAL_REV_SPD[::-1], CAL_REV_CMD[::-1]).clamp(min=-1.0)
    a = c.abs()
    taper_f = ((a - lo) / 0.05).clamp(0, 1) * ((hi - a) / 0.1).clamp(0, 1)
    taper_r = ((a - lo) / 0.05).clamp(0, 1) * ((rev_hi - a) / 0.1).clamp(0, 1)
    out = torch.where(c > 0, c + taper_f * (fwd - c), c + taper_r * (rev - c))
    band = torch.where(c > 0, (a >= lo) & (a <= hi), (a >= lo) & (a <= rev_hi))
    return torch.where(band, out, c)


class R2A2BCPPO(R2BCPPO):
    def __init__(self, actor, critic, storage, **kw) -> None:
        super().__init__(actor, critic, storage, **kw)
        g = lambda k, d: float(os.environ.get(k, d))  # noqa: E731
        self._t_path = os.environ.get("XT_R2_TEACHER_JIT", "")
        assert self._t_path and os.path.isfile(self._t_path), f"r2a2 needs XT_R2_TEACHER_JIT, got {self._t_path!r}"
        self._t_jit = None
        self._t_checked = False
        self._low_other_w = g("XT_R2A2_LOW_OTHER_WHEEL_W", "0.0")
        self._stance_cap = g("XT_R2A2_STANCE_CAP", "0.15")
        print(f"[INFO] R2A2BCPPO: low-speed teacher {self._t_path}; other low rows wheel weight {self._low_other_w}; "
              f"stance correction cap {self._stance_cap} rad")

    def _teacher(self, x):
        if self._t_jit is None:
            self._t_jit = torch.jit.load(self._t_path, map_location=x.device)
            self._t_jit.eval()
        return self._t_jit(x)

    def _r1_weights(self, obs):
        W, tgt, sets = super()._r1_weights(obs)
        a = obs["actor"]
        n = a.shape[0]
        if "xt_r1" not in obs.keys():
            return W, tgt, sets
        feat = obs["xt_r1"].reshape(n, N_FEAT).float()
        h = a.shape[-1] // ONE_STEP_WIDTH
        cmd_cols = torch.arange(h, device=a.device) * 3                        # forward command, oldest -> newest
        cx_hist = a[:, cmd_cols]
        cx, cy, cw = a[:, 3 * (h - 1)], a[:, 3 * (h - 1) + 1], a[:, 3 * (h - 1) + 2]
        settled = (cx_hist - cx.unsqueeze(1)).abs().amax(dim=1) < 1e-4
        straight = (a[:, torch.arange(h, device=a.device) * 3 + 1].abs().amax(dim=1) < 0.05) & \
                   (a[:, torch.arange(h, device=a.device) * 3 + 2].abs().amax(dim=1) < 0.1)
        clean = ~sets["r1_obst"] & ~sets["r1_loaded"]
        ac = cx.abs()
        band = (ac >= 0.15) & torch.where(cx > 0, ac <= 2.0, ac <= 0.6)
        s = self._ramp()
        # ---- low-speed teacher on flat, unloaded, settled straight rows ----
        teach = clean & settled & straight & band & ~sets["r1_stop"]
        if not self._t_checked and n > 0:                                     # once: identity map == parent
            self._t_checked = True
            k = min(n, 4096)
            ref = self._ref()
            ref(obs[:k], stochastic_output=True)
            d = (self._teacher(a[:k]).to(tgt.dtype) - ref.output_distribution_params[0].detach()).abs()
            print(f"[INFO] R2A2BCPPO: teacher vs parent on unmapped rows: max |diff| {float(d.max()):.5f} action units")
        if bool(teach.any()):
            x = a[teach].clone()
            x[:, cmd_cols] = calibrated_command(x[:, cmd_cols])
            lab = self._teacher(x).to(tgt.dtype)
            tgt = tgt.clone()
            tgt[teach] = tgt[teach] + s * (lab - tgt[teach])
            W[teach] = 1.0
        # ---- other straight low-speed rows: wheels fully released to the tracking reward ----
        other = ~clean & straight & band & ~sets["r1_stop"]
        W[:, WHEELS] = torch.where(other.unsqueeze(1), torch.full_like(W[:, WHEELS], self._low_other_w), W[:, WHEELS])
        # ---- stance: measured-pose correction on flat, unloaded stance rows ----
        stance = sets.get("r2_stance")
        if stance is not None and bool(stance.any()):
            jp0 = h * 9 + 16 * (h - 1)                                         # joint_pos_rel, newest frame
            q_rel = a[stance][:, jp0:jp0 + 16]                                 # measured q - default (wheels 0)
            scale = ACTION_SCALE.to(a.device, a.dtype)
            corr = (-q_rel).clamp(-self._stance_cap, self._stance_cap) / scale
            tgt = tgt.clone()
            legs = torch.tensor(LEGS, device=a.device)
            tgt[stance.nonzero().squeeze(1)[:, None], legs[None, :]] += s * corr[:, LEGS]
            W[:, LEGS] = torch.where(stance.unsqueeze(1), torch.ones_like(W[:, LEGS]), W[:, LEGS])
        sets = dict(sets)
        sets["r2a2_teach"] = teach
        sets["r2a2_other_low"] = other
        return W, tgt, sets
