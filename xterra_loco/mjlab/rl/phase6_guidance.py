"""Fall-adaptive teacher guidance for the Phase6 student fine-tune.

Builds on :class:`.teacher_student.DistillPPO` without changing it.

Phase4/5 fine-tuned the student with PPO plus a behaviour-cloning pull toward
the teacher whose weight decayed on a fixed schedule (0.5 -> 0 over 1500
updates). Once it reached 0 nothing stopped the student drifting: the Phase5
fine-tune traded about 0.3 m/s of speed for safety, and nothing pulled it back.
Here the BC weight follows the student's own fall rate, in the spirit of
teacher-guided RL (TGRL, Shenfeld et al., ICML 2023), which balances the RL
and imitation objectives by how the policy is doing rather than by the clock:

    base(t)  = the scheduled decay, bc_coef -> bc_coef_end (kept > 0 as a floor)
    ref      = mean fall rate over the first ``ref_updates`` updates (the
               distilled student, which still acts like the teacher)
    ema      = EMA of the fall rate per rollout (falls = dones that are not
               time-outs, per env-step)
    gap      = clamp((ema - ref) / ref, 0, 2)
    bc_coef  = clamp(base(t) + guidance_gain * gap, base(t), guidance_max)

So the teacher pulls harder exactly while the student is falling more than the
policy it started from, and lets go while the student is at least as safe.
Logged as ``distill/fall_rate``, ``distill/fall_ref``, ``distill/guidance_gap``
and (as before) ``distill/bc_coef``.
"""

from __future__ import annotations

import torch

from .teacher_student import DistillPPO


class AdaptiveDistillPPO(DistillPPO):
    def __init__(self, *args, guidance_gain: float = 0.5, guidance_max: float = 1.0,
                 ref_updates: int = 50, fall_ema: float = 0.95, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.guidance_gain = float(guidance_gain)
        self.guidance_max = float(guidance_max)
        self.ref_updates = int(ref_updates)
        self.fall_ema_decay = float(fall_ema)
        self._roll_falls = 0.0
        self._roll_steps = 0.0
        self._ref_sum = 0.0
        self._ref_n = 0
        self.fall_ref: float | None = None
        self.fall_rate_ema: float | None = None

    # ---- signal
    def process_env_step(self, obs, rewards, dones, extras) -> None:
        super().process_env_step(obs, rewards, dones, extras)
        d = dones.to(torch.bool).flatten()
        t = extras.get("time_outs")
        falls = d & ~t.to(d.device, torch.bool).flatten() if t is not None else d
        self._roll_falls += float(falls.sum())
        self._roll_steps += float(d.numel())

    def _close_rollout(self) -> None:
        if self._roll_steps <= 0:
            return
        rate = self._roll_falls / self._roll_steps
        self._roll_falls = self._roll_steps = 0.0
        if self.fall_ref is None:
            self._ref_sum += rate
            self._ref_n += 1
            if self._ref_n >= self.ref_updates:
                self.fall_ref = max(self._ref_sum / self._ref_n, 1e-5)
        a = self.fall_ema_decay
        self.fall_rate_ema = rate if self.fall_rate_ema is None else a * self.fall_rate_ema + (1 - a) * rate

    def guidance_gap(self) -> float:
        if self.fall_ref is None or self.fall_rate_ema is None:
            return 0.0
        return min(2.0, max(0.0, (self.fall_rate_ema - self.fall_ref) / self.fall_ref))

    # ---- schedule
    def current_bc_coef(self) -> float:
        base = super().current_bc_coef()
        return min(max(base + self.guidance_gain * self.guidance_gap(), base), max(self.guidance_max, base))

    def update(self) -> dict[str, float]:
        self._close_rollout()
        out = super().update()
        out["distill/fall_rate"] = float(self.fall_rate_ema or 0.0)
        out["distill/fall_ref"] = float(self.fall_ref or 0.0)
        out["distill/guidance_gap"] = self.guidance_gap()
        return out

    # ---- checkpoint
    def save(self) -> dict:
        saved = super().save()
        saved["guidance_state"] = {"fall_ref": self.fall_ref, "fall_rate_ema": self.fall_rate_ema,
                                   "ref_sum": self._ref_sum, "ref_n": self._ref_n}
        return saved

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        resume = super().load(loaded_dict, load_cfg, strict)
        g = loaded_dict.get("guidance_state")
        if resume and g:
            self.fall_ref = g.get("fall_ref")
            self.fall_rate_ema = g.get("fall_rate_ema")
            self._ref_sum = float(g.get("ref_sum", 0.0))
            self._ref_n = int(g.get("ref_n", 0))
        return resume
