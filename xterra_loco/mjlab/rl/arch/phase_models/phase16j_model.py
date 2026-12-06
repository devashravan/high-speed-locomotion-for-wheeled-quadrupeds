"""Phase16j algorithm: ``AnchorPPO`` with two frozen teachers, each trusted only where it is good.

* HIGH teacher (p16i_100, ``XT16J_TEACHER_HI``): its LEG actions only, and only while already
  running fast and straight: vx command >= ``hi_on`` (full weight from ``hi_full``), the estimated
  forward speed >= ``hi_vhat`` (so the launch from standing, where p16i_100 dips, is left out) and
  |wz command| < ``hi_wz``. Its wheel actions are never copied: the student keeps its own wheels.
* LOW teacher (p16i_1000 itself, ``XT16J_TEACHER_LO``): ALL actions while walking / rolling straight
  at 0.3 <= vx command <= ``lo_max`` with the estimated speed already near the command (not the
  launch, not standing: the nose-down stance before the run is what 16j changes) and |wz| < ``lo_wz``
  (turns are left free so the yaw gait can lift its legs higher). This keeps p16i_1000's legs +
  wheels gait below 3 m/s.

Each anchor is a squared action error averaged over its dims and samples, weighted; the high one fades
``hi_w0 -> hi_w1`` over ``hi_fade`` updates (after the actor freeze), the low one is constant.
"""

from __future__ import annotations

import os

import torch
import torch.nn as nn

from xterra_loco.mjlab.rl.arch.phase_models.phase16b_model import SOFT_BETA, soft_cap
from xterra_loco.mjlab.rl.arch.phase_models.phase16h_model import AnchorPPO


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def _ramp(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    return ((x - lo) / max(hi - lo, 1e-6)).clamp(0.0, 1.0)


def hi_mask16j(vx_cmd, wz_cmd, vx_hat, hi_on=4.0, hi_full=5.0, hi_vhat=3.0, hi_wz=0.5):
    """Weight 0..1 of the high-speed leg teacher per sample."""
    return _ramp(vx_cmd, hi_on, hi_full) * (vx_hat >= hi_vhat).float() * (wz_cmd.abs() < hi_wz).float()


def lo_mask16j(vx_cmd, wz_cmd, vx_hat, lo_min=0.3, lo_max=3.0, lo_wz=0.3, settle=0.6):
    """1 where the low-speed teacher (p16i_1000) is kept: walking / rolling straight, already at speed."""
    return ((vx_cmd >= lo_min) & (vx_cmd <= lo_max) & (wz_cmd.abs() < lo_wz)
            & (vx_hat >= settle * vx_cmd)).float()


def _load(path: str, device) -> nn.Module | None:
    if not path:
        return None
    if not os.path.isfile(path):
        raise SystemExit(f"[ERROR] Phase16j teacher not found: {path}")
    t = torch.jit.load(path, map_location=device).eval()
    for p in t.parameters():
        p.requires_grad_(False)
    return t


class DualAnchorPPO(AnchorPPO):
    def __init__(self, actor, critic, storage, **kwargs) -> None:
        os.environ["XT16H_TEACHER"] = ""             # the single-teacher anchor of 16h stays off
        kwargs["teacher_path"] = ""
        super().__init__(actor, critic, storage, **kwargs)
        self.t_hi = _load(os.environ.get("XT16J_TEACHER_HI", ""), self.device)
        self.t_lo = _load(os.environ.get("XT16J_TEACHER_LO", ""), self.device)
        self.hi_w0, self.hi_w1 = _f("XT16J_HI_W0", 0.5), _f("XT16J_HI_W1", 0.1)
        self.hi_fade = max(1, int(_f("XT16J_HI_FADE", 600)))
        self.lo_w = _f("XT16J_LO_W", 0.3)
        self.hi_kw = dict(hi_on=_f("XT16J_HI_ON", 4.0), hi_full=_f("XT16J_HI_FULL", 5.0),
                          hi_vhat=_f("XT16J_HI_VHAT", 3.0), hi_wz=0.5)
        self.lo_kw = dict(lo_min=0.3, lo_max=_f("XT16J_LO_MAX", 3.0), lo_wz=0.3, settle=0.6)
        self._wz_col = None
        a = self._raw_actor
        self.leg_mask = (1.0 - a.wheel_mask.float()).to(self.device)
        print(f"[INFO] Phase16j anchors: high-speed legs '{os.environ.get('XT16J_TEACHER_HI', '') or 'none'}' "
              f"{self.hi_w0} -> {self.hi_w1} over {self.hi_fade} updates; low speed "
              f"'{os.environ.get('XT16J_TEACHER_LO', '') or 'none'}' x{self.lo_w}")

    def hi_weight(self) -> float:
        k = min(1.0, max(0, self.anchor_updates - self.actor_freeze) / self.hi_fade)
        return self.hi_w0 + (self.hi_w1 - self.hi_w0) * k

    def _cols(self):
        from xterra_loco.mjlab.rl.arch.phase_models.estimator import actor_layout

        if self._wz_col is None:
            vx, wz = actor_layout(int(self._raw_actor.obs_dim))[1]
            self._vx_col, self._wz_col = vx, wz
        return self._vx_col, self._wz_col

    def dual_loss(self, actor_obs: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        a = self._raw_actor
        vx_c, wz_c = self._cols()
        vx, wz = actor_obs[:, vx_c], actor_obs[:, wz_c]
        with torch.no_grad():
            vhat = a.estimate(actor_obs)[:, 0]
        mean = a.mean_from_actor_obs(actor_obs)
        loss = mean.new_zeros(())
        info: dict[str, float] = {}
        if self.t_hi is not None:
            with torch.no_grad():
                m = hi_mask16j(vx, wz, vhat, **self.hi_kw)
                tgt = soft_cap(self.t_hi(actor_obs), a.wheel_cap, a.wheel_mask, SOFT_BETA)
            err = ((mean - tgt).square() * self.leg_mask).sum(1) / self.leg_mask.sum()
            l_hi = (err * m).sum() / m.sum().clamp(min=1.0)
            loss = loss + self.hi_weight() * l_hi
            info.update(anchor_hi=float(l_hi), anchor_hi_share=float((m > 0).float().mean()))
        if self.t_lo is not None and self.lo_w > 0:
            with torch.no_grad():
                m = lo_mask16j(vx, wz, vhat, **self.lo_kw)
                tgt = soft_cap(self.t_lo(actor_obs), a.wheel_cap, a.wheel_mask, SOFT_BETA)
            l_lo = ((mean - tgt).square().mean(1) * m).sum() / m.sum().clamp(min=1.0)
            loss = loss + self.lo_w * l_lo
            info.update(anchor_lo=float(l_lo), anchor_lo_share=float(m.mean()))
        return loss, info

    def _dual_pass(self) -> dict[str, float]:
        a = self._raw_actor
        acc: dict[str, float] = {}
        n = 0
        for batch in self.storage.mini_batch_generator(self.num_mini_batches, 1):
            loss, info = self.dual_loss(a.actor_obs(batch.observations))
            if loss.requires_grad:
                self.anchor_optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(a.mlp.parameters(), self.max_grad_norm)
                self.anchor_optimizer.step()
            for k, v in info.items():
                acc[k] = acc.get(k, 0.0) + v
            n += 1
        out = {k: v / max(n, 1) for k, v in acc.items()}
        out["anchor_hi_weight"] = self.hi_weight()
        return out

    def update(self) -> dict[str, float]:
        frozen = self.anchor_updates < self.actor_freeze
        if self.t_hi is None and self.t_lo is None:
            return super().update()
        # super().update() clears the storage; run the anchor pass on the same rollout first by
        # deferring the clear, exactly as AnchorPPO does for its own anchor.
        clear = self.storage.clear
        self.storage.clear = lambda: None
        try:
            loss_dict = super().update()             # PPO + estimator (+ freeze); anchor_updates += 1
        finally:
            self.storage.clear = clear
        if not frozen:
            loss_dict.update(self._dual_pass())
        self.storage.clear()
        return loss_dict


__all__ = ["DualAnchorPPO", "hi_mask16j", "lo_mask16j"]
