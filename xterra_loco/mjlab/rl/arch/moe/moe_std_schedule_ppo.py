"""MoeRoutePPO with staged action-noise caps and entropy coefficient.

``wheel_std_max`` / ``leg_std_max`` of :class:`.moe_ppo.MoePPO` project the std
parameter onto a cap after every optimizer step, so a cap far below the current
std cuts the noise at once: a resume from Tile40PrivLat1LowCaps ``model_3200``
(wheel std 3.7-4.0, leg 0.8-1.0, entropy 27) onto caps of 0.5 / 0.40 would
change the exploration noise 8x on the first update. Here the caps (and
``entropy_coef``) move through stages, each one a linear ramp over
``std_ramp_iters`` updates.

``std_stages`` is a tuple of ``(start_iter, start_speed, wheel_cap, leg_cap,
entropy_coef)``. Stage ``k`` starts when the previous stage's ramp has finished
and either the update count (``_route_iter``, saved in checkpoints, so it is the
run's iteration) reaches ``start_iter`` or the smoothed ``std_speed_quantile``
of the batch's true ``|vx|`` reaches ``start_speed`` (``start_speed`` <= 0: the
iteration only). The first ramp leaves from the current largest std of each
group (never from a cap the std is already under), the later ones from the
previous stage's targets, so no update changes a cap by more than
``(from - to) / std_ramp_iters``. Before the first stage nothing is capped and
``entropy_coef`` is the config's.

The stage state is saved with the checkpoint, so a resume carries on mid-ramp.
A checkpoint without it (a resume from before this algorithm) starts at stage 0
as soon as its first update has run.

The staged caps live on ``self.std_schedule``. ``self.schedule`` is PPO's learning-rate
schedule string (``"adaptive"``); the first version of this class stored the
:class:`StdSchedule` on it, which switched the adaptive learning rate and its KL logs
off for every run of this algorithm (Tile40PrivLat12AbsCapsSettle: ``Loss/learning_rate``
flat at the cfg's 1e-3 in TensorBoard while the optimizer sat at the resumed checkpoint's
1.139e-4 from ``model_3200`` to ``model_5400``, no ``Loss/moe/kl_all``).
"""

from __future__ import annotations

import torch

from .moe_route_ppo import MoeRoutePPO

_STD_KEY = "xt_std_schedule"


class StdSchedule:
    """The staged caps as plain Python (no torch), so it can be tested alone."""

    def __init__(self, stages, ramp_iters: int) -> None:
        self.stages = tuple(tuple(float(x) for x in s) for s in stages)
        for s in self.stages:
            if len(s) != 5:
                raise ValueError(f"std stage {s} needs (start_iter, start_speed, wheel_cap, leg_cap, entropy_coef)")
            if s[2] <= 0 or s[3] <= 0 or s[4] < 0:
                raise ValueError(f"std stage {s}: caps must be > 0 and entropy_coef >= 0")
        if ramp_iters < 1:
            raise ValueError("std_ramp_iters must be >= 1")
        self.ramp = float(ramp_iters)
        self.stage = -1  # last stage started
        self.t0 = 0.0  # update count when it started
        self.frm = (0.0, 0.0, 0.0)  # (wheel cap, leg cap, entropy) it left from

    def levels(self, it: float):
        """(wheel_cap, leg_cap, entropy_coef) now, or None before the first stage."""
        if self.stage < 0:
            return None
        to = self.stages[self.stage][2:]
        f = min(max((it - self.t0) / self.ramp, 0.0), 1.0)
        return tuple(a + (b - a) * f for a, b in zip(self.frm, to))

    def advance(self, it: float, speed: float | None, now) -> bool:
        """Start the next stage if it is due. ``now`` = the (largest wheel std,
        largest leg std, entropy_coef) the run has right now. True if one started."""
        nxt = self.stage + 1
        if nxt >= len(self.stages):
            return False
        if self.stage >= 0 and it < self.t0 + self.ramp:
            return False  # previous ramp still running
        start_iter, start_speed, *_ = self.stages[nxt]
        due = it >= start_iter or (start_speed > 0 and speed is not None and speed >= start_speed)
        if not due:
            return False
        if self.stage < 0:
            frm = tuple(float(x) for x in now)
        else:
            prev = self.stages[self.stage][2:]
            frm = (min(prev[0], now[0]), min(prev[1], now[1]), prev[2])
        self.stage, self.t0, self.frm = nxt, float(it), frm
        return True

    def state_dict(self) -> dict:
        return {"stage": self.stage, "t0": self.t0, "frm": list(self.frm)}

    def load_state_dict(self, s: dict) -> None:
        self.stage, self.t0, self.frm = int(s["stage"]), float(s["t0"]), tuple(float(x) for x in s["frm"])
        if self.stage >= len(self.stages):
            raise ValueError(f"checkpoint is at std stage {self.stage}; this run has {len(self.stages)}")


class MoeStdSchedulePPO(MoeRoutePPO):
    def __init__(
        self,
        actor,
        critic,
        storage,
        std_stages: tuple[tuple[float, ...], ...] = (),
        std_ramp_iters: int = 300,
        std_speed_quantile: float = 0.95,
        **kwargs,
    ) -> None:
        super().__init__(actor, critic, storage, **kwargs)
        if std_stages and not (self.project_std and self.wheel_action_ids):
            raise ValueError("std_stages needs project_std and wheel_action_ids")
        if self.wheel_std_max is not None or self.leg_std_max is not None:
            raise ValueError("std_stages replaces wheel_std_max / leg_std_max; leave them None")
        if not 0.0 < std_speed_quantile < 1.0:
            raise ValueError("std_speed_quantile must be in (0, 1)")
        self.std_schedule = StdSchedule(std_stages, std_ramp_iters) if std_stages else None
        self.std_speed_quantile = float(std_speed_quantile)
        self._speed_ema: float | None = None
        self._speed_acc: list[float] = []

    # ------------------------------------------------------------- update
    def update(self) -> dict[str, float]:
        if self.std_schedule is None:
            return super().update()
        levels = self.std_schedule.levels(self._route_iter)
        if levels is not None:  # the base class projects onto these after every step
            self.wheel_std_max, self.leg_std_max, self.entropy_coef = levels
        self._speed_acc = []
        out = super().update()  # _route_iter + 1
        if self._speed_acc:
            q = sum(self._speed_acc) / len(self._speed_acc)
            self._speed_ema = q if self._speed_ema is None else 0.9 * self._speed_ema + 0.1 * q
        w, g = self._largest_stds()
        if self.std_schedule.advance(self._route_iter, self._speed_ema, (w, g, self.entropy_coef)):
            k = self.std_schedule.stage
            print(f"[INFO] std stage {k} started at update {self._route_iter}: caps -> "
                  f"wheel {self.std_schedule.stages[k][2]:g}, leg {self.std_schedule.stages[k][3]:g}, "
                  f"entropy_coef {self.std_schedule.stages[k][4]:g} (from {w:.3g} / {g:.3g}, speed "
                  f"{self._speed_ema if self._speed_ema is not None else float('nan'):.2f} m/s)")
        return out

    def _largest_stds(self) -> tuple[float, float]:
        p = self._raw_actor.distribution.std_param.detach()
        ids = list(self.wheel_action_ids)
        legs = [i for i in range(p.shape[-1]) if i not in self.wheel_action_ids]
        return float(p[ids].max()), float(p[legs].max())

    def _extra_actor_loss(self, batch) -> torch.Tensor | None:
        loss = super()._extra_actor_loss(batch)
        if self.std_schedule is not None:
            with torch.no_grad():
                vx = batch.observations[self._raw_actor.estimator_target_group][:, 0].abs().float()
                self._speed_acc.append(float(torch.quantile(vx, self.std_speed_quantile)))
        return loss

    def _extra_logs(self, num_updates: int) -> dict[str, float]:
        log = super()._extra_logs(num_updates)
        if self.std_schedule is not None:
            levels = self.std_schedule.levels(self._route_iter)
            log["moe/std_stage"] = float(self.std_schedule.stage)
            log["moe/entropy_coef"] = float(self.entropy_coef)
            if levels is not None:
                log["moe/std_cap_wheel"], log["moe/std_cap_leg"] = levels[0], levels[1]
            if self._speed_ema is not None:
                log["moe/speed_ema"] = self._speed_ema
        return log

    # ---------------------------------------------------------- checkpoint
    def save(self) -> dict:
        saved = super().save()
        if self.std_schedule is not None:
            saved[_STD_KEY] = self.std_schedule.state_dict()
        return saved

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        resume = super().load(loaded_dict, load_cfg, strict)
        state = loaded_dict.get(_STD_KEY)
        if self.std_schedule is not None and state is not None:
            self.std_schedule.load_state_dict(state)
        return resume
