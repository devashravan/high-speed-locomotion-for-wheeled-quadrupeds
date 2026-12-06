"""PPO for the split-head VPIES actor (``split_vpies.py``).

``VpiesPPO`` with two velocity estimators instead of one: the wheel path's
body-velocity estimator (label ``vel_target``) and the leg path's estimator
(label ``leg_vel_target``: vx - mean wheel speed x R, vy, vz). Both are left
out of the PPO optimizer and its gradient clip, and one Adam steps both on the
sum of their losses once per minibatch.

Frozen parameters (the wheel path in stage 1) have ``requires_grad=False``:
they never get a gradient, and are left out of the PPO optimizer.

``leg_lr_scale`` scales the PPO rate of the leg path (leg encoders and leg
head) against everything else (wheel path, action std, critic). Stage 2 sets
it below 1: the leg path comes trained from stage 1, while the wheel head
starts from zero and the critic from locked-wheel values. At 1 the optimizer
keeps the single param group, so stage 1 checkpoints still resume.

The action std is projected into the distribution's ``std_range`` after every
update (:func:`project_std_into_range`). rsl-rl builds the Normal from
``std_param.clamp(*std_range)``, and the clamp passes no gradient outside the
range, so a std that steps past the cap stays there for good: in run
2026-11-17_03-52-53 (init std 0.6 = cap 0.6) seven leg dims went to
0.601-0.607 at iteration ~4 and sat at 0.6 for 5000 iterations, whatever the
entropy coefficient. Projected, a std at the cap still gets PPO's gradient.

``leg_std_floor`` (floor, hold_until, zero_at) raises the lower end of that
projection for the 12 leg dims: ``floor`` up to update ``hold_until``, then
linearly down to 0 at ``zero_at``. The fixed projection let the thigh and
calf stds fall to ~0.3 by iteration 500 (run 2026-11-21_19-48-06), where the
old run's bug held five leg dims at 0.6, and the gait formed ~400 iterations
later; the floor keeps leg exploration up while the trot forms. The update
count is saved in the checkpoint, so ``--resume`` keeps the schedule.
"""

from __future__ import annotations

from itertools import chain

import torch
from rsl_rl.utils import resolve_optimizer

from .split_vpies import SplitVpiesActor
from .vpies import VEL_TARGET_OBS_GROUP
from .vpies_ppo import VpiesPPO


def project_std_into_range(actor) -> None:
    """Clamp the actor's std parameter into its distribution's range, in place
    (scalar std: ``std_range``; log std: ``log_std_range``)."""
    dist = getattr(actor, "distribution", None)
    if dist is None:
        return
    with torch.no_grad():
        if getattr(dist, "std_type", None) == "scalar":
            dist.std_param.clamp_(dist.std_range[0], dist.std_range[1])
        elif getattr(dist, "std_type", None) == "log":
            dist.log_std_param.clamp_(dist.log_std_range[0], dist.log_std_range[1])


class SplitVpiesPPO(VpiesPPO):
    actor: SplitVpiesActor

    def __init__(
        self,
        actor: SplitVpiesActor,
        critic,
        storage,
        est_learning_rate: float = 1.0e-3,
        leg_lr_scale: float = 1.0,
        leg_std_floor: tuple[float, int, int] = (0.0, 0, 0),
        **kwargs,
    ) -> None:
        super().__init__(actor, critic, storage, est_learning_rate=est_learning_rate, **kwargs)
        if not isinstance(self._raw_actor, SplitVpiesActor):
            raise TypeError("SplitVpiesPPO needs a SplitVpiesActor (actor.class_name)")
        if not 0.0 < leg_lr_scale <= 1.0:
            raise ValueError(f"leg_lr_scale must be in (0, 1], got {leg_lr_scale}")
        self.leg_lr_scale = float(leg_lr_scale)
        floor, hold_until, zero_at = leg_std_floor
        if floor < 0.0 or (floor > 0.0 and not 0 <= hold_until < zero_at):
            raise ValueError(f"leg_std_floor needs floor 0 (off) or 0 <= hold_until < zero_at, got {leg_std_floor}")
        self.leg_std_floor = (float(floor), int(hold_until), int(zero_at))
        self.num_updates = 0

        # Rebuild both optimizers: PPO over the trainable actor + critic minus
        # BOTH estimators, the estimator Adam over both estimators.
        raw = self._raw_actor
        est_modules = (raw.velocity_estimator, raw.leg_velocity_estimator)
        est_ids = {id(p) for m in est_modules for p in m.parameters()}
        self._ppo_actor_params = [p for p in raw.parameters() if id(p) not in est_ids and p.requires_grad]
        optimizer_cls = resolve_optimizer(self._optimizer_name)
        if self.leg_lr_scale == 1.0:
            self.optimizer = optimizer_cls(chain(self._ppo_actor_params, self._critic_params), lr=self.learning_rate)
        else:
            leg_modules = (raw.leg_short_encoder, raw.leg_long_encoder, raw.leg_mlp)
            leg_ids = {id(p) for m in leg_modules for p in m.parameters()}
            leg = [p for p in self._ppo_actor_params if id(p) in leg_ids]
            rest = [p for p in self._ppo_actor_params if id(p) not in leg_ids] + self._critic_params
            self.optimizer = optimizer_cls(
                [
                    {"params": leg, "lr": self.learning_rate * self.leg_lr_scale, "lr_scale": self.leg_lr_scale},
                    {"params": rest, "lr": self.learning_rate, "lr_scale": 1.0},
                ],
                lr=self.learning_rate,
            )
        self._est_params = [p for m in est_modules for p in m.parameters()]
        self.est_optimizer = torch.optim.Adam(self._est_params, lr=est_learning_rate)

    def update(self) -> dict[str, float]:
        loss_dict = super().update()
        project_std_into_range(self._raw_actor)
        floor = self.current_leg_std_floor()
        if floor > 0.0:
            self._apply_leg_std_floor(floor)
        self.num_updates += 1
        if self.leg_std_floor[0] > 0.0:
            loss_dict["leg_std_floor"] = floor
        return loss_dict

    def current_leg_std_floor(self) -> float:
        """The leg std floor for the update about to finish."""
        floor, hold_until, zero_at = self.leg_std_floor
        if floor <= 0.0 or self.num_updates >= zero_at:
            return 0.0
        if self.num_updates <= hold_until:
            return floor
        return floor * (zero_at - self.num_updates) / (zero_at - hold_until)

    def _apply_leg_std_floor(self, floor: float) -> None:
        actor = self._raw_actor
        p = actor._std_tensor()
        legs = ~actor.wheel_action_mask
        lo = floor if actor.distribution.std_type == "scalar" else float(torch.log(torch.tensor(floor)))
        with torch.no_grad():
            p[legs] = torch.clamp(p[legs], min=lo)

    def save(self) -> dict:
        saved = super().save()
        saved["vpies_state"]["num_updates"] = self.num_updates
        return saved

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        load_iteration = super().load(loaded_dict, load_cfg, strict)
        cfg = load_cfg if load_cfg is not None else {"optimizer": True, "iteration": True}
        state = loaded_dict.get("vpies_state") or {}
        if cfg.get("iteration") and "num_updates" in state:
            self.num_updates = int(state["num_updates"])
        return load_iteration

    def _estimator_step(self, obs) -> float:
        self.est_optimizer.zero_grad(set_to_none=True)
        actor = self._raw_actor
        target = obs[VEL_TARGET_OBS_GROUP]
        leg_target = obs[actor.leg_vel_target_group]
        loss = (actor.estimate_velocity(obs) - target).square().sum(dim=-1).mean()
        loss = loss + (actor.estimate_leg_velocity(obs) - leg_target).square().sum(dim=-1).mean()
        if actor.mirror:
            # Mirrored labels: vy flips; mean wheel speed is mirror-invariant.
            sgn = actor.mirror_vel_sgn
            loss_m = (actor.estimate_velocity(obs, mirrored=True) - target * sgn).square().sum(dim=-1).mean()
            loss_m = loss_m + (
                (actor.estimate_leg_velocity(obs, mirrored=True) - leg_target * sgn).square().sum(dim=-1).mean()
            )
            loss = 0.5 * (loss + loss_m)
        loss.backward()
        if self.is_multi_gpu:
            for p in self._est_params:
                if p.grad is not None:
                    torch.distributed.all_reduce(p.grad, op=torch.distributed.ReduceOp.SUM)
                    p.grad /= self.gpu_world_size
        self.est_optimizer.step()
        self.est_optimizer.zero_grad(set_to_none=True)
        return loss.item()
