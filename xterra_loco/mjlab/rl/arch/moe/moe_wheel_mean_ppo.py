"""MoE PPO with a penalty on the wheel actor mean beyond the executable range.

On top of :class:`.moe_std_schedule_ppo.MoeStdSchedulePPO`.

Why. The wheel action is mapped to a velocity target ``a * 5 rad/s`` and the
target is clipped to +-45 rad/s (``deploy.yaml``), i.e. +-9 in action units.
Model_4400 / 5400 of the Tile40PrivLat12AbsCaps run output a raw wheel action
of 13-15 (a 66-75 rad/s target), so the executed target sits on the clip on
96-99 % of the steps (scenario sweep ``target_clip_frac``). Every raw action
above 9 executes the same target, the reward cannot tell them apart, and
nothing pulls the mean back into the range.

What. A squared hinge on the Gaussian mean of the wheel dims on the minibatch's
own PPO pass, added to the actor loss::

    L = wheel_mean_coef * mean_{batch, wheel}( relu(|mu| - wheel_mean_limit)^2 )

It is zero for every mean inside ``+-wheel_mean_limit``, so it does not touch a
policy that already executes what it asks for. It acts on the pre-clip mean (the
variable the environment's clip sees), not on the sampled action, and adds no
parameter: the actor, the distribution and the checkpoints are unchanged, so a
resume loads strictly.

``wheel_mean_warmup_iters`` ramps the coefficient linearly from 0 over the first updates of THIS run
(a counter that starts at 0 on every start or resume, not the checkpoint's update count): the first
smoke resume of model_4400 had a first-update KL of ~1.1 at LR 1e-5 with the unweighted term's
gradient norm at 146 (x 0.05 = 7.3 against the actor's clip of 1.0), later ~3, so the term dominated
the first step. The first update runs with the term at 0.

Logged under ``Loss/moe/``: ``wheel_mean_abs`` (mean ``|mu|`` over the wheel
dims), ``wheel_mean_over_frac`` (share of the wheel means beyond the limit),
``wheel_sample_over_frac`` (share of the SAMPLED raw wheel actions beyond the limit, i.e. clipped by the
environment), ``wheel_mean_abs_w0..3`` (per wheel), ``wheel_mean_excess`` (mean hinge, in action units), ``wheel_mean_loss`` (the
loss before the coefficient) and ``wheel_mean_grad_norm`` (L2 norm of its
gradient on the actor, measured on the first minibatch of each update, for
calibrating the coefficient against ``max_grad_norm``). They are logged also at
``wheel_mean_coef = 0`` (the term is then not added to the loss).
"""

from __future__ import annotations

import torch

from .moe_std_schedule_ppo import MoeStdSchedulePPO


def wheel_mean_hinge(mu: torch.Tensor, wheel_ids, limit: float) -> torch.Tensor:
    """Per-element squared hinge ``relu(|mu| - limit)^2`` on the wheel columns of ``mu`` (B, A)."""
    return torch.relu(mu[:, list(wheel_ids)].abs() - limit).square()


class MoeWheelMeanPPO(MoeStdSchedulePPO):
    def __init__(
        self,
        actor,
        critic,
        storage,
        wheel_mean_coef: float = 0.0,
        wheel_mean_limit: float = 9.0,
        wheel_mean_warmup_iters: int = 0,
        **kwargs,
    ) -> None:
        super().__init__(actor, critic, storage, **kwargs)
        if not self.wheel_action_ids:
            raise ValueError("wheel_mean_coef needs wheel_action_ids")
        if wheel_mean_coef < 0.0 or wheel_mean_limit <= 0.0 or wheel_mean_warmup_iters < 0:
            raise ValueError("wheel_mean_coef and wheel_mean_warmup_iters must be >= 0 and wheel_mean_limit > 0")
        self.wheel_mean_coef = float(wheel_mean_coef)
        self.wheel_mean_limit = float(wheel_mean_limit)
        self.wheel_mean_warmup_iters = int(wheel_mean_warmup_iters)
        self._wm_updates = 0  # updates of this run; not saved, so every start or resume warms up again
        self._wm_first = True

    def wheel_mean_coef_now(self) -> float:
        """``wheel_mean_coef`` ramped linearly from 0 over ``wheel_mean_warmup_iters`` updates of this run."""
        if self.wheel_mean_warmup_iters <= 0:
            return self.wheel_mean_coef
        return self.wheel_mean_coef * min(1.0, self._wm_updates / self.wheel_mean_warmup_iters)

    def update(self) -> dict[str, float]:
        self._wm_first = True
        out = super().update()
        self._wm_updates += 1
        return out

    def _extra_actor_loss(self, batch) -> torch.Tensor | None:
        # Take the mean of THIS minibatch's PPO pass before the parent runs: the mirror loss re-runs
        # the actor on mirrored observations and replaces ``output_mean``.
        mu = self.actor.output_mean
        loss = super()._extra_actor_loss(batch)
        hinge = wheel_mean_hinge(mu, self.wheel_action_ids, self.wheel_mean_limit)
        term = hinge.mean()
        with torch.no_grad():
            wheel_mu = mu[:, list(self.wheel_action_ids)].abs()
            self._add("wheel_mean_abs", wheel_mu.mean())
            self._add("wheel_mean_over_frac", (wheel_mu > self.wheel_mean_limit).float().mean())
            self._add("wheel_mean_excess", torch.relu(wheel_mu - self.wheel_mean_limit).mean())
            self._add("wheel_mean_loss", term)
            # What the environment executes: a sampled raw action beyond the limit is clipped to the
            # +-45 rad/s target (the sweep's ``target_clip_frac``). Per wheel (FL, FR, RL, RR order).
            sampled = batch.actions[:, list(self.wheel_action_ids)].abs()
            self._add("wheel_sample_over_frac", (sampled > self.wheel_mean_limit).float().mean())
            for i in range(wheel_mu.shape[1]):
                self._add(f"wheel_mean_abs_w{i}", wheel_mu[:, i].mean())
        if self._wm_first:
            self._wm_first = False
            params = [p for p in self.actor.parameters() if p.requires_grad]
            grads = torch.autograd.grad(term, params, retain_graph=True, allow_unused=True)
            sq = sum(float(g.square().sum()) for g in grads if g is not None)
            self._add("wheel_mean_grad_norm", sq**0.5 * self._num_updates_hint())
        coef = self.wheel_mean_coef_now()
        self._acc["wheel_mean_coef"] = coef * self._num_updates_hint()  # logged as the value (divided back)
        if coef > 0.0:
            extra = coef * term
            loss = extra if loss is None else loss + extra
        return loss

    def _num_updates_hint(self) -> int:
        """``_extra_logs`` divides the accumulators by the number of minibatch updates; the gradient
        norm is measured once per update, so scale it to come out as the measured value."""
        return self.num_learning_epochs * self.num_mini_batches
