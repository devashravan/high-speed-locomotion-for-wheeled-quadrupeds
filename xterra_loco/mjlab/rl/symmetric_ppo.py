"""Velocity-estimator PPO with a STAGED left/right symmetry schedule.

rsl-rl's ``Symmetry`` extension (Mittal et al., ICRA 2024) offers a mirror loss
(``||mu(M s) - M mu(s)||^2`` on the policy mean) and data augmentation (every
mini-batch doubled with its mirror image). Augmented samples reuse the
original sample's old log-prob: that is the correct importance weight for the
mirrored behaviour policy ``pi_b(M a | M s) = pi_old(a | s)``. But when the
current policy is strongly asymmetric (a warm start from the lopsided stride
trot: -7 deg roll, 0.3 rad of hip splay between the sides), ``pi(M a | M s)`` is
far from ``pi_b`` and most mirrored samples are clipped away or carry huge
ratios.

So this algorithm stages it, per PPO update:

1. updates ``[0, augment_start)``: mirror loss only, its coefficient ramped
   ``0 -> mirror_loss_coeff_max`` over ``mirror_loss_ramp`` updates. This pulls
   the mean action toward symmetry without importance weights.
2. from ``augment_start``: data augmentation on, mirror loss kept at
   ``mirror_loss_coeff_hold``.

Augmentation does not stop a trot (the mirror of a trot is the same trot half
a period later), unlike the mirror-equivariant actor (``mirror=True``), which
cannot break symmetry from rest.

Once augmentation is on, the estimator is also trained on the mirrored
batches (target vy flipped by the ``estimator_target`` mirror rule), since the
actor now sees mirrored histories. The schedule restarts with the update
counter: a ``--resume`` continues it, a ``--warm_start`` begins at 0.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .velocity_estimator_ppo import VelocityEstimatorPPO


class SymmetricVelocityEstimatorPPO(VelocityEstimatorPPO):
    """:class:`VelocityEstimatorPPO` + rsl-rl symmetry on a staged schedule."""

    def __init__(
        self,
        actor,
        critic,
        storage,
        *,
        mirror_loss_coeff_max: float = 0.5,
        mirror_loss_ramp: int = 200,
        augment_start: int = 300,
        mirror_loss_coeff_hold: float = 0.1,
        **kwargs,
    ) -> None:
        if not kwargs.get("symmetry_cfg"):
            raise ValueError("SymmetricVelocityEstimatorPPO needs a symmetry_cfg")
        super().__init__(actor, critic, storage, **kwargs)
        self.mirror_loss_coeff_max = float(mirror_loss_coeff_max)
        self.mirror_loss_ramp = max(1, int(mirror_loss_ramp))
        self.augment_start = int(augment_start)
        self.mirror_loss_coeff_hold = float(mirror_loss_coeff_hold)
        self._sym_updates = 0
        self._apply_schedule()

    # ------------------------------------------------------------------ #
    def _apply_schedule(self) -> None:
        s = self.symmetry
        k = self._sym_updates
        if k < self.augment_start:
            s.use_data_augmentation = False
            s.use_mirror_loss = True
            s.mirror_loss_coeff = self.mirror_loss_coeff_max * min(1.0, k / self.mirror_loss_ramp)
        else:
            s.use_data_augmentation = True
            s.use_mirror_loss = self.mirror_loss_coeff_hold > 0.0
            s.mirror_loss_coeff = self.mirror_loss_coeff_hold

    def _mirrored_estimator_pass(self) -> float:
        """Extra estimator epochs on mirrored mini-batches (augmentation stage)."""
        est = self._raw_actor
        fn = self.symmetry.data_augmentation_func
        total, n = 0.0, 0
        for batch in self.storage.mini_batch_generator(self.num_mini_batches, 1):
            obs_aug, _ = fn(env=self.symmetry.env, obs=batch.observations, actions=None)
            m = batch.observations.batch_size[0]
            loss = est.estimator_loss(obs_aug[m:])
            self.estimator_optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(est.estimator.parameters(), self.max_grad_norm)
            self.estimator_optimizer.step()
            total += loss.item()
            n += 1
        return total / max(n, 1)

    def update(self) -> dict[str, float]:
        self._apply_schedule()
        est_mirror = None
        if self.symmetry.use_data_augmentation:
            est_mirror = self._mirrored_estimator_pass()
        loss_dict = super().update()
        loss_dict["symmetry_coeff"] = float(self.symmetry.mirror_loss_coeff)
        loss_dict["symmetry_augment"] = float(self.symmetry.use_data_augmentation)
        if est_mirror is not None:
            loss_dict["estimator_mirror"] = est_mirror
        self._sym_updates += 1
        return loss_dict

    def save(self) -> dict:
        saved = super().save()
        saved["symmetry_updates"] = int(self._sym_updates)
        return saved

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        resume = super().load(loaded_dict, load_cfg, strict)
        self._sym_updates = int(loaded_dict.get("symmetry_updates", 0)) if resume else 0
        self._apply_schedule()
        return resume


@torch.no_grad()
def mirror_symmetry_error(actor, obs, fn, env) -> float:
    """Mean ``|mu(M s) - M mu(s)|`` over a batch (diagnostic for tests and logs)."""
    obs_aug, _ = fn(env=env, obs=obs, actions=None)
    n = obs.batch_size[0]
    mu = actor(obs_aug)
    _, mu_m = fn(env=env, obs=None, actions=mu[:n])
    return float((mu[n:] - mu_m[n:]).abs().mean())
