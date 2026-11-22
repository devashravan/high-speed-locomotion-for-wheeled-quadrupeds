"""Velocity-estimator actor with a separate payload head (Run 1, 20 Nov).

:class:`PayloadEstimatorMLPModel` is :class:`velocity_estimator.VelocityEstimatorMLPModel`
whose ``estimator`` returns ``[vx, vy, vz, mass, com_x, com_y]``: the velocity
estimator as before (``estimator.vel``: same MLP, same loss) plus a SEPARATE
payload MLP (``estimator.payload``) on the same input. The payload part is the
added mass and the WHOLE robot's COM shift x / y, normalised as
``payload_estimator_label`` (mass / 10 kg, COM / 7 cm). Separate trunks, so the
payload loss never moves the velocity estimate. Everything else is the
parent's:

* both heads read the actor history without the command terms and are trained
  only by their supervised loss (``estimator_loss``: velocity MSE + payload
  MSE) against the ``estimator_target`` group, which then holds
  ``[base_lin_vel, payload]``; one Adam (``VelocityEstimatorPPO``) and one
  gradient clip cover both;
* the estimate is detached and appended to the actor input, so the policy MLP
  takes ``obs_dim + 3 + payload_dim`` inputs;
* with ``mirror`` the mean action is left/right equivariant and both heads are
  also taught the mirrored histories (mirrored payload: COM y flips sign);
* the TorchScript export is the parent's (it calls ``estimator`` and
  concatenates whatever it returns), so ``model_<N>_jit.pt`` takes the plain
  actor vector and returns the 16 actions: deploy.yaml is unchanged.

Why (repo ``docs/doc.md`` section 60): the estimator probe found the payload's
mass and COM x / y recoverable from the actor's inputs (R2 0.94-0.99). This
model hands the policy that estimate explicitly, so "does the policy steer
better under an off-centre 10 kg load when it is told the load" is answered by
swapping the estimate for the true payload or for zero at evaluation time
(``scripts/mjlab/payload_steer_test.py``).

Warm start from a :class:`VelocityEstimatorMLPModel` checkpoint with
``scripts/mjlab/add_payload_head.py``: velocity weights renamed into
``estimator.vel``, a fresh ``estimator.payload``, and the policy's new input
columns zero, so the converted policy acts exactly like its donor.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.modules import MLP

from .velocity_estimator import (
    _EST_TARGET_SIGN,
    ESTIMATOR_OUTPUT_DIM,
    VelocityEstimatorMLPModel,
)

PAYLOAD_DIM = 3                              # mass, COM x, COM y (normalised)
PAYLOAD_TARGET_SIGN = (1.0, 1.0, -1.0)       # under the x-z mirror: COM y flips


class VelocityPayloadEstimator(nn.Module):
    """Two estimators on the same input: ``[vel(x), payload(x)]``."""

    def __init__(self, vel: nn.Module, payload: nn.Module) -> None:
        super().__init__()
        self.vel = vel
        self.payload = payload

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat((self.vel(x), self.payload(x)), dim=-1)


class PayloadEstimatorMLPModel(VelocityEstimatorMLPModel):
    """Velocity-estimator actor with a separate payload estimator."""

    def __init__(self, obs: TensorDict, obs_groups: dict[str, list[str]], obs_set: str, output_dim: int,
                 *args, payload_dim: int = PAYLOAD_DIM,
                 estimator_hidden_dims: tuple[int, ...] | list[int] = (256, 128),
                 estimator_activation: str = "elu", **kwargs) -> None:
        if payload_dim != PAYLOAD_DIM:
            raise ValueError(f"payload_dim must be {PAYLOAD_DIM} (mass, COM x, COM y); got {payload_dim}")
        # Read by _get_latent_dim inside the parent's __init__ (sizes the policy MLP).
        object.__setattr__(self, "payload_dim", int(payload_dim))
        super().__init__(obs, obs_groups, obs_set, output_dim, *args,
                         estimator_hidden_dims=estimator_hidden_dims,
                         estimator_activation=estimator_activation, **kwargs)
        est_in = sum(b - a for a, b in self.estimator_input_slices)
        self.estimator = VelocityPayloadEstimator(
            self.estimator, MLP(est_in, self.payload_dim, estimator_hidden_dims, estimator_activation)
        )
        self.register_buffer(
            "estimator_target_sign", torch.tensor(_EST_TARGET_SIGN + PAYLOAD_TARGET_SIGN), persistent=False
        )
        self._est_part_sums = {"vel": 0.0, "payload": 0.0, "n": 0}

    @property
    def estimator_output_dim(self) -> int:
        return ESTIMATOR_OUTPUT_DIM + self.payload_dim

    def _get_latent_dim(self) -> int:
        return self.obs_dim + ESTIMATOR_OUTPUT_DIM + self.payload_dim

    def estimator_loss(self, obs: TensorDict) -> torch.Tensor:
        actor_obs = torch.cat([obs[g] for g in self.obs_groups], dim=-1)
        target = obs[self.estimator_target_group]
        if target.shape[-1] != self.estimator_output_dim:
            raise RuntimeError(
                f"estimator target has {target.shape[-1]} columns, expected {self.estimator_output_dim} "
                "([base_lin_vel (3), payload_estimator_label (3)] in the estimator_target group)"
            )
        err = (self.estimate(actor_obs) - target) ** 2
        if self.mirror:
            # The mirrored branch feeds the estimators mirrored histories; teach them
            # those too (mirrored velocity: vy flips; mirrored payload: COM y flips).
            x_m = actor_obs.index_select(-1, self.mirror_obs_idx) * self.mirror_obs_sgn
            err = 0.5 * (err + (self.estimate(x_m) - target * self.estimator_target_sign) ** 2)
        vel = err[:, :ESTIMATOR_OUTPUT_DIM].mean()     # the parent's velocity loss, unchanged
        payload = err[:, ESTIMATOR_OUTPUT_DIM:].mean()
        s = self._est_part_sums
        s["vel"] += float(vel.detach())
        s["payload"] += float(payload.detach())
        s["n"] += 1
        return vel + payload

    def pop_estimator_parts(self) -> dict[str, float]:
        """Mean squared error per part since the last call (velocity in (m/s)^2,
        payload in normalised units), for logging; resets the sums."""
        s = self._est_part_sums
        n = max(s["n"], 1)
        out = {"estimator_vel_mse": s["vel"] / n, "estimator_payload_mse": s["payload"] / n}
        self._est_part_sums = {"vel": 0.0, "payload": 0.0, "n": 0}
        return out
