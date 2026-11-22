"""PPO for the payload-head actor (``payload_estimator.py``).

Robust3's algorithm (:class:`anchor_ppo.AnchoredCaTVelocityEstimatorPPO`:
velocity-estimator PPO + Constraints-as-Terminations + teacher anchor),
unchanged, plus two logged values per update: the estimator's mean squared
error on the velocity part and on the payload part (``Loss/estimator_vel_mse``,
``Loss/estimator_payload_mse``). The total ``Loss/estimator`` is still logged.
"""

from __future__ import annotations

from .anchor_ppo import AnchoredCaTVelocityEstimatorPPO
from .payload_estimator import PayloadEstimatorMLPModel


class AnchoredCaTPayloadEstimatorPPO(AnchoredCaTVelocityEstimatorPPO):
    """:class:`AnchoredCaTVelocityEstimatorPPO` with the estimator loss split per part."""

    def __init__(self, actor, critic, storage, **kwargs) -> None:
        super().__init__(actor, critic, storage, **kwargs)
        if not isinstance(self._raw_actor, PayloadEstimatorMLPModel):
            raise TypeError("AnchoredCaTPayloadEstimatorPPO requires a PayloadEstimatorMLPModel actor.")

    def update(self) -> dict[str, float]:
        loss_dict = super().update()
        loss_dict.update(self._raw_actor.pop_estimator_parts())
        return loss_dict
