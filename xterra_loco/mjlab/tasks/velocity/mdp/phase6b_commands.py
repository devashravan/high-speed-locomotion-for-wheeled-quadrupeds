"""Phase6b: an acceleration-limited REFERENCE of the twist command, for rewards only.

The P6 teacher's flat-easy exam passed on accuracy (rel 7.9 %, abs 0.35 m/s)
but failed on falls (14 %), and many of those falls happen while speeding
up: a 0 -> 4.6 m/s step command gives zero tracking reward until the robot
gets there, so the gradient says "accelerate as hard as possible", and it
pitches over.

``twist_ref`` follows ``twist`` with a limited rate (``accel`` m/s^2 when
speeding up, ``decel`` when slowing down) on the forward axis; lateral and
yaw are copied. Tracking rewards read ``twist_ref``, so an on-ramp robot
earns full reward and over-hurrying is no longer paid. The POLICY still
observes the raw ``twist`` command (observations are unchanged), so it learns
to ramp on its own: the deploy side needs no change and a full-stick step on
the real robot is handled the same way.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

if TYPE_CHECKING:
    from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


class RampedReferenceCommand(CommandTerm):
    cfg: "RampedReferenceCommandCfg"

    def __init__(self, cfg: "RampedReferenceCommandCfg", env: "ManagerBasedRlEnv"):
        super().__init__(cfg, env)
        self._ref = torch.zeros(self.num_envs, 3, device=self.device)
        self.metrics["ref_gap_x"] = torch.zeros(self.num_envs, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return self._ref

    def _source(self) -> torch.Tensor:
        return self._env.command_manager.get_command(self.cfg.source)

    def _update_metrics(self) -> None:
        # mean |twist_x - twist_ref_x| over the episode (how much the ramp holds back)
        n = self._env.max_episode_length
        self.metrics["ref_gap_x"] += (self._source()[:, 0] - self._ref[:, 0]).abs() / max(n, 1)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        # Only on episode reset (the own resampling time is effectively infinite):
        # the robot spawns at rest, so the reference starts from 0 forward speed.
        src = self._source()
        self._ref[env_ids, 0] = 0.0
        self._ref[env_ids, 1:] = src[env_ids, 1:]

    def _update_command(self) -> None:
        src = self._source()
        dt = float(self._env.step_dt)
        dx = src[:, 0] - self._ref[:, 0]
        speeding_up = dx * src[:, 0] > 0.0          # moving toward a larger |v| in the command's direction
        rate = torch.where(speeding_up, torch.full_like(dx, self.cfg.accel), torch.full_like(dx, self.cfg.decel)) * dt
        self._ref[:, 0] += torch.maximum(torch.minimum(dx, rate), -rate)
        self._ref[:, 1:] = src[:, 1:]


@dataclass(kw_only=True)
class RampedReferenceCommandCfg(CommandTermCfg):
    source: str = "twist"
    accel: float = 3.0
    """Forward reference acceleration when speeding up [m/s^2]."""
    decel: float = 4.0
    """Forward reference deceleration when slowing down [m/s^2]."""
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)

    def build(self, env: "ManagerBasedRlEnv") -> RampedReferenceCommand:
        return RampedReferenceCommand(self, env)
