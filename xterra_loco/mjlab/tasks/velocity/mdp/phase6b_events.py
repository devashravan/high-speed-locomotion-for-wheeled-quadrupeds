"""Phase6b: the PS push, made speed-aware (fewer and milder pushes at high speed).

``domain_randomization.horizontal_push_impulse`` (150-250 N for 0.1 s every
5-10 s, about a 1.1 m/s kick to the bare robot) is the problem statement's
disturbance, so it is kept. At a high forward command it is now:

* rarer: the cooldown is stretched up to ``cooldown_scale`` times, and
* milder on average: the lower bound of the force range drops to
  ``lo_scale`` times its value, the upper bound (the full PS push) is kept,

both faded in over ``v_on .. v_full`` of forward command. Below ``v_on``
nothing changes, so push robustness at normal speeds is untouched.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg

from .domain_randomization import horizontal_push_impulse
from .phase5_rewards import fast_gate

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


class speed_aware_push_impulse(horizontal_push_impulse):
    def __call__(
        self,
        env: "ManagerBasedRlEnv",
        env_ids: torch.Tensor | None,
        force_magnitude: tuple[float, float],
        duration_s: tuple[float, float],
        cooldown_s: tuple[float, float],
        asset_cfg: SceneEntityCfg,
        command_name: str = "twist",
        v_on: float = 3.5,
        v_full: float = 5.0,
        lo_scale: float = 0.5,
        cooldown_scale: float = 2.0,
    ) -> None:
        del env_ids, asset_cfg, cooldown_s
        gate = fast_gate(env, command_name, v_on, v_full)
        dt = self._step_dt

        def _cooldown(ids):
            return self._sample_cooldown(len(ids)) * (1.0 + (cooldown_scale - 1.0) * gate[ids])

        self._time_remaining[self._active] -= dt
        expired = self._active & (self._time_remaining <= 0)
        if expired.any():
            ids = expired.nonzero(as_tuple=False).squeeze(-1)
            zeros = torch.zeros((len(ids), self._num_bodies, 3), device=self._device)
            self._asset.write_external_wrench_to_sim(zeros, zeros, env_ids=ids, body_ids=self._body_ids)
            self._active[ids] = False
            self._time_remaining[ids] = 0.0
            self._interval_time_left[ids] = _cooldown(ids)

        self._interval_time_left -= dt
        eligible = (~self._active) & (self._interval_time_left <= 0)
        if not eligible.any():
            return
        ids = eligible.nonzero(as_tuple=False).squeeze(-1)
        n = len(ids)
        lo, hi = force_magnitude
        lo_i = lo * (1.0 - (1.0 - lo_scale) * gate[ids])
        mag = lo_i + torch.rand(n, device=self._device) * (hi - lo_i)
        heading = torch.rand(n, device=self._device) * (2.0 * torch.pi)
        forces = torch.zeros((n, self._num_bodies, 3), device=self._device)
        forces[:, :, 0] = (mag * torch.cos(heading)).unsqueeze(1)
        forces[:, :, 1] = (mag * torch.sin(heading)).unsqueeze(1)
        torques = torch.zeros_like(forces)
        self._asset.write_external_wrench_to_sim(forces, torques, env_ids=ids, body_ids=self._body_ids)
        d_lo, d_hi = duration_s
        self._time_remaining[ids] = d_lo + torch.rand(n, device=self._device) * (d_hi - d_lo)
        self._active[ids] = True
        self._interval_time_left[ids] = _cooldown(ids)
