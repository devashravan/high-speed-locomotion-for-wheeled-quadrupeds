"""Rewards for the Phase4-M / Phase4-MPen tasks (Claude + Codex, round 9, 23 Nov)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from xterra_loco.mjlab.sensor.episode_contact import EpisodeContactSensor

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def step_contact_penalty(env: ManagerBasedRlEnv, sensor_names: tuple[str, ...], cap: float = 2.0) -> torch.Tensor:
    """Number of the named contact groups that touched at ANY physics substep of this policy step
    (each group counts once), capped at ``cap``; then the groups' latches are cleared, so the next
    call sees only the next policy step. Use with a negative weight. The sensors must be
    ``EpisodeContactSensor`` (``apply_contact_latch`` swaps them in) and nothing else may read their
    latch as an episode flag in the same task."""
    hits = torch.zeros(env.num_envs, device=env.device)
    for name in sensor_names:
        s = env.scene[name]
        assert isinstance(s, EpisodeContactSensor), name
        hits += s.touched.float()
        s.touched.zero_()
    return torch.clamp(hits, max=cap)
