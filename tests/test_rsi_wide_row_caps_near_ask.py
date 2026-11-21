"""SprintTrotStrideLegClearFlyTrotRsiWideRowCapsNearAskH12Phase: RowCaps with fewer,
smaller over-asked commands
(sprint_trot_stride_leg_clear_fly_trot_rsi_wide_row_caps_near_ask_h12_phase_env_cfg.py,
twist.terrain_cap_overask_margin)."""

from __future__ import annotations

import dataclasses

import torch

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401  (registers the tasks)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from xterra_loco.mjlab.tasks.velocity.config.dhav1w import (
    sprint_trot_stride_leg_clear_fly_trot_rsi_wide_row_caps_near_ask_h12_phase_env_cfg as near,
)

ROWCAPS = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiWideRowCapsH12PhaseBlendXml-Dhav1w-Phase1"
NEAR = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiWideRowCapsNearAskH12PhaseBlendXml-Dhav1w-Phase1"
N = 8


def test_near_ask_changes_only_the_overask_share_and_margin():
    new, base = load_env_cfg(NEAR), load_env_cfg(ROWCAPS)
    tw, btw = new.commands["twist"], base.commands["twist"]
    assert (tw.terrain_cap_overask_frac, tw.terrain_cap_overask_margin) == (near.OVERASK_FRAC, near.OVERASK_MARGIN)
    assert (btw.terrain_cap_overask_frac, btw.terrain_cap_overask_margin) == (0.5, None)
    tw.terrain_cap_overask_frac, tw.terrain_cap_overask_margin = btw.terrain_cap_overask_frac, None
    new.scene.terrain.spec_fn = base.scene.terrain.spec_fn  # a lambda built per task instance
    assert dataclasses.asdict(new) == dataclasses.asdict(base)


def test_play_shows_the_command_as_is():
    tw = load_env_cfg(NEAR, play=True).commands["twist"]
    assert tw.terrain_cap_overask_frac == 0.0 and tw.terrain_cap_overask_margin is None


def test_near_ask_uses_the_rowcaps_network():
    assert dataclasses.asdict(load_rl_cfg(NEAR)) == dataclasses.asdict(load_rl_cfg(ROWCAPS))


def test_overask_is_shown_at_most_the_margin_above_the_cap():
    cfg = load_env_cfg(NEAR)
    cfg.scene.num_envs = N
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    try:
        tw = env.command_manager.get_term("twist")
        terrain = env.scene.terrain
        names = list(cfg.scene.terrain.terrain_generator.sub_terrains)
        ids = torch.arange(N)
        terrain.terrain_types[:] = names.index("blocks")
        terrain.terrain_levels[:] = 0
        tw.cfg.terrain_band_speed_caps = {**tw.cfg.terrain_band_speed_caps, "blocks": (3.0, 3.0, 3.0, 3.0)}
        tw._band_table = None
        tw.cfg.ranges.lin_vel_x = (-1.0, 6.0)
        tw.cfg.terrain_cap_overask_frac = 1.0
        tw.vel_command_b[:] = torch.tensor([5.0, 0.0, 0.2])
        tw.vel_command_b[0] = torch.tensor([2.0, 0.0, 0.0])  # under the cap: not cut, not over-asked
        tw.vel_command_b[1] = torch.tensor([3.5, 0.0, 0.0])  # cut, under cap + margin: shown uncut
        tw._apply_terrain_speed_caps(ids)
        cut = torch.linalg.norm(tw.command[:, :2], dim=1)
        shown = torch.linalg.norm(tw.observed_command[:, :2], dim=1)
        assert torch.allclose(cut, torch.tensor([2.0] + [3.0] * (N - 1)))
        assert torch.allclose(shown, torch.tensor([2.0, 3.5] + [3.0 + near.OVERASK_MARGIN] * (N - 2)))
        assert torch.equal(tw.observed_command[:, 2], tw.command[:, 2])
        # the share is drawn per cut resample
        tw.cfg.terrain_cap_overask_frac = near.OVERASK_FRAC
        tw.vel_command_b[:] = torch.tensor([5.0, 0.0, 0.0])
        asked = 0
        for _ in range(200):
            tw.vel_command_b[:, 0] = 5.0
            tw._apply_terrain_speed_caps(ids)
            asked += int((tw.overask_norm > 0).sum())
        assert abs(asked / (200 * N) - near.OVERASK_FRAC) < 0.05
    finally:
        env.close()
