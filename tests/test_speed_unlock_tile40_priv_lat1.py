"""SpeedUnlockTile40PrivLat1: lateral commands up to +-1 m/s with a ceiling that
grows 0.5 -> 1.0 m/s with each env's terrain row; nothing else changes vs
SpeedUnlockTile40Priv."""

import dataclasses
from dataclasses import asdict

import pytest
import torch

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import (
    sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat1_h12_env_cfg as lat1,
)

BASE = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockTile40PrivScratchH12BlendXml-Dhav1w-Phase1"
NEW = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockTile40PrivLat1ScratchH12BlendXml-Dhav1w-Phase1"


def test_only_the_lateral_command_changes():
    base, new = load_env_cfg(BASE), load_env_cfg(NEW)
    bt, nt = base.commands["twist"], new.commands["twist"]
    assert nt.ranges.lin_vel_y == (-1.0, 1.0) and bt.ranges.lin_vel_y == (-0.6, 0.6)
    assert nt.lateral_cap_by_row == (0.5, 1.0) and bt.lateral_cap_by_row is None
    same = dataclasses.replace(nt, ranges=bt.ranges, lateral_cap_by_row=None)
    assert asdict(same) == asdict(bt)
    for k in ("observations", "rewards", "events", "curriculum", "actions"):
        assert repr(getattr(new, k)) == repr(getattr(base, k)), k
    assert load_rl_cfg(NEW) == load_rl_cfg(BASE)
    assert load_env_cfg(NEW, play=True).commands["twist"].ranges.lin_vel_y == (-1.0, 1.0)
    assert load_env_cfg(BASE).commands["twist"].ranges.lin_vel_y == (-0.6, 0.6)  # parent not mutated


@pytest.fixture(scope="module")
def env():
    cfg = load_env_cfg(NEW)
    cfg.scene.num_envs = 96
    e = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    e.reset()
    yield e
    e.close()


def test_lateral_ceiling_follows_the_row(env):
    terrain = env.scene.terrain
    last = terrain.terrain_origins.shape[0] - 1
    ids = torch.arange(env.num_envs)
    rows = torch.tensor([0, last // 2, last]).repeat_interleave(env.num_envs // 3)
    terrain.terrain_levels[:] = rows
    lo, hi = lat1.LATERAL_CAP_BY_ROW
    cap = lo + (hi - lo) * rows.float() / last
    twist = env.command_manager.get_term("twist")
    assert torch.allclose(twist._axis_caps()[1], cap)
    vmax = torch.zeros(env.num_envs)
    for _ in range(60):
        twist._resample_command(ids)
        vy = twist.vel_command_b[:, 1].abs()
        probe = twist.is_probe_env
        # probes ask past the cap on purpose: up to min(probe_gain * cap, cap + probe_abs)
        pcap = torch.minimum(twist.cfg.probe_gain * cap, cap + twist.cfg.probe_abs)
        assert torch.all(vy[~probe] <= cap[~probe] + 1e-5)
        assert torch.all(vy[probe] <= pcap[probe] + 1e-5)
        vmax = torch.maximum(vmax, torch.where(probe, torch.zeros_like(vy), vy))
    for r, c in ((0, lo), (last // 2, None), (last, hi)):
        m = rows == r
        top = float(vmax[m].max())
        want = float(cap[m][0]) if c is None else c
        assert want * 0.85 <= top <= want + 1e-5, (r, top, want)
