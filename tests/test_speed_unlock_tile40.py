"""SpeedUnlockTile40: config deltas vs SpeedUnlockScratch, the tile lookup, the
fall-location grading of the terrain-level / speed-exam / per-terrain-cap
curricula, and a resume of a SpeedUnlockScratch checkpoint."""

import dataclasses
from dataclasses import asdict

import pytest
import torch

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.terrains.terrain_generator import SubTerrainCfg
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import (
    sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_h12_env_cfg as t40,
)
from xterra_loco.mjlab.tasks.velocity.mdp import curriculums

BASE = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockScratchH12BlendXml-Dhav1w-Phase1"
NEW = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockTile40ScratchH12BlendXml-Dhav1w-Phase1"


def test_config_deltas():
    base, new = load_env_cfg(BASE), load_env_cfg(NEW)
    assert list(new.observations["actor"].terms) == list(base.observations["actor"].terms)
    assert new.observations["actor"].history_length == base.observations["actor"].history_length
    assert asdict(new.scene.entities["robot"]) == asdict(base.scene.entities["robot"])
    assert {k: asdict(v) for k, v in new.actions.items()} == {k: asdict(v) for k, v in base.actions.items()}
    assert new.decimation == base.decimation and new.sim.mujoco.timestep == base.sim.mujoco.timestep
    assert set(new.rewards) == set(base.rewards) and set(new.events) == set(base.events)
    assert new.episode_length_s == t40.EPISODE_LENGTH_S and base.episode_length_s == 30.0
    gb, gn = base.scene.terrain.terrain_generator, new.scene.terrain.terrain_generator
    assert gb.size == (24.0, 24.0) and gn.size == (t40.TILE_SIZE, t40.TILE_SIZE)
    area = (t40.TILE_SIZE / 24.0) ** 2
    assert gn.sub_terrains["obstacles"].num_obstacles == round(150 * area)
    assert gn.sub_terrains["blocks"].count_range == (round(8 * area), round(50 * area))
    assert abs(gn.sub_terrains["uneven"].scale - 8.0 * t40.TILE_SIZE / 24.0) < 1e-9
    # parent cfg not mutated
    assert load_env_cfg(BASE).scene.terrain.terrain_generator.sub_terrains["obstacles"].num_obstacles == 150
    for name in ("terrain_levels", "speed_levels", "terrain_speed_caps"):
        assert new.curriculum[name].params["fall_at_location"] is True
        assert "fall_at_location" not in base.curriculum[name].params
    assert load_rl_cfg(NEW) == load_rl_cfg(BASE)


WIDE_ROW_CAPS = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiWideRowCapsH12PhaseBlendXml-Dhav1w-Phase1"
PHASE1_HS = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1"


def test_helper_on_other_tasks():
    # band caps are found by function, whatever the term is called
    cfg = load_env_cfg(WIDE_ROW_CAPS)
    t40.apply_tile40(cfg)
    names = [n for n, t in cfg.curriculum.items() if t.params.get("fall_at_location")]
    assert "terrain_band_speed_caps" in names and "terrain_levels" in names
    assert cfg.scene.terrain.terrain_generator.size == (t40.TILE_SIZE, t40.TILE_SIZE)
    assert cfg.episode_length_s == t40.EPISODE_LENGTH_S
    gen = cfg.scene.terrain.terrain_generator
    assert all(sub.size == gen.size for sub in gen.sub_terrains.values())
    # play keeps its episode length
    play = load_env_cfg(WIDE_ROW_CAPS, play=True)
    ep = play.episode_length_s
    assert t40.apply_tile40(play, play=True).episode_length_s == ep
    # already 40 m: no second scaling
    again = load_env_cfg(NEW)
    t40.scale_terrain_tiles(again, t40.TILE_SIZE)
    assert again.scene.terrain.terrain_generator.sub_terrains["obstacles"].num_obstacles == round(150 * (t40.TILE_SIZE / 24.0) ** 2)
    # spawn-tile-only curricula: refuse instead of grading half of them
    with pytest.raises(ValueError, match="terrain_levels_vel|spawn tile"):
        t40.grade_falls_at_location(load_env_cfg(PHASE1_HS))


def test_helper_refuses_unknown_sub_terrain():
    @dataclasses.dataclass
    class Odd(SubTerrainCfg):
        def function(self, difficulty, spec, rng):
            raise NotImplementedError

    cfg = load_env_cfg(BASE)
    gen = cfg.scene.terrain.terrain_generator
    gen.sub_terrains["odd"] = Odd(proportion=0.1)
    with pytest.raises(TypeError, match="odd"):
        t40.scale_terrain_tiles(cfg, t40.TILE_SIZE)


@pytest.fixture(scope="module")
def env():
    cfg = load_env_cfg(NEW)
    cfg.scene.num_envs = 64
    e = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    e.reset()
    yield e
    e.close()


def _put(env, ids, xy):
    """Move the robots' bases (sim state only) to world ``xy`` [n, 2]."""
    robot = env.scene["robot"]
    pose = robot.data.root_link_pose_w[ids].clone()
    pose[:, :2] = xy
    robot.write_root_link_pose_to_sim(pose, env_ids=ids)
    env.sim.forward()


def test_tile_lookup_matches_the_grid(env):
    terrain = env.scene.terrain
    R, C = terrain.terrain_origins.shape[:2]
    rr, cc = torch.meshgrid(torch.arange(R), torch.arange(C), indexing="ij")
    origins = terrain.terrain_origins.reshape(-1, 3)
    r, c, on = curriculums.tile_at(env, origins[:, :2])
    assert on.all() and torch.equal(r, rr.reshape(-1)) and torch.equal(c, cc.reshape(-1))
    # one tile over in +x is the next row, in +y the next column; far away is border
    s = t40.TILE_SIZE
    o = terrain.terrain_origins[0, 0, :2]
    pts = torch.stack((o + torch.tensor([s, 0.0]), o + torch.tensor([0.0, s]), o - torch.tensor([s, 0.0])))
    r, c, on = curriculums.tile_at(env, pts)
    assert (r[0], c[0], on[0]) == (1, 0, True) and (r[1], c[1], on[1]) == (0, 1, True) and not on[2]


def _set_fallen(env, ids):
    env.termination_manager._terminated_buf[:] = False
    env.termination_manager._terminated_buf[ids] = True


def test_terrain_levels_charge_only_falls_on_own_tile(env):
    terrain = env.scene.terrain
    ids = torch.arange(env.num_envs)
    terrain.terrain_levels[:] = 5
    terrain.update_env_origins(ids, torch.zeros_like(ids, dtype=torch.bool), torch.zeros_like(ids, dtype=torch.bool))
    params = dict(env.curriculum_manager.get_term_cfg("terrain_levels").params)
    s = t40.TILE_SIZE
    own = env.scene.env_origins[ids, :2]
    # quarter 0: fell on own tile; 1: fell one row harder; 2: fell on next column;
    # 3: fell one row easier (own column, below its level: still charged)
    q = env.num_envs // 4
    off = torch.zeros(env.num_envs, 2)
    off[q:2 * q, 0] = s
    off[2 * q:3 * q, 1] = s if int(terrain.terrain_types[2 * q]) < terrain.terrain_origins.shape[1] - 1 else -s
    off[3 * q:, 0] = -s
    _put(env, ids, own + off)
    _set_fallen(env, ids)
    counter = env.common_step_counter
    env.common_step_counter = max(counter, 1)
    out = curriculums.terrain_levels_tracking(env, ids, **params)
    env.common_step_counter = counter
    lv = terrain.terrain_levels
    assert torch.all(lv[:q] == 4) and torch.all(lv[3 * q:] == 4)  # charged
    assert torch.all(lv[q:3 * q] == 5)  # left alone (and not promoted: it fell)
    assert abs(float(out["offtile_frac"]) - 0.75) < 1e-6
    assert abs(float(out["offtile_fall_frac"]) - 0.75) < 1e-6


def test_column_filter_for_exam_and_caps(env):
    ids = torch.arange(env.num_envs)
    terrain = env.scene.terrain
    names = list(env.cfg.scene.terrain.terrain_generator.sub_terrains)
    flat = names.index("flat")
    s = t40.TILE_SIZE
    own = env.scene.env_origins[ids, :2]
    half = env.num_envs // 2
    off = torch.zeros(env.num_envs, 2)
    # second half ends one column over (towards the grid interior)
    step = torch.where(terrain.terrain_types[ids] < terrain.terrain_origins.shape[1] - 1, s, -s)
    off[half:, 1] = step[half:]
    _put(env, ids, own + off)
    fell = torch.ones(env.num_envs, dtype=torch.bool)
    kept_own = curriculums._fell_on_columns(env, ids, fell, None)
    assert kept_own[:half].all() and not kept_own[half:].any()
    kept_flat = curriculums._fell_on_columns(env, ids, fell, torch.tensor([flat]))
    _r, c, on = curriculums.tile_at(env, own + off)
    assert torch.equal(kept_flat, on & (c == flat))


def test_a_scratch_checkpoint_resumes(tmp_path):
    def runner(task, d):
        cfg = load_env_cfg(task)
        cfg.scene.num_envs = 4
        agent = load_rl_cfg(task)
        agent.num_steps_per_env, agent.logger = 4, "tensorboard"
        e = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cpu"), clip_actions=agent.clip_actions)
        return load_runner_cls(task)(e, asdict(agent), str(d), "cpu")

    r0 = runner(BASE, tmp_path / "a")
    r0.current_learning_iteration = 1200
    r0.save(str(tmp_path / "a" / "model_1200.pt"))
    r0.env.close()
    r1 = runner(NEW, tmp_path / "b")
    r1.load(str(tmp_path / "a" / "model_1200.pt"))
    assert r1.current_learning_iteration == 1200
    r1.learn(num_learning_iterations=2)
    r1.env.close()
