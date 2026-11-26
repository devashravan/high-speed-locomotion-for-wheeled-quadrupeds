"""Exp B1 "terrain": the pothole deck, the per-tile speed curriculum, the new
reward terms and the config's changes against A10 (no simulator)."""

import dataclasses
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase2_env_cfg_split_vpies_sprint import (
    dhav1w_phase2_split_vpies_sprint_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase2_env_cfg_split_vpies_terrain import (
    _ROW_CAPS,
    dhav1w_phase2_split_vpies_terrain_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.split_vpies_sprint_rl_cfg import (
    dhav1w_split_vpies_sprint_ppo_runner_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.split_vpies_terrain_rl_cfg import (
    dhav1w_split_vpies_terrain_ppo_runner_cfg,
)
from xterra_loco.mjlab.tasks.velocity.mdp import commands as xc
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.tasks.velocity.mdp.curriculums import row_speed_and_terrain_levels
from xterra_loco.mjlab.terrains import BoxPotholeDeckTerrainCfg

DT = 0.02
NAMES = ["flat", "uneven", "potholes"]


# --------------------------------------------------------------------------- terrain
def _tile(difficulty, seed=3):
    spec = mujoco.MjSpec()
    spec.worldbody.add_body(name="terrain")
    out = BoxPotholeDeckTerrainCfg(proportion=0.2, size=(100.0, 100.0)).function(
        difficulty, spec, np.random.default_rng(seed))
    return out, spec.compile()


def _deck_cover(m, pts):
    cov = np.zeros(len(pts), bool)
    for i in range(m.ngeom):
        p, s = m.geom_pos[i], m.geom_size[i]
        if p[2] > 0:  # deck boxes sit above the base slab
            cov |= (np.abs(pts[:, 0] - p[0]) <= s[0]) & (np.abs(pts[:, 1] - p[1]) <= s[1])
    return cov


@pytest.mark.parametrize("difficulty,depth", [(0.0, 0.02), (0.5, 0.06), (1.0, 0.10)])
def test_pothole_deck_depth_spawn_and_holes(difficulty, depth):
    out, m = _tile(difficulty)
    assert abs(out.origin[2] - depth) < 1e-9
    tops = {round(float(m.geom_pos[i][2] + m.geom_size[i][2]), 6) for i in range(m.ngeom) if m.geom_pos[i][2] > 0}
    assert tops == {round(depth, 6)}
    assert m.ngeom < 220  # broadphase budget, same order as the blocks column
    rng = np.random.default_rng(0)
    plat = rng.uniform(48.5, 51.5, (2000, 2))
    assert _deck_cover(m, plat).all()  # spawn platform is solid
    field = rng.uniform(40.0, 60.0, (20000, 2))
    field = field[(np.abs(field - 50.0) > 1.5).any(axis=1)]
    share = 1.0 - _deck_cover(m, field).mean()
    assert 0.06 < share < 0.14
    outside = rng.uniform(0.0, 100.0, (20000, 2))
    outside = outside[(np.abs(outside - 50.0) > 10.0).any(axis=1)]
    assert _deck_cover(m, outside).all()  # plain deck beyond the field


def test_pothole_count_does_not_change_by_row():
    assert _tile(0.0)[1].ngeom == _tile(1.0)[1].ngeom


# --------------------------------------------------------------------------- command cap lookup
def test_per_tile_cap_lookup():
    terrain = SimpleNamespace(terrain_types=torch.tensor([0, 1, 1, 2]), terrain_levels=torch.tensor([3, 0, 2, 1]))
    fake = SimpleNamespace(column_cap_x=None, device="cpu", _env=SimpleNamespace(scene=SimpleNamespace(terrain=terrain)))
    f = xc.XTerraVelocityCommand._env_column_cap_x
    assert f(fake) is None
    fake.column_cap_x = torch.tensor([5.0, 3.0, 2.5])
    assert torch.allclose(f(fake), torch.tensor([5.0, 3.0, 3.0, 2.5]))
    fake.column_cap_x = torch.arange(12, dtype=torch.float32).reshape(3, 4)  # [cols, rows]
    assert torch.allclose(f(fake), torch.tensor([3.0, 4.0, 6.0, 9.0]))


# --------------------------------------------------------------------------- curriculum
class _Terrain:
    def __init__(self, types, levels, nrow=4):
        gen = SimpleNamespace(sub_terrains={n: None for n in NAMES})
        self.cfg = SimpleNamespace(terrain_generator=gen)
        self.terrain_types = torch.tensor(types)
        self.terrain_levels = torch.tensor(levels)
        self.terrain_origins = torch.zeros(nrow, len(NAMES), 3)

    def update_env_origins(self, env_ids, up, down):
        lv = self.terrain_levels[env_ids] + up.long() - down.long()
        self.terrain_levels[env_ids] = lv.clamp(0, self.terrain_origins.shape[0] - 1)


def _curr_env(types, levels, ratio, fell, band_cnt, band_rel, step=10_000):
    n = len(types)
    metrics = {
        "expected_net_dx": torch.full((n,), 10.0), "expected_net_dy": torch.zeros(n),
        "band_x_cnt": torch.tensor(band_cnt, dtype=torch.float32),
        "band_x_mag": torch.tensor(band_cnt, dtype=torch.float32) * 3.0,
        "band_x_seen": (torch.tensor(band_cnt) > 0).float(),
    }
    metrics["band_x_err"] = metrics["band_x_mag"] * torch.tensor(band_rel)
    term = SimpleNamespace(metrics=metrics, column_cap_x=None, column_x_reverse=1.0,
                           cfg=SimpleNamespace(ranges=SimpleNamespace(lin_vel_x=(-1.0, 1.0))))
    fall = torch.tensor(fell, dtype=torch.bool)
    tm = SimpleNamespace(active_terms=["fell_over"], get_term=lambda name: fall)
    pos = torch.zeros(n, 3)
    pos[:, 0] = 10.0 * torch.tensor(ratio)
    robot = SimpleNamespace(data=SimpleNamespace(root_link_pos_w=pos))
    terrain = _Terrain(types, levels)

    class _Scene(SimpleNamespace):
        def __getitem__(self, k):
            return {"robot": robot}[k]

    sc = _Scene(terrain=terrain, env_origins=torch.zeros(n, 3))
    return SimpleNamespace(scene=sc, command_manager=SimpleNamespace(get_term=lambda name: term),
                           termination_manager=tm, common_step_counter=step, max_episode_length=400,
                           device="cpu", num_envs=n), term


_PARAMS = dict(target=7.0, column_fracs={"flat": 6.5 / 7.0}, start_cap_by_column={"flat": 5.0},
               min_cap_by_column={"flat": 5.0}, fall_terms=("fell_over",),
               promote_ratio_by_column={"potholes": 0.65})
_ROWS = {"uneven": (3.0, 6.0), "potholes": (2.0, 5.0)}


def _run(types, levels, ratio, fell, band_cnt, band_rel, step=10_000):
    env, term = _curr_env(types, levels, ratio, fell, band_cnt, band_rel, step)
    out = row_speed_and_terrain_levels(env, torch.arange(len(types)), "twist", _ROWS, **_PARAMS)
    return env, term, out


def test_row_moves():
    # env: 0 flat (never moves) | 1 uneven, all good -> up | 2 uneven, slow
    # commands only (no band steps) -> stays | 3 uneven, band error 0.2 -> stays
    # 4 uneven, fell -> down | 5 potholes, 70 % covered (>= 0.65) -> up
    # 6 uneven, 30 % covered -> down | 7 uneven, 85 % (< 0.9) -> stays
    env, _, out = _run(
        types=[0, 1, 1, 1, 1, 2, 1, 1], levels=[2, 1, 1, 1, 1, 1, 1, 1],
        ratio=[1, 1, 1, 1, 1, 0.7, 0.3, 0.85], fell=[0, 0, 0, 0, 1, 0, 0, 0],
        band_cnt=[100, 100, 0, 100, 100, 100, 100, 100], band_rel=[0, 0.05, 0, 0.2, 0.05, 0.05, 0.05, 0.05])
    assert env.scene.terrain.terrain_levels.tolist() == [2, 2, 1, 1, 0, 2, 0, 1]
    assert float(out["promoted_frac"]) == pytest.approx(2 / 8)
    assert float(out["demoted_frac"]) == pytest.approx(2 / 8)


def test_no_moves_before_training_starts():
    env, _, _ = _run([1, 1], [1, 1], [1, 0.1], [0, 1], [100, 100], [0.0, 0.0], step=0)
    assert env.scene.terrain.terrain_levels.tolist() == [1, 1]


def test_cap_table_and_command_range():
    _, term, out = _run([0, 1, 2], [0, 3, 2], [1, 1, 1], [0, 0, 0], [0, 0, 0], [0, 0, 0])
    t = term.column_cap_x
    assert t.shape == (3, 4)
    assert torch.allclose(t[0], torch.full((4,), 5.0))  # flat: its own cap, starting at 5.0
    assert torch.allclose(t[1], torch.tensor([3.0, 4.0, 5.0, 6.0]))
    assert torch.allclose(t[2], torch.tensor([2.0, 3.0, 4.0, 5.0]))
    assert term.cfg.ranges.lin_vel_x == (-1.0, 6.0)
    assert "cap/uneven" not in out and "cap/flat" in out
    assert float(out["cap_mean/uneven"]) == pytest.approx(6.0)


def test_fixed_ramp_column_rejected():
    env, _ = _curr_env([1], [0], [1], [0], [0], [0])
    with pytest.raises(ValueError):
        row_speed_and_terrain_levels(env, torch.arange(1), "twist", _ROWS, fixed_columns=("uneven",), **_PARAMS)


# --------------------------------------------------------------------------- rewards
@pytest.fixture
def gate_one(monkeypatch):
    monkeypatch.setattr(xr, "speed_gate", lambda env, *a, **k: torch.ones(env.num_envs))


def _rew_env(cmd, vx, ep_len=10, sensor=None, joint_pos=None):
    robot = SimpleNamespace(data=SimpleNamespace(
        root_link_lin_vel_b=torch.tensor([[v, 0.0, 0.0] for v in vx]),
        joint_pos=joint_pos, default_joint_pos=None if joint_pos is None else torch.zeros_like(joint_pos)))
    c = torch.tensor(cmd, dtype=torch.float32)
    scene = {"robot": robot, "s": sensor}
    return SimpleNamespace(scene=scene, step_dt=DT, num_envs=len(vx), device="cpu",
                           episode_length_buf=torch.full((len(vx),), ep_len),
                           command_manager=SimpleNamespace(get_command=lambda name: c))


def test_overspeed_avg_tight_allowance_after_settle(gate_one):
    env = _rew_env([[1.0, 0, 0], [1.0, 0, 0], [-1.0, 0, 0]], [1.10, 1.02, -1.10])
    f = lambda: xr.command_overspeed_avg(env, "twist", window_s=0.5, settle_s=1.0, allowance=0.03)
    assert torch.allclose(f(), torch.zeros(3))  # first call: settle not over
    for _ in range(60):  # 1.2 s on the same command
        out = f()
    # EMA of a constant is the constant: 0.10 - 0.03 / within allowance / backward overshoot
    assert torch.allclose(out, torch.tensor([0.07, 0.0, 0.07]), atol=1e-5)


def test_overspeed_avg_restarts_on_new_command(gate_one):
    env = _rew_env([[1.0, 0, 0]], [1.5])
    for _ in range(60):
        xr.command_overspeed_avg(env, "twist")
    env.command_manager = SimpleNamespace(get_command=lambda name: torch.tensor([[2.0, 0.0, 0.0]]))
    assert torch.allclose(xr.command_overspeed_avg(env, "twist"), torch.zeros(1))


def test_overspeed_avg_ignores_in_stride_peaks(gate_one):
    env = _rew_env([[6.0, 0, 0]], [6.0])
    out = None
    for k in range(200):  # 6.0 +- 0.34 m/s at ~4 Hz: mean on the command
        env.scene["robot"].data.root_link_lin_vel_b[0, 0] = 6.0 + 0.34 * float(np.sin(2 * np.pi * 4.0 * k * DT))
        out = xr.command_overspeed_avg(env, "twist")
    assert float(out) < 0.02


def _air_sensor(air):
    return SimpleNamespace(data=SimpleNamespace(current_air_time=torch.tensor([air], dtype=torch.float32)))


def test_front_swing_abduction(gate_one):
    asset = SimpleNamespace(name="robot", joint_ids=[0, 1])
    q = torch.tensor([[0.17, -0.17]])  # both front hips 10 deg out
    env = _rew_env([[3.0, 0, 0]], [3.0], sensor=_air_sensor([0.05, 0.0, 0.0, 0.0]), joint_pos=q)
    out = xr.front_swing_abduction(env, "s", "twist", asset, tol=0.07)
    assert torch.allclose(out, torch.tensor([0.10]), atol=1e-6)  # FL in the air only
    env.command_manager = SimpleNamespace(get_command=lambda name: torch.tensor([[3.0, 0.5, 0.0]]))
    assert torch.allclose(xr.front_swing_abduction(env, "s", "twist", asset), torch.zeros(1))  # sidestep
    env.command_manager = SimpleNamespace(get_command=lambda name: torch.tensor([[-3.0, 0.0, 0.0]]))
    assert torch.allclose(xr.front_swing_abduction(env, "s", "twist", asset), torch.zeros(1))  # backward


def test_terrain_fall_scales_with_row_and_skips_flat():
    terrain = _Terrain(types=[0, 1, 1, 2], levels=[3, 3, 0, 2])
    fall = torch.tensor([True, True, True, False])
    env = SimpleNamespace(scene=SimpleNamespace(terrain=terrain), num_envs=4, device="cpu",
                          termination_manager=SimpleNamespace(active_terms=["fell_over"], get_term=lambda n: fall))
    out = xr.terrain_fall(env, fall_terms=("fell_over",))
    assert torch.allclose(out, torch.tensor([0.0, 1.0, 0.0, 0.0]))


# --------------------------------------------------------------------------- config against A10
def _cfgs(play=False):
    return dhav1w_phase2_split_vpies_sprint_env_cfg(play=play), dhav1w_phase2_split_vpies_terrain_env_cfg(play=play)


def test_actor_and_deploy_contract_unchanged():
    a, b = _cfgs()
    for part in ("observations", "actions", "terminations", "events"):
        assert repr(getattr(a, part)) == repr(getattr(b, part)), part
    assert a.decimation == b.decimation and a.sim.mujoco.timestep == b.sim.mujoco.timestep
    assert a.episode_length_s == b.episode_length_s


def test_rewards_only_added():
    a, b = _cfgs()
    assert set(b.rewards) - set(a.rewards) == {"terrain_fall", "command_overspeed_avg", "front_swing_abduction"}
    assert all(repr(a.rewards[n]) == repr(b.rewards[n]) for n in a.rewards)
    assert all(b.rewards[n].weight < 0 for n in ("terrain_fall", "command_overspeed_avg", "front_swing_abduction"))


def test_terrain_and_commands():
    a, b = _cfgs()
    g = b.scene.terrain.terrain_generator
    assert list(g.sub_terrains) == ["flat", "uneven", "potholes", "blocks", "hurdles"]
    assert abs(sum(s.proportion for s in g.sub_terrains.values()) - 1.0) < 1e-9
    for n in ("flat", "uneven", "blocks", "hurdles"):  # same generators, new proportions
        sa, sb = a.scene.terrain.terrain_generator.sub_terrains[n], g.sub_terrains[n]
        assert repr(dataclasses.replace(sa, proportion=0)) == repr(dataclasses.replace(sb, proportion=0)), n
    tw = b.commands["twist"]
    assert tw.rel_lowspeed_envs == 0.15 and tw.lowspeed_range == (0.15, 2.0) and tw.terrain_speed_caps == {}
    p = b.curriculum["speed_terrain_levels"].params
    assert b.curriculum["speed_terrain_levels"].func is row_speed_and_terrain_levels
    assert p["row_cap_by_column"] == _ROW_CAPS and all(hi == 6.5 for _, hi in _ROW_CAPS.values())
    assert p["start_cap_by_column"] == {"flat": 5.0} and p["min_cap_by_column"] == {"flat": 5.0}
    assert abs(p["target"] * p["column_fracs"]["flat"] - 6.5) < 1e-9 and p["target"] == 7.0
    assert set(a.curriculum) == set(b.curriculum)


def test_play_cfg_builds():
    _, b = _cfgs(play=True)
    assert "potholes" in b.scene.terrain.terrain_generator.sub_terrains


def test_rl_cfg_is_a10_with_its_own_experiment():
    da = dataclasses.asdict(dhav1w_split_vpies_sprint_ppo_runner_cfg())
    db = dataclasses.asdict(dhav1w_split_vpies_terrain_ppo_runner_cfg())
    assert db.pop("experiment_name") == "mjlab/dhav1w_split_vpies_terrain"
    da.pop("experiment_name")
    assert da == db
