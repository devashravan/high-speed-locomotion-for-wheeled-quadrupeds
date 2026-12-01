"""Measured Stab2 with explicit high-payload uneven courses and sprint rehearsal."""

from dataclasses import dataclass, replace

import mujoco
import numpy as np
import torch
from mjlab.envs.mdp.events import reset_root_state_uniform
from mjlab.managers import CurriculumTermCfg, EventTermCfg, TerminationTermCfg
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput

from xterra_loco.mjlab.tasks.velocity.mdp.deploy_payload import payload_whole_body_com
from xterra_loco.mjlab.tasks.velocity.mdp.stab_rewards import pure_nominal

from .phase4_gait_env_cfg import _meas_env_cfg
from .phase4_motor_env_cfg import _runner
from .phase4_stab_env_cfg import _reset_stab2

LOADED = "arm8_uneven"
RUNUP_M, FINISH_M, HALF_WIDTH_M = 20.0, 60.0, 2.0
HF_CELL_M = 0.10


@dataclass(kw_only=True)
class _LoadedUnevenCfg(SubTerrainCfg):
    """Three 24 m rows per course: flat start, ramp onto broken deck, continued deck."""

    num_rows: int

    def function(self, difficulty, spec, rng):
        row = round(difficulty * (self.num_rows - 1))
        phase = row % 3
        sx, sy = self.size
        center_y = sy / 2
        body = spec.body("terrain")
        ground = body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX,
                               size=(sx / 2, center_y, 0.5), pos=(sx / 2, center_y, -0.5))
        origin = np.array([sx - RUNUP_M, center_y, 0.0])
        geometries = [TerrainGeometry(geom=ground)]
        if phase == 0:
            return TerrainOutput(origin=origin, geometries=geometries)

        # A 4 m heightfield is cheaper than a large collection of colliders. Sample
        # 3.5-10 cm spherical crowns and 5-10 cm potholes relative to a 10 cm deck.
        width = 2 * HALF_WIDTH_M
        # 10 cm cells (24 Nov, design review): at 4 cm the wheels hit MuJoCo's 50-contacts-per-pair limit on the training machine
        # ("height field collision overflow", 500k warnings in 2 min) and contacts were dropped.
        x = np.linspace(0, sx, round(sx / HF_CELL_M) + 1)
        y = np.linspace(0, width, round(width / HF_CELL_M) + 1)
        ramp_end = 1.0 if phase == 1 else 0.0
        heights = np.broadcast_to(0.10 * np.clip(x, 0, 1) if phase == 1 else np.full_like(x, 0.10),
                                  (y.size, x.size)).copy()
        holes = np.zeros_like(heights, dtype=bool)
        start = ramp_end + rng.uniform(0.5, 1.5)
        while start < sx - 1.0:
            stop = start + rng.uniform(0.25, 0.50)
            for lo in (0.0, HALF_WIDTH_M):
                hole_width = rng.uniform(0.4, 1.0)
                side = rng.uniform(lo + 0.1, lo + HALF_WIDTH_M - hole_width - 0.1)
                hole = ((x >= start) & (x <= stop))[None, :] & (
                    (y >= side) & (y <= side + hole_width))[:, None]
                holes |= hole
                heights[hole] = rng.uniform(0.0, 0.05)
            start = stop + rng.uniform(0.5, 1.5)

        spacing = 0.55
        for cx in np.arange(ramp_end + 0.55, sx - 0.55, spacing):
            for cy in np.arange(0.25, width - 0.20, spacing):
                bx, by = np.array([cx, cy]) + rng.uniform(-0.19, 0.19, size=2)
                radius = 0.28 * rng.uniform(0.8, 1.4)
                rise = rng.uniform(0.035, 0.10)
                crown_radius = np.sqrt(radius**2 - (radius - rise)**2)
                xi = slice(*x.searchsorted([bx - crown_radius, bx + crown_radius]))
                yi = slice(*y.searchsorted([by - crown_radius, by + crown_radius]))
                dist_sq = (x[xi] - bx)[None, :] ** 2 + (y[yi] - by)[:, None] ** 2
                crown = np.sqrt(np.maximum(radius**2 - dist_sq, 0.0)) - (radius - rise)
                if not (holes[yi, xi] & (crown > 0)).any():
                    np.maximum(heights[yi, xi], 0.10 + crown, out=heights[yi, xi])

        peak = float(heights.max())
        field = spec.add_hfield(name=f"arm8_uneven_{row}", size=(sx / 2, width / 2, peak, 0.15),
                                nrow=y.size, ncol=x.size,
                                userdata=(heights / peak).astype(np.float32).ravel().tolist())
        geom = body.add_geom(type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname=field.name,
                             pos=(sx / 2, center_y, 0.0))
        geometries.append(TerrainGeometry(geom=geom))
        return TerrainOutput(origin=origin, geometries=geometries)


def _reset_arm8(env, env_ids, pose_range, velocity_range, loaded_col, course_count):
    terrain = env.scene.terrain
    loaded = terrain.terrain_types[env_ids] == loaded_col
    _reset_stab2(env, env_ids[~loaded], pose_range, velocity_range, pure_frac=0.75)
    ids = env_ids[loaded]
    env._xt_pure[ids] = True  # Skip background payload draws and disturbances for both cohorts.
    if ids.numel():
        rows = 3 * torch.randint(course_count, ids.shape, device=env.device)
        terrain.terrain_levels[ids] = rows
        terrain.env_origins[ids] = terrain.terrain_origins[rows, loaded_col]
        reset_root_state_uniform(env, ids, pose_range={"y": (-0.20, 0.20)}, velocity_range={})


@requires_model_fields("body_mass", "body_ipos", "body_inertia", "body_iquat",
                       recompute=RecomputeLevel.set_const)
def _reset_payload(env, env_ids, asset_cfg, loaded_col):
    loaded = env.scene.terrain.terrain_types[env_ids] == loaded_col
    pure_nominal(env, env_ids[~loaded], asset_cfg)
    ids = env_ids[loaded]
    forward = torch.rand(ids.shape, device=env.device) < 0.5
    for chosen, shift in ((ids[~forward], 0.0), (ids[forward], 0.07)):
        payload_whole_body_com(env, chosen, asset_cfg=asset_cfg, mass_range=(10.0, 10.0),
                               shift_x=(shift, shift), shift_y=(0.0, 0.0), shift_z=(0.14, 0.14),
                               zero_frac=0.0, corner_frac=0.0)
    env._xt_loaded[ids] = True


def _course_position(env):
    return env.scene["robot"].data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]


def _lane_exit(env, loaded_col):
    return ((env.scene.terrain.terrain_types == loaded_col)
            & (_course_position(env)[:, 1].abs() > HALF_WIDTH_M))


class _CourseFinish(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(env)
        self.rough_steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.entry_vx = torch.zeros(env.num_envs, device=env.device)
        self.fast_steps = torch.zeros_like(self.rough_steps)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.rough_steps[ids] = 0
        self.entry_vx[ids] = 0
        self.fast_steps[ids] = 0

    def __call__(self, env, loaded_col):
        x, y = _course_position(env).unbind(1)
        in_lane = (env.scene.terrain.terrain_types == loaded_col) & (y.abs() <= HALF_WIDTH_M)
        rough = (x >= RUNUP_M) & in_lane
        vx = env.scene["robot"].data.root_link_lin_vel_w[:, 0].nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
        self.entry_vx.copy_(torch.where(rough & (self.rough_steps == 0), vx, self.entry_vx))
        self.rough_steps.add_(rough)
        self.fast_steps.add_(rough & (vx >= 5.5))
        return in_lane & (x >= FINISH_M) & ~env.termination_manager.terminated


def _course_stats(env, env_ids, loaded_col):
    loaded = (env.scene.terrain.terrain_types[env_ids] == loaded_col)
    ids = env_ids[loaded]
    if not ids.numel() or env.common_step_counter == 0:
        return {}
    tm = env.termination_manager
    course = tm.get_term_cfg("arm8_finish").func
    stats = {}
    for case, is_forward in (("C", False), ("F", True)):
        subset = ids[(env._xt_payload_shift[ids, 0] > 0.03) == is_forward]
        if not subset.numel():
            continue
        rough = course.rough_steps[subset]
        entered = rough > 0
        stats[f"{case}_entry_frac"] = entered.float().mean()
        stats[f"{case}_entry_vx"] = (course.entry_vx[subset] * entered).sum() / entered.sum().clamp_min(1)
        stats[f"{case}_rough_seconds"] = rough.float().mean() * env.step_dt
        stats[f"{case}_rough_fast_frac"] = course.fast_steps[subset].sum() / rough.sum().clamp_min(1)
        stats[f"{case}_finish_frac"] = tm.get_term("arm8_finish")[subset].float().mean()
    return stats


def arm8_env_cfg(play=False):
    cfg = _meas_env_cfg(play, "stab2")
    cfg.events["leg_motor_law"].params["exact_frac"] = 1.0
    if play:
        return cfg

    gen = cfg.scene.terrain.terrain_generator
    assert gen.curriculum and gen.size[0] == 24.0 and gen.difficulty_range == (0.0, 1.0)
    loaded_col = len(gen.sub_terrains)
    gen.sub_terrains = {name: replace(sub, proportion=sub.proportion * (1 if name == "flat" else 2 / 3))
                        for name, sub in gen.sub_terrains.items()}
    gen.sub_terrains[LOADED] = _LoadedUnevenCfg(num_rows=gen.num_rows, proportion=0.20)
    cfg.events["reset_base"].func = _reset_arm8
    cfg.events["reset_base"].params.update(loaded_col=loaded_col, course_count=gen.num_rows // 3)
    for name in ("push_force", "yaw_moment"):
        cfg.events[name].params["exclude_attr"] = "_xt_pure"
    asset = cfg.events["payload_full_cases"].params["asset_cfg"]
    cfg.events["arm8_payload"] = EventTermCfg(func=_reset_payload, mode="reset",
                                              params={"asset_cfg": asset, "loaded_col": loaded_col})

    tw = cfg.commands["twist"]
    tw.dash_terrains = ("flat", LOADED)
    tw.dash_frac_by_terrain = {"flat": 0.0, LOADED: 1.0}
    tw.dash_full_target = True
    tw.terrain_speed_caps = dict(tw.terrain_target_caps)
    tw.terrain_target_caps = {}
    cfg.curriculum.pop("terrain_target_caps")
    cfg.curriculum["speed_levels"].params.update(x_min=6.0, x_max=6.0)
    cfg.curriculum["arm8_loaded"] = CurriculumTermCfg(func=_course_stats, params={"loaded_col": loaded_col})
    cfg.terminations["arm8_lane_exit"] = TerminationTermCfg(func=_lane_exit, params={"loaded_col": loaded_col})
    cfg.terminations["arm8_finish"] = TerminationTermCfg(func=_CourseFinish, time_out=True,
                                                       params={"loaded_col": loaded_col})
    return cfg


def arm8_runner_cfg():
    cfg = _runner("phase4_arm8")
    cfg.num_steps_per_env = 48
    cfg.max_iterations = 1200
    cfg.save_interval = 50
    cfg.algorithm.actor_freeze_updates = 15
    cfg.algorithm.schedule = "fixed"
    cfg.algorithm.learning_rate = 3e-6
    cfg.algorithm.estimator_learning_rate = 0.0
    return cfg
