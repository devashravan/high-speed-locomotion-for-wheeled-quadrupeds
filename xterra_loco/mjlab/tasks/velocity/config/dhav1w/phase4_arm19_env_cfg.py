"""Arm 19 (24 Nov, ChatGPT round 14): loaded pothole curriculum.

Finding (dist gate v2, collab/tools/pothole_check.py, pothole_diag.py): forward-high 10 kg falls 10/10 on the evaluator's
10 cm uneven deck for every candidate and at every command from 3.0 to 6.0 m/s, so speed is not the mechanism. Each fall
starts with a front wheel dropping into a 5-10 cm pothole while the other front wheel is in swing; the policy keeps
commanding the gait-phase knee fold (calf cmd -1.2 -> -2.7 rad, torque only ~10 N.m, so not actuator-limited). The bare robot
crosses the same holes. No candidate ever trained full load over deep holes (the arm 15 cohort stayed at 3 cm scale).

From 16b @349 (best official 77/93; wheel margin kept): the uneven cohort (4 %, its own column) runs the evaluator-like course
(20 m run-up, 1 m ramp onto a 10 cm deck, crowns up to 10 cm, rows of potholes) with pothole DEPTH as the curriculum axis
3 / 5 / 7 / 10 cm (each hole 50-100 % of the level depth, like teammate A's _track_builder), plus one pothole row across the path
within the first 5 m. Full 10 kg always: 75 % forward-high (+7, 0, +14) cm, 25 % centred (0, 0, +14) cm. Commands 50 %
U(3, 6), 25 % exactly 4.0, 25 % exactly 6.0, eval line hold, no stand phase. Levels: 70 % current, 20 % full depth, 10 %
previous; promotion on forward-high current-level episodes only (85 % of 200 and 80 % of the last 50 at 6.0). Success = 50 m,
no fall, no lane exit, rough average speed >= 2.5 m/s. No new reward terms.
"""

from dataclasses import dataclass

import mujoco
import numpy as np
import torch
from mjlab.envs.mdp.events import reset_root_state_uniform
from mjlab.managers import CurriculumTermCfg
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.terrains.terrain_generator import TerrainGeometry, TerrainOutput

from xterra_loco.mjlab.tasks.velocity.mdp.deploy_payload import payload_whole_body_com

from .phase4_arm8_env_cfg import HALF_WIDTH_M, HF_CELL_M, RUNUP_M, _LoadedUnevenCfg
from .phase4_arm15_env_cfg import (LAUNCH_LEVELS, LAUNCH_SUCCESS_M, LOADED, UNEVEN_SUCCESS_M, Arm15CommandCfg, _levels,
                                   _reset_arm15, _table)
from .phase4_arm16b_env_cfg import Arm16bCommand, arm16b_env_cfg, arm16b_runner_cfg

UNEVEN_LEVELS_19 = {0: (1.0, 0.03, (3.0, 6.0)), 1: (1.0, 0.05, (3.0, 6.0)), 2: (1.0, 0.07, (3.0, 6.0)),
                    3: (1.0, 0.10, (3.0, 6.0))}                 # (alpha, pothole depth, command range)
COURSE_DEPTHS = (0.03, 0.05, 0.07, 0.10, 0.10, 0.10)
DECK_M = 0.10
CENTRED_FRAC = 0.25
ROUGH_MIN_SPEED = 2.5


def course_depth(course):
    return COURSE_DEPTHS[min(int(course), len(COURSE_DEPTHS) - 1)]


def courses_for_depth(depth):
    return [c for c, d in enumerate(COURSE_DEPTHS) if abs(d - depth) < 1e-9]


def sample_pothole_speed(u, coin):
    """50 % U(3, 6), 25 % exactly 4.0, 25 % exactly 6.0."""
    return torch.where(coin < 0.5, 3.0 + 3.0 * u, torch.where(coin < 0.75, torch.full_like(u, 4.0), torch.full_like(u, 6.0)))


def pothole_success(fell, lane, x, rough_v):
    return ~fell & ~lane & (x >= UNEVEN_SUCCESS_M) & (rough_v >= ROUGH_MIN_SPEED)


@dataclass(kw_only=True)
class _PotholeCourseCfg(_LoadedUnevenCfg):
    """Arm 8's course at full height (10 cm deck, crowns 3.5-10 cm) with hole depth set by the course (3 / 5 / 7 / 10 cm,
    each hole 50-100 % of it), plus one pothole row across the path 1-3.5 m after the ramp on the first rough tile."""

    def function(self, difficulty, spec, rng):
        row = round(difficulty * (self.num_rows - 1))
        phase, depth = row % 3, course_depth(row // 3)
        sx, sy = self.size
        center_y = sy / 2
        body = spec.body("terrain")
        ground = body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=(sx / 2, center_y, 0.5), pos=(sx / 2, center_y, -0.5))
        origin = np.array([sx - RUNUP_M, center_y, 0.0])
        geometries = [TerrainGeometry(geom=ground)]
        if phase == 0:
            return TerrainOutput(origin=origin, geometries=geometries)
        width = 2 * HALF_WIDTH_M
        x = np.linspace(0, sx, round(sx / HF_CELL_M) + 1)
        y = np.linspace(0, width, round(width / HF_CELL_M) + 1)
        ramp_end = 1.0 if phase == 1 else 0.0
        heights = np.broadcast_to(DECK_M * np.clip(x, 0, 1) if phase == 1 else np.full_like(x, DECK_M),
                                  (y.size, x.size)).copy()
        holes = np.zeros_like(heights, dtype=bool)

        def dig(x0, x1, y0, y1):
            hole = ((x >= x0) & (x <= x1))[None, :] & ((y >= y0) & (y <= y1))[:, None]
            heights[hole] = DECK_M - rng.uniform(0.5, 1.0) * depth
            holes[:] |= hole

        if phase == 1:                                         # guaranteed: across the path within the first 5 m
            gx = ramp_end + rng.uniform(1.0, 3.5)
            dig(gx, gx + rng.uniform(0.25, 0.50), HALF_WIDTH_M - 0.5, HALF_WIDTH_M + 0.5)
        start = ramp_end + rng.uniform(0.5, 1.5)
        while start < sx - 1.0:
            stop = start + rng.uniform(0.25, 0.50)
            for lo in (0.0, HALF_WIDTH_M):
                hole_width = rng.uniform(0.4, 1.0)
                side = rng.uniform(lo + 0.1, lo + HALF_WIDTH_M - hole_width - 0.1)
                dig(start, stop, side, side + hole_width)
            start = stop + rng.uniform(0.5, 1.5)
        for cx in np.arange(ramp_end + 0.55, sx - 0.55, 0.55):
            for cy in np.arange(0.25, width - 0.20, 0.55):
                bx, by = np.array([cx, cy]) + rng.uniform(-0.19, 0.19, size=2)
                radius = 0.28 * rng.uniform(0.8, 1.4)
                rise = rng.uniform(0.035, 0.10)
                crown_radius = np.sqrt(radius**2 - (radius - rise) ** 2)
                xi = slice(*x.searchsorted([bx - crown_radius, bx + crown_radius]))
                yi = slice(*y.searchsorted([by - crown_radius, by + crown_radius]))
                dist_sq = (x[xi] - bx)[None, :] ** 2 + (y[yi] - by)[:, None] ** 2
                crown = np.sqrt(np.maximum(radius**2 - dist_sq, 0.0)) - (radius - rise)
                if not (holes[yi, xi] & (crown > 0)).any():
                    np.maximum(heights[yi, xi], DECK_M + crown, out=heights[yi, xi])
        peak = float(heights.max())
        field = spec.add_hfield(name=f"a19_pothole_{row}", size=(sx / 2, width / 2, peak, 0.15), nrow=y.size, ncol=x.size,
                                userdata=(heights / peak).astype(np.float32).ravel().tolist())
        geom = body.add_geom(type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname=field.name, pos=(sx / 2, center_y, 0.0))
        geometries.append(TerrainGeometry(geom=geom))
        return TerrainOutput(origin=origin, geometries=geometries)


def _reset_arm19(env, env_ids, pose_range, velocity_range, flat_extension_frac=0.0, loaded_col=-1, course_count=6):
    """arm 15's reset, then the uneven cohort is moved to a course of its episode's depth level and draws centred / forward-high."""
    _reset_arm15(env, env_ids, pose_range, velocity_range, flat_extension_frac=flat_extension_frac, loaded_col=loaded_col,
                 course_count=course_count)
    if not hasattr(env, "_xt_a19_centred"):
        env._xt_a19_centred = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        env._xt_a19_t20 = torch.full((env.num_envs,), float("inf"), device=env.device)
    env._xt_a19_t20[env_ids] = float("inf")
    ids = env_ids[env._xt_a15_uneven[env_ids]]
    if not ids.numel():
        return
    env._xt_a19_centred[ids] = torch.rand(ids.shape, device=env.device) < CENTRED_FRAC
    depth = _table(env._xt_a15_lvl["uneven"][ids], 1, UNEVEN_LEVELS_19)
    course = torch.empty_like(ids)
    for d in depth.unique().tolist():
        m = (depth - d).abs() < 1e-6
        choices = torch.tensor([c for c in courses_for_depth(round(d, 2)) if c < course_count], device=env.device)
        course[m] = choices[torch.randint(len(choices), (int(m.sum()),), device=env.device)]
    terrain = env.scene.terrain
    rows = 3 * course
    terrain.terrain_levels[ids] = rows
    terrain.env_origins[ids] = terrain.terrain_origins[rows, loaded_col]
    reset_root_state_uniform(env, ids, pose_range={"y": (-0.20, 0.20)}, velocity_range={})


@requires_model_fields("body_mass", "body_ipos", "body_inertia", "body_iquat", recompute=RecomputeLevel.set_const)
def _a19_payload(env, env_ids, asset_cfg):
    """Launch cohort as in arm 15; uneven cohort: full 10 kg, forward-high (+0.07, 0, 0.14) or centred (0, 0, 0.14)."""
    _levels(env)
    if not hasattr(env, "_xt_a15_launch"):
        return
    ids = env_ids[env._xt_a15_launch[env_ids]]
    if ids.numel():
        alpha = _table(env._xt_a15_lvl["launch"][ids], 0, LAUNCH_LEVELS)
        for a in alpha.unique().tolist():
            sub = ids[alpha == a]
            payload_whole_body_com(env, sub, asset_cfg=asset_cfg, mass_range=(10.0, 10.0), shift_x=(0.07 * a, 0.07 * a),
                                   shift_y=(0.0, 0.0), shift_z=(0.14, 0.14), zero_frac=0.0, corner_frac=0.0)
        env._xt_loaded[ids] = True
    ids = env_ids[env._xt_a15_uneven[env_ids]]
    if ids.numel():
        centred = getattr(env, "_xt_a19_centred", torch.zeros(env.num_envs, dtype=torch.bool, device=env.device))[ids]
        for flag, dx in ((False, 0.07), (True, 0.0)):
            sub = ids[centred == flag]
            if sub.numel():
                payload_whole_body_com(env, sub, asset_cfg=asset_cfg, mass_range=(10.0, 10.0), shift_x=(dx, dx),
                                       shift_y=(0.0, 0.0), shift_z=(0.14, 0.14), zero_frac=0.0, corner_frac=0.0)
        env._xt_loaded[ids] = True


class Arm19Command(Arm16bCommand):
    uneven_levels = UNEVEN_LEVELS_19
    uneven_frozen = False
    launch_frozen = True
    uneven_challenge = True
    uneven_rule = (0, 50, 0.80)                      # promotion also needs 80 % of the last 50 episodes at 6.0 (from L0)

    def _fixed_dash_speed(self, ids, u):
        out = super()._fixed_dash_speed(ids, u)
        uneven = getattr(self._env, "_xt_a15_uneven", None)
        if uneven is None:
            return out
        return torch.where(uneven[ids], sample_pothole_speed(u, torch.rand_like(u)).to(out.dtype), out)

    def _update_command(self):
        super()._update_command()
        env = self._env
        if not hasattr(env, "_xt_a19_t20"):
            return
        x = self.robot.data.root_link_pos_w[:, 0] - env.scene.env_origins[:, 0]
        t = env.episode_length_buf.float() * env.step_dt
        first = env._xt_a15_uneven & torch.isinf(env._xt_a19_t20) & (x >= RUNUP_M)
        env._xt_a19_t20.copy_(torch.where(first, t, env._xt_a19_t20))


@dataclass(kw_only=True)
class Arm19CommandCfg(Arm15CommandCfg):
    def build(self, env):
        return Arm19Command(self, env)


def _a19_levels(env, env_ids):
    """Before the reset. Launch: arm 15's rule (frozen). Uneven: forward-high current-level episodes only, success =
    pothole_success, top = commanded 6.0. Logs per payload and per command."""
    lv = _levels(env)
    if env.common_step_counter == 0 or not hasattr(env, "_xt_a15_launch"):
        return {}
    tm = env.termination_manager
    fell = (tm.get_term("fell_over") | tm.get_term("base_contact"))[env_ids]
    launch = env._xt_a15_launch[env_ids]
    if launch.any():
        pos = env.scene["robot"].data.root_link_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2]
        ok = ~fell & (pos.norm(dim=1) >= LAUNCH_SUCCESS_M)
        cur = launch & (env._xt_a15_lvl["launch"][env_ids] == lv["launch"].level)
        if cur.any():
            lv["launch"].record(ok[cur].cpu())
    out = {}
    uneven = env._xt_a15_uneven[env_ids]
    if uneven.any() and hasattr(env, "_xt_a19_t20"):
        x = env.scene["robot"].data.root_link_pos_w[env_ids, 0] - env.scene.env_origins[env_ids, 0]
        t = env.episode_length_buf[env_ids].float() * env.step_dt
        t20 = env._xt_a19_t20[env_ids]
        rough_v = torch.where(torch.isfinite(t20), (x - RUNUP_M) / (t - t20).clamp_min(1e-3), torch.zeros_like(x))
        ok = pothole_success(fell, tm.get_term("a15_lane_exit")[env_ids], x, rough_v)
        centred = env._xt_a19_centred[env_ids]
        cmd = env.command_manager.get_term("twist")._dash_cmd[env_ids, 0]
        cur = uneven & ~centred & (env._xt_a15_lvl["uneven"][env_ids] == lv["uneven"].level)
        if cur.any():
            lv["uneven"].record(ok[cur].cpu(), ((cmd - 6.0).abs() < 1e-3)[cur].cpu())
        acc = env.__dict__.setdefault("_xt_a19_win", {"fh": [], "c": [], "fh6": [], "full_fh": []})
        full = (env._xt_a15_lvl["uneven"][env_ids] == max(UNEVEN_LEVELS_19))
        for key, m in (("fh", uneven & ~centred), ("c", uneven & centred), ("fh6", uneven & ~centred & ((cmd - 6.0).abs() < 1e-3)),
                       ("full_fh", uneven & ~centred & full)):
            if m.any():
                acc[key] = (acc[key] + ok[m].tolist())[-200:]
    for k, w in getattr(env, "_xt_a19_win", {}).items():
        if w:
            out[f"uneven_success_{k}"] = sum(w) / len(w)
    for k, tr in lv.items():
        out[f"{k}_level"] = float(tr.level)
        if tr.window:
            out[f"{k}_cur_success"] = sum(tr.window) / len(tr.window)
    return out


def arm19_env_cfg(play=False):
    cfg = arm16b_env_cfg(play)
    if play:
        return cfg
    gen = cfg.scene.terrain.terrain_generator
    old = gen.sub_terrains[LOADED]
    gen.sub_terrains = {**gen.sub_terrains, LOADED: _PotholeCourseCfg(num_rows=gen.num_rows, proportion=old.proportion)}
    cfg.events["reset_base"].func = _reset_arm19
    cfg.events["a15_payload"].func = _a19_payload
    cfg.commands["twist"] = Arm19CommandCfg(**vars(cfg.commands["twist"]))
    cfg.curriculum = {("a19_levels" if k == "a15_levels" else k): (CurriculumTermCfg(func=_a19_levels) if k == "a15_levels" else v)
                      for k, v in cfg.curriculum.items()}
    return cfg


def arm19_runner_cfg():
    cfg = arm16b_runner_cfg()
    cfg.experiment_name = "mjlab/dhav1w_phase4_arm19"
    cfg.max_iterations = 100
    cfg.save_interval = 5
    return cfg
