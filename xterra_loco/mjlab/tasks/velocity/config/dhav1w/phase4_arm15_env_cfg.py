"""Arm 15 (24 Nov; ChatGPT GPT-6.2 round 5 + Claude round 5b): curriculum-only forward-high payload training.

Why: every policy falls with 10 kg at whole-robot COM (+7, 0, +14) cm on 10 cm uneven (slow nose-down divergence ~5 m into the
rough), and since arm 10 our faster launch also tips over with this load at 5.5-6.0 m/s (pitch +3 -> +24 -> +63 deg within 1.8 s
while accelerating). Reward changes did not fix it (arms 8, 9, 12, 12c, 12d, 13, 14): ChatGPT, "we have spent enough compute
guessing reward functions" - so arm 15 changes ONLY the training distribution, with no new reward terms and no new observations.

From arm 12 @50 (full resume; best eval 76/93). Two loaded cohorts, exactly 10 kg, COM (+0.07 alpha, 0, +0.14) m:
- loaded launch (~164 envs, flat, from the non-protected flat share), standing straight dashes; levels (alpha, command):
  (0.5, 2.5-4.0) (0.75, 2.5-4.0) (1.0, 2.5-4.0) (1.0, 2.5-5.0) (1.0, 2.5-6.0); success = no fall and >= 10 m progress.
- loaded uneven (4 % of envs, its own column): arm 8's course (20 m run-up, 4 m strip of crowns + potholes, finish at 60 m,
  lane exit ends the episode) with heights scaled per course (3 / 6 / 10 cm); levels (alpha, height, command):
  (0.5, 3) (0.75, 3) (1.0, 3) (1.0, 6) (1.0, 10) at 3-4 m/s, then (1.0, 10) at 3-6 m/s; success = no fall, no lane exit, >= 50 m (30 m of rough;
  60 m does not fit a 20 s episode at 3 m/s).
A cohort moves up one level when >= 85 % of its last 200 completed episodes succeed (never down). Both cohorts skip the background
payload and push events (their own payload is applied last) and are loaded, so the sprint anchor never sees them.
Gates (ChatGPT): eval >= 76/93, D >= 16/23, half-speed pushes 6/6, no new falls, 100 m <= 17.8 s, cruise >= 6.15, dip <= 14 deg,
centred payload no regression; forward-high launch and full uneven targets 10/10; loaded rough speed >= 2.5 m/s.
Stop: @25 roll back on new falls / half-speed push loss / sprint regression; @50 stop if no cohort advanced and validation
survival did not improve; hard limit 150 updates.
"""

import math
import os
from dataclasses import dataclass, replace

import mujoco
import numpy as np
import torch
from mjlab.envs.mdp.events import reset_root_state_uniform
from mjlab.managers import CurriculumTermCfg, EventTermCfg, TerminationTermCfg
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.terrains.terrain_generator import TerrainGeometry, TerrainOutput

from xterra_loco.mjlab.tasks.velocity.mdp.deploy_payload import payload_whole_body_com

from .phase4_arm8_env_cfg import HALF_WIDTH_M, HF_CELL_M, RUNUP_M, _CourseFinish, _lane_exit, _LoadedUnevenCfg
from .phase4_arm10_env_cfg import _reset_arm10
from .phase4_arm12_env_cfg import Arm12Command, Arm12CommandCfg, arm12_env_cfg, arm12_runner_cfg

LOADED = "a15_uneven"
PROPORTIONS = {"obstacles": 0.29, "flat": 0.36, "random_rough": 0.31, LOADED: 0.04}
LAUNCH_SHARE = 164.0 / 451.0          # of the non-protected flat resets (ordinary flat 287 + launch 164)
LAUNCH_LEVELS = {0: (0.5, (2.5, 4.0)), 1: (0.75, (2.5, 4.0)), 2: (1.0, (2.5, 4.0)), 3: (1.0, (2.5, 5.0)),
                 4: (1.0, (2.5, 6.0))}
UNEVEN_LEVELS = {0: (0.5, 0.03, (3.0, 4.0)), 1: (0.75, 0.03, (3.0, 4.0)), 2: (1.0, 0.03, (3.0, 4.0)),
                 3: (1.0, 0.06, (3.0, 4.0)), 4: (1.0, 0.10, (3.0, 4.0)), 5: (1.0, 0.10, (3.0, 6.0))}
COURSE_HEIGHTS = (0.03, 0.03, 0.06, 0.06, 0.10, 0.10)
PROMOTE_FRAC, WINDOW = 0.85, 200
LAUNCH_SUCCESS_M = 10.0
UNEVEN_SUCCESS_M = 50.0


def course_height(course):
    return COURSE_HEIGHTS[min(int(course), len(COURSE_HEIGHTS) - 1)]


def courses_for_height(h):
    return [c for c, ch in enumerate(COURSE_HEIGHTS) if abs(ch - h) < 1e-9]


TOP_WINDOW = 100


class LevelTracker:
    """Promote at >= 85 % of the last 200 current-level episodes. With ``top_from`` (arm 15c, ChatGPT round 8), from that
    level on it also needs >= 85 % of the last 100 episodes run at the level's top command; both windows clear on promotion."""

    def __init__(self, max_level, top_from=None, top_window=None, top_frac=None):
        self.level, self.max_level, self.window, self.top_window, self.top_from = 0, max_level, [], [], top_from
        self.top_n = TOP_WINDOW if top_window is None else int(top_window)
        self.top_frac = PROMOTE_FRAC if top_frac is None else float(top_frac)

    def record(self, outcomes, top=None):
        self.window.extend(bool(x) for x in outcomes.tolist())
        self.window = self.window[-WINDOW:]
        if top is not None and self.top_from is not None:
            self.top_window.extend(bool(x) for x, t in zip(outcomes.tolist(), top.tolist()) if t)
            self.top_window = self.top_window[-self.top_n:]
        top_ok = self.top_from is None or self.level < self.top_from or (
            len(self.top_window) >= self.top_n and sum(self.top_window) / len(self.top_window) >= self.top_frac)
        if self.level < self.max_level and len(self.window) >= WINDOW and \
                sum(self.window) / len(self.window) >= PROMOTE_FRAC and top_ok:
            self.level += 1
            self.window, self.top_window = [], []


REHEARSAL_FRAC = 0.20


def assign_levels(n, current, device):
    """Per-episode level (ChatGPT round 5b): 80 % the cohort's current level, 20 % a uniformly drawn mastered level below it
    (rehearsal; excluded from promotion statistics)."""
    lv = torch.full((n,), int(current), dtype=torch.long, device=device)
    if current > 0:
        rehearse = torch.rand(n, device=device) < REHEARSAL_FRAC
        lv = torch.where(rehearse, torch.randint(0, int(current), (n,), device=device), lv)
    return lv


def uneven_levels(env):
    """The uneven cohort's level table: the command class's (copied onto the env when it is built), else arm 15's."""
    return getattr(env, "_xt_a15_uneven_levels", UNEVEN_LEVELS)


def uneven_top(env):
    """Arm 15c: {level: upper end of the uniform draw}; the other half of those episodes run exactly at the top command."""
    return getattr(env, "_xt_a15_uneven_top", None)


TOP_SHARE = 0.5


def sample_uneven_speed(levels, u, coin, table, top=None):
    """Per-env dash command for the uneven cohort: U(lo, hi) of the level, or for levels in ``top`` a TOP_SHARE coin between
    exactly hi and U(lo, top[level])."""
    order = sorted(table)
    lo = torch.tensor([table[i][2][0] for i in order], device=u.device)[levels]
    hi = torch.tensor([table[i][2][1] for i in order], device=u.device)[levels]
    if not top:
        return lo + u * (hi - lo)
    lim = torch.tensor([top.get(i, table[i][2][1]) for i in order], device=u.device)[levels]
    has = torch.tensor([i in top for i in order], device=u.device)[levels]
    return torch.where(has & (coin < TOP_SHARE), hi, lo + u * (lim - lo))


def _levels(env):
    if not hasattr(env, "_xt_a15"):
        top = uneven_top(env)
        rule = getattr(env, "_xt_a15_uneven_rule", None)            # arm 19: (top_from, top_window, top_frac)
        uneven = (LevelTracker(max(uneven_levels(env)), *rule) if rule else
                  LevelTracker(max(uneven_levels(env)), top_from=min(top) if top else None))
        env._xt_a15 = {"launch": LevelTracker(max(LAUNCH_LEVELS)), "uneven": uneven}
        # Levels live in env memory, not in the checkpoint: a continuation passes the parent's final levels.
        for key, var in (("launch", "A15_START_LAUNCH"), ("uneven", "A15_START_UNEVEN")):
            tr = env._xt_a15[key]
            tr.level = min(max(int(os.environ.get(var, "0")), 0), tr.max_level)
        if getattr(env, "_xt_a15_uneven_frozen", False):          # arm 16: the uneven cohort stays at its start level
            env._xt_a15["uneven"].max_level = env._xt_a15["uneven"].level
        if getattr(env, "_xt_a15_launch_frozen", False):          # arm 16b: so does the launch cohort
            env._xt_a15["launch"].max_level = env._xt_a15["launch"].level
        env._xt_a15_lvl = {k: torch.zeros(env.num_envs, dtype=torch.long, device=env.device) for k in env._xt_a15}
    return env._xt_a15


def challenge_levels(n, current, max_level, device):
    """Arm 19 (ChatGPT round 14): 70 % current, 20 % the full-difficulty level, 10 % the previous level. At level 0 the
    rehearsal share goes to the current level; at the top level the challenge share does."""
    u = torch.rand(n, device=device)
    lv = torch.full((n,), int(current), dtype=torch.long, device=device)
    if current < max_level:
        lv = torch.where(u < 0.2, torch.full_like(lv, int(max_level)), lv)
    if current > 0:
        lv = torch.where((u >= 0.2) & (u < 0.3), torch.full_like(lv, int(current) - 1), lv)
    return lv


def cohort_levels(env, key, n, current):
    """This episode's level: assign_levels (80 % current, 20 % rehearsal), or always the current level for the launch
    cohort when the task turns its rehearsal off (arm 16: always the full load)."""
    if key == "launch" and not getattr(env, "_xt_a15_launch_rehearsal", True):
        return torch.full((n,), int(current), dtype=torch.long, device=env.device)
    if key == "uneven" and getattr(env, "_xt_a15_uneven_challenge", False):
        return challenge_levels(n, current, max(uneven_levels(env)), env.device)
    return assign_levels(n, current, env.device)


def _table(levels, column, values):
    """values[level][column] looked up per env (levels: long tensor)."""
    t = torch.tensor([values[i][column] for i in sorted(values)], device=levels.device, dtype=torch.float32)
    return t[levels]


@dataclass(kw_only=True)
class _ScaledCourseCfg(_LoadedUnevenCfg):
    """Arm 8's loaded course with every height (deck, ramp, crowns, potholes) scaled by course: 3 / 6 / 10 cm."""

    def function(self, difficulty, spec, rng):
        row = round(difficulty * (self.num_rows - 1))
        phase, s = row % 3, course_height(row // 3) / 0.10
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
        deck = 0.10 * s
        heights = np.broadcast_to(deck * np.clip(x, 0, 1) if phase == 1 else np.full_like(x, deck), (y.size, x.size)).copy()
        holes = np.zeros_like(heights, dtype=bool)
        start = ramp_end + rng.uniform(0.5, 1.5)
        while start < sx - 1.0:
            stop = start + rng.uniform(0.25, 0.50)
            for lo in (0.0, HALF_WIDTH_M):
                hole_width = rng.uniform(0.4, 1.0)
                side = rng.uniform(lo + 0.1, lo + HALF_WIDTH_M - hole_width - 0.1)
                hole = ((x >= start) & (x <= stop))[None, :] & ((y >= side) & (y <= side + hole_width))[:, None]
                holes |= hole
                heights[hole] = rng.uniform(0.0, 0.05) * s
            start = stop + rng.uniform(0.5, 1.5)
        for cx in np.arange(ramp_end + 0.55, sx - 0.55, 0.55):
            for cy in np.arange(0.25, width - 0.20, 0.55):
                bx, by = np.array([cx, cy]) + rng.uniform(-0.19, 0.19, size=2)
                radius = 0.28 * rng.uniform(0.8, 1.4)
                rise = rng.uniform(0.035, 0.10) * s
                crown_radius = np.sqrt(radius**2 - (radius - rise) ** 2)
                xi = slice(*x.searchsorted([bx - crown_radius, bx + crown_radius]))
                yi = slice(*y.searchsorted([by - crown_radius, by + crown_radius]))
                dist_sq = (x[xi] - bx)[None, :] ** 2 + (y[yi] - by)[:, None] ** 2
                crown = np.sqrt(np.maximum(radius**2 - dist_sq, 0.0)) - (radius - rise)
                if not (holes[yi, xi] & (crown > 0)).any():
                    np.maximum(heights[yi, xi], deck + crown, out=heights[yi, xi])
        peak = float(heights.max())
        field = spec.add_hfield(name=f"a15_uneven_{row}", size=(sx / 2, width / 2, peak, 0.15), nrow=y.size, ncol=x.size,
                                userdata=(heights / peak).astype(np.float32).ravel().tolist())
        geom = body.add_geom(type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname=field.name, pos=(sx / 2, center_y, 0.0))
        geometries.append(TerrainGeometry(geom=geom))
        return TerrainOutput(origin=origin, geometries=geometries)


def _reset_arm15(env, env_ids, pose_range, velocity_range, flat_extension_frac=0.0, loaded_col=-1, course_count=6):
    _reset_arm10(env, env_ids, pose_range, velocity_range, flat_extension_frac=flat_extension_frac)
    lv = _levels(env)
    if not hasattr(env, "_xt_a15_launch"):
        env._xt_a15_launch = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        env._xt_a15_uneven = torch.zeros_like(env._xt_a15_launch)
    terrain = env.scene.terrain
    cols = terrain.terrain_types[env_ids]
    flat = cols == env.cfg.commands["twist"].dash_terrains.index("flat")
    launch = flat & ~env._xt_pure[env_ids] & (torch.rand(env_ids.shape, device=env.device) < LAUNCH_SHARE)
    uneven = cols == loaded_col
    env._xt_a15_launch[env_ids] = launch
    env._xt_a15_uneven[env_ids] = uneven
    for key in ("launch", "uneven"):            # this episode's level: 80 % current, 20 % rehearsal below it
        env._xt_a15_lvl[key][env_ids] = cohort_levels(env, key, env_ids.numel(), lv[key].level)
    for mask in (launch, uneven):
        ids = env_ids[mask]
        env._xt_pure[ids] = True              # background payload / pushes skip them; their own payload comes last
        env._xt_force_dash[ids] = True
        env._xt_arm10_exam[ids] = False
        if hasattr(env, "_xt_flat_extension"):
            env._xt_flat_extension[ids] = False
    ids = env_ids[launch]
    if ids.numel():
        east = env.scene.env_origins[ids, 0] < 0
        for m, yaw in ((east, 0.0), (~east, math.pi)):
            sub = ids[m]
            if sub.numel():
                pose = dict(pose_range, x=(0.0, 0.0), y=(0.0, 0.0), yaw=(yaw, yaw))
                reset_root_state_uniform(env, sub, pose_range=pose, velocity_range={})
    ids = env_ids[uneven]
    if ids.numel():
        h = _table(env._xt_a15_lvl["uneven"][ids], 1, uneven_levels(env))
        first = torch.tensor([courses_for_height(x)[0] for x in (0.03, 0.06, 0.10)], device=env.device)
        band = torch.bucketize(h, torch.tensor([0.045, 0.08], device=env.device))   # 3 cm -> 0, 6 cm -> 1, 10 cm -> 2
        course = (first[band] + torch.randint(2, ids.shape, device=env.device)).clamp_max(course_count - 1)
        rows = 3 * course
        terrain.terrain_levels[ids] = rows
        terrain.env_origins[ids] = terrain.terrain_origins[rows, loaded_col]
        reset_root_state_uniform(env, ids, pose_range={"y": (-0.20, 0.20)}, velocity_range={})


@requires_model_fields("body_mass", "body_ipos", "body_inertia", "body_iquat", recompute=RecomputeLevel.set_const)
def _a15_payload(env, env_ids, asset_cfg):
    lv = _levels(env)
    if not hasattr(env, "_xt_a15_launch"):
        return
    for key, flag, table in (("launch", env._xt_a15_launch, LAUNCH_LEVELS),
                             ("uneven", env._xt_a15_uneven, uneven_levels(env))):
        ids = env_ids[flag[env_ids]]
        if not ids.numel():
            continue
        alpha = _table(env._xt_a15_lvl[key][ids], 0, table)
        for a in alpha.unique().tolist():                      # one call per COM severity in use
            sub = ids[alpha == a]
            dx = 0.07 * a
            payload_whole_body_com(env, sub, asset_cfg=asset_cfg, mass_range=(10.0, 10.0), shift_x=(dx, dx),
                                   shift_y=(0.0, 0.0), shift_z=(0.14, 0.14), zero_frac=0.0, corner_frac=0.0)
        env._xt_loaded[ids] = True
    del lv


LINE_GAIN, LINE_LOOKAHEAD, LINE_WZ_MAX = 2.0, 2.0, 1.0   # teammate A's scripts/eval_scenario_dhav1w.py defaults (team eval: line)


def line_hold_wz(yaw, dy, heading_ref=0.0):
    """The team eval's 'line' heading hold: aim at the centre line LINE_LOOKAHEAD m ahead, wz = clip(gain * wrap(error))."""
    target = heading_ref - torch.atan2(dy, torch.full_like(dy, LINE_LOOKAHEAD))
    err = torch.atan2(torch.sin(target - yaw), torch.cos(target - yaw))
    return (LINE_GAIN * err).clamp(-LINE_WZ_MAX, LINE_WZ_MAX)


class Arm15Command(Arm12Command):
    line_hold = False  # arm 15b (ChatGPT round 7): the loaded uneven cohort gets the eval's line hold
    uneven_levels = UNEVEN_LEVELS
    uneven_top = None
    uneven_frozen = False
    launch_frozen = False
    launch_rehearsal = True
    uneven_challenge = False
    uneven_rule = None

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        env._xt_a15_uneven_levels = type(self).uneven_levels
        env._xt_a15_uneven_top = type(self).uneven_top
        env._xt_a15_uneven_frozen = type(self).uneven_frozen
        env._xt_a15_launch_frozen = type(self).launch_frozen
        env._xt_a15_uneven_challenge = type(self).uneven_challenge
        env._xt_a15_uneven_rule = type(self).uneven_rule
        env._xt_a15_launch_rehearsal = type(self).launch_rehearsal

    def _update_command(self):
        super()._update_command()
        if not self.line_hold or not hasattr(self._env, "_xt_a15_uneven"):
            return
        ids = (self._env._xt_a15_uneven & self.is_dash_env).nonzero(as_tuple=False).flatten()
        if ids.numel():
            dy = self.robot.data.root_link_pos_w[ids, 1] - self._env.scene.env_origins[ids, 1]
            self.vel_command_b[ids, 2] = line_hold_wz(self.robot.data.heading_w[ids], dy)

    def _fixed_dash_speed(self, ids, u):
        base = super()._fixed_dash_speed(ids, u)
        env = self._env
        if not hasattr(env, "_xt_a15_launch"):
            return base
        _levels(env)
        out = base
        for key, flag, table, col in (("launch", env._xt_a15_launch, LAUNCH_LEVELS, 1),
                                      ("uneven", env._xt_a15_uneven, uneven_levels(env), 2)):
            lvl = env._xt_a15_lvl[key][ids]
            if key == "uneven":
                v = sample_uneven_speed(lvl, u, torch.rand_like(u), table, uneven_top(env))
            else:
                lo = torch.tensor([table[i][col][0] for i in sorted(table)], device=u.device)[lvl]
                hi = torch.tensor([table[i][col][1] for i in sorted(table)], device=u.device)[lvl]
                v = lo + u * (hi - lo)
            out = torch.where(flag[ids], v.to(out.dtype), out)
        return out


@dataclass(kw_only=True)
class Arm15CommandCfg(Arm12CommandCfg):
    def build(self, env):
        return Arm15Command(self, env)


def _a15_levels(env, env_ids):
    """Before the reset: score the finished episodes of both cohorts, promote, and log levels and success rates."""
    lv = _levels(env)
    if env.common_step_counter == 0 or not hasattr(env, "_xt_a15_launch"):
        return {}
    tm = env.termination_manager
    fell = (tm.get_term("fell_over") | tm.get_term("base_contact"))[env_ids]
    launch = env._xt_a15_launch[env_ids]
    if launch.any():
        pos = env.scene["robot"].data.root_link_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2]
        ok = ~fell & (pos.norm(dim=1) >= LAUNCH_SUCCESS_M)
        current = launch & (env._xt_a15_lvl["launch"][env_ids] == lv["launch"].level)   # rehearsal does not count
        if current.any():
            lv["launch"].record(ok[current].cpu())
    uneven = env._xt_a15_uneven[env_ids]
    if uneven.any():
        # 50 m = 30 m into the rough: reachable inside the 20 s episode at the 3 m/s low end (60 m is not).
        x = env.scene["robot"].data.root_link_pos_w[env_ids, 0] - env.scene.env_origins[env_ids, 0]
        ok = ~fell & ~tm.get_term("a15_lane_exit")[env_ids] & (x >= UNEVEN_SUCCESS_M)
        current = uneven & (env._xt_a15_lvl["uneven"][env_ids] == lv["uneven"].level)
        top = None
        if uneven_top(env) and current.any():   # arm 15c: which episodes ran at the level's top command
            table = uneven_levels(env)
            hi = torch.tensor([table[i][2][1] for i in sorted(table)], device=env.device)[env._xt_a15_lvl["uneven"][env_ids]]
            cmd = env.command_manager.get_term("twist")._dash_cmd[env_ids, 0]
            top = (cmd >= hi - 1e-3)[current].cpu()
        if current.any():
            lv["uneven"].record(ok[current].cpu(), top)
    out = {}
    for k, tr in lv.items():
        out[f"{k}_level"] = float(tr.level)
        if tr.window:
            out[f"{k}_success"] = sum(tr.window) / len(tr.window)
        if tr.top_window:
            out[f"{k}_top_success"] = sum(tr.top_window) / len(tr.top_window)
    return out


def arm15_env_cfg(play=False):
    cfg = arm12_env_cfg(play)
    if play:
        return cfg
    gen = cfg.scene.terrain.terrain_generator
    subs = {name: replace(gen.sub_terrains[name], proportion=p) for name, p in PROPORTIONS.items() if name != LOADED}
    subs[LOADED] = _ScaledCourseCfg(num_rows=gen.num_rows, proportion=PROPORTIONS[LOADED])
    gen.sub_terrains = subs
    gen.num_cols = len(subs)
    loaded_col = list(subs).index(LOADED)
    tw = cfg.commands["twist"]
    tw.dash_terrains = tuple(subs)
    tw.dash_frac_by_terrain = {**{n: tw.dash_frac_by_terrain.get(n, 0.15) for n in subs if n != LOADED}, LOADED: 1.0}
    cfg.commands["twist"] = Arm15CommandCfg(**vars(tw))
    cfg.events["reset_base"].func = _reset_arm15
    cfg.events["reset_base"].params.update(loaded_col=loaded_col, course_count=gen.num_rows // 3)
    asset = cfg.events["push_force"].params["asset_cfg"]
    cfg.events["a15_payload"] = EventTermCfg(func=_a15_payload, mode="reset", params={"asset_cfg": asset})
    cfg.terminations["a15_lane_exit"] = TerminationTermCfg(func=_lane_exit, params={"loaded_col": loaded_col})
    cfg.terminations["a15_finish"] = TerminationTermCfg(func=_CourseFinish, time_out=True, params={"loaded_col": loaded_col})
    cfg.curriculum = {"a15_levels": CurriculumTermCfg(func=_a15_levels), **cfg.curriculum}
    return cfg


def arm15_runner_cfg():
    cfg = arm12_runner_cfg()
    cfg.experiment_name = "mjlab/dhav1w_phase4_arm15"
    cfg.max_iterations = 150
    cfg.save_interval = 25
    return cfg


# Arm 15b (24 Nov, ChatGPT round 7): the uneven cohort failed 77 % of episodes by LANE EXIT (1 % falls): straight dashes had
# no line correction. Same task, with the team eval's line hold on that cohort; continue from arm 15 @199 with start levels
# A15_START_LAUNCH=2, A15_START_UNEVEN=0, 100 more updates. Rewards unchanged.
class Arm15bCommand(Arm15Command):
    line_hold = True


@dataclass(kw_only=True)
class Arm15bCommandCfg(Arm15CommandCfg):
    def build(self, env):
        return Arm15bCommand(self, env)


def arm15b_env_cfg(play=False):
    cfg = arm15_env_cfg(play)
    if play:
        return cfg
    cfg.commands["twist"] = Arm15bCommandCfg(**vars(cfg.commands["twist"]))
    return cfg


def arm15b_runner_cfg():
    cfg = arm15_runner_cfg()
    cfg.experiment_name = "mjlab/dhav1w_phase4_arm15b"
    cfg.max_iterations = 100
    return cfg


# Arm 15c (24 Nov, ChatGPT round 8): forward-high 10 kg fell 10/10 on the uneven gate at a 6.0 request: the robot keeps 5.6 m/s
# under the load, the front unloads on the first bumps (~25 m) and the pitch diverges. Training never showed load + >4 m/s +
# bumps. Speed before height, half of the speed-level episodes exactly at the top command, and the top-command episodes must
# also pass (85 % of the last 100) from L3. Resume from arm 15b @298 with A15_START_LAUNCH=4 A15_START_UNEVEN=2, 100 updates.
UNEVEN_LEVELS_C = {0: UNEVEN_LEVELS[0], 1: UNEVEN_LEVELS[1], 2: UNEVEN_LEVELS[2],
                   3: (1.0, 0.03, (3.0, 5.0)), 4: (1.0, 0.03, (3.0, 6.0)), 5: (1.0, 0.06, (3.0, 6.0)),
                   6: (1.0, 0.10, (3.0, 6.0))}
UNEVEN_TOP_C = {3: 4.5, 4: 5.5, 5: 5.5, 6: 5.5}


class Arm15cCommand(Arm15bCommand):
    uneven_levels = UNEVEN_LEVELS_C
    uneven_top = UNEVEN_TOP_C


@dataclass(kw_only=True)
class Arm15cCommandCfg(Arm15CommandCfg):
    def build(self, env):
        return Arm15cCommand(self, env)


def arm15c_env_cfg(play=False):
    cfg = arm15_env_cfg(play)
    if play:
        return cfg
    cfg.commands["twist"] = Arm15cCommandCfg(**vars(cfg.commands["twist"]))
    return cfg


def arm15c_runner_cfg():
    cfg = arm15_runner_cfg()
    cfg.experiment_name = "mjlab/dhav1w_phase4_arm15c"
    cfg.max_iterations = 100
    return cfg


# Arm 15c2 (24 Nov, ChatGPT round 8b): 15b @298 regressed physically (E 15 -> 8/18: new self-collisions on bars / step 10 cm on
# every seed, two base-contact falls inside the launch on rough), so it is not a valid parent. Same 15c task from 15b @250 with
# its levels (A15_START_LAUNCH=3 A15_START_UNEVEN=1). Checkpoints every 5 updates so group E can be run right at the launch
# L3->L4 and uneven L1->L2 promotions, the two transitions that preceded the regression.
def arm15c2_runner_cfg():
    cfg = arm15c_runner_cfg()
    cfg.experiment_name = "mjlab/dhav1w_phase4_arm15c2"
    cfg.save_interval = 5
    return cfg
