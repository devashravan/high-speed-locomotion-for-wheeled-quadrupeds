"""Append the Objective C1 task to a Mars checkout after the four B patches."""

import argparse
from pathlib import Path


ENV = r'''

# ===================== Objective C1: rough terrain x speed x payload x fixed delay =====================
import math as _c1_math
from dataclasses import dataclass as _c1_dataclass, replace as _c1_replace
from itertools import product as _c1_product

import mujoco as _c1_mujoco
import numpy as _c1_np
from mjlab.envs.mdp.events import reset_root_state_uniform as _c1_reset_root
from mjlab.managers import EventTermCfg as _C1EventTermCfg
from mjlab.managers.event_manager import RecomputeLevel as _C1Recompute, requires_model_fields as _c1_fields
from mjlab.sensor import ContactMatch as _C1ContactMatch
from mjlab.terrains.terrain_generator import TerrainGeometry as _C1Geometry, TerrainOutput as _C1Output

from xterra_loco.mjlab.sensor.episode_contact import EpisodeContactSensorCfg as _C1ContactCfg
from xterra_loco.mjlab.tasks.velocity.mdp.curriculums import terrain_levels_tracking as _c1_tracking
from xterra_loco.mjlab.tasks.velocity.mdp.deploy_payload import FULL_EXTENT_CASES as _C1_CASES
from xterra_loco.mjlab.tasks.velocity.mdp.deploy_payload import payload_whole_body_com as _c1_set_payload

from .phase4_arm8_env_cfg import FINISH_M as _C1_ARM8_FINISH, RUNUP_M as _C1_ARM8_RUNUP, _LoadedUnevenCfg
from .phase4_arm15_env_cfg import LOADED as _C1_UNEVEN, _a15_levels, _a15_payload, _reset_arm15, line_hold_wz
from .rl_cfg import Dhav1wVelocityRunner as _C1BaseRunner


def _c1_setting(name, default):
    return type(default)(os.environ.get("XT_C1_" + name, default))


_C1_BARS = "eval_bars"
_C1_ROUGH = ("obstacles", "random_rough", _C1_BARS, _C1_UNEVEN)
_C1_SHARES = {
    "obstacles": _c1_setting("OBSTACLES_SHARE", 0.19),
    "flat": _c1_setting("FLAT_SHARE", 0.36),
    "random_rough": _c1_setting("RANDOM_ROUGH_SHARE", 0.21),
    _C1_UNEVEN: _c1_setting("UNEVEN_SHARE", 0.14),
    _C1_BARS: _c1_setting("BARS_SHARE", 0.10),
}
_C1_DEPTH = _c1_setting("BAR_DEPTH_M", 0.05)
_C1_SPACING = _c1_setting("BAR_SPACING_M", 2.0)
_C1_BAR_RUNUP = _c1_setting("BAR_RUNUP_M", 3.0)
_C1_FIRST_BAR = _c1_setting("FIRST_BAR_M", 1.0)
_C1_END_MARGIN = _c1_setting("COURSE_END_MARGIN_M", 0.5)
_C1_LANE_HALF = _c1_setting("LANE_HALF_WIDTH_M", 2.0)
_C1_Y_JITTER = _c1_setting("SPAWN_Y_JITTER_M", 0.20)
_C1_UNEVEN_FINISH = _c1_setting("UNEVEN_FINISH_M", _C1_ARM8_FINISH)
_C1_BAR_LOW = _c1_setting("BAR_LOW_M", 0.02)
_C1_BAR_HIGH = _c1_setting("BAR_HIGH_M", 0.10)
_C1_BAR_RISE_ROW = _c1_setting("BAR_RISE_ROW", 17)
_C1_BAR_TOP_ROW = _c1_setting("BAR_TOP_ROW", 19)
_C1_BAR_TOP = _c1_setting("BAR_TOP_M", 0.12)
_C1_DASH_LO = _c1_setting("DASH_LO", 1.0)
_C1_DASH_HI = _c1_setting("DASH_HI", 7.0)
_C1_TOP_FRAC = _c1_setting("TOP_FRAC", 0.20)
_C1_GENERIC_DASH = _c1_setting("GENERIC_DASH_FRAC", 0.15)
_C1_HARD_FRAC = _c1_setting("HARD_FRAC", 0.25)
_C1_HARD_ROWS = tuple(map(int, _c1_setting("HARD_ROWS", "17,18,19").split(",")))
_C1_LOAD_FRAC = _c1_setting("LOAD_FRAC", 0.50)
_C1_MASS = _c1_setting("PAYLOAD_KG", 10.0)
_C1_CASE_WEIGHTS = tuple(map(float, _c1_setting("CASE_WEIGHTS", "2,2,1,2,2,2,2,1,1").split(",")))
_C1_BC_LAG = _c1_setting("BC_LAG", 0)
_C1_ROW_EDGES = tuple(map(int, _c1_setting("ROW_BAND_ENDS", "8,16").split(",")))
_C1_SPEED_EDGES = tuple(map(float, _c1_setting("SPEED_BAND_STARTS", "3,5,7").split(",")))
_C1_LEGS = ("FL", "FR", "RL", "RR")
_C1_CONTACTS = tuple(f"c1_own_hip_{leg.lower()}" for leg in _C1_LEGS)
_C1_RECOMPUTE_FIELDS = ("body_mass", "body_ipos", "body_inertia", "body_iquat")
# Corner trials (27 Nov, the team lead "Run both trials"; Codex 131 / 132), both load-gated, off unless the weight is > 0:
#   A support: cost ((T - s_min) / T)^2, s_min = the lowest of the four wheels' share of the last 1 s with ground
#     contact (any substep |F| > SUPPORT_FORCE_N), T = SUPPORT_TARGET
#   B margin: sum over legs of ((M - d) / M)^2 for d = distance of the hip to its OUTWARD stop and of the knee to its
#     FOLDED stop (rad), M = MARGIN_RAD, total capped at 2
_C1_W_SUPPORT = _c1_setting("W_SUPPORT", 0.0)
_C1_SUPPORT_TARGET = _c1_setting("SUPPORT_TARGET", 0.30)
_C1_SUPPORT_FORCE = _c1_setting("SUPPORT_FORCE_N", 15.0)
_C1_SUPPORT_WIN = 50
_C1_W_MARGIN = _c1_setting("W_MARGIN", 0.0)
_C1_MARGIN = _c1_setting("MARGIN_RAD", 0.15)
_C1_HIP_STOP = _c1_setting("HIP_STOP", 0.838)
_C1_KNEE_FOLD = _c1_setting("KNEE_FOLD_STOP", -2.800)


@_c1_dataclass(kw_only=True)
class _C1BarsCfg(_LoadedUnevenCfg):
    def function(self, difficulty, spec, rng):
        row = round(difficulty * (self.num_rows - 1))
        h = _C1_BAR_LOW + min(row / _C1_BAR_RISE_ROW, 1.0) * (_C1_BAR_HIGH - _C1_BAR_LOW)
        if row >= _C1_BAR_TOP_ROW:
            h = _C1_BAR_TOP
        sx, sy = self.size
        hw = sy / 2
        body = spec.body("terrain")
        box = _c1_mujoco.mjtGeom.mjGEOM_BOX
        ground = body.add_geom(type=box, size=(sx / 2, hw, 0.5), pos=(sx / 2, hw, -0.5))
        geoms = [_C1Geometry(geom=ground)]
        # Same square-edged boxes and longitudinal offsets as the evaluator.
        for xb in _c1_np.arange(_C1_BAR_RUNUP + _C1_FIRST_BAR, sx - _C1_END_MARGIN, _C1_SPACING):
            bar = body.add_geom(type=box, size=(_C1_DEPTH / 2, hw, h / 2), pos=(xb, hw, h / 2))
            geoms.append(_C1Geometry(geom=bar))
        return _C1Output(origin=_c1_np.array([0.0, hw, 0.0]), geometries=geoms)


class _C1Exposure:
    def __init__(self, env):
        gen = env.cfg.scene.terrain.terrain_generator
        self.names = tuple(gen.sub_terrains)
        self.num_rows = gen.num_rows
        self.bars_col = self.names.index(_C1_BARS)
        self.uneven_col = self.names.index(_C1_UNEVEN)
        self.rough_col = torch.tensor([name in _C1_ROUGH for name in self.names], device=env.device)
        self.hard_rows = torch.tensor(_C1_HARD_ROWS, device=env.device)
        self.row_edges = torch.tensor(_C1_ROW_EDGES, device=env.device)
        self.speed_edges = torch.tensor(_C1_SPEED_EDGES, device=env.device)
        self.lags = tuple(sorted(set(B1_LAGS)))
        self.lag_slot = torch.full((B1_MAX_LAG + 1,), -1, dtype=torch.long, device=env.device)
        self.lag_slot[list(self.lags)] = torch.arange(len(self.lags), device=env.device)
        self.weights = torch.tensor(_C1_CASE_WEIGHTS, device=env.device)
        self.row = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.pinned = torch.zeros_like(self.row, dtype=torch.bool)
        self.course_finish = torch.zeros(env.num_envs, device=env.device)
        self.ones = torch.ones_like(self.row)
        self.bar_heights = ("below_high", "high", "top")
        self.step_slots = torch.zeros_like(self.row)
        self.steps = self.row.new_zeros(len(self.names) * 3 * 5 * 2 * len(self.lags))
        self.episodes = torch.zeros_like(self.steps)
        self.bar_ends = self.row.new_zeros(len(self.bar_heights))
        self.bar_success = torch.zeros_like(self.bar_ends)
        self.calf_hip = self.row.new_zeros(())
        # Probe P1 (27 Nov): bars episodes by payload case (index 9 = unloaded): episodes, clean finishes, ends by
        # fall / leg-leg / calf-hip, summed end distance along the course (m)
        self.case_stats = torch.zeros(len(_C1_CASES) + 1, 6, device=env.device)
        # corner trials: loaded samples, per-wheel contact share sums (FL FR RL RR), support cost sum, margin cost sum
        self.trial = torch.zeros(7, device=env.device)

    def slots(self, env):
        tw = env.command_manager.get_term("twist")
        col = env.scene.terrain.terrain_types
        row_band = torch.bucketize(self.row, self.row_edges)
        speed = tw.command[:, :2].norm(dim=1)
        speed_band = torch.bucketize(speed, self.speed_edges, right=True)
        speed_band = torch.where(speed > self.speed_edges[-1], 4, speed_band)
        loaded = env._xt_loaded.long()
        lag = self.lag_slot[env._xt_b1_lag]
        return (((col * 3 + row_band) * 5 + speed_band) * 2 + loaded) * len(self.lags) + lag

    def write(self, writer, iteration, twist):
        steps, episodes = torch.stack((self.steps, self.episodes)).cpu().tolist()
        row_labels = (f"0-{_C1_ROW_EDGES[0]}", f"{_C1_ROW_EDGES[0] + 1}-{_C1_ROW_EDGES[1]}",
                      f"{_C1_ROW_EDGES[1] + 1}-{self.num_rows - 1}")
        lo, mid, hi = _C1_SPEED_EDGES
        speed_labels = (f"lt{lo:g}", f"{lo:g}-lt{mid:g}", f"{mid:g}-lt{hi:g}", f"eq{hi:g}", f"gt{hi:g}")
        total_steps = max(sum(steps), 1)
        groups = _c1_product(self.names, row_labels, speed_labels, ("unloaded", "loaded"), self.lags)
        for slot, (name, row, speed, load, lag) in enumerate(groups):
            group = f"{name}/row_{row}/cmd_{speed}/{load}/lag_{lag}"
            writer.add_scalar(f"Curriculum/c1_episodes/{group}", episodes[slot], iteration)
            writer.add_scalar(f"Curriculum/c1_time_share/{group}", steps[slot] / total_steps, iteration)
        ends, successes = torch.stack((self.bar_ends, self.bar_success)).cpu().tolist()
        for band, n, ok in zip(self.bar_heights, ends, successes):
            writer.add_scalar(f"Curriculum/c1_bars/{band}/episodes", n, iteration)
            writer.add_scalar(f"Curriculum/c1_bars/{band}/successes", ok, iteration)
            writer.add_scalar(f"Curriculum/c1_bars/{band}/success_rate", ok / max(n, 1), iteration)
        writer.add_scalar("Curriculum/c1_calf_hip_terminations", self.calf_hip.item(), iteration)
        names = ("c0", "x+7", "x-7", "y+7", "y-7", "cFL", "cFR", "cRL", "cRR", "none")
        for k, row in enumerate(self.case_stats.cpu().tolist()):
            n = row[0]
            if n <= 0:
                continue
            tag = f"Curriculum/c1_bars_case/{names[k]}"
            writer.add_scalar(f"{tag}/episodes", n, iteration)
            writer.add_scalar(f"{tag}/success_rate", row[1] / n, iteration)
            writer.add_scalar(f"{tag}/fell_frac", row[2] / n, iteration)
            writer.add_scalar(f"{tag}/legleg_frac", row[3] / n, iteration)
            writer.add_scalar(f"{tag}/calfhip_frac", row[4] / n, iteration)
            writer.add_scalar(f"{tag}/end_x_m", row[5] / n, iteration)
        self.case_stats.zero_()
        tr = self.trial.cpu().tolist()
        if tr[0] > 0:
            for k, w in enumerate(("FL", "FR", "RL", "RR")):
                writer.add_scalar(f"Curriculum/c1_trial/cFL_contact_share_{w}", tr[1 + k] / tr[0], iteration)
            writer.add_scalar("Curriculum/c1_trial/support_cost", tr[5] / tr[0], iteration)
            writer.add_scalar("Curriculum/c1_trial/margin_cost", tr[6] / tr[0], iteration)
        self.trial.zero_()
        for attr in ("terrain_speed_caps", "terrain_target_caps"):
            caps = getattr(twist.cfg, attr) or {}
            writer.add_scalar(f"Curriculum/c1_{attr}/entries", len(caps), iteration)
            assert not caps, f"C1_CAPS_CHANGED: {attr}={caps}"
        for window in (self.steps, self.episodes, self.bar_ends, self.bar_success, self.calf_hip):
            window.zero_()


def _c1_reset_base(env, env_ids, pose_range, velocity_range, flat_extension_frac=0.0):
    st = getattr(env, "_xt_c1_exposure", None)
    if st is None:
        st = env._xt_c1_exposure = _C1Exposure(env)
    terrain = env.scene.terrain
    cols = terrain.terrain_types[env_ids]
    pinned = st.rough_col[cols] & (torch.rand(cols.shape, device=env.device) < _C1_HARD_FRAC)
    forced = st.hard_rows[torch.randint(len(_C1_HARD_ROWS), cols.shape, device=env.device)]
    rows = torch.where(pinned, forced, terrain.terrain_levels[env_ids])
    st.row[env_ids] = rows
    st.pinned[env_ids] = pinned
    uneven = cols == st.uneven_col
    course = uneven | (cols == st.bars_col)
    # Keep the adaptive terrain level intact. The physical spawn goes at the run-up
    # of the assigned uneven course, including when the assigned row is its ramp/deck.
    start_rows = torch.where(uneven, rows - rows.remainder(3), rows)
    terrain.env_origins[env_ids] = terrain.terrain_origins[start_rows, cols]
    sx = env.cfg.scene.terrain.terrain_generator.size[0]
    remaining = (terrain.max_terrain_level - start_rows - 1) * sx + _C1_ARM8_RUNUP
    st.course_finish[env_ids] = torch.where(
        uneven, (remaining - _C1_END_MARGIN).clamp_max(_C1_UNEVEN_FINISH), sx - _C1_END_MARGIN,
    )

    _reset_arm15(env, env_ids[~course], pose_range, velocity_range, flat_extension_frac=flat_extension_frac)
    ids = env_ids[course]
    env._xt_a15_launch[ids] = False
    env._xt_a15_uneven[ids] = uneven[course]
    env._xt_pure[ids] = True
    env._xt_force_dash[ids] = True
    env._xt_arm10_exam[ids] = False
    if hasattr(env, "_xt_flat_extension"):
        env._xt_flat_extension[ids] = False
    if ids.numel():
        _c1_reset_root(env, ids, pose_range={"y": (-_C1_Y_JITTER, _C1_Y_JITTER)}, velocity_range={})


def _c1_tracking_levels(env, env_ids, **params):
    st = getattr(env, "_xt_c1_exposure", None)
    env_ids = env_ids[env.episode_length_buf[env_ids] > 0]          # Codex 127: only finished episodes
    # A forced challenge is a one-episode draw and leaves the adaptive rung alone.
    ids = env_ids if st is None else env_ids[~st.pinned[env_ids]]
    return _c1_tracking(env, ids, **params) if ids.numel() else {}


def _c1_launch_levels(env, env_ids):
    if not hasattr(env, "_xt_a15_launch"):
        return {}
    env_ids = env_ids[env.episode_length_buf[env_ids] > 0]          # Codex 127: only finished episodes
    sel = env_ids[env._xt_a15_launch[env_ids]]
    if not sel.numel():
        return {}
    out = _a15_levels(env, sel)
    return {name: value for name, value in out.items() if name.startswith("launch_")}


@_c1_fields(*_C1_RECOMPUTE_FIELDS, recompute=_C1Recompute.set_const)
def _c1_launch_payload(env, env_ids, asset_cfg):
    _a15_payload(env, env_ids[env._xt_a15_launch[env_ids]], asset_cfg)


@_c1_fields(*_C1_RECOMPUTE_FIELDS, recompute=_C1Recompute.set_const)
def _c1_course_payload(env, env_ids, asset_cfg):
    st = env._xt_c1_exposure
    cols = env.scene.terrain.terrain_types[env_ids]
    ids = env_ids[(cols == st.bars_col) | (cols == st.uneven_col)]
    load = torch.rand(ids.shape, device=env.device) < _C1_LOAD_FRAC
    env._xt_loaded[ids] = load
    env._xt_full_case[ids] = -1
    nominal = ids[~load]
    if nominal.numel():
        _c1_set_payload(env, nominal, asset_cfg=asset_cfg, mass_range=(0.0, 0.0),
                        zero_frac=1.0, corner_frac=0.0)
    loaded = ids[load]
    if loaded.numel():
        cases = torch.multinomial(st.weights, loaded.numel(), replacement=True)
        env._xt_full_case[loaded] = cases
        for case, (x, y, z) in enumerate(_C1_CASES):
            chosen = loaded[cases == case]
            if chosen.numel():
                # The helper reconstructs from nominal inertia and overwrites the trunk.
                _c1_set_payload(env, chosen, asset_cfg=asset_cfg, mass_range=(_C1_MASS, _C1_MASS),
                                shift_x=(x, x), shift_y=(y, y), shift_z=(z, z),
                                zero_frac=0.0, corner_frac=0.0)


def _c1_command_cfg(base):
    @_c1_dataclass(kw_only=True)
    class C1CommandCfg(type(base)):
        def build(self, env):
            cmd = super().build(env)

            class C1Command(type(cmd)):
                def _fixed_dash_speed(self, ids, u):
                    out = super()._fixed_dash_speed(ids, u)
                    st = env._xt_c1_exposure
                    rough = st.rough_col[env.scene.terrain.terrain_types[ids]]
                    v = _C1_DASH_LO + u * (_C1_DASH_HI - _C1_DASH_LO)
                    v = torch.where(torch.rand_like(u) < _C1_TOP_FRAC, _C1_DASH_HI, v)
                    return torch.where(rough, v, out)

                def _update_command(self):
                    super()._update_command()
                    st = env._xt_c1_exposure
                    bars = (env.scene.terrain.terrain_types == st.bars_col) & self.is_dash_env
                    dy = self.robot.data.root_link_pos_w[:, 1] - env.scene.env_origins[:, 1]
                    wz = line_hold_wz(self.robot.data.heading_w, dy)
                    self.vel_command_b[:, 2] = torch.where(bars, wz, self.vel_command_b[:, 2])

            cmd.__class__ = C1Command
            return cmd

    return C1CommandCfg(**vars(base))


def _c1_lane_exit(env, loaded_col):
    dy = env.scene["robot"].data.root_link_pos_w[:, 1] - env.scene.env_origins[:, 1]
    return (env.scene.terrain.terrain_types == loaded_col) & (dy.abs() > _C1_LANE_HALF)


def _c1_course_finish(env, loaded_col):
    st = env._xt_c1_exposure
    dx, dy = (env.scene["robot"].data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]).unbind(1)
    return ((env.scene.terrain.terrain_types == loaded_col)
            & (dy.abs() <= _C1_LANE_HALF) & (dx >= st.course_finish))


def _c1_clear_spawn_latches(env):
    """Codex 127: a contact latched on the spawn step would otherwise carry into step 2 (B1b only masked step 1)."""
    fresh = env.episode_length_buf <= 1
    if bool(fresh.any()):
        for name in (*B1B_SENSORS, *_C1_CONTACTS):
            env.scene[name].touched[fresh] = False


def _c1_b1_contact(env):
    # Runs first of the contact terminations (b1_contact precedes c1_calf_hip in the termination dict).
    _c1_clear_spawn_latches(env)
    return _b1b_contact(env)


def _c1_calf_hip(env):
    _c1_clear_spawn_latches(env)
    hit = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for name in _C1_CONTACTS:
        hit |= env.scene[name].touched
    return hit & (env.episode_length_buf > 1)    # as B1b: ignore the spawn step


def _c1_contact_fail(env):
    tm = env.termination_manager
    return (tm.get_term("b1_contact") | tm.get_term("c1_calf_hip")).float()


def _c1_trial_update(env):
    """Corner-trial signals, computed every policy step from the termination pass (which runs before the rewards):
    env._xt_c1_support_cost, env._xt_c1_margin_cost (load-gated), plus logged loaded-sample sums."""
    n, dev = env.num_envs, env.device
    if not hasattr(env, "_xt_c1_cbuf"):
        env._xt_c1_cbuf = torch.zeros(n, _C1_SUPPORT_WIN, 4, device=dev)
        env._xt_c1_ccount = torch.zeros(n, device=dev)
        env._xt_c1_cptr = 0
        names = env.scene["robot"].joint_names
        env._xt_c1_fl_hip = names.index("FL_hip_joint")
        env._xt_c1_fl_calf = names.index("FL_calf_joint")
        assert HIP_SIGN[0] == 1.0, "C1_HIP_SIGN"                                # + FL hip = outward (stop +0.838)
    fh = env.scene["wheels_ground_contact"].data.force_history                  # [n, 4, H, 3], FL FR RL RR
    # Codex 133: the diagnostic's test, any substep |Fz| > 15 N
    touched = fh[..., 2].abs().max(dim=-1)[0] > _C1_SUPPORT_FORCE               # [n, 4]
    fresh = env.episode_length_buf <= 1
    # Codex 133: count only this episode's ticks (no padding that hides early unloading)
    env._xt_c1_cbuf[fresh] = 0.0
    env._xt_c1_ccount[fresh] = 0.0
    env._xt_c1_cbuf[:, env._xt_c1_cptr % _C1_SUPPORT_WIN] = touched.float()
    env._xt_c1_cptr += 1
    env._xt_c1_ccount = (env._xt_c1_ccount + 1.0).clamp_max(float(_C1_SUPPORT_WIN))
    share = env._xt_c1_cbuf.sum(1) / env._xt_c1_ccount.unsqueeze(1)             # [n, 4]
    loaded = env._xt_loaded & ~fresh
    lf = loaded.float()
    # Codex 133: both costs only on front-left corner loads (FULL_EXTENT_CASES index 5 = (+7, +7, +14) cm)
    corner = (loaded & (env._xt_full_case == 5) & (env._xt_c1_ccount >= 10)).float()
    sup = corner * ((_C1_SUPPORT_TARGET - share[:, 3]) / _C1_SUPPORT_TARGET).clamp(0.0, 1.0).square()   # RR wheel
    q = env.scene["robot"].data.joint_pos
    d_hip = _C1_HIP_STOP - q[:, env._xt_c1_fl_hip]                              # FL hip to its OUTWARD stop
    d_knee = q[:, env._xt_c1_fl_calf] - _C1_KNEE_FOLD                          # FL knee to its FOLDED stop
    mar = (((_C1_MARGIN - d_hip) / _C1_MARGIN).clamp(0.0, 1.0).square()
           + ((_C1_MARGIN - d_knee) / _C1_MARGIN).clamp(0.0, 1.0).square())
    mar = corner * mar
    env._xt_c1_support_cost, env._xt_c1_margin_cost = sup, mar
    st = env._xt_c1_exposure
    st.trial += torch.cat((corner.sum().view(1), (share * corner.unsqueeze(1)).sum(0), sup.sum().view(1), mar.sum().view(1)))
    del lf


def _c1_support_cost(env):
    return env._xt_c1_support_cost


def _c1_margin_cost(env):
    return env._xt_c1_margin_cost


def _c1_mask_term(env):
    _c1_trial_update(env)
    st = env._xt_c1_exposure
    tw = env.command_manager.get_term("twist")
    _, col = tw.current_tiles()
    rough_dash = st.rough_col[env.scene.terrain.terrain_types] & tw.is_dash_env
    env.extras["b1_bc_mask"] = ((env._xt_b1_lag == _C1_BC_LAG) & ~env._xt_loaded
                               & (col == tw.flat_col) & ~rough_dash)
    # The termination pass sees the command just executed, including the last
    # step of an episode, before the command manager samples the next one.
    st.step_slots.copy_(st.slots(env))
    st.steps.scatter_add_(0, st.step_slots, st.ones)
    return torch.zeros_like(rough_dash)


def _c1_stats(env, env_ids):
    st = getattr(env, "_xt_c1_exposure", None)
    if st is None:
        return {}
    ids = env_ids[env.episode_length_buf[env_ids] > 0]
    if not ids.numel():
        return {}
    st.episodes.scatter_add_(0, st.step_slots[ids], st.ones[ids])
    tm = env.termination_manager
    st.calf_hip.add_(tm.get_term("c1_calf_hip")[ids].sum())
    bars = ids[env.scene.terrain.terrain_types[ids] == st.bars_col]
    row = st.row[bars]
    band = (row >= _C1_BAR_RISE_ROW).long() + (row >= _C1_BAR_TOP_ROW).long()
    success = tm.get_term("c1_bars_finish")[bars] & ~tm.terminated[bars]
    st.bar_ends.scatter_add_(0, band, st.ones[bars])
    st.bar_success.scatter_add_(0, band, success.long())
    if bars.numel():
        case = env._xt_full_case[bars].long()
        case = torch.where(case < 0, len(_C1_CASES), case)
        fell = tm.get_term("fell_over")[bars] | tm.get_term("base_contact")[bars]
        end_x = env.scene["robot"].data.root_link_pos_w[bars, 0] - env.scene.env_origins[bars, 0]
        vals = torch.stack((torch.ones_like(end_x), success.float(), fell.float(), tm.get_term("b1_contact")[bars].float(),
                            tm.get_term("c1_calf_hip")[bars].float(), end_x), dim=1)
        st.case_stats.index_add_(0, case, vals)
    return {}


def arm21c1_env_cfg(play=False):
    cfg = arm21b1c_env_cfg(play)
    if play:
        return cfg
    gen = cfg.scene.terrain.terrain_generator
    assert gen.curriculum and set(gen.sub_terrains) == set(_C1_SHARES) - {_C1_BARS}, "C1_TERRAIN_ANCHOR"
    assert all(p > 0 for p in _C1_SHARES.values()) and _c1_math.isclose(sum(_C1_SHARES.values()), 1), "C1_SHARES"
    assert _C1_HARD_ROWS and min(_C1_HARD_ROWS) >= 0 and max(_C1_HARD_ROWS) < gen.num_rows, "C1_HARD_ROWS"
    assert len(set(_C1_HARD_ROWS)) == len(_C1_HARD_ROWS), "C1_HARD_ROWS_DUPLICATE"
    assert 0 < _C1_BAR_RISE_ROW < _C1_BAR_TOP_ROW < gen.num_rows, "C1_BAR_ROWS"
    assert 0 < _C1_BAR_LOW <= _C1_BAR_HIGH <= _C1_BAR_TOP, "C1_BAR_HEIGHTS"
    assert 0 < _C1_DEPTH < _C1_SPACING and _C1_DEPTH / 2 < min(_C1_FIRST_BAR, _C1_END_MARGIN), "C1_BAR_BOX"
    assert 0 < _C1_BAR_RUNUP and _C1_BAR_RUNUP + _C1_FIRST_BAR < gen.size[0] - _C1_END_MARGIN, "C1_BAR_RUNUP"
    assert 0 <= _C1_Y_JITTER < _C1_LANE_HALF <= gen.size[1] / 2, "C1_LANE_WIDTH"
    assert 0 < _C1_END_MARGIN < _C1_ARM8_RUNUP < _C1_UNEVEN_FINISH, "C1_FINISH"
    assert 0 < _C1_DASH_LO < _C1_DASH_HI, "C1_DASH_RANGE"
    assert all(0 <= p <= 1 for p in (_C1_HARD_FRAC, _C1_TOP_FRAC, _C1_LOAD_FRAC, _C1_GENERIC_DASH)), "C1_FRACS"
    assert _C1_MASS > 0 and len(_C1_CASE_WEIGHTS) == len(_C1_CASES), "C1_PAYLOAD"
    assert min(_C1_CASE_WEIGHTS) >= 0 and sum(_C1_CASE_WEIGHTS) > 0, "C1_PAYLOAD_WEIGHTS"
    assert len(_C1_ROW_EDGES) == 2 and 0 <= _C1_ROW_EDGES[0] < _C1_ROW_EDGES[1] < gen.num_rows - 1, "C1_ROW_BANDS"
    assert len(_C1_SPEED_EDGES) == 3 and 0 < _C1_SPEED_EDGES[0] < _C1_SPEED_EDGES[1] < _C1_SPEED_EDGES[2], "C1_SPEED_BANDS"
    gen.sub_terrains = {name: _c1_replace(sub, proportion=_C1_SHARES[name]) for name, sub in gen.sub_terrains.items()}
    gen.sub_terrains[_C1_BARS] = _C1BarsCfg(num_rows=gen.num_rows, proportion=_C1_SHARES[_C1_BARS])
    gen.num_cols = len(gen.sub_terrains)

    tw = cfg.commands["twist"]
    assert tw.dash_cap_band == 0 and not tw.dash_cruise_frac and not tw.dash_profile_probs, "C1_FIXED_DASH_ANCHOR"
    tw.dash_terrains = tuple(gen.sub_terrains)
    tw.dash_frac_by_terrain = {**tw.dash_frac_by_terrain, "obstacles": _C1_GENERIC_DASH,
                              "random_rough": _C1_GENERIC_DASH, _C1_BARS: 1.0, _C1_UNEVEN: 1.0}
    tw.terrain_speed_caps = {}
    tw.terrain_target_caps = {}
    cfg.commands["twist"] = _c1_command_cfg(tw)

    events = cfg.events
    assert {"reset_base", "a15_payload", "base_inertia", "payload_full_cases", "payload_ps_uniform", "b1_set_lag"} <= events.keys(), "C1_RESET_ANCHORS"
    reset = events["reset_base"]
    assert reset.func is _reset_arm15 and {"loaded_col", "course_count"} <= reset.params.keys(), "C1_ARM15_RESET_ANCHOR"
    params = dict(reset.params)
    del params["loaded_col"], params["course_count"]
    events["reset_base"] = _c1_replace(reset, func=_c1_reset_base, params=params)
    payload = events["a15_payload"]
    assert payload.func is _a15_payload, "C1_ARM15_PAYLOAD_ANCHOR"
    events["a15_payload"] = _c1_replace(payload, func=_c1_launch_payload)
    events["c1_course_payload"] = _C1EventTermCfg(func=_c1_course_payload, mode="reset", params=dict(payload.params))

    terms = cfg.terminations
    assert {"fell_over", "base_contact", "a15_finish", "a15_lane_exit", "b1_contact", "b1_bc_mask"} <= terms.keys(), "C1_TERM_ANCHORS"
    assert all(c.contype == 1 and c.conaffinity == 1 for c in cfg.scene.entities["robot"].collisions), "C1_SELF_COLLISION_MASKS"
    # Hip is the calf's grandparent. The immediate parent (thigh) is filtered
    # by MuJoCo. Match the actual calf geoms and their own hip, excluding wheels.
    cfg.scene.sensors = (*cfg.scene.sensors, *(
        _C1ContactCfg(name=name,
                      primary=_C1ContactMatch(mode="geom", entity="robot", pattern=rf"{leg}_calf_collision[123]"),
                      secondary=_C1ContactMatch(mode="geom", entity="robot", pattern=f"{leg}_hip_collision"),
                      fields=("found", "force"), reduce="netforce", num_slots=1)
        for leg, name in zip(_C1_LEGS, _C1_CONTACTS)
    ))
    assert terms["b1_contact"].func is _b1b_contact, "C1_B1B_CONTACT_ANCHOR"
    terms["b1_contact"] = _c1_replace(terms["b1_contact"], func=_c1_b1_contact)
    terms["c1_calf_hip"] = TerminationTermCfg(func=_c1_calf_hip)
    if B1B_FAIL > 0.0:
        old = cfg.rewards["b1_contact_fail"]
        assert old.func is _b1b_fail, "C1_B1B_COST_ANCHOR"
        cfg.rewards["b1_contact_fail"] = _c1_replace(old, func=_c1_contact_fail)
    for name, col in (("c1_bars", gen.num_cols - 1), ("a15", tw.dash_terrains.index(_C1_UNEVEN))):
        params = {"loaded_col": col}
        terms[f"{name}_lane_exit"] = TerminationTermCfg(func=_c1_lane_exit, params=params)
        terms[f"{name}_finish"] = TerminationTermCfg(func=_c1_course_finish, time_out=True, params=params)
    terms["b1_bc_mask"] = TerminationTermCfg(func=_c1_mask_term)
    assert "wheels_ground_contact" in {s.name for s in cfg.scene.sensors}, "C1_WHEEL_SENSOR"
    if _C1_W_SUPPORT > 0.0:
        cfg.rewards["c1_support"] = RewardTermCfg(func=_c1_support_cost, weight=-_C1_W_SUPPORT)
    if _C1_W_MARGIN > 0.0:
        cfg.rewards["c1_margin"] = RewardTermCfg(func=_c1_margin_cost, weight=-_C1_W_MARGIN)

    curriculum = cfg.curriculum
    assert curriculum["terrain_levels"].func is _c1_tracking, "C1_TRACKING_ANCHOR"
    assert curriculum["a15_levels"].func is _a15_levels, "C1_ARM15_LEVELS_ANCHOR"
    curriculum["terrain_levels"] = _c1_replace(curriculum["terrain_levels"], func=_c1_tracking_levels)
    curriculum["a15_levels"] = _c1_replace(curriculum["a15_levels"], func=_c1_launch_levels)
    # Count ending episodes before any other curriculum term can move their origins.
    cfg.curriculum = {"c1_stats": CurriculumTermCfg(func=_c1_stats), **curriculum}
    return cfg


def arm21c1_runner_cfg():
    cfg = arm21b1c_runner_cfg()
    cfg.algorithm.learning_rate = _c1_setting("LR", 1e-5)
    cfg.algorithm.actor_freeze_updates = _c1_setting("CRITIC_UPDATES", 10)
    cfg.save_interval = _c1_setting("SAVE_INTERVAL", 10)
    cfg.max_iterations = _c1_setting("UPDATES", 50)
    return cfg


class ObjC1Runner(_C1BaseRunner):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        logger = self.logger
        log = logger.log

        def log_c1(it, *args, **kwargs):
            env = self.env.unwrapped
            if logger.writer is not None:
                twist = env.command_manager.get_term("twist")
                env._xt_c1_exposure.write(logger.writer, it, twist)
            return log(it, *args, **kwargs)

        logger.log = log_c1

    def load(self, path, load_cfg=None, strict=True, map_location=None):
        result = super().load(path, load_cfg=load_cfg, strict=strict, map_location=map_location)
        if load_cfg is None or load_cfg.get("iteration", True):
            # Parent load remaps columns and restores levels. Reset once on that
            # grid so the first rollout's pose, command, payload and lags agree.
            self.env.reset()
        return result
'''


REG = '''

from .phase4_arm21s_env_cfg import ObjC1Runner, arm21c1_env_cfg, arm21c1_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjC1",
    env_cfg=arm21c1_env_cfg(),
    play_env_cfg=arm21c1_env_cfg(play=True),
    rl_cfg=arm21c1_runner_cfg(),
    runner_cls=ObjC1Runner,
)
'''


def patch(root):
    config = root / "xterra_loco" / "mjlab" / "tasks" / "velocity" / "config" / "dhav1w"
    targets = (
        (config / "phase4_arm21s_env_cfg.py", ENV, "def arm21c1_env_cfg(",
         ("def arm21s1_env_cfg(", "def arm21b1_env_cfg(", "def _b1b_fail(",
          "def arm21b1c_env_cfg(", "def arm21b1c_runner_cfg(", "def arm21b3_env_cfg(")),
        (config / "__init__.py", REG, 'Phase4-ObjC1"',
         tuple(f'Phase4-Obj{suffix}"' for suffix in ("B1", "B1b", "B1c", "B3"))),
    )
    updates = []
    for path, block, marker, anchors in targets:
        source = path.read_bytes().decode("utf-8")
        for anchor in anchors:
            if source.count(anchor) != 1:
                raise AssertionError(f"C1_PATCH_ANCHOR: {path}: expected one {anchor!r}")
        if source.count(marker) > 1:
            raise AssertionError(f"C1_PATCH_DUPLICATE: {path}: {marker!r}")
        compile(block, f"{path.name} C1 block", "exec")
        eol = "\r\n" if "\r\n" in source else "\n"
        keep = ""
        if marker in source:
            head = "# ===================== Objective C1:"
            if path.name == "__init__.py" or block.replace("\n", eol).strip("\r\n") in source:
                print("already patched:", path.name)
                continue
            # Codex 127 fixes: the installed C1 block is the file's last block; replace it with this version.
            assert source.count(head) == 1, f"C1_PATCH_HEAD: {path}"
            tail = source[source.index(head):]
            # Codex 136: a later block (Objective C2) may follow; keep it verbatim after the new C1 block.
            c2 = "# ===================== Objective C2"
            if c2 in tail:
                keep = tail[tail.index(c2):].strip("\r\n")
                tail = tail[:tail.index(c2)]
            # Codex 128: only replace when nothing else was appended inside the C1 block.
            assert tail.count("# =====================") == 1 and "\nREG" not in tail, f"C1_PATCH_SUFFIX: {path}"
            source = source[:source.index(head)]
            print("replacing the installed C1 block:", path.name)
        updated = source.rstrip("\r\n") + eol + block.replace("\n", eol)
        if keep:
            updated = updated.rstrip("\r\n") + eol + eol + eol + keep + eol
        compile(updated, str(path), "exec")
        updates.append((path, updated.encode("utf-8")))
    for path, updated in updates:
        path.write_bytes(updated)
        print("patched:", path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Mars checkout containing xterra_loco")
    patch(parser.parse_args().root)
