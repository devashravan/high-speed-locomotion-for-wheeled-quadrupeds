"""Measured Stab2 with independent sprint rehearsal, speed exams and terrain practice."""

import math
from dataclasses import dataclass

import torch
from mjlab.envs.mdp.events import reset_root_state_uniform
from mjlab.managers import CurriculumTermCfg, RewardTermCfg, TerminationTermCfg
from mjlab.managers.manager_base import ManagerTermBase

from xterra_loco.mjlab.tasks.velocity.mdp.commands import XTerraVelocityCommand, XTerraVelocityCommandCfg
from xterra_loco.mjlab.tasks.velocity.mdp.contact_terminations import latched_any_contact
from xterra_loco.mjlab.tasks.velocity.mdp.deploy_payload import FULL_EXTENT_CASES
from xterra_loco.mjlab.tasks.velocity.mdp.stab_rewards import loaded_pitch_rate

from .phase4_arm9_env_cfg import arm9_runner_cfg
from .phase4_deploy_env_cfg import LATCHED
from .phase4_gait_env_cfg import _meas_env_cfg
from .phase4_stab_env_cfg import _reset_stab2

SPEED_MIN, SPEED_MAX, SPEED_STEP = 4.25, 6.5, 0.25
SPRINT_RANGE = (5.5, 6.5)
FLAT_SPRINT_FRAC, FLAT_EXAM_FRAC = 0.25, 0.30
LAUNCH_S = 3.0
TRAIN_HORIZON_S, SPRINT_HORIZON_S = 12.0, 20.0
ROLLOUT_STEPS, FREEZE_UPDATES = 48, 15
EXAM_COOLDOWN = 1440
ORDINARY_CAPS = {"obstacles": 3.5, "random_rough": 4.0,
                 "hf_pyramid_slope": 3.5, "hf_pyramid_slope_inv": 3.5}


def _reset_arm10(env, env_ids, pose_range, velocity_range, flat_extension_frac=0.0):
    terrain = env.scene.terrain
    cfg = env.cfg.commands["twist"]
    cols = terrain.terrain_types[env_ids]
    flat = cols == cfg.dash_terrains.index("flat")
    u = torch.rand(env_ids.shape, device=env.device)
    pure = flat & (u < FLAT_SPRINT_FRAC)
    exam = flat & ~pure & (u < FLAT_SPRINT_FRAC + FLAT_EXAM_FRAC)
    p = torch.full_like(u, cfg.rel_dash_envs)
    for col, name in enumerate(cfg.dash_terrains):
        p = torch.where(cols == col, cfg.dash_frac_by_terrain[name], p)
    fast = ~pure & ~exam & (torch.rand_like(u) < p)
    # The existing PS payload and disturbance terms exempt the protected flat starts.
    if not hasattr(env, "_xt_pure"):
        env._xt_pure = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        env._xt_force_dash = torch.zeros_like(env._xt_pure)
        env._xt_arm10_exam = torch.zeros_like(env._xt_pure)
    env._xt_pure[env_ids] = pure | exam
    env._xt_force_dash[env_ids] = pure | fast
    env._xt_arm10_exam[env_ids] = exam

    # Face inward along the same terrain column. Other flat starts retain Stab2's
    # aimed transitions into adjacent rough and obstacle columns.
    aligned = pure | exam | (fast & ~flat)
    if flat_extension_frac > 0.0:
        if not hasattr(env, "_xt_flat_extension"):
            env._xt_flat_extension = torch.zeros_like(env._xt_pure)
        extension = flat & ~pure & ~exam & ~fast & (torch.rand_like(u) < flat_extension_frac)
        env._xt_flat_extension[env_ids] = extension
        env._xt_force_dash[env_ids] |= extension
        aligned |= extension
    east = env.scene.env_origins[env_ids, 0] < 0
    for mask, yaw in ((aligned & east, 0.0), (aligned & ~east, math.pi)):
        ids = env_ids[mask]
        if ids.numel():
            pose = dict(pose_range, x=(0.0, 0.0), y=(0.0, 0.0), yaw=(yaw, yaw))
            reset_root_state_uniform(env, ids, pose_range=pose, velocity_range={})
    other = env_ids[~aligned]
    if other.numel():
        _reset_stab2(env, other, pose_range, velocity_range, hard_frac=0.0)


class Arm10Command(XTerraVelocityCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.exam_goal = torch.zeros(self.num_envs, device=self.device)
        self.exam_start = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        for key in ("dash_native_steps", "dash_native_v55_steps"):
            self.metrics[key] = torch.zeros_like(self.exam_goal)

    def _draw_dash(self, env_ids):
        return self._env._xt_force_dash[env_ids]

    def _exam_speed(self):
        return self.cfg.ranges.lin_vel_x[1]

    def _resample_lanes(self, env_ids):
        super()._resample_lanes(env_ids)
        exam = env_ids[self._env._xt_arm10_exam[env_ids]]
        new = exam[self._resetting[exam]]
        self.exam_goal[new] = self._exam_speed()
        self.exam_start[new] = self._env.common_step_counter
        self.vel_command_b[exam] = 0.0
        self.vel_command_b[exam, 0] = self.exam_goal[exam]
        self.vel_command_w[exam] = self.vel_command_b[exam]
        for flag in (self.is_probe_env, self.is_heading_env, self.is_world_env, self.is_standing_env):
            flag[exam] = False

        fast = env_ids[self.vel_command_b[env_ids, 0] >= self.cfg.straight_above_vx]
        self.vel_command_b[fast, 1:] = 0.0
        self.vel_command_w[fast] = self.vel_command_b[fast]
        self.is_heading_env[fast] = False
        self.is_world_env[fast] = False

    def _apply_terrain_speed_caps(self, env_ids):
        # The cap applies to ordinary command draws. Fixed dashes on every terrain
        # keep their 5.5–6.5 m/s command and the same reward target.
        super()._apply_terrain_speed_caps(env_ids[~self.is_dash_env[env_ids]])

    def _update_metrics(self):
        super()._update_metrics()
        _, col = self.current_tiles()
        native = self.is_dash_env & (col == self._env.scene.terrain.terrain_types)
        native &= self.dash_time <= self.cfg.dash_window_s
        vx = self.robot.data.root_link_lin_vel_b[:, 0]
        self.metrics["dash_native_steps"] += native
        self.metrics["dash_native_v55_steps"] += native & torch.isfinite(vx) & (vx >= 5.5)


@dataclass(kw_only=True)
class Arm10CommandCfg(XTerraVelocityCommandCfg):
    def build(self, env):
        return Arm10Command(self, env)


def _anchor_mask(env, flat_col):
    twist = env.command_manager.get_term("twist")
    _, col = twist.current_tiles()
    dy = (env.scene["robot"].data.root_link_pos_w[:, 1] - env.scene.env_origins[:, 1]).abs()
    mask = (env._xt_pure & ~env._xt_loaded & twist.is_dash_env & (col == flat_col)
            & (dy < 1.0) & (twist.command[:, 0] >= SPRINT_RANGE[0]) & (twist.dash_time >= LAUNCH_S))
    env.extras["anchor_mask"] = mask
    return torch.zeros_like(mask)


def _terrain_horizon(env):
    twist = env.command_manager.get_term("twist")
    pure_sprint = env._xt_pure & twist.is_dash_env
    return ~pure_sprint & (env.episode_length_buf >= round(TRAIN_HORIZON_S / env.step_dt))


def _pitch_cost(env):
    twist = env.command_manager.get_term("twist")
    launch = ((twist.is_dash_env & (twist.dash_time < LAUNCH_S))
              | (env._xt_arm10_exam & (env.episode_length_buf * env.step_dt <= LAUNCH_S)))
    g = env.scene["robot"].data.projected_gravity_b[:, 0]
    free = torch.where(launch, math.radians(7), math.radians(12))
    excess = ((torch.asin(g.clamp(-1.0, 1.0)) - free) / math.radians(10)).clamp(0.0, 2.0)
    return torch.where(launch | env._xt_loaded, excess.square(), 0.0)


def _loaded_pitch_rate(env):
    return loaded_pitch_rate(env).clamp_max(3.0)


def _promote_error(cap):
    if cap < 5.0:
        return 0.18, 0.75
    if cap < 5.75:
        return 0.12, 0.60
    return 0.09, 0.50


class _SpeedExam(ManagerTermBase):
    """Pool completed straight flat exams, including failures before tracking settles."""

    speed_min = SPEED_MIN
    speed_max = SPEED_MAX
    promote_error = staticmethod(_promote_error)

    def __init__(self, cfg, env):
        super().__init__(env)
        self.window = torch.zeros(5, device=env.device)
        self.last_check = 0
        self.latest = (math.nan, math.nan, math.nan, 0.0)
        self.checked_cap = self.checked_steps = self.passed_cap = 0.0

    def _tracking(self, env, ids, twist):
        samples = torch.stack([twist.metrics[f"band_x_{key}"][ids] for key in ("err", "mag", "cnt")])
        return samples, torch.zeros_like(ids, dtype=torch.bool)

    def _apply_cap(self, twist, cap):
        twist.cfg.ranges.lin_vel_x = (-1.0, cap)
        caps = {name: min(6.0, base + cap - SPEED_MIN) for name, base in ORDINARY_CAPS.items()}
        if caps != twist.cfg.terrain_speed_caps:
            twist.cfg.terrain_speed_caps = caps
            twist._cap_table = None

    def __call__(self, env, env_ids):
        twist = env.command_manager.get_term("twist")
        cap = getattr(env, "_xt_speed_cap_x", self.speed_min)
        last_change = getattr(env, "_xt_speed_last_change", 0)
        step = env.common_step_counter
        if step > 0:
            ids = env_ids[env._xt_arm10_exam[env_ids] & (twist.exam_goal[env_ids] == cap)
                          & (twist.exam_start[env_ids] >= last_change)]
            tracking, invalid = self._tracking(env, ids, twist)
            finite = torch.isfinite(tracking).all(dim=0)
            err, mag, count = torch.where(finite, tracking, 0.0).sum(dim=1)
            failed = env.termination_manager.terminated[ids] | env.termination_manager.get_term("out_of_bounds")[ids]
            failed |= invalid | ~finite
            self.window += torch.stack((err, mag, count, torch.ones_like(failed).sum(), failed.sum()))

        if step >= max(FREEZE_UPDATES * ROLLOUT_STEPS, last_change + EXAM_COOLDOWN, self.last_check + 240):
            self.last_check = step
            err, mag, count, episodes, fails = self.window.tolist()
            # An entire window of failed launches can back off even with no tracking samples.
            if episodes >= 80 and (count >= 10_000 or fails / episodes > 0.22):
                rel, abs_err = (err / mag, err / count) if count and mag else (math.inf, math.inf)
                fall = fails / episodes
                self.latest = (rel, abs_err, fall, episodes)
                self.checked_cap, self.checked_steps = cap, count
                rel_up, abs_up = self.promote_error(cap)
                passed = fall < 0.12 and rel < rel_up and abs_err < abs_up
                if passed:
                    self.passed_cap = cap
                elif cap <= self.passed_cap:
                    self.passed_cap = 0.0
                if fall > 0.22 or abs_err > 1.0 or rel > 0.23:
                    new_cap = max(self.speed_min, cap - SPEED_STEP)
                elif passed:
                    new_cap = min(self.speed_max, cap + SPEED_STEP)
                else:
                    new_cap = cap
                if new_cap != cap:
                    cap, last_change = new_cap, step
                self.window.zero_()

        env._xt_speed_cap_x, env._xt_speed_last_change = cap, last_change
        self._apply_cap(twist, cap)
        rel, abs_err, fall, episodes = self.latest
        return {"speed_cap_x": cap, "atcap_rel_err": rel, "atcap_abs_err": abs_err,
                "atcap_fall_frac": fall, "exam_episodes": episodes}


class _EpisodeCounts(ManagerTermBase):
    """Add episode totals before row changes and before the next payload is sampled."""

    split_payload_dashes = False

    def __init__(self, cfg, env):
        super().__init__(env)
        self.names = tuple(env.cfg.commands["twist"].dash_terrains)
        self.keys = ("episodes", "falls", "failures", "boundary", "fast_episodes", "fast_falls",
                     "fast_loaded_episodes", "fast_v_sum", "fast_steps", "fast_native_steps", "fast_native_v55_steps")
        if self.split_payload_dashes:
            self.keys += ("fast_loaded_falls", "loaded_episodes", "loaded_falls")
        self.counts = torch.zeros((len(self.names), len(self.keys)), device=env.device, dtype=torch.float64)

    def __call__(self, env, env_ids):
        if env.common_step_counter > 0:
            tm = env.termination_manager
            twist = env.command_manager.get_term("twist")
            dash = twist.is_dash_env[env_ids]
            loaded = env._xt_loaded[env_ids]
            fast = dash & ~loaded if self.split_payload_dashes else dash
            falls = (tm.get_term("fell_over") | tm.get_term("base_contact"))[env_ids]
            vx_sum = twist.metrics["dash_v_sum"][env_ids].nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
            dash_metrics = (vx_sum, twist.metrics["dash_cnt"][env_ids], twist.metrics["dash_native_steps"][env_ids],
                            twist.metrics["dash_native_v55_steps"][env_ids])
            if self.split_payload_dashes:
                dash_metrics = tuple(torch.where(fast, metric, 0.0) for metric in dash_metrics)
            values = (torch.ones_like(dash), falls, tm.terminated[env_ids],
                      tm.get_term("out_of_bounds")[env_ids], fast, fast & falls, dash & loaded, *dash_metrics)
            if self.split_payload_dashes:
                values += (dash & loaded & falls, loaded, loaded & falls)
            cols = env.scene.terrain.terrain_types[env_ids]
            self.counts.index_add_(0, cols, torch.stack(values, dim=1).to(self.counts.dtype))
        # Transfer once per reset batch so the curriculum logger reads host scalars.
        return {f"{key}/{name}": value for name, row in zip(self.names, self.counts.tolist(), strict=True)
                for key, value in zip(self.keys, row, strict=True)}


def arm10_env_cfg(play=False):
    cfg = _meas_env_cfg(play, "stab2")
    cfg.events["leg_motor_law"].params["exact_frac"] = 1.0
    gen = cfg.scene.terrain.terrain_generator
    gen.sub_terrains["random_rough"].scale_with_difficulty = True
    gen.sub_terrains["obstacles"].obstacle_height_range = (0.02, 0.10)
    tw = cfg.commands["twist"]
    tw.terrain_target_caps = {}
    if play:
        tw.ranges.lin_vel_x = (-1.0, SPEED_MAX)
        for name in LATCHED:
            cfg.terminations[name] = TerminationTermCfg(func=latched_any_contact, params={"sensor_name": name})
        return cfg

    cfg.scene.terrain.max_init_terrain_level = 4
    cfg.episode_length_s = SPRINT_HORIZON_S
    cfg.events["reset_base"].func = _reset_arm10
    cfg.events["base_inertia"].params["zero_frac"] = 1.0
    cfg.events["payload_full_cases"].params.update(
        frac=0.30, cases=FULL_EXTENT_CASES + (FULL_EXTENT_CASES[0],) + (FULL_EXTENT_CASES[1],) * 3,
    )
    cfg.events["payload_ps_uniform"].params.update(frac=0.10, mass_range=(10.0, 10.0))
    for name in ("push_force", "yaw_moment"):
        cfg.events[name].params["exclude_attr"] = "_xt_pure"

    cfg.commands["twist"] = Arm10CommandCfg(**vars(tw))
    tw = cfg.commands["twist"]
    tw.ranges.lin_vel_x = (-1.0, SPEED_MIN)
    tw.terrain_speed_caps = dict(ORDINARY_CAPS)
    tw.turn_accel_budget = 0.0
    tw.rel_probe_envs = 0.0
    tw.band_settle_s = 1.0
    tw.dash_terrains = tuple(gen.sub_terrains)
    tw.rel_dash_envs = 0.15
    tw.dash_frac_by_terrain = {name: 0.20 if name == "flat" else tw.rel_dash_envs for name in tw.dash_terrains}
    tw.dash_range = SPRINT_RANGE
    tw.dash_cap_band = 0.0
    tw.dash_full_target = True
    cfg.curriculum.pop("terrain_target_caps")
    cfg.curriculum["speed_levels"] = CurriculumTermCfg(func=_SpeedExam)
    cfg.curriculum["terrain_levels"].params.update(
        promote_ratio=0.75, demote_ratio=0.40, min_expected_m=8.0,
        retain_top_row=True, exclude_boundary_promotions=True,
    )
    cfg.curriculum = {"arm10_episodes": CurriculumTermCfg(func=_EpisodeCounts), **cfg.curriculum}
    cfg.terminations["terrain_horizon"] = TerminationTermCfg(func=_terrain_horizon, time_out=True)
    cfg.terminations["anchor_mask"] = TerminationTermCfg(
        func=_anchor_mask, params={"flat_col": tw.dash_terrains.index("flat")},
    )
    cfg.rewards["nose_down"] = RewardTermCfg(func=_pitch_cost, weight=-0.40)
    cfg.rewards["loaded_pitch_rate"] = RewardTermCfg(func=_loaded_pitch_rate, weight=-0.12)
    return cfg


def arm10_runner_cfg():
    cfg = arm9_runner_cfg()
    cfg.experiment_name = "mjlab/dhav1w_phase4_arm10"
    cfg.num_steps_per_env = ROLLOUT_STEPS
    cfg.max_iterations = 401  # includes saved label 400
    cfg.algorithm.actor_freeze_updates = FREEZE_UPDATES
    return cfg
