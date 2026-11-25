"""Arm 11 continuation with a higher flat exam and fast-terrain stability work."""

from dataclasses import dataclass, replace
import math

import torch
from mjlab.managers import CurriculumTermCfg, RewardTermCfg

from xterra_loco.mjlab.rl.runner import resample_terrain_types

from .phase4_arm10_env_cfg import SPEED_STEP, _EpisodeCounts
from .phase4_arm11_env_cfg import Arm11Command, Arm11CommandCfg, _FastSpeedExam, arm11_env_cfg, arm11_runner_cfg
from .phase4_stab_env_cfg import STAB2_PROPORTIONS
from .rl_cfg import Dhav1wVelocityRunner

EXAM_MIN, EXAM_MAX = 6.5, 7.5
FLAT_EXTENSION_FRAC = 0.15
FAST_TILT_RATE_WEIGHT = -0.12
LOADED_VX_SLACK = 1.5
# Keep flat between the two hazards so the aimed run-ups still reach both.
TERRAIN_PROPORTIONS = {"obstacles": 0.29, "flat": 0.40, "random_rough": 0.31}


class Arm12Runner(Dhav1wVelocityRunner):
    def warm_start(self, path: str) -> None:
        super().warm_start(path)
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        self._inherit_curriculum(checkpoint)

    def _inherit_curriculum(self, checkpoint):
        env = self.env.unwrapped
        terrain = env.scene.terrain
        state = checkpoint.get("xt_terrain") or {}
        levels, types = state.get("terrain_levels"), state.get("terrain_types")
        for values in (levels, types):
            if (not torch.is_tensor(values) or values.dtype != torch.long
                    or values.shape != (env.num_envs,) or bool((values < 0).any())):
                raise SystemExit("[ERROR] Arm 12 needs donor terrain rows and columns for the same fleet size.")
        rows, cols = terrain.terrain_origins.shape[:2]
        old_cols = state.get("num_cols", len(STAB2_PROPORTIONS))
        if old_cols not in (cols, len(STAB2_PROPORTIONS)) or int(levels.max()) >= rows or int(types.max()) >= old_cols:
            raise SystemExit("[ERROR] Arm 12 donor terrain grid is incompatible.")
        cap = float((checkpoint.get("xt_curriculum") or {}).get("_xt_speed_cap_x", math.nan))
        if not (EXAM_MIN <= cap <= EXAM_MAX and (cap - EXAM_MIN) % SPEED_STEP == 0):
            raise SystemExit("[ERROR] Arm 12 needs a saved exam request on the 6.50–7.50 m/s ladder.")

        if old_cols != cols:
            shares = [max(0.0, p - STAB2_PROPORTIONS[name]) for name, p in TERRAIN_PROPORTIONS.items()]
            reassigned = resample_terrain_types(env.num_envs, shares)
            types = torch.where(types < cols, types, reassigned)
            print(f"[INFO] reassigned removed terrain columns ({old_cols} -> {cols}), retaining per-env rows")
        env._xt_speed_cap_x = cap
        env._xt_speed_last_change = 0
        self._restore_terrain({"terrain_levels": levels, "terrain_types": types, "num_cols": cols})
        # The wrapper reset before the runner existed. Spawn on the inherited grid
        # and issue the inherited exam request before collecting the first rollout.
        self.env.reset()


class Arm12Command(Arm11Command):
    def _exam_speed(self):
        return getattr(self._env, "_xt_speed_cap_x", EXAM_MIN)

    def _fixed_dash_speed(self, ids, u):
        reference = super()._fixed_dash_speed(ids, u)
        lo = min(self._exam_speed(), EXAM_MAX - SPEED_STEP)
        return torch.where(self._env._xt_flat_extension[ids], lo + u * SPEED_STEP, reference)


@dataclass(kw_only=True)
class Arm12CommandCfg(Arm11CommandCfg):
    def build(self, env):
        return Arm12Command(self, env)


class _ExtendedSpeedExam(_FastSpeedExam):
    speed_min = EXAM_MIN
    speed_max = EXAM_MAX


class _Arm12EpisodeCounts(_EpisodeCounts):
    split_payload_dashes = True


def _fast_tilt_rate(env):
    """Damp tilt rates on fast hazards and during loaded runs, including launch."""
    twist = env.command_manager.get_term("twist")
    _, col = twist.current_tiles()
    active = twist.is_dash_env & (col >= 0) & (col != twist.flat_col)
    rates = twist.robot.data.root_link_ang_vel_b[:, :2]
    excess = (rates.norm(dim=1) - 0.75).clamp(0.0, 2.0)
    loaded = env._xt_loaded
    return torch.where(active | loaded, excess.square() * torch.where(loaded, 1.5, 1.0), 0.0)


def _forward_high_nose_down(env, rough_col):
    """Penalize nose-down excursions for the exact forward-high load on rough."""
    twist = env.command_manager.get_term("twist")
    gravity_x = twist.robot.data.projected_gravity_b[:, 0]
    shift = getattr(env, "_xt_payload_shift", None)
    if shift is None:
        return torch.zeros_like(gravity_x)
    _, col = twist.current_tiles()
    x, y, z = shift.unbind(dim=1)
    forward_high = env._xt_loaded & (env._xt_full_case >= 0) & (x > 0.069) & (y.abs() < 1e-4) & (z > 0.139)
    pitch = torch.asin(gravity_x.clamp(-1.0, 1.0))
    excess = ((pitch - math.radians(8.0)) / math.radians(10.0)).clamp(0.0, 2.0)
    return torch.where(forward_high & (col == rough_col), excess.square(), 0.0)


def arm12_env_cfg(play=False):
    cfg = arm11_env_cfg(play)
    twist = cfg.commands["twist"]
    gen = cfg.scene.terrain.terrain_generator
    gen.sub_terrains = {name: replace(gen.sub_terrains[name], proportion=share)
                        for name, share in TERRAIN_PROPORTIONS.items()}
    gen.num_cols = len(gen.sub_terrains)
    if play:
        twist.ranges.lin_vel_x = (-1.0, EXAM_MAX)
        return cfg

    twist.dash_terrains = tuple(gen.sub_terrains)
    twist.dash_frac_by_terrain = {name: twist.dash_frac_by_terrain[name] for name in twist.dash_terrains}
    twist.terrain_speed_caps = {name: cap for name, cap in twist.terrain_speed_caps.items()
                                if name in gen.sub_terrains}
    cfg.events["reset_base"].params["flat_extension_frac"] = FLAT_EXTENSION_FRAC
    cfg.commands["twist"] = Arm12CommandCfg(**vars(twist))
    cfg.curriculum["arm10_episodes"] = CurriculumTermCfg(func=_Arm12EpisodeCounts)
    cfg.curriculum["speed_levels"] = CurriculumTermCfg(func=_ExtendedSpeedExam)
    for name in ("track_lin_vel_x", "track_lin_vel_x_lin", "track_avg_lin_vel_xy"):
        cfg.rewards[name].params["loaded_vx_slack"] = LOADED_VX_SLACK
    cfg.rewards["fast_tilt_rate"] = RewardTermCfg(func=_fast_tilt_rate, weight=FAST_TILT_RATE_WEIGHT)
    cfg.rewards["forward_high_nose_down"] = RewardTermCfg(
        func=_forward_high_nose_down, weight=-0.20,
        params={"rough_col": twist.dash_terrains.index("random_rough")},
    )
    return cfg


def arm12_runner_cfg():
    cfg = arm11_runner_cfg()
    cfg.experiment_name = "mjlab/dhav1w_phase4_arm12"
    cfg.max_iterations = 251  # At least five exam windows are needed to pass 7.5.
    return cfg
