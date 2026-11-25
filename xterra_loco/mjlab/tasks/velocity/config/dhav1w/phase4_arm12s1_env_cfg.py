"""S1 laptop speed screen (24 Nov; ChatGPT GPT-6.2 in the browser, round 3, agreed with Claude).

Hypothesis (ChatGPT): the existing reward balance makes the 6.2 m/s gait a local optimum between tracking, energy, smoothness and
stability; make escaping it more rewarding instead of prescribing the gait. Arm 12 already had unanchored 6.5+ practice for 250
updates and its cruise stayed 6.16-6.19 m/s, so relaxing the anchor alone is not enough.
From arm 12 @50 (weights only), 192 robots, all unloaded on flat, half commanded 6.5 m/s and half 7.0 (straight, held), the
sprint anchor OFF, every existing reward unchanged, plus
    r_speed = 0.5 x clip((min(vx, v_cmd) - 6.0) / 0.5, -2, 2)   from 3 s after reset (w_v = 1.0).
No sweep, impulse, stance, flight or joint-speed terms. Pass: measured cruise (50-100 m) >= 6.35 m/s at either command on two
consecutive checkpoints (50, 100, 200, 300), no falls; flight <= 50 % is a diagnostic.
"""

import math
from dataclasses import dataclass, replace

import torch
from mjlab.envs.mdp.events import reset_root_state_uniform
from mjlab.managers import RewardTermCfg, TerminationTermCfg

from .phase4_arm10_env_cfg import LAUNCH_S, _anchor_mask
from .phase4_arm12_env_cfg import Arm12Command, Arm12CommandCfg, arm12_env_cfg, arm12_runner_cfg

SPEED_FLOOR, SPEED_SCALE, WEIGHT = 6.0, 0.5, 0.5


def fixed_speed(ids):
    return torch.where(ids % 2 == 0, 6.5, 7.0)


def speed_incentive(vx, cmd, active):
    v = ((torch.minimum(vx, cmd) - SPEED_FLOOR) / SPEED_SCALE).clamp(-2.0, 2.0)
    return torch.where(active, v, torch.zeros_like(v))


class S1Command(Arm12Command):
    def _fixed_dash_speed(self, ids, u):
        return fixed_speed(ids).to(u.dtype)


@dataclass(kw_only=True)
class S1CommandCfg(Arm12CommandCfg):
    def build(self, env):
        return S1Command(self, env)


def _reset_s1(env, env_ids, pose_range, velocity_range, **_):
    if not hasattr(env, "_xt_pure"):
        env._xt_pure = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        env._xt_force_dash = torch.zeros_like(env._xt_pure)
        env._xt_arm10_exam = torch.zeros_like(env._xt_pure)
        env._xt_flat_extension = torch.zeros_like(env._xt_pure)
    env._xt_pure[env_ids] = True          # unloaded, no background pushes
    env._xt_force_dash[env_ids] = True    # straight held dash at 6.5 / 7.0
    env._xt_arm10_exam[env_ids] = False
    env._xt_flat_extension[env_ids] = False
    east = env.scene.env_origins[env_ids, 0] < 0
    for mask, yaw in ((east, 0.0), (~east, math.pi)):
        ids = env_ids[mask]
        if ids.numel():
            pose = dict(pose_range, x=(0.0, 0.0), y=(0.0, 0.0), yaw=(yaw, yaw))
            reset_root_state_uniform(env, ids, pose_range=pose, velocity_range={})


def _speed_incentive(env):
    twist = env.command_manager.get_term("twist")
    vx = twist.robot.data.root_link_lin_vel_b[:, 0].nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
    return speed_incentive(vx, twist.command[:, 0], twist.is_dash_env & (twist.dash_time >= LAUNCH_S))


def arm12s1_env_cfg(play=False):
    cfg = arm12_env_cfg(play)
    if play:
        return cfg
    gen = cfg.scene.terrain.terrain_generator
    gen.sub_terrains = {"flat": replace(gen.sub_terrains["flat"], proportion=1.0)}
    gen.num_cols = 1
    old = cfg.commands["twist"]
    old.dash_terrains = ("flat",)
    old.dash_frac_by_terrain = {"flat": 1.0}
    old.terrain_speed_caps = {}
    cfg.commands["twist"] = S1CommandCfg(**vars(old))
    cfg.events["reset_base"].func = _reset_s1
    cfg.terminations["anchor_mask"] = TerminationTermCfg(func=_anchor_mask, params={"flat_col": 0})
    cfg.rewards.pop("forward_high_nose_down", None)
    cfg.rewards["speed_incentive"] = RewardTermCfg(func=_speed_incentive, weight=WEIGHT)
    return cfg


def arm12s1_runner_cfg():
    cfg = arm12_runner_cfg()
    cfg.experiment_name = "mjlab/dhav1w_phase4_arm12s1"
    cfg.max_iterations = 300
    a = cfg.algorithm
    a.anchor_lambda = a.anchor_lambda_end = 0.0
    a.anchor_mask_key = None
    return cfg
