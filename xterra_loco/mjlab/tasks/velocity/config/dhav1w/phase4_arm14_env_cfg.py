"""Arm 14 (24 Nov; ChatGPT GPT-6.2 round 4b in the browser + Claude): mid-command gait regulation.

Why: arm 13 (top-speed push recovery) failed: eval 76 -> 68 -> 72, group D 16 -> 8 -> 16. Claude's trace of the eval's half-speed
push (command 3.0 m/s): lateral velocity and heading recover exactly as in the parent; the failure is a FORWARD OVERSHOOT - after the
push the robot settles at 3.24-3.27 m/s (parent 3.15-3.18), outside the 0.20 m/s band. The push knocks it from the wheel-rolling gait
(wheel limit 3.07 m/s) into the leg-assisted gait, which runs faster; the same mid-command overshoot as before (+0.5 to +0.9 m/s at
commands 4.0-5.5). So: teach the robot to hold mid commands, not "recover harder".

From arm 12 @50 (full resume; the current best candidate, 76/93). Two unloaded, unanchored flat cohorts, 18.75 % of flat each
(7.5 % of all envs), straight held commands: 40 % exactly 3.0 m/s, 30 % U(2.5, 3.5), 30 % U(3.5, 5.5):
- clean: no disturbance;
- disturbed: single lateral pushes 150-250 N x 0.1 s, balanced sides, random timing after 3 s (arm 13's push event, stage 0).
One new term on both cohorts, from 3 s after reset, no achieved-speed gating:
    r = -0.35 x clip(max(0, vx - v_cmd - 0.05) / 0.25, 0, 4)        (w_v = 1.0)
Arm 13's recovery and ripple terms are NOT carried over. Gates at 25 / 50 / 75 / 100 (ChatGPT round 4b): half-speed pushes 6/6,
post-push speed at 3 m/s in 2.90-3.10, mid-command error -25 %, D >= 16/23, eval >= 76/93, 100 m <= 17.8 s, cruise >= 6.15.
Stop: roll back at 25 on a half-speed push or sprint regression; futility at 50 (< 10 % better); hard limit 100 updates.
"""

from dataclasses import dataclass

import torch
from mjlab.managers import CurriculumTermCfg, EventTermCfg, RewardTermCfg, TerminationTermCfg

from .phase4_arm10_env_cfg import LAUNCH_S
from .phase4_arm12_env_cfg import Arm12Command, Arm12CommandCfg, arm12_env_cfg, arm12_runner_cfg
from .phase4_arm13_env_cfg import _anchor_mask13, _CohortPush, _push_stats, _reset_arm13

PUSH_SHARE = CLEAN_SHARE = 0.1875 / 0.45
WEIGHT = -0.35


def overshoot_cost(vx, cmd, active):
    c = ((vx - cmd - 0.05).clamp_min(0.0) / 0.25).clamp(0.0, 4.0)
    return torch.where(active, c, torch.zeros_like(c))


def mid_commands(n, device):
    u = torch.rand(n, device=device)
    low = 2.5 + torch.rand(n, device=device)
    high = 3.5 + 2.0 * torch.rand(n, device=device)
    return torch.where(u < 0.4, torch.full_like(u, 3.0), torch.where(u < 0.7, low, high))


class Arm14Command(Arm12Command):
    def _fixed_dash_speed(self, ids, u):
        base = super()._fixed_dash_speed(ids, u)
        cohort = getattr(self._env, "_xt_push_cohort", None)
        if cohort is None:
            return base
        mine = cohort[ids] | self._env._xt_ripple_cohort[ids]
        return torch.where(mine, mid_commands(ids.numel(), base.device).to(base.dtype), base)


@dataclass(kw_only=True)
class Arm14CommandCfg(Arm12CommandCfg):
    def build(self, env):
        return Arm14Command(self, env)


class _Arm14Push(_CohortPush):
    fixed_stage = 0


def _reset_arm14(env, env_ids, pose_range, velocity_range, flat_extension_frac=0.0):
    _reset_arm13(env, env_ids, pose_range, velocity_range, flat_extension_frac=flat_extension_frac,
                 push_share=PUSH_SHARE, ripple_share=CLEAN_SHARE)


def _overshoot(env):
    twist = env.command_manager.get_term("twist")
    vx = twist.robot.data.root_link_lin_vel_b[:, 0].nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
    cohort = getattr(env, "_xt_push_cohort", None)
    if cohort is None:
        return torch.zeros_like(vx)
    active = (cohort | env._xt_ripple_cohort) & twist.is_dash_env & (twist.dash_time >= LAUNCH_S)
    return overshoot_cost(vx, twist.command[:, 0], active)


def arm14_env_cfg(play=False):
    cfg = arm12_env_cfg(play)
    if play:
        return cfg
    cfg.events["reset_base"].func = _reset_arm14
    asset = cfg.events["push_force"].params["asset_cfg"]
    cfg.events["cohort_push"] = EventTermCfg(func=_Arm14Push, mode="step", params={"asset_cfg": asset})
    cfg.commands["twist"] = Arm14CommandCfg(**vars(cfg.commands["twist"]))
    flat_col = cfg.terminations["anchor_mask"].params["flat_col"]
    cfg.terminations["anchor_mask"] = TerminationTermCfg(func=_anchor_mask13, params={"flat_col": flat_col})
    cfg.rewards["overshoot"] = RewardTermCfg(func=_overshoot, weight=WEIGHT)
    cfg.curriculum["arm14_push"] = CurriculumTermCfg(func=_push_stats)
    return cfg


def arm14_runner_cfg():
    cfg = arm12_runner_cfg()
    cfg.experiment_name = "mjlab/dhav1w_phase4_arm14"
    cfg.max_iterations = 100
    cfg.save_interval = 25
    return cfg
