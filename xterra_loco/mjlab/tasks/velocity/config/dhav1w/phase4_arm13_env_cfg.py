"""Arm 13 (24 Nov; agreed by Claude and ChatGPT GPT-6.2 in the browser, "RL locomotion planning", rounds 1-3):
arm 12 @50 (best eval 76/93, D 16/23) + push recovery at top speed, the eval's group D, which every model fails.

The D rule (team eval): after a 250 N x 0.1 s push at max speed, the planar velocity error must stay within
max(0.20, 1.5 x pre-push error) for 0.5 s, starting within 4 s. Two mechanisms (Claude's traces): side pushes cost a real
0.3-0.45 m/s for 7-9 s; back pushes recover in 3-4 s but the flying trot's speed ripple leaves the ~0.23 m/s band even
undisturbed (only 24-85 % of the time inside). So two unloaded, unanchored flat cohorts (commands U(5.5, 6.5), straight):
- push cohort (~25 % of flat): lateral pushes after cruise (>= 3 s); recovery cost -0.5 x clip((e - 0.20) / 0.20, 0, 2) in the
  0.1-4.0 s window after each onset, with a FIXED 0.20 m/s band (the policy cannot widen the band by raising its pre-push
  error). Stages (50 updates each): 0-1 single pushes, half 150-200 N, half 200-250 N; 2+ 250 N, single or triple
  (alternating sides, 4.1-5.0 s apart, as max_three).
- cruise cohort (~12.5 % of flat): from stage 1 (update 50), cost -0.15 x clip((E_0.5 - 0.20) / 0.20, 0, 2) where E_0.5 is the
  largest planar error over the last 0.5 s, from 3 s after launch, no disturbance: targets the 0.5 s dwell directly.
Both are excluded from the sprint anchor (their actions must be free to change). w_v (track_lin_vel_x weight) = 1.0.
"""

import math
from dataclasses import replace

import torch
from mjlab.envs.mdp.events import reset_root_state_uniform
from mjlab.managers import CurriculumTermCfg, EventTermCfg, RewardTermCfg, TerminationTermCfg
from mjlab.managers.manager_base import ManagerTermBase

from .phase4_arm10_env_cfg import LAUNCH_S, _anchor_mask, _reset_arm10
from .phase4_arm12_env_cfg import arm12_env_cfg, arm12_runner_cfg

UPDATE_STEPS = 48
STAGE_STEPS = 50 * UPDATE_STEPS
BAND = 0.20
POLICY_DT = 0.02
DWELL_STEPS = round(0.5 / POLICY_DT)
WINDOW_S = (0.1, 4.0)
# Shares of the flat resets that are neither the protected sprint nor the exam (~45 % of flat): 25 % / 12.5 % of all flat.
PUSH_SHARE, RIPPLE_SHARE = 0.25 / 0.45, 0.125 / 0.45
RECOVERY_WEIGHT, RIPPLE_WEIGHT = -0.5, -0.15


def stage_of(step: int) -> int:
    return min(int(step) // STAGE_STEPS, 2)


def run_stage(env) -> int:
    """Stage of THIS run: a full resume restores the env step counter (arm 12 @50 -> 2400), so count from the first call."""
    if not hasattr(env, "_xt_arm13_t0"):
        env._xt_arm13_t0 = int(env.common_step_counter)
    return stage_of(int(env.common_step_counter) - env._xt_arm13_t0)


def recovery_cost(err, in_window):
    return torch.where(in_window, ((err - BAND) / BAND).clamp(0.0, 2.0), torch.zeros_like(err))


def ripple_cost(buf, active):
    return torch.where(active, ((buf.amax(dim=1) - BAND) / BAND).clamp(0.0, 2.0), torch.zeros(buf.shape[0], device=buf.device))


def draw_pushes(n, stage, device):
    if stage < 2:
        u, v = torch.rand(n, device=device), torch.rand(n, device=device)
        mag = torch.where(u < 0.5, 150.0 + 50.0 * v, 200.0 + 50.0 * v)
        return mag, torch.ones(n, dtype=torch.long, device=device)
    count = torch.where(torch.rand(n, device=device) < 0.5, 1, 3).long()
    return torch.full((n,), 250.0, device=device), count


def assign_cohorts(flat, protected, push_share=None, ripple_share=None):
    push_share = PUSH_SHARE if push_share is None else push_share
    ripple_share = RIPPLE_SHARE if ripple_share is None else ripple_share
    free = flat & ~protected
    u = torch.rand(flat.shape, device=flat.device)
    push = free & (u < push_share)
    ripple = free & ~push & (u < push_share + ripple_share)
    return push, ripple


def exclude_cohorts_from_anchor(env):
    m = env.extras.get("anchor_mask")
    if m is not None:
        env.extras["anchor_mask"] = m & ~(env._xt_push_cohort | env._xt_ripple_cohort)


def _planar_error(env):
    twist = env.command_manager.get_term("twist")
    v = twist.robot.data.root_link_lin_vel_b[:, :2]
    return (v - twist.command[:, :2]).norm(dim=1).nan_to_num(nan=10.0, posinf=10.0, neginf=10.0)


def _reset_arm13(env, env_ids, pose_range, velocity_range, flat_extension_frac=0.0, push_share=None, ripple_share=None):
    _reset_arm10(env, env_ids, pose_range, velocity_range, flat_extension_frac=flat_extension_frac)
    if not hasattr(env, "_xt_push_cohort"):
        env._xt_push_cohort = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        env._xt_ripple_cohort = torch.zeros_like(env._xt_push_cohort)
    flat = env.scene.terrain.terrain_types[env_ids] == env.cfg.commands["twist"].dash_terrains.index("flat")
    push, ripple = assign_cohorts(flat, env._xt_pure[env_ids], push_share, ripple_share)
    env._xt_push_cohort[env_ids] = push
    env._xt_ripple_cohort[env_ids] = ripple
    chosen = push | ripple
    ids = env_ids[chosen]
    if not ids.numel():
        return
    # Unloaded and free of background pushes (payload / push events skip _xt_pure), a straight fixed dash.
    env._xt_pure[ids] = True
    env._xt_force_dash[ids] = True
    env._xt_arm10_exam[ids] = False
    if hasattr(env, "_xt_flat_extension"):
        env._xt_flat_extension[ids] = False
    east = env.scene.env_origins[ids, 0] < 0
    for mask, yaw in ((east, 0.0), (~east, math.pi)):
        sub = ids[mask]
        if sub.numel():
            pose = dict(pose_range, x=(0.0, 0.0), y=(0.0, 0.0), yaw=(yaw, yaw))
            reset_root_state_uniform(env, sub, pose_range=pose, velocity_range={})


class _CohortPush:
    """Lateral pushes for the push cohort, on the dash clock (episodes are detected by the dash timer restarting)."""

    fixed_stage = None  # arm 14: always stage 0 (single 150-250 N pushes)

    def __init__(self, cfg, env):
        self._asset = env.scene[cfg.params["asset_cfg"].name]
        self._body_ids = cfg.params["asset_cfg"].body_ids
        self._num_bodies = len(self._body_ids) if isinstance(self._body_ids, list) else self._asset.num_bodies
        n, dev = env.num_envs, env.device
        self._dt = env.step_dt
        self._ticks = round(0.1 / self._dt)
        z = lambda dtype=torch.float32: torch.zeros(n, dtype=dtype, device=dev)  # noqa: E731
        self.last_t, self.next_t, self.onset_t, self.mag = z(), z(), z(), z()
        self.done, self.planned, self.active = z(torch.long), z(torch.long), z(torch.long)
        self.side = torch.ones(n, device=dev)
        self.streak, self.closed = z(torch.long), z(torch.bool)
        self.success = z(torch.bool)
        self.first = z(torch.bool) | True
        env._xt_push_window = z(torch.bool)
        env._xt_push_stats = {"windows": 0.0, "dwell_ok": 0.0}

    def __call__(self, env, env_ids, asset_cfg):
        del env_ids, asset_cfg
        cohort = getattr(env, "_xt_push_cohort", None)
        if cohort is None:
            return
        twist = env.command_manager.get_term("twist")
        t = twist.dash_time
        dev = t.device
        new = cohort & (self.first | (t < self.last_t - 1e-6))
        if new.any():
            ids = new.nonzero().squeeze(1)
            stage = self.fixed_stage if self.fixed_stage is not None else run_stage(env)
            mag, count = draw_pushes(ids.numel(), stage, dev)
            self.mag[ids], self.planned[ids] = mag, count
            self.done[ids] = 0
            self.active[ids] = 0
            self.side[ids] = torch.where(torch.rand(ids.numel(), device=dev) < 0.5, 1.0, -1.0)
            self.next_t[ids] = LAUNCH_S + 2.0 * torch.rand(ids.numel(), device=dev)
            self.closed[ids] = True
        self.first[:] = False

        fire = cohort & (self.active == 0) & (self.done < self.planned) & (t >= self.next_t)
        if fire.any():
            ids = fire.nonzero().squeeze(1)
            self.side[ids] = torch.where(self.done[ids] > 0, -self.side[ids], self.side[ids])
            self.onset_t[ids] = t[ids]
            self.done[ids] += 1
            self.active[ids] = self._ticks
            self.next_t[ids] = t[ids] + 4.1 + 0.9 * torch.rand(ids.numel(), device=dev)
            self.streak[ids] = 0
            self.success[ids] = False
            self.closed[ids] = False

        ids = cohort.nonzero().squeeze(1)
        if ids.numel():
            yaw = self._asset.data.heading_w[ids] + self.side[ids] * (math.pi / 2)
            on = (self.active[ids] > 0).float() * self.mag[ids]
            forces = torch.zeros((ids.numel(), self._num_bodies, 3), device=dev)
            forces[:, :, 0] = (on * torch.cos(yaw)).unsqueeze(1)
            forces[:, :, 1] = (on * torch.sin(yaw)).unsqueeze(1)
            self._asset.write_external_wrench_to_sim(forces, torch.zeros_like(forces), env_ids=ids, body_ids=self._body_ids)
        self.active = (self.active - 1).clamp_min(0)

        since = t - self.onset_t
        window = cohort & (self.done > 0) & (since >= WINDOW_S[0]) & (since <= WINDOW_S[1])
        env._xt_push_window = window
        inband = window & (_planar_error(env) <= BAND)
        self.streak = torch.where(inband, self.streak + 1, torch.zeros_like(self.streak))
        self.success |= window & (self.streak >= DWELL_STEPS)
        ended = cohort & (self.done > 0) & ~self.closed & (since > WINDOW_S[1])
        if ended.any():
            env._xt_push_stats["windows"] += float(ended.sum())
            env._xt_push_stats["dwell_ok"] += float((ended & self.success).sum())
            self.closed |= ended
        self.last_t = t.clone()


def _push_recovery(env):
    window = getattr(env, "_xt_push_window", None)
    err = _planar_error(env)
    if window is None:
        return torch.zeros_like(err)
    return recovery_cost(err, window)


class _CruiseRipple(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(env)
        self.buf = torch.zeros((env.num_envs, DWELL_STEPS), device=env.device)

    def __call__(self, env):
        err = _planar_error(env)
        self.buf = torch.cat((self.buf[:, 1:], err[:, None]), dim=1)
        cohort = getattr(env, "_xt_ripple_cohort", None)
        if cohort is None or run_stage(env) < 1:
            return torch.zeros_like(err)
        twist = env.command_manager.get_term("twist")
        active = cohort & twist.is_dash_env & (twist.dash_time >= LAUNCH_S)
        return ripple_cost(self.buf, active)


def _anchor_mask13(env, flat_col):
    out = _anchor_mask(env, flat_col)
    if hasattr(env, "_xt_push_cohort"):
        exclude_cohorts_from_anchor(env)
    return out


def _push_stats(env, env_ids):
    s = getattr(env, "_xt_push_stats", None)
    if not s or s["windows"] <= 0:
        return {}
    return {"push_windows": s["windows"], "dwell_success_frac": s["dwell_ok"] / s["windows"]}


def arm13_env_cfg(play=False):
    cfg = arm12_env_cfg(play)
    if play:
        return cfg
    cfg.events["reset_base"].func = _reset_arm13
    asset = cfg.events["push_force"].params["asset_cfg"]
    cfg.events["cohort_push"] = EventTermCfg(func=_CohortPush, mode="step", params={"asset_cfg": asset})
    flat_col = cfg.terminations["anchor_mask"].params["flat_col"]
    cfg.terminations["anchor_mask"] = TerminationTermCfg(func=_anchor_mask13, params={"flat_col": flat_col})
    cfg.rewards["push_recovery"] = RewardTermCfg(func=_push_recovery, weight=RECOVERY_WEIGHT)
    cfg.rewards["cruise_ripple"] = RewardTermCfg(func=_CruiseRipple, weight=RIPPLE_WEIGHT)
    cfg.curriculum["arm13_push"] = CurriculumTermCfg(func=_push_stats)
    return cfg


def arm13_runner_cfg():
    cfg = arm12_runner_cfg()
    cfg.experiment_name = "mjlab/dhav1w_phase4_arm13"
    cfg.max_iterations = 150  # with --resume_from arm 12 @50: labels 51-200
    return cfg
