"""Arm 20e (24 Nov evening, ChatGPT round 24): fix the launch nose dip first, then the launch and cruise leg tuck.

The team lead, watching the 20d @370 videos: "the starting nose dive, the robot fixes it by tucking its legs in". On the evaluator
(collab/tools/launch_timeline.py) the nose dips to +12 deg 0.8-1.3 s after the command (pitch = asin(-R[2,0]), + = nose
down) while the front thighs swing back to +0.54 rad past default; vx stalls at ~3.0 m/s through the dip; 67-93 % of the
front-thigh samples above +0.40 rad lie in the first 2.5 s. Cruise: front thigh p95 +0.40, same-side wheel gap 251-259 mm.

Training clock fix: ``twist.dash_time`` counts from the episode start, so in the Arm 20a stand episodes the sprint anchor
(dash_time >= 3 s) covered most or all of the launch and the launch ``nose_down`` branch fired while still standing. Here
every window is measured from command onset: since = min(dash_time, t - stand).

Unloaded fast flat sprints only (w_v = 1), three stages counted in this run's PPO updates (freeze included):
  0-25   dip           -1.0 clip((pitch_deg - 4) / 5, 0, 2)^2 in the launch (0 <= since < 3 s); replaces nose_down there
  25-    launch thigh  -0.5 sum_FL,FR clip((dq - 0.35) / 0.15, 0, 2)^2 in the launch
  50-    cruise thigh  -1.0 sum_FL,FR clip((dq - 0.25) / 0.15, 0, 2)^2 and wheel gap -0.4 sum_sides
         clip((0.30 - d) / 0.04, 0, 2)^2 in the cruise (since >= 3 s); sprint anchor weight 0 on FL / FR thigh + calf
Rear legs, stance_retraction and the standing imitation of Arm 20d are unchanged. Parent 20d @370, 100 updates.
"""
import torch
from mjlab.managers import CurriculumTermCfg, TerminationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg

from .phase4_arm10_env_cfg import _anchor_mask, _pitch_cost
from .phase4_arm20a_env_cfg import (STEPS_PER_UPDATE, _acc, _fast_flat_unloaded, _thigh_ids, _wheel_ids,
                                    arm20d_env_cfg, arm20d_runner_cfg)

LAUNCH_WIN_S = 3.0
DIP_FREE_DEG, DIP_SCALE_DEG, DIP_W = 4.0, 5.0, 1.0
THIGH_SCALE = 0.15
LAUNCH_THIGH_LIM, LAUNCH_THIGH_W, LAUNCH_THIGH_FROM = 0.35, 0.5, 25
CRUISE_THIGH_LIM, CRUISE_THIGH_W = 0.25, 1.0
GAP_MIN, GAP_SCALE, GAP_W = 0.30, 0.04, 0.4
CRUISE_FROM = 50
ANCHOR_WEIGHTS_20E = tuple(0.0 if i in (1, 2, 5, 6) else 1.0 for i in range(16))   # FL / FR thigh + calf (deploy order)
A20E_ITERS = 100


def since_onset(dash_time, t, stand):
    """Seconds since the sprint command arrived; negative while still standing. A dash drawn later in the episode resets
    dash_time below t - stand, so the minimum covers both."""
    return torch.minimum(dash_time, t - stand)


def dip_cost(pitch):
    return ((torch.rad2deg(pitch) - DIP_FREE_DEG) / DIP_SCALE_DEG).clamp(0.0, 2.0).square()


def excess_cost(dq, lim, scale=THIGH_SCALE):
    return ((dq - lim) / scale).clamp(0.0, 2.0).square().sum(dim=-1)


def gap_cost(d):
    return ((GAP_MIN - d) / GAP_SCALE).clamp(0.0, 2.0).square()


def run_update(env):
    """PPO updates of THIS run so far (a full resume restores the step counter, so count from the first call)."""
    if not hasattr(env, "_xt_a20e_t0"):
        env._xt_a20e_t0 = int(env.common_step_counter)
    return (int(env.common_step_counter) - env._xt_a20e_t0) // STEPS_PER_UPDATE


def _since(env):
    twist = env.command_manager.get_term("twist")
    t = env.episode_length_buf.float() * env.step_dt
    stand = getattr(env, "_xt_a20a_stand", None)
    if stand is None:
        stand = torch.zeros_like(t)
    return since_onset(twist.dash_time, t, stand)


def _windows(env):
    s = _since(env)
    m = _fast_flat_unloaded(env)
    return m & (s >= 0.0) & (s < LAUNCH_WIN_S), m & (s >= LAUNCH_WIN_S), m & (s < LAUNCH_WIN_S)


def _pitch(env):
    return torch.asin(env.scene["robot"].data.projected_gravity_b[:, 0].clamp(-1.0, 1.0))


def _a20e_dip(env):
    launch, _, _ = _windows(env)
    p = _pitch(env)
    pmax = getattr(env, "_xt_a20e_pmax", None)
    if pmax is None:
        pmax = env._xt_a20e_pmax = torch.full((env.num_envs,), -90.0, device=p.device)
    pmax.copy_(torch.where(launch, torch.maximum(pmax, torch.rad2deg(p)), pmax))
    cost = torch.where(launch, dip_cost(p), torch.zeros_like(p))
    _acc(env, "dip", launch, cost)
    return cost


def _a20e_nose_down(env):
    """The lineage's nose_down everywhere except this cohort before cruise (the dip term owns the launch there)."""
    _, _, pre = _windows(env)
    base = _pitch_cost(env)
    return torch.where(pre, torch.zeros_like(base), base)


def _front_dq(env):
    data = env.scene["robot"].data
    ids = _thigh_ids(env)
    return data.joint_pos[:, ids] - data.default_joint_pos[:, ids]


def _a20e_launch_thigh(env):
    launch, _, _ = _windows(env)
    if run_update(env) < LAUNCH_THIGH_FROM:
        return torch.zeros(env.num_envs, device=env.device)
    cost = torch.where(launch, excess_cost(_front_dq(env), LAUNCH_THIGH_LIM), torch.zeros(env.num_envs, device=env.device))
    _acc(env, "lthigh", launch, cost)
    return cost


def _a20e_cruise_thigh(env):
    _, cruise, _ = _windows(env)
    if run_update(env) < CRUISE_FROM:
        return torch.zeros(env.num_envs, device=env.device)
    cost = torch.where(cruise, excess_cost(_front_dq(env), CRUISE_THIGH_LIM), torch.zeros(env.num_envs, device=env.device))
    _acc(env, "cthigh", cruise, cost)
    return cost


def _a20e_gap(env):
    _, cruise, _ = _windows(env)
    if run_update(env) < CRUISE_FROM:
        return torch.zeros(env.num_envs, device=env.device)
    pos = env.scene["robot"].data.geom_pos_w[:, _wheel_ids(env)]
    left = (pos[:, 0] - pos[:, 1]).norm(dim=1)
    right = (pos[:, 2] - pos[:, 3]).norm(dim=1)
    cost = torch.where(cruise, gap_cost(left) + gap_cost(right), torch.zeros_like(left))
    _acc(env, "gap", cruise, cost)
    return cost


def _a20e_anchor_mask(env, flat_col):
    """The lineage's sprint anchor mask, but never in the first 3 s after the command (stand episodes included)."""
    out = _anchor_mask(env, flat_col)
    env.extras["anchor_mask"] = env.extras["anchor_mask"] & (_since(env) >= LAUNCH_WIN_S)
    return out


def _a20e_stats(env, env_ids):
    out = {"run_update": float(run_update(env)) if hasattr(env, "_xt_a20e_t0") else 0.0}
    for key, a in getattr(env, "_xt_a20a_acc", {}).items():
        if key not in ("dip", "lthigh", "cthigh", "gap"):
            continue
        masked, on, cost = (float(v) for v in a)
        if masked > 0:
            out[f"{key}_active_frac"] = on / masked
            out[f"{key}_cost_when_active"] = cost / max(on, 1.0)
        a.zero_()
    pmax = getattr(env, "_xt_a20e_pmax", None)
    if pmax is not None and env.common_step_counter > 0:
        vals = pmax[env_ids]
        sel = vals[vals > -45.0]
        w = env.__dict__.setdefault("_xt_a20e_win", [])
        if sel.numel():
            w.extend(sel.tolist())
            del w[:-200]
        pmax[env_ids] = -90.0
        if w:
            out["launch_pitch_peak_deg"] = sum(w) / len(w)
    return out


def arm20e_env_cfg(play=False):
    cfg = arm20d_env_cfg(play)
    if play:
        return cfg
    w_v = abs(cfg.rewards["track_lin_vel_x"].weight)
    cfg.rewards["nose_down"] = RewardTermCfg(func=_a20e_nose_down, weight=cfg.rewards["nose_down"].weight)
    cfg.rewards["a20e_dip"] = RewardTermCfg(func=_a20e_dip, weight=-DIP_W * w_v)
    cfg.rewards["a20e_launch_thigh"] = RewardTermCfg(func=_a20e_launch_thigh, weight=-LAUNCH_THIGH_W * w_v)
    cfg.rewards["a20e_cruise_thigh"] = RewardTermCfg(func=_a20e_cruise_thigh, weight=-CRUISE_THIGH_W * w_v)
    cfg.rewards["a20e_gap"] = RewardTermCfg(func=_a20e_gap, weight=-GAP_W * w_v)
    flat_col = cfg.terminations["anchor_mask"].params["flat_col"]
    cfg.terminations["anchor_mask"] = TerminationTermCfg(func=_a20e_anchor_mask, params={"flat_col": flat_col})
    cfg.curriculum["a20e_stats"] = CurriculumTermCfg(func=_a20e_stats)
    return cfg


def arm20e_runner_cfg():
    cfg = arm20d_runner_cfg()
    cfg.experiment_name = "mjlab/dhav1w_phase4_arm20e"
    cfg.max_iterations = A20E_ITERS
    cfg.algorithm.anchor_action_weights = ANCHOR_WEIGHTS_20E
    cfg.algorithm.anchor_weights_from_update = CRUISE_FROM
    return cfg
