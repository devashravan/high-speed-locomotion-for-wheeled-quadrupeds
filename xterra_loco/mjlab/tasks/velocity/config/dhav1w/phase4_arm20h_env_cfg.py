"""Arm 20h (24 Nov night, design review; the team lead: "launch it"): short-window launch imitation of a teammate's Robust3 with
flat-only wheel-spacing guards and full obstacle / payload anchoring, from 20d @370 (the last policy with noisy E 18/18).

Evaluator handover S12 (Robust3 drives to 1.2 s after the command, then 20d @370): nose dip 6.4 / 5.0 deg (official /
noisy) against 11.9 / 11.2, launch thigh p95 0.40 / 0.40 against 0.54 / 0.52, 100 m 17.68 / 17.58 against 17.66 / 17.58.
Arm 20f (2.5 s window) cut obstacle wheel spacing; arm 20g (spacing rewards on all terrains + obstacle anchor) still
regressed noisy E (16, 15, 12 of 18). Here the new spacing terms act on unloaded flat sprints only, never standing:
  launch BC   all 16 actions toward Robust3, m(t) = 1 to 0.9 s after the command, linear to 0 at 1.2 s
  fore-aft    -0.5 w_v  band +-60 mm around 537 mm on the 0.3 s mean          (Arm 20g term A)
  min gap     -1.0 w_v  3-D same-side wheel-centre distance below 0.28 m      (Arm 20g term B)
  anchors     standing BC; sprint anchor from 3 s after the command (onset clock, Arm 20e); obstacle / payload anchor
              toward @370 with own Adam, deviation logged per category: 1 obstacle tile < 3 s after the command,
              2 obstacle tile later, 3 loaded, 4 rough / uneven tiles (design review: coverage alone did not protect 20g)
No lateral-track term. 50 updates in the config; the first commitment is 15 (command line), then design review decides.
"""
import torch
from mjlab.managers import TerminationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg

from .phase4_arm20a_env_cfg import _acc, _fast_flat_unloaded, _standing, arm20d_env_cfg, arm20d_runner_cfg
from .phase4_arm20e_env_cfg import _a20e_anchor_mask, _since
from .phase4_arm20f_env_cfg import TEACHER_HISTORY, TEACHER_JIT
from .phase4_arm20g_env_cfg import FA_W, FA_WINDOW_S, MIN_W, SAFE_FLAT, RunningMean, _loaded, _spacing, fa_cost, min_cost

FULL_S, END_S = 0.9, 1.2
OBSTACLE_COL, FLAT_COL = 0, 1          # twist.cfg.dash_terrains = ("obstacles", "flat", "random_rough", "a15_uneven")
A20H_ITERS = 50


def launch_weight_short(s):
    w = ((END_S - s) / (END_S - FULL_S)).clamp(0.0, 1.0)
    return torch.where(s >= 0.0, w, torch.zeros_like(s))


def _a20h_launch_w(env):
    s = _since(env)
    w = torch.where(_fast_flat_unloaded(env), launch_weight_short(s), torch.zeros_like(s))
    env.extras["launch_w"] = w
    return torch.zeros_like(w, dtype=torch.bool)


def _sprint_mask(env):
    """Unloaded fast flat sprints after the command (not standing), past the first policy step of the episode."""
    return _fast_flat_unloaded(env) & ~_standing(env) & (_since(env) >= 0.0) & (env.episode_length_buf > 1)


def _a20h_fore_aft(env):
    on = _sprint_mask(env)
    _, (fa, _) = _spacing(env)
    rm = getattr(env, "_xt_a20h_rm", None)
    if rm is None:
        rm = env._xt_a20h_rm = RunningMean(env.num_envs, 2, round(FA_WINDOW_S / env.step_dt), env.device)
    mean, ready = rm.update(fa, on)
    act = on & ready
    cost = torch.where(act, fa_cost(mean), torch.zeros(env.num_envs, device=env.device))
    _acc(env, "fa", act, cost)
    return cost


def _a20h_min_gap(env):
    on = _sprint_mask(env)
    pos, _ = _spacing(env)
    d = torch.stack(((pos[:, 0] - pos[:, 1]).norm(dim=1), (pos[:, 2] - pos[:, 3]).norm(dim=1)), dim=1)
    cost = torch.where(on, min_cost(d, torch.full_like(d[:, 0], SAFE_FLAT)), torch.zeros(env.num_envs, device=env.device))
    _acc(env, "gmin", on, cost)
    return cost


def _tile_col(env):
    _, col = env.command_manager.get_term("twist").current_tiles()
    return col


def _a20h_anchor2(env):
    """extras["anchor2_mask"] = obstacle / rough tiles or loaded, not standing; extras["anchor2_cat"] = category id."""
    col = _tile_col(env)
    loaded = _loaded(env)
    m = ((col != FLAT_COL) | loaded) & ~_standing(env)
    s = _since(env)
    cat = torch.full_like(col, 4)
    cat = torch.where(col == OBSTACLE_COL, torch.where(s < 3.0, torch.ones_like(col), torch.full_like(col, 2)), cat)
    cat = torch.where(loaded, torch.full_like(col, 3), cat)
    env.extras["anchor2_mask"] = m
    env.extras["anchor2_cat"] = torch.where(m, cat, torch.zeros_like(cat))
    return torch.zeros_like(m, dtype=torch.bool)


def arm20h_env_cfg(play=False):
    cfg = arm20d_env_cfg(play)
    if play:
        return cfg
    w_v = abs(cfg.rewards["track_lin_vel_x"].weight)
    cfg.rewards["a20h_fore_aft"] = RewardTermCfg(func=_a20h_fore_aft, weight=-FA_W * w_v)
    cfg.rewards["a20h_min_gap"] = RewardTermCfg(func=_a20h_min_gap, weight=-MIN_W * w_v)
    flat_col = cfg.terminations["anchor_mask"].params["flat_col"]
    assert flat_col == FLAT_COL, flat_col
    cfg.terminations["anchor_mask"] = TerminationTermCfg(func=_a20e_anchor_mask, params={"flat_col": flat_col})
    cfg.terminations["launch_w"] = TerminationTermCfg(func=_a20h_launch_w)
    cfg.terminations["anchor2_mask"] = TerminationTermCfg(func=_a20h_anchor2)
    return cfg


def arm20h_runner_cfg():
    cfg = arm20d_runner_cfg()
    cfg.experiment_name = "mjlab/dhav1w_phase4_arm20h"
    cfg.max_iterations = A20H_ITERS
    a = cfg.algorithm
    a.launch_bc_weight_key = "launch_w"
    a.launch_bc_teacher = TEACHER_JIT
    a.launch_bc_learning_rate = 1e-5
    a.launch_bc_term_dims = (3, 3, 3, 16, 16, 16, 3)
    a.launch_bc_teacher_history = TEACHER_HISTORY
    a.launch_bc_obs_group = "actor"
    a.anchor2_mask_key = "anchor2_mask"
    a.anchor2_learning_rate = 1e-5
    a.anchor2_cat_key = "anchor2_cat"
    return cfg
