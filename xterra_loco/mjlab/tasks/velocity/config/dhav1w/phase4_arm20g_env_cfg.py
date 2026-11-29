"""Arm 20g (24 Nov night, ChatGPT rounds 27-28): keep the wheel spacing near the standing pose.

The team lead: "don't bring the wheels closer together" (hard rule: no checkpoint below its parent's flat or obstacle wheel gap)
and "keep the wheel spacing near the normal standing position, not too wide, not too close". Arm 20f's launch imitation
cut the obstacle wheel-centre minimum 179.6 -> 154 mm (noisy E 18/18 -> 11/18) and is rejected.

Measured (collab/tools/wheel_spacing.py, wheel centres in the BASE frame): default pose fore-aft 537 mm (same side,
front-to-rear along base x), track 395 mm (left-to-right along base y, front and rear pairs). 20d @370 running on flat:
fore-aft median 537 (the stride swings it 258-785), track front 319 / rear 275 (-76 / -120 mm: the "tucked" look from
the front); obstacles: fore-aft median ~495 (-40), minimum 154-188.

From 20d @370 (launch imitation off), locomotion only (command active, not in the zero-command stand):
  A  -0.5 w_v  sum_sides clip((|mean_0.3s(fore-aft_s) - 0.537| - 0.060) / 0.040, 0, 3)^2   from update 0; the 0.3 s mean
               (~1.2 strides at 4.07 Hz) restarts when locomotion starts and is used once the window is full
  B  -1.0 w_v  sum_sides clip((d_safe - d3_s) / 0.03, 0, 3)^2, 3-D same-side centre distance, d_safe 0.28 m on flat
               tiles, 0.20 m elsewhere                                                     from update 0
  C  -0.35 w_v sum_pairs clip((|track_p - 0.395| - 0.050) / 0.040, 0, 3)^2, scaled to 0.15 w_v off flat-unloaded
                                                                                           from update 25
Anchors: standing BC, flat sprint anchor (unchanged mask) and a second masked anchor toward 20d @370 (own Adam, all 16
actions) on obstacle / uneven tiles and payload envs, launches included, standing excluded. 75 updates, lr 1e-5, freeze 5.
"""
import torch
from mjlab.managers import CurriculumTermCfg, TerminationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.utils.lab_api.math import quat_apply_inverse

from .phase4_arm20a_env_cfg import _acc, _standing, _wheel_ids, arm20d_env_cfg, arm20d_runner_cfg
from .phase4_arm20e_env_cfg import run_update

FA_REF, FA_FREE, FA_SCALE, FA_W = 0.537, 0.060, 0.040, 0.5
FA_WINDOW_S = 0.3
MIN_SCALE, MIN_W, SAFE_FLAT, SAFE_ROUGH = 0.03, 1.0, 0.28, 0.20
TR_REF, TR_FREE, TR_SCALE, TR_W, TR_W_ROUGH = 0.395, 0.050, 0.040, 0.35, 0.15
TRACK_FROM = 25
A20G_ITERS = 75


def fa_cost(fa):
    return ((((fa - FA_REF).abs() - FA_FREE) / FA_SCALE).clamp(0.0, 3.0).square()).sum(dim=-1)


def min_cost(d, safe):
    return (((safe[:, None] - d) / MIN_SCALE).clamp(0.0, 3.0).square()).sum(dim=-1)


def track_cost(b):
    return ((((b - TR_REF).abs() - TR_FREE) / TR_SCALE).clamp(0.0, 3.0).square()).sum(dim=-1)


def spacing_b(pos_w, base_pos, base_quat):
    """Wheel centres (WHEELS order FL, RL, FR, RR) -> base-frame fore-aft per side [L, R] and track per pair [F, R]."""
    n = pos_w.shape[0]
    rel = pos_w - base_pos[:, None, :]
    q = base_quat[:, None, :].expand(n, 4, 4).reshape(-1, 4)
    pb = quat_apply_inverse(q, rel.reshape(-1, 3)).view(n, 4, 3)
    fl, rl, fr, rr = pb[:, 0], pb[:, 1], pb[:, 2], pb[:, 3]
    fa = torch.stack((fl[:, 0] - rl[:, 0], fr[:, 0] - rr[:, 0]), dim=1)
    tr = torch.stack((fl[:, 1] - fr[:, 1], rl[:, 1] - rr[:, 1]), dim=1)
    return fa, tr


class RunningMean:
    """Per-env mean of the last ``window`` samples; restarts whenever ``on`` is False; ready once the window is full."""

    def __init__(self, num_envs, width, window, device):
        self.buf = torch.zeros(num_envs, int(window), int(width), device=device)
        self.count = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.window = int(window)

    def update(self, x, on):
        on = on.bool()
        idx = self.count % self.window
        rows = on.nonzero().flatten()
        self.buf[rows, idx[rows]] = x[rows]
        self.count = torch.where(on, self.count + 1, torch.zeros_like(self.count))
        return self.buf.mean(dim=1), self.count >= self.window


def _twist(env):
    return env.command_manager.get_term("twist")


def _flat_tile(env):
    tw = _twist(env)
    _, col = tw.current_tiles()
    return col == tw.flat_col


def _loaded(env):
    m = getattr(env, "_xt_loaded", None)
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device) if m is None else m


def _locomoting(env):
    cmd = _twist(env).command
    return (cmd[:, :3].abs().sum(dim=1) > 0.1) & ~_standing(env) & (env.episode_length_buf > 1)


def _spacing(env):
    robot = env.scene["robot"]
    pos = robot.data.geom_pos_w[:, _wheel_ids(env)]
    return pos, spacing_b(pos, robot.data.root_link_pos_w, robot.data.root_link_quat_w)


def _stat(env, key, mask, value):
    s = env.__dict__.setdefault("_xt_a20g_sum", {})
    a = s.get(key)
    if a is None:
        a = s[key] = torch.zeros(2, device=value.device)
    a += torch.stack((mask.sum().float(), torch.where(mask, value, torch.zeros_like(value)).sum()))


def _a20g_fore_aft(env):
    loco = _locomoting(env)
    _, (fa, _) = _spacing(env)
    rm = getattr(env, "_xt_a20g_rm", None)
    if rm is None:
        rm = env._xt_a20g_rm = RunningMean(env.num_envs, 2, round(FA_WINDOW_S / env.step_dt), env.device)
    mean, ready = rm.update(fa, loco)
    on = loco & ready
    cost = torch.where(on, fa_cost(mean), torch.zeros(env.num_envs, device=env.device))
    _acc(env, "fa", on, cost)
    flat_run = on & _flat_tile(env) & ~_loaded(env)
    _stat(env, "fa_mean_flat", flat_run, mean.mean(dim=1))
    _stat(env, "fa_mean_rough", on & ~_flat_tile(env), mean.mean(dim=1))
    return cost


def _a20g_min_gap(env):
    loco = _locomoting(env)
    pos, _ = _spacing(env)
    d = torch.stack(((pos[:, 0] - pos[:, 1]).norm(dim=1), (pos[:, 2] - pos[:, 3]).norm(dim=1)), dim=1)
    safe = torch.where(_flat_tile(env), torch.full_like(d[:, 0], SAFE_FLAT), torch.full_like(d[:, 0], SAFE_ROUGH))
    cost = torch.where(loco, min_cost(d, safe), torch.zeros(env.num_envs, device=env.device))
    _acc(env, "gmin", loco, cost)
    return cost


def _a20g_track(env):
    loco = _locomoting(env)
    _, (_, tr) = _spacing(env)
    flat_unl = _flat_tile(env) & ~_loaded(env)
    _stat(env, "track_front_flat", loco & flat_unl, tr[:, 0])
    _stat(env, "track_rear_flat", loco & flat_unl, tr[:, 1])
    if run_update(env) < TRACK_FROM:
        return torch.zeros(env.num_envs, device=env.device)
    scale = torch.where(flat_unl, torch.ones_like(tr[:, 0]), torch.full_like(tr[:, 0], TR_W_ROUGH / TR_W))
    cost = torch.where(loco, scale * track_cost(tr), torch.zeros(env.num_envs, device=env.device))
    _acc(env, "track", loco, cost)
    return cost


def _anchor2_mask_term(env):
    """extras["anchor2_mask"]: obstacle / uneven tiles and payload envs, launches included, standing excluded."""
    m = (~_flat_tile(env) | _loaded(env)) & ~_standing(env)
    env.extras["anchor2_mask"] = m
    return torch.zeros_like(m, dtype=torch.bool)


def _a20g_stats(env, env_ids):
    out = {"run_update": float(run_update(env)) if hasattr(env, "_xt_a20e_t0") else 0.0}
    for key, a in getattr(env, "_xt_a20g_sum", {}).items():
        n, total = (float(v) for v in a)
        if n > 0:
            out[f"{key}_mm"] = 1000.0 * total / n
        a.zero_()
    return out


def arm20g_env_cfg(play=False):
    cfg = arm20d_env_cfg(play)
    if play:
        return cfg
    w_v = abs(cfg.rewards["track_lin_vel_x"].weight)
    cfg.rewards["a20g_fore_aft"] = RewardTermCfg(func=_a20g_fore_aft, weight=-FA_W * w_v)
    cfg.rewards["a20g_min_gap"] = RewardTermCfg(func=_a20g_min_gap, weight=-MIN_W * w_v)
    cfg.rewards["a20g_track"] = RewardTermCfg(func=_a20g_track, weight=-TR_W * w_v)
    cfg.terminations["anchor2_mask"] = TerminationTermCfg(func=_anchor2_mask_term)
    cfg.curriculum["a20g_stats"] = CurriculumTermCfg(func=_a20g_stats)
    return cfg


def arm20g_runner_cfg():
    cfg = arm20d_runner_cfg()
    cfg.experiment_name = "mjlab/dhav1w_phase4_arm20g"
    cfg.max_iterations = A20G_ITERS
    cfg.algorithm.anchor2_mask_key = "anchor2_mask"
    cfg.algorithm.anchor2_learning_rate = 1e-5
    return cfg
