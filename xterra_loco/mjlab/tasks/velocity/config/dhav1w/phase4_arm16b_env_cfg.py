"""Arm 16b (24 Nov, ChatGPT rounds 10 / 10b): same-side front-rear wheel clearance margin.

Twice, loaded training (15b @298, arm 16 @275) ate the few millimetres of same-side wheel margin the policy had on 10 cm
obstacles: bars / steps then fail on every seed by FL|RL or FR|RR wheel brushes (0.5-10 mm). The evaluator fails a run on ANY
robot-robot contact (teammate A's scripts/_contacts.py: every physics step; wheel geom margin 0), so the contact threshold g_c = 0.
Training only penalised actual contact (limb_contact), which never fires at +3-6 mm, so nothing protected the margin.

Cost per side s in {left, right}: clip((G_SAFE - g_s) / 0.01, 0, 3)^2, G_SAFE = g_c + 5 mm, weight -0.5 w_v, every env, every
step; g_s = signed wheel-surface clearance. Cylinder approximation (r 86 mm, half-width 27 mm): c = centre difference,
a = mean axis, s = |c.a|, p = |c - (c.a) a|; g = p - 2r when the rims overlap axially (s < 2h), else
hypot((p - 2r)+, s - 2h) - r sin(tilt). Checked against mj_geomDistance on logged evaluator gaits (collab/tools/wheel_clear.py):
<= 0.7 mm error near contact; the tilt term makes the rim-edge case conservative (it was up to 11 mm optimistic).
"""

from dataclasses import dataclass

from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.utils.lab_api.math import quat_apply
import torch

from .phase4_arm15_env_cfg import Arm15bCommand, Arm15CommandCfg, arm15b_env_cfg, arm15b_runner_cfg

WHEEL_R, WHEEL_H = 0.086, 0.027
G_SAFE, G_SCALE, G_CLIP = 0.005, 0.01, 3.0
MARGIN_WEIGHT_FRAC = 0.5
WHEELS = ("FL_wheel_collision", "RL_wheel_collision", "FR_wheel_collision", "RR_wheel_collision")


def wheel_clearance(ca, cb, aa, ab, r=WHEEL_R, h=WHEEL_H):
    """Signed surface clearance between two wheel cylinders (centres ca, cb; unit axes aa, ab), batched [N, 3] -> [N]."""
    sign = torch.sign((aa * ab).sum(-1, keepdim=True))
    sign = torch.where(sign == 0, torch.ones_like(sign), sign)
    a = aa + sign * ab
    a = a / a.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    c = ca - cb
    ax = (c * a).sum(-1, keepdim=True)
    s = ax.squeeze(-1).abs()
    p = (c - ax * a).norm(dim=-1)
    cos_tilt = (aa * ab).sum(-1).abs().clamp(max=1.0)
    sin_tilt = (1.0 - cos_tilt.square()).clamp_min(0.0).sqrt()
    inside = p - 2.0 * r
    outside = torch.hypot(inside.clamp_min(0.0), s - 2.0 * h) - r * sin_tilt
    return torch.where(s < 2.0 * h, inside, outside)


def margin_cost(g):
    return ((G_SAFE - g) / G_SCALE).clamp(0.0, G_CLIP).square()


def _wheel_ids(env):
    if not hasattr(env, "_xt_a16b_wheels"):
        robot = env.scene["robot"]
        ids, names = robot.find_geoms(list(WHEELS), preserve_order=True)
        assert tuple(names) == WHEELS, names
        env._xt_a16b_wheels = ids
    return env._xt_a16b_wheels


def side_clearances(env):
    robot = env.scene["robot"]
    ids = _wheel_ids(env)
    pos = robot.data.geom_pos_w[:, ids]
    quat = robot.data.geom_quat_w[:, ids]
    z = torch.tensor([0.0, 0.0, 1.0], device=pos.device).expand(pos.shape[0], 3)
    axes = [quat_apply(quat[:, k], z) for k in range(4)]
    left = wheel_clearance(pos[:, 0], pos[:, 1], axes[0], axes[1])
    right = wheel_clearance(pos[:, 2], pos[:, 3], axes[2], axes[3])
    return left, right


def _a16b_wheel_margin(env):
    left, right = side_clearances(env)
    g = torch.minimum(left, right)
    low = getattr(env, "_xt_a16b_min", None)
    env._xt_a16b_min = g if low is None else torch.minimum(low, g)
    cost = margin_cost(left) + margin_cost(right)
    acc = getattr(env, "_xt_a16b_acc", None)            # device sums: no host sync per step
    if acc is None:
        acc = env._xt_a16b_acc = torch.zeros(4, device=cost.device)
    acc += torch.stack((torch.tensor(float(cost.numel()), device=cost.device), (cost > 0).sum().float(), cost.sum(),
                        (g < 0).sum().float()))
    return cost


def _a16b_margin_stats(env, env_ids):
    """Round 10b logging: activation frequency, mean cost over the fleet and when active, policy steps in contact (g < 0),
    and the mean per-episode minimum clearance (mm) of finished episodes on the obstacles column vs elsewhere."""
    out = {}
    acc = getattr(env, "_xt_a16b_acc", None)
    if acc is not None and float(acc[0]) > 0:
        steps, active, cost, below0 = (float(x) for x in acc)
        out["active_frac"] = active / steps
        out["cost_mean"] = cost / steps
        out["cost_when_active"] = cost / max(active, 1.0)
        out["contact_frac"] = below0 / steps
        acc.zero_()
    low = getattr(env, "_xt_a16b_min", None)
    if low is not None and env.common_step_counter > 0 and env_ids.numel():
        twist = env.command_manager.get_term("twist")
        obst = env.scene.terrain.terrain_types[env_ids] == twist.cfg.dash_terrains.index("obstacles")
        mins = low[env_ids] * 1000.0
        if obst.any():
            out["ep_min_clear_mm_obstacles"] = float(mins[obst].mean())
            out["ep_contact_frac_obstacles"] = float((mins[obst] < 0).float().mean())
        if (~obst).any():
            out["ep_min_clear_mm_other"] = float(mins[~obst].mean())
        low[env_ids] = float("inf")
    return out


def add_wheel_margin(cfg):
    w_v = abs(cfg.rewards["track_lin_vel_x"].weight)
    cfg.rewards["a16b_wheel_margin"] = RewardTermCfg(func=_a16b_wheel_margin, weight=-MARGIN_WEIGHT_FRAC * w_v)
    return cfg


# ---------------------------------------------------------------- Arm 16b task (ChatGPT round 10b: margin only)
# The parent's own task (arm 15b: line hold, curriculum) with both cohorts frozen at the parent's levels (launch L3,
# uneven L1 via A15_START_LAUNCH=3 A15_START_UNEVEN=1) and the wheel margin as the only new reward. From 15b @250, 100 updates.
class Arm16bCommand(Arm15bCommand):
    uneven_frozen = True
    launch_frozen = True


@dataclass(kw_only=True)
class Arm16bCommandCfg(Arm15CommandCfg):
    def build(self, env):
        return Arm16bCommand(self, env)


def arm16b_env_cfg(play=False):
    cfg = arm15b_env_cfg(play)
    if play:
        return cfg
    cfg.commands["twist"] = Arm16bCommandCfg(**vars(cfg.commands["twist"]))
    add_wheel_margin(cfg)
    cfg.curriculum["a16b_margin_stats"] = CurriculumTermCfg(func=_a16b_margin_stats)
    return cfg


def arm16b_runner_cfg():
    cfg = arm15b_runner_cfg()
    cfg.experiment_name = "mjlab/dhav1w_phase4_arm16b"
    cfg.max_iterations = 100
    cfg.save_interval = 5
    return cfg
