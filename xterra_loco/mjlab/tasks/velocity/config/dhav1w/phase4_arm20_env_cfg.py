"""Arm 20 (24 Nov, ChatGPT round 15; spec in collab/ARM20_SPEC.md): event-triggered front-leg support shaping.

Diagnostic (collab/tools/pothole_diag.py, 15b @250, forward-high 10 kg at 3 m/s): a front wheel drops into a 5-10 cm pothole
while the other front wheel is in swing, so both are unsupported; the policy keeps commanding the gait-phase knee fold
(FL calf cmd -1.22 -> -1.92 -> -2.66 rad, actual -0.99 -> -1.90) with only 8-11 N.m of knee torque, and the nose dives at
100-200 deg/s. Arm 19 (exposure only) did not teach the counter-response (forward-high success < 3 %).

Arm 19's terrain, cohorts, curriculum and success, from 16b @349, plus ONE term on the loaded pothole cohort in the rough:
trigger = both front wheels unsupported AND nose-down pitch rate > 30 deg/s AND a front wheel had contact within 120 ms
AND the terrain under that wheel is below its last supported terrain height by min(3 cm, half the hole depth) and below the
rear wheels' terrain by half that (round 17: without it the latch fired on 12 % of rough steps, i.e. ordinary flight);
the most recently supported front leg is latched until a front wheel touches, the nose-down rate drops below 15 deg/s, or
200 ms pass. Cost on the latched leg: clip((q_reach - q_cmd) / 0.25, 0, 4), q_reach = min(q_actual + 0.20, -0.90),
weight -0.5 w_v. The cap is -0.90 rad: the calf joint range is [-2.80, -0.86] (ChatGPT's provisional -0.80 is outside it).
Training-only signals; the actor sees nothing new.
"""

import torch
from mjlab.managers import CurriculumTermCfg
from mjlab.managers.reward_manager import RewardTermCfg

from .phase4_arm8_env_cfg import RUNUP_M
from .phase4_arm19_env_cfg import arm19_env_cfg, arm19_runner_cfg

TRIGGER_RATE, RELEASE_RATE = 0.524, 0.262          # rad/s nose-down (30 / 15 deg/s)
RECENT_S, LATCH_S = 0.120, 0.200
Q_CAP, Q_STEP, Q_SCALE = -0.90, 0.20, 0.25
CONTACT_SENSOR = "wheels_ground_contact"            # primaries in LEG_ORDER FL, FR, RL, RR
TERRAIN_SENSOR = "foot_terrain_patch"               # one 3 x 3 ray patch per axle, FL FR RL RR
EPS = 1e-6


def depth_threshold(depth):
    """Required terrain depression under the recovery wheel: min(3 cm, half the level's hole depth)."""
    return torch.clamp(0.5 * depth, max=0.03)


def depressed(z_ref, z_now, rear, thr):
    """[N, 2] front wheels over a hole: below their last supported terrain height by thr, and below the rear wheels'
    terrain by thr / 2 (so a robot whose rear wheels sit on a bump does not count)."""
    t = thr[:, None]
    return (z_ref - z_now >= t - EPS) & (rear[:, None] - z_now >= 0.5 * t - EPS)


def q_reach(q_actual):
    return torch.clamp(q_actual + Q_STEP, max=Q_CAP)


def support_cost(q_target, q_cmd):
    return ((q_target - q_cmd) / Q_SCALE).clamp(0.0, 4.0)


def support_latch(leg, t_on, t, contact, since, rate, active, dep):
    """leg: [N] long, -1 none / 0 FL / 1 FR; t_on: [N] latch start; contact: [N, 2] front wheels; since: [N, 2] seconds since
    each front wheel last touched; rate: [N] nose-down pitch rate (rad/s); active: [N] cohort in the rough."""
    any_contact = contact.any(dim=1)
    release = (leg >= 0) & (any_contact | (rate < RELEASE_RATE) | (t - t_on > LATCH_S))
    leg = torch.where(release, torch.full_like(leg, -1), leg)
    pick = since.argmin(dim=1)
    over_hole = dep.gather(1, pick[:, None]).squeeze(1)
    trig = ((leg < 0) & active & ~any_contact & (rate > TRIGGER_RATE) & (since.min(dim=1).values <= RECENT_S)
            & over_hole)
    leg = torch.where(trig, pick, leg)
    t_on = torch.where(trig, torch.as_tensor(t, dtype=t_on.dtype).expand_as(t_on), t_on)
    return leg, t_on


def _state(env):
    if not hasattr(env, "_xt_a20_leg"):
        n, dev = env.num_envs, env.device
        env._xt_a20_leg = torch.full((n,), -1, dtype=torch.long, device=dev)
        env._xt_a20_ton = torch.zeros(n, device=dev)
        env._xt_a20_since = torch.full((n, 2), 9.0, device=dev)
        env._xt_a20_zref = torch.full((n, 2), float("nan"), device=dev)
        env._xt_a20_acc = torch.zeros(4, device=dev)       # cohort-rough steps, latched steps, cost sum, gap sum
        robot = env.scene["robot"]
        env._xt_a20_calf = robot.find_joints(["FL_calf_joint", "FR_calf_joint"], preserve_order=True)[0]
    return env


def _targets(env, name):
    """Commanded joint targets of a position action term: raw * scale + offset (mjlab keeps them in _processed_actions)."""
    term = env.action_manager.get_term(name)
    return getattr(term, "processed_actions", None) if hasattr(term, "processed_actions") else term._processed_actions


def _a20_support(env):
    _state(env)
    robot = env.scene["robot"]
    found = env.scene[CONTACT_SENSOR].data.found
    contact = found[:, :2] > 0
    t = env.episode_length_buf.float() * env.step_dt
    since = torch.where(contact, torch.zeros_like(env._xt_a20_since), env._xt_a20_since + env.step_dt)
    since = torch.where((env.episode_length_buf <= 1)[:, None], torch.full_like(since, 9.0), since)
    env._xt_a20_since.copy_(since)
    uneven = getattr(env, "_xt_a15_uneven", torch.zeros(env.num_envs, dtype=torch.bool, device=env.device))
    x = robot.data.root_link_pos_w[:, 0] - env.scene.env_origins[:, 0]
    active = uneven & (x >= RUNUP_M)
    rate = robot.data.root_link_ang_vel_b[:, 1]                       # + = nose down (pitch convention of this repo)
    raw = env.scene[TERRAIN_SENSOR].data
    hz = raw.hit_pos_w[..., 2].reshape(env.num_envs, 4, -1)
    hz = torch.where(raw.distances.reshape(env.num_envs, 4, -1) >= 0, hz, torch.full_like(hz, float("nan")))
    z = hz.nanmedian(dim=2).values                                          # terrain height under each wheel
    zref = torch.where(contact, z[:, :2], env._xt_a20_zref)
    zref = torch.where((env.episode_length_buf <= 1)[:, None], z[:, :2], zref)
    env._xt_a20_zref.copy_(zref)
    from .phase4_arm19_env_cfg import UNEVEN_LEVELS_19
    depth_tab = torch.tensor([UNEVEN_LEVELS_19[i][1] for i in sorted(UNEVEN_LEVELS_19)], device=env.device)
    lvl = env._xt_a15_lvl["uneven"] if hasattr(env, "_xt_a15_lvl") else torch.zeros(env.num_envs, dtype=torch.long,
                                                                                     device=env.device)
    thr = depth_threshold(depth_tab[lvl.clamp(0, len(depth_tab) - 1)])
    dep = depressed(zref, z[:, :2], z[:, 2:].nanmean(dim=1), thr)
    dep = dep & ~torch.isnan(zref) & ~torch.isnan(z[:, :2])
    leg, t_on = support_latch(env._xt_a20_leg, env._xt_a20_ton, t, contact, since, rate, active, dep)
    env._xt_a20_leg.copy_(leg)
    env._xt_a20_ton.copy_(t_on)
    on = leg >= 0
    idx = leg.clamp_min(0)
    q_act = robot.data.joint_pos[:, env._xt_a20_calf].gather(1, idx[:, None]).squeeze(1)
    cmd = torch.stack((_targets(env, "Pos_FL")[:, 2], _targets(env, "Pos_FR")[:, 2]), dim=1)
    q_cmd = cmd.gather(1, idx[:, None]).squeeze(1)
    target = q_reach(q_act)
    cost = torch.where(on, support_cost(target, q_cmd), torch.zeros_like(q_act))
    env._xt_a20_acc += torch.stack((active.sum().float(), on.sum().float(), cost.sum(),
                                    torch.where(on, target - q_cmd, torch.zeros_like(q_act)).sum()))
    return cost


def _a20_stats(env, env_ids):
    out = {}
    acc = getattr(env, "_xt_a20_acc", None)
    if acc is not None and float(acc[0]) > 0:
        steps, latched, cost, gap = (float(v) for v in acc)
        out["latched_frac_of_rough"] = latched / steps
        out["cost_when_latched"] = cost / max(latched, 1.0)
        out["cmd_gap_when_latched"] = gap / max(latched, 1.0)     # q_reach - q_cmd (rad), > 0 = still folding
        acc.zero_()
    if hasattr(env, "_xt_a20_leg"):
        env._xt_a20_leg[env_ids] = -1
        env._xt_a20_since[env_ids] = 9.0
        env._xt_a20_zref[env_ids] = float("nan")
    return out


def arm20_env_cfg(play=False):
    cfg = arm19_env_cfg(play)
    if play:
        return cfg
    w_v = abs(cfg.rewards["track_lin_vel_x"].weight)
    cfg.rewards["a20_support"] = RewardTermCfg(func=_a20_support, weight=-0.5 * w_v)
    cfg.curriculum["a20_stats"] = CurriculumTermCfg(func=_a20_stats)
    return cfg


def arm20_runner_cfg():
    cfg = arm19_runner_cfg()
    cfg.experiment_name = "mjlab/dhav1w_phase4_arm20"
    return cfg
