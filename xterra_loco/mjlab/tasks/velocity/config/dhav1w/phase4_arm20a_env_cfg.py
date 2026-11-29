"""Arm 20a (24 Nov, ChatGPT round 16): deployable stance with the sprint speed locked.

The team lead, watching the 16b @349 videos: "looks very bad, wtf is this stance". Measured on the evaluator 100 m dash
(collab/tools/stance_report.py): the launch squats into a wide low "spider" (body height 0.304 m against 0.47 m cruising;
arm 12 @50 only 0.401 m), and while running the front thigh swings up to +0.54 rad past its default, which brings the front
wheel back under the body toward the rear one (same-side wheel-centre distance 254 mm on flat, 160-180 mm on obstacles,
where the wheels brush). FK check: + front thigh deviation moves the front wheel backward (0 -> +0.54 rad: x +0.229 ->
+0.046 m from the base). Duty factor at 6.12 m/s: front 0.31, rear 0.37, all four airborne 21 %.

From 16b @349, three terms on UNLOADED FLAT fast locomotion only (dash command >= 5.5), so obstacle articulation is free:
  A launch height  -0.25 w_v clip((0.40 - h) / 0.05, 0, 2)^2 in the first 2 s while vx < 3      (from update 0)
  B anti-tuck      -0.15 w_v sum_sides clip((0.28 - d_s) / 0.03, 0, 2)^2, d_s = 3-D wheel-centre distance (from update 25)
  C front thigh    -0.10 w_v sum_front clip((dq - 0.40) / 0.15, 0, 2)^2, one-sided, no symmetric band (from update 25)
From update 25 the masked sprint anchor weights the front thigh and calf actions at 25 % (others 100 %). Speed is the hard
gate: 100 m <= 17.75 s, cruise >= 6.10, peak >= 6.20, and no reproducible slowdown against the parent on noisy seeds.
"""

from dataclasses import dataclass, replace

import torch
from mjlab.managers import CurriculumTermCfg
from mjlab.managers.reward_manager import RewardTermCfg

from .phase4_arm15_env_cfg import Arm15CommandCfg
from .phase4_arm16b_env_cfg import Arm16bCommand, arm16b_env_cfg, arm16b_runner_cfg

H_MIN, H_SCALE = 0.40, 0.05
D_MIN, D_SCALE = 0.28, 0.03
DQ_MAX, DQ_SCALE = 0.40, 0.15
LAUNCH_S, LAUNCH_VX = 2.0, 3.0
FAST_CMD = 5.5
STAGE_UPDATE, STEPS_PER_UPDATE = 25, 48
ANCHOR_WEIGHTS = tuple(0.25 if i in (1, 2, 5, 6) else 1.0 for i in range(16))   # FL / FR thigh + calf (deploy order)
WHEELS = ("FL_wheel_collision", "RL_wheel_collision", "FR_wheel_collision", "RR_wheel_collision")


STAND_SHARE = 0.5


def sample_sprint_stand(u, c1, c2):
    """Unloaded flat sprints: 50 % no stand; else 1 s (25 %), 3 s (25 %) or U(0.5, 3) s (50 %) at zero command first."""
    t = torch.where(c2 < 0.25, torch.full_like(u, 1.0), torch.where(c2 < 0.5, torch.full_like(u, 3.0), 0.5 + 2.5 * u))
    return torch.where(c1 < STAND_SHARE, t, torch.zeros_like(u))


def launch_height_cost(h):
    return ((H_MIN - h) / H_SCALE).clamp(0.0, 2.0).square()


def tuck_cost(d):
    return ((D_MIN - d) / D_SCALE).clamp(0.0, 2.0).square()


def thigh_cost(dq):
    return ((dq - DQ_MAX) / DQ_SCALE).clamp(0.0, 2.0).square()


def stage_on(counter, t0, stage_update=STAGE_UPDATE):
    return counter - t0 >= stage_update * STEPS_PER_UPDATE


def _stage(env):
    if not hasattr(env, "_xt_a20a_t0"):
        env._xt_a20a_t0 = int(env.common_step_counter)      # a full resume restores the counter: count from this run
    return stage_on(int(env.common_step_counter), env._xt_a20a_t0, getattr(env, "_xt_a20a_stage_update", STAGE_UPDATE))


def _fast_flat_unloaded(env):
    twist = env.command_manager.get_term("twist")
    _, col = twist.current_tiles()
    loaded = getattr(env, "_xt_loaded", torch.zeros(env.num_envs, dtype=torch.bool, device=env.device))
    return (col == twist.flat_col) & ~loaded & twist.is_dash_env & (twist._dash_cmd[:, 0] >= FAST_CMD)   # target, so
    # robots standing before their sprint count too


def _acc(env, key, mask, cost):
    """Device sums for cost-when-active logging (ChatGPT round 17): masked steps, steps with cost > 0, cost sum."""
    store = env.__dict__.setdefault("_xt_a20a_acc", {})
    a = store.get(key)
    if a is None:
        a = store[key] = torch.zeros(3, device=cost.device)
    a += torch.stack((mask.sum().float(), (cost > 0).sum().float(), cost.sum()))


def _a20a_launch_height(env):
    robot = env.scene["robot"]
    t = env.episode_length_buf.float() * env.step_dt
    stand = getattr(env, "_xt_a20a_stand", torch.zeros(env.num_envs, device=env.device))
    m = _fast_flat_unloaded(env) & (t < stand + LAUNCH_S) & ((t < stand) | (robot.data.root_link_lin_vel_b[:, 0] < LAUNCH_VX))
    h = robot.data.root_link_pos_w[:, 2]
    low = getattr(env, "_xt_a20a_hmin", None)
    if low is None:
        low = env._xt_a20a_hmin = torch.full((env.num_envs,), 9.0, device=env.device)
    low.copy_(torch.where(m, torch.minimum(low, h), low))
    cost = torch.where(m, launch_height_cost(h), torch.zeros_like(h))
    _acc(env, "launch", m, cost)
    return cost


def _wheel_ids(env):
    if not hasattr(env, "_xt_a20a_wheels"):
        ids, names = env.scene["robot"].find_geoms(list(WHEELS), preserve_order=True)
        assert tuple(names) == WHEELS, names
        env._xt_a20a_wheels = ids
    return env._xt_a20a_wheels


def _a20a_tuck(env):
    pos = env.scene["robot"].data.geom_pos_w[:, _wheel_ids(env)]
    left = (pos[:, 0] - pos[:, 1]).norm(dim=1)
    right = (pos[:, 2] - pos[:, 3]).norm(dim=1)
    m = _fast_flat_unloaded(env)
    low = getattr(env, "_xt_a20a_dmin", None)
    if low is None:
        low = env._xt_a20a_dmin = torch.full((env.num_envs,), 9.0, device=env.device)
    low.copy_(torch.where(m, torch.minimum(low, torch.minimum(left, right)), low))
    if not _stage(env):
        return torch.zeros_like(left)
    cost = torch.where(m, tuck_cost(left) + tuck_cost(right), torch.zeros_like(left))
    _acc(env, "tuck", m, cost)
    return cost


def _thigh_ids(env):
    if not hasattr(env, "_xt_a20a_thighs"):
        ids, names = env.scene["robot"].find_joints(["FL_thigh_joint", "FR_thigh_joint"], preserve_order=True)
        env._xt_a20a_thighs = ids
    return env._xt_a20a_thighs


def _a20a_thigh(env):
    data = env.scene["robot"].data
    ids = _thigh_ids(env)
    dq = data.joint_pos[:, ids] - data.default_joint_pos[:, ids]
    m = _fast_flat_unloaded(env)
    hi = getattr(env, "_xt_a20a_dqmax", None)
    if hi is None:
        hi = env._xt_a20a_dqmax = torch.full((env.num_envs,), -9.0, device=env.device)
    hi.copy_(torch.where(m, torch.maximum(hi, dq.max(dim=1).values), hi))
    if not _stage(env):
        return torch.zeros(env.num_envs, device=env.device)
    cost = torch.where(m, thigh_cost(dq).sum(dim=1), torch.zeros(env.num_envs, device=env.device))
    _acc(env, "thigh", m, cost)
    return cost


def _a20a_stats(env, env_ids):
    """Per finished episode that ran fast on flat unloaded: launch min height, min wheel-centre distance, max front-thigh
    deviation (means of the last 200), and whether the stage-2 terms are on."""
    out = {"stage2": float(_stage(env)) if hasattr(env, "_xt_a20a_t0") else 0.0}
    for key, a in getattr(env, "_xt_a20a_acc", {}).items():
        masked, on, cost = (float(v) for v in a)
        if masked > 0:
            out[f"{key}_active_frac"] = on / masked
            out[f"{key}_cost_when_active"] = cost / max(on, 1.0)
        a.zero_()
    acc = env.__dict__.setdefault("_xt_a20a_win", {"hmin": [], "dmin": [], "dqmax": []})
    for key, name, empty, ok in (("hmin", "_xt_a20a_hmin", 9.0, lambda v: v < 5.0),
                                 ("dmin", "_xt_a20a_dmin", 9.0, lambda v: v < 5.0),
                                 ("dqmax", "_xt_a20a_dqmax", -9.0, lambda v: v > -5.0)):
        buf = getattr(env, name, None)
        if buf is None or env.common_step_counter == 0:
            continue
        vals = buf[env_ids]
        sel = vals[ok(vals)]
        if sel.numel():
            acc[key] = (acc[key] + sel.tolist())[-200:]
        buf[env_ids] = empty
        if acc[key]:
            out[f"{key}_mean"] = sum(acc[key]) / len(acc[key])
    return out


class Arm20aCommand(Arm16bCommand):
    """Half the unloaded fast flat sprints stand at zero command first (the evaluator stands 1 s before every case)."""
    stage_update = STAGE_UPDATE

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        env._xt_a20a_stage_update = type(self).stage_update

    def _fixed_dash_speed(self, ids, u):
        out = super()._fixed_dash_speed(ids, u)
        env = self._env
        stand = getattr(env, "_xt_a20a_stand", None)
        if stand is None:
            stand = env._xt_a20a_stand = torch.zeros(env.num_envs, device=env.device)
        _, col = self.current_tiles()
        loaded = getattr(env, "_xt_loaded", torch.zeros(env.num_envs, dtype=torch.bool, device=env.device))
        ok = (col[ids] == self.flat_col) & ~loaded[ids] & (out >= FAST_CMD)
        st = sample_sprint_stand(torch.rand_like(u), torch.rand_like(u), torch.rand_like(u))
        stand[ids] = torch.where(ok, st, torch.zeros_like(st))
        return out

    def _update_command(self):
        super()._update_command()
        env = self._env
        stand = getattr(env, "_xt_a20a_stand", None)
        if stand is None:
            return
        t = env.episode_length_buf.float() * env.step_dt
        st = t < stand
        self.vel_command_b[st] = 0.0
        after = (stand > 0) & ~st & self.is_dash_env
        self.vel_command_b[after, 0] = self._dash_cmd[after, 0]


@dataclass(kw_only=True)
class Arm20aCommandCfg(Arm15CommandCfg):
    def build(self, env):
        return Arm20aCommand(self, env)


def _a20a_time_out(env):
    """The usual horizon plus the sprint's stand time (standing must not shorten the run)."""
    stand = getattr(env, "_xt_a20a_stand", None)
    if stand is None:
        return env.episode_length_buf >= env.max_episode_length
    return env.episode_length_buf >= env.max_episode_length + torch.round(stand / env.step_dt).long()


def arm20a_env_cfg(play=False):
    cfg = arm16b_env_cfg(play)
    if play:
        return cfg
    cfg.commands["twist"] = Arm20aCommandCfg(**vars(cfg.commands["twist"]))
    cfg.terminations["time_out"] = replace(cfg.terminations["time_out"], func=_a20a_time_out)
    w_v = abs(cfg.rewards["track_lin_vel_x"].weight)
    cfg.rewards["a20a_launch_height"] = RewardTermCfg(func=_a20a_launch_height, weight=-0.25 * w_v)
    cfg.rewards["a20a_tuck"] = RewardTermCfg(func=_a20a_tuck, weight=-0.15 * w_v)
    cfg.rewards["a20a_thigh"] = RewardTermCfg(func=_a20a_thigh, weight=-0.10 * w_v)
    cfg.curriculum["a20a_stats"] = CurriculumTermCfg(func=_a20a_stats)
    return cfg


def arm20a_runner_cfg():
    cfg = arm16b_runner_cfg()
    cfg.experiment_name = "mjlab/dhav1w_phase4_arm20a"
    cfg.max_iterations = 100
    cfg.save_interval = 5
    cfg.algorithm.anchor_action_weights = ANCHOR_WEIGHTS
    cfg.algorithm.anchor_weights_from_update = STAGE_UPDATE
    return cfg


# ---------------------------------------------------------------- Arm 20a' (ChatGPT round 17)
# Arm 20a moved nothing in 100 updates (launch min 0.304 m, front-thigh p95 +0.411, wheel gap 252 mm; speed intact). Restart
# from 16b @349 with the same terms at 4x (A 1.0, B 0.6, C 0.4 w_v), same staging (B, C and the 25 % front-leg anchor from
# update 25), 75 updates; stop at update 25 unless the evaluator launch minimum height rises by >= 30 mm.
def arm20a2_env_cfg(play=False):
    cfg = arm20a_env_cfg(play)
    if play:
        return cfg
    w_v = abs(cfg.rewards["track_lin_vel_x"].weight)
    for k, f in (("a20a_launch_height", 1.0), ("a20a_tuck", 0.6), ("a20a_thigh", 0.4)):
        cfg.rewards[k].weight = -f * w_v
    return cfg


def arm20a2_runner_cfg():
    cfg = arm20a_runner_cfg()
    cfg.experiment_name = "mjlab/dhav1w_phase4_arm20a2"
    cfg.max_iterations = 75
    return cfg


# ---------------------------------------------------------------- Arm 20a'' (ChatGPT round 18): anchor-off diagnostic
# Arms 20a (1x) and 20a' (4x) did not move the stance (the terms were active, cost ~1.5 when active). Does the masked sprint
# anchor (BC toward the donor's tucked gait on flat sprints) block it? 25 updates from 16b @349: the 4x terms all from
# update 0, the anchor's action weights all 0 from update 0 (anchor off), the same speed lock.
class Arm20a3Command(Arm20aCommand):
    stage_update = 0


@dataclass(kw_only=True)
class Arm20a3CommandCfg(Arm15CommandCfg):
    def build(self, env):
        return Arm20a3Command(self, env)


def arm20a3_env_cfg(play=False):
    cfg = arm20a2_env_cfg(play)
    if play:
        return cfg
    cfg.commands["twist"] = Arm20a3CommandCfg(**vars(cfg.commands["twist"]))
    return cfg


def arm20a3_runner_cfg():
    cfg = arm20a_runner_cfg()
    cfg.experiment_name = "mjlab/dhav1w_phase4_arm20a3"
    cfg.max_iterations = 25
    cfg.algorithm.anchor_action_weights = tuple(0.0 for _ in range(16))
    cfg.algorithm.anchor_weights_from_update = 0
    return cfg


# ---------------------------------------------------------------- Arm 20b (round 19): unbraked stance run
# Every run of this lineage carries actor_freeze_updates 15 and learning_rate 3e-6 (set to protect the sprint): arm 20a''
# showed the actor bit-identical to 16b @349 after 10 updates and only 5e-4 away after 25, so no stance weight could move the
# gait in 25-100 updates. Arm 20b: 4x terms from update 0, actor freeze 5, a larger learning rate, the front thigh / calf
# anchor at 25 % from update 0 (wheels and rear legs stay anchored), speed gate every ~10 updates with rollback.
A20B_LR, A20B_FREEZE, A20B_ITERS = 1e-5, 5, 75


class Arm20bCommand(Arm20aCommand):
    stage_update = 0


@dataclass(kw_only=True)
class Arm20bCommandCfg(Arm15CommandCfg):
    def build(self, env):
        return Arm20bCommand(self, env)


def arm20b_env_cfg(play=False):
    cfg = arm20a2_env_cfg(play)
    if play:
        return cfg
    cfg.commands["twist"] = Arm20bCommandCfg(**vars(cfg.commands["twist"]))
    return cfg


def arm20b_runner_cfg():
    cfg = arm20a_runner_cfg()
    cfg.experiment_name = "mjlab/dhav1w_phase4_arm20b"
    cfg.max_iterations = A20B_ITERS
    cfg.algorithm.learning_rate = A20B_LR
    cfg.algorithm.actor_freeze_updates = A20B_FREEZE
    cfg.algorithm.anchor_action_weights = ANCHOR_WEIGHTS
    cfg.algorithm.anchor_weights_from_update = 0
    return cfg


# ---------------------------------------------------------------- Arm 20c (ChatGPT round 20): standing-only posture
# Arm 20b (lr 1e-5) raised standing / launch height +12 mm, but its running-posture terms broke 10 cm steps (new falls in
# every checkpoint from @370). Arm 20c changes ONLY the standing posture, from which the launch squat is inherited:
# while an unloaded fast flat sprinter stands at zero command (Arm20aCommand's stand phase), a height floor at 0.42 m
# (the default pose stands at 0.440 m, FK) and a joint-pose term toward the default on the 12 leg joints. Not gated on
# velocity. The sprint anchor is back at 100 % on every action; no running terms. lr 1e-5, freeze 5, 75 updates.
H_STAND, H_STAND_SCALE = 0.42, 0.05
POSE_SCALE = 0.30
LEG_JOINTS = tuple(f"{l}_{p}_joint" for l in ("FL", "FR", "RL", "RR") for p in ("hip", "thigh", "calf"))


def stand_height_cost(h, target=H_STAND):
    return ((target - h) / H_STAND_SCALE).clamp(0.0, 3.0).square()


def stand_pose_cost(dq):
    return (dq / POSE_SCALE).clamp(-3.0, 3.0).square().mean(dim=1)


def _standing(env):
    stand = getattr(env, "_xt_a20a_stand", None)
    if stand is None:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    t = env.episode_length_buf.float() * env.step_dt
    return _fast_flat_unloaded(env) & (t < stand)


def _leg_ids(env):
    if not hasattr(env, "_xt_a20c_legs"):
        env._xt_a20c_legs = env.scene["robot"].find_joints(list(LEG_JOINTS), preserve_order=True)[0]
    return env._xt_a20c_legs


def _a20c_stand_height(env, target=H_STAND):
    m = _standing(env)
    h = env.scene["robot"].data.root_link_pos_w[:, 2]
    cost = torch.where(m, stand_height_cost(h, target), torch.zeros_like(h))
    _acc(env, "stand_h", m, cost)
    return cost


def _a20c_stand_pose(env):
    m = _standing(env)
    data = env.scene["robot"].data
    ids = _leg_ids(env)
    dq = data.joint_pos[:, ids] - data.default_joint_pos[:, ids]
    cost = torch.where(m, stand_pose_cost(dq), torch.zeros(env.num_envs, device=env.device))
    _acc(env, "stand_pose", m, cost)
    end = getattr(env, "_xt_a20c_hend", None)                         # height at the end of the stand (last standing step)
    if end is None:
        end = env._xt_a20c_hend = torch.full((env.num_envs,), 9.0, device=env.device)
    end.copy_(torch.where(m, data.root_link_pos_w[:, 2], end))
    return cost


def _a20c_stats(env, env_ids):
    out = {}
    for key, a in getattr(env, "_xt_a20a_acc", {}).items():
        masked, on, cost = (float(v) for v in a)
        if masked > 0:
            out[f"{key}_active_frac"] = on / masked
            out[f"{key}_cost_when_active"] = cost / max(on, 1.0)
        a.zero_()
    end = getattr(env, "_xt_a20c_hend", None)
    if end is not None and env.common_step_counter > 0:
        vals = end[env_ids]
        sel = vals[vals < 5.0]
        w = env.__dict__.setdefault("_xt_a20c_win", [])
        if sel.numel():
            w.extend(sel.tolist())
            del w[:-200]
        end[env_ids] = 9.0
        if w:
            out["stand_end_height_mean"] = sum(w) / len(w)
    return out


def arm20c_env_cfg(play=False):
    cfg = arm16b_env_cfg(play)
    if play:
        return cfg
    cfg.commands["twist"] = Arm20aCommandCfg(**vars(cfg.commands["twist"]))
    cfg.terminations["time_out"] = replace(cfg.terminations["time_out"], func=_a20a_time_out)
    w_v = abs(cfg.rewards["track_lin_vel_x"].weight)
    cfg.rewards["a20c_stand_height"] = RewardTermCfg(func=_a20c_stand_height, weight=-1.0 * w_v)
    cfg.rewards["a20c_stand_pose"] = RewardTermCfg(func=_a20c_stand_pose, weight=-0.5 * w_v)
    cfg.curriculum["a20c_stats"] = CurriculumTermCfg(func=_a20c_stats)
    return cfg


def arm20c_runner_cfg():
    cfg = arm16b_runner_cfg()
    cfg.experiment_name = "mjlab/dhav1w_phase4_arm20c"
    cfg.max_iterations = 75
    cfg.save_interval = 5
    cfg.algorithm.learning_rate = 1e-5
    cfg.algorithm.actor_freeze_updates = 5
    cfg.algorithm.anchor_action_weights = None
    cfg.algorithm.anchor_weights_from_update = 0
    return cfg


# ---------------------------------------------------------------- Arm 20d (ChatGPT round 22): standing imitation
# Attribution: the default-pose hold earns +5.22 per standing step against the policy's +1.51 and stands at 0.410 m with
# |vx| 0.037; nothing pays for the crouch. Arm 20c plus a second masked behavioural-cloning pass in EstimatorPPO (own Adam,
# same lambda as the sprint anchor, mutually exclusive masks, skipped during the actor freeze) that pulls the actor mean to
# zero raw action on standing transitions; the standing height target drops to the measured PD equilibrium 0.41 m.
STAND_TARGET_20D = 0.41


def _stand_mask_term(env):
    """Write env.extras["stand_mask"] (unloaded fast flat sprinters in their zero-command stand); terminate nothing."""
    m = _standing(env)
    env.extras["stand_mask"] = m
    return torch.zeros_like(m, dtype=torch.bool)


def arm20d_env_cfg(play=False):
    from mjlab.managers import TerminationTermCfg
    cfg = arm20c_env_cfg(play)
    if play:
        return cfg
    cfg.rewards["a20c_stand_height"].params = {"target": STAND_TARGET_20D}
    cfg.terminations["stand_mask"] = TerminationTermCfg(func=_stand_mask_term)
    return cfg


def arm20d_runner_cfg():
    cfg = arm20c_runner_cfg()
    cfg.experiment_name = "mjlab/dhav1w_phase4_arm20d"
    cfg.algorithm.stand_bc_mask_key = "stand_mask"
    cfg.algorithm.stand_bc_learning_rate = 1e-5
    return cfg
