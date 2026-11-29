"""rl_ownfast stage r2a (30 Nov 2026): calibrated stance at zero command + low-speed tracking, from r1b @89.

Agreed plan: ``plans/rl_ownfast/08_agreed_plan_r2.md`` (stage r2a). Built on ``phase4_r1_env_cfg.r1_env_cfg`` (flipped
braking, Kp scale, self-contact termination everywhere, paired corner turns, per-row features); it changes:

1. Stance gate, shared with the trainer through ``extras["r1_feat"][:, 3]``: a row is a stance row once every command
   axis has stayed <= 0.01 for 0.25 s (any axis >= 0.02 resets it), outside the moving-stop window of r1; its weight
   blends in over 0.5 s (and over 0.5 s after a moving stop ends, as in r1).
2. Stance rewards on stance rows:
   - ``r2_stance_pose``: ``stand_pose_cost`` on MEASURED leg joint positions vs default_joint_pos, scale 0.10 rad,
     flat unloaded tiles only (a blind policy may need load-dependent offsets; r1 @50 showed what forcing the action
     does), weight -0.5;
   - ``r2_stance_motion``: capped squared planar speed / 0.10 m/s and yaw rate / 0.20 rad/s (each <= 9), weight -0.5;
   - ``r2_stance_wheel``: mean squared wheel speed / 2 rad/s (<= 9), weight -0.1.
   The inherited ``stand_still`` / ``joint_pos_penalty`` pull toward the same pose and are kept.
3. Low-speed tracking: ``r2_track_low`` on settled (>= 1 s after a command change), straight rows with
   0.20 <= |vx command| < 2.0 outside any stop: exp(-(e / sigma)^2) with sigma = clip(0.30 |c|, 0.075, 0.25) minus a
   linear tail 0.25 * min(|e| / max(|c|, 0.25), 3), e = forward speed - command, weight +1.0. The D cohort mix on
   clean flat rows (``XT_D2_MIX_FLAT``) is set by the launcher.
4. Paired corner-payload STOPS are off (owner, 30 Nov: no work on braking with the maximum COM shift); paired turns stay.
5. Termination causes by row class (stance / low-speed / sprint / loaded turn / obstacle / other), logged as
   ``Curriculum/r2_stats/term_<cause>_<class>``.
"""

from __future__ import annotations

import os

import torch
from mjlab.managers import CurriculumTermCfg, TerminationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg

from . import phase4_r1_env_cfg as r1
from .phase4_arm20a_env_cfg import stand_pose_cost  # noqa: F401  (documented reuse; scale differs, see _pose)
from .phase4_arm20g_env_cfg import _flat_tile, _twist


def _f(name, default):
    return float(os.environ.get(f"XT_R2_{name}", default))


R2_GATE_IN, R2_GATE_OUT, R2_GATE_T, R2_GATE_BLEND = 0.01, 0.02, _f("GATE_T", 0.25), _f("GATE_BLEND", 0.5)
R2_POSE_SCALE = _f("POSE_SCALE", 0.10)
R2_V_SCALE, R2_WZ_SCALE, R2_WHEEL_SCALE = _f("V_SCALE", 0.10), _f("WZ_SCALE", 0.20), _f("WHEEL_SCALE", 2.0)
R2_W = {"pose": _f("W_POSE", 0.5), "motion": _f("W_MOTION", 0.5), "wheel": _f("W_WHEEL", 0.1),
        "track": _f("W_TRACK_LOW", 1.0)}
R2_LOW = (_f("LOW_LO", 0.20), _f("LOW_HI", 2.0))
R2_SETTLE_S = _f("SETTLE_S", 1.0)
LEG_COLS = [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14]     # actuator / joint order FL, FR, RL, RR x (hip, thigh, calf, wheel)
WHEEL_COLS = [3, 7, 11, 15]
CLASSES = ("stance", "low", "sprint", "loadturn", "obstacle", "other")
CAUSES = ("fell_over", "base_contact", "b1_contact", "c1_calf_hip", "time_out")


def _joint_ids(env):
    if not hasattr(env, "_xt_r2_ids"):
        robot = env.scene["robot"]
        names = [f"{l}_{p}_joint" for l in ("FL", "FR", "RL", "RR") for p in ("hip", "thigh", "calf", "wheel")]
        ids = robot.find_joints(names, preserve_order=True)[0]
        env._xt_r2_ids = (torch.as_tensor([ids[i] for i in LEG_COLS], device=env.device),
                          torch.as_tensor([ids[i] for i in WHEEL_COLS], device=env.device))
    return env._xt_r2_ids


def _r2_state(env):
    """Per-step quantities shared by the rewards and the feature term; computed once per policy step."""
    step = int(env.common_step_counter) if hasattr(env, "common_step_counter") else None
    st = env.__dict__.get("_xt_r2")
    if st is not None and step is not None and st["step"] == step:
        return st
    n, dev, dt = env.num_envs, env.device, float(env.step_dt)
    if st is None:
        st = env._xt_r2 = {"zt": torch.zeros(n, device=dev), "cmd_prev": torch.zeros(n, 3, device=dev),
                           "since_cmd": torch.zeros(n, device=dev), "step": None}
    tw = _twist(env)
    c = tw.vel_command_b[:, :3]
    mag = c.abs().amax(dim=1)
    new_ep = env.episode_length_buf <= 1
    st["zt"] = torch.where(mag <= R2_GATE_IN, st["zt"] + dt, torch.where(mag >= R2_GATE_OUT, torch.zeros_like(mag), st["zt"]))
    # an episode that spawns at a zero command is standing (r2a2 fix: only those, not every new episode)
    st["zt"] = torch.where(new_ep & (mag <= R2_GATE_IN), torch.full_like(mag, R2_GATE_T + R2_GATE_BLEND),
                           torch.where(new_ep, torch.zeros_like(mag), st["zt"]))
    changed = (c - st["cmd_prev"]).abs().amax(dim=1) > 1e-4
    st["since_cmd"] = torch.where(changed | new_ep, torch.zeros_like(mag), st["since_cmd"] + dt)
    st["cmd_prev"] = c.clone()
    stop = getattr(env, "_xt_r1_stop", None)
    stop_active = stop["active"] if stop is not None else torch.zeros(n, dtype=torch.bool, device=dev)
    stop_blend = ((stop["since_end"] / max(r1.R1_STAND_BLEND_S, 1e-6)).clamp(0.0, 1.0) if stop is not None
                  else torch.ones(n, device=dev))
    gate = ((st["zt"] - R2_GATE_T) / max(R2_GATE_BLEND, 1e-6)).clamp(0.0, 1.0)
    st["stance"] = torch.where(stop_active, torch.zeros_like(gate), torch.minimum(gate, stop_blend))
    st["flat"] = _flat_tile(env)
    loaded = getattr(env, "_xt_loaded", None)
    st["loaded"] = torch.zeros(n, dtype=torch.bool, device=dev) if loaded is None else loaded
    st["stop"] = stop_active
    st["cmd"] = c
    st["step"] = step
    return st


def _r2_stance_pose(env):
    st = _r2_state(env)
    legs, _ = _joint_ids(env)
    d = env.scene["robot"].data
    dq = d.joint_pos[:, legs] - d.default_joint_pos[:, legs]
    cost = (dq / R2_POSE_SCALE).clamp(-3.0, 3.0).square().mean(dim=1)
    w = st["stance"] * (st["flat"] & ~st["loaded"]).float()
    return w * cost


def _r2_stance_motion(env):
    st = _r2_state(env)
    d = env.scene["robot"].data
    v = d.root_link_lin_vel_b[:, :2].norm(dim=1)
    wz = d.root_link_ang_vel_b[:, 2]
    cost = (v / R2_V_SCALE).square().clamp(max=9.0) + (wz / R2_WZ_SCALE).square().clamp(max=9.0)
    return st["stance"] * cost


def _r2_stance_wheel(env):
    st = _r2_state(env)
    _, wheels = _joint_ids(env)
    w = env.scene["robot"].data.joint_vel[:, wheels]
    cost = (w / R2_WHEEL_SCALE).square().clamp(max=9.0).mean(dim=1)
    return st["stance"] * cost


def _low_rows(st):
    c = st["cmd"]
    cx = c[:, 0].abs()
    straight = (c[:, 1].abs() < 0.05) & (c[:, 2].abs() < 0.1)
    return straight & (cx >= R2_LOW[0]) & (cx < R2_LOW[1]) & ~st["stop"]


def _r2_track_low(env):
    st = _r2_state(env)
    c = st["cmd"][:, 0]
    v = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
    e = v - c
    sigma = (0.30 * c.abs()).clamp(0.075, 0.25)
    r = torch.exp(-(e / sigma).square()) - 0.25 * (e.abs() / c.abs().clamp(min=0.25)).clamp(max=3.0)
    m = _low_rows(st) & (st["since_cmd"] >= R2_SETTLE_S)
    acc = env.__dict__.setdefault("_xt_r2_track", torch.zeros(3, device=env.device))
    acc += torch.stack((m.float().sum(), (e.abs() * m.float()).sum(), (e.abs() / c.abs().clamp(min=0.25) * m.float()).sum()))
    return torch.where(m, r, torch.zeros_like(r))


def _r2_feat_term(env):
    """r1's feature term, then the stance blend replaces feature 3; also counts termination causes by row class."""
    r1._r1_feat_term(env)
    st = _r2_state(env)
    f = env.extras["r1_feat"]
    f[:, 3] = st["stance"]
    env.extras["r1_feat"] = f
    # termination causes of THIS step (terms evaluated before this one in the termination dict)
    tm = env.termination_manager
    c = st["cmd"]
    cls = torch.full((env.num_envs,), 5, dtype=torch.long, device=env.device)
    cls = torch.where(~st["flat"], torch.full_like(cls, 4), cls)
    cls = torch.where(st["loaded"] & (c[:, 2].abs() >= 0.3), torch.full_like(cls, 3), cls)
    cls = torch.where((c[:, 0] >= 5.5) & (c[:, 2].abs() < 0.1), torch.full_like(cls, 2), cls)
    cls = torch.where(_low_rows(st), torch.full_like(cls, 1), cls)
    cls = torch.where(st["stance"] > 0, torch.full_like(cls, 0), cls)
    acc = env.__dict__.setdefault("_xt_r2_term", torch.zeros(len(CAUSES) + 1, len(CLASSES), device=env.device))
    acc[len(CAUSES)] += torch.bincount(cls, minlength=len(CLASSES)).float()          # row exposure
    for i, name in enumerate(CAUSES):
        try:
            hit = tm.get_term(name)
        except (KeyError, AttributeError):
            continue
        if hit is not None and bool(hit.any()):
            acc[i] += torch.bincount(cls[hit], minlength=len(CLASSES)).float()
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def _r2_stats(env, env_ids):
    out = r1._r1_stats(env, env_ids)
    acc = getattr(env, "_xt_r2_term", None)
    if acc is not None:
        rows = acc[len(CAUSES)]
        for j, k in enumerate(CLASSES):
            out[f"rows_{k}_frac"] = float(rows[j] / rows.sum().clamp(min=1.0))
            for i, name in enumerate(CAUSES):        # terminations per 1000 rows of that class
                out[f"term_{name}_{k}"] = float(1000.0 * acc[i, j] / rows[j].clamp(min=1.0))
        acc.zero_()
    tr = getattr(env, "_xt_r2_track", None)
    if tr is not None and float(tr[0]) > 0:
        out["low_abs_err"] = float(tr[1] / tr[0])
        out["low_rel_err"] = float(tr[2] / tr[0])
        tr.zero_()
    st = getattr(env, "_xt_r2", None)
    if st is not None and "stance" in st:
        out["stance_frac"] = float((st["stance"] > 0).float().mean())
    return out


def r2a_env_cfg(play: bool = False):
    cfg = r1.r1_env_cfg(play)
    if play:
        return cfg
    rw = cfg.rewards
    rw["r2_stance_pose"] = RewardTermCfg(func=_r2_stance_pose, weight=-R2_W["pose"])
    rw["r2_stance_motion"] = RewardTermCfg(func=_r2_stance_motion, weight=-R2_W["motion"])
    rw["r2_stance_wheel"] = RewardTermCfg(func=_r2_stance_wheel, weight=-R2_W["wheel"])
    rw["r2_track_low"] = RewardTermCfg(func=_r2_track_low, weight=R2_W["track"])
    terms = cfg.terminations
    assert list(terms)[-1] == "r1_feat", list(terms)
    terms["r1_feat"] = TerminationTermCfg(func=_r2_feat_term)
    cfg.curriculum.pop("r1_stats", None)
    cfg.curriculum["r2_stats"] = CurriculumTermCfg(func=_r2_stats)
    return cfg


def r2a_runner_cfg():
    cfg = r1.r1_runner_cfg()
    cfg.algorithm.class_name = "xterra_loco.mjlab.rl.r2_bc:R2BCPPO"
    cfg.run_name = "r2a"
    return cfg
