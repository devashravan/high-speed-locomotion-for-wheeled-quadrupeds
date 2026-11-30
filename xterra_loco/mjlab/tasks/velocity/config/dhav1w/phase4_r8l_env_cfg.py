"""rl_ownfast stage r8l (1 Dec 2026): the r8 slope env with grade-masked climb / descent rewards, and (leg arm only)
the leg pose terms relaxed on moving ramps.

Owner (1 Dec): on slopes the robot does not use its legs while climbing or descending; the legs should help it climb
faster, hold speed on the descent and stay stable. Agreed plan (Claude + Codex): plans/rl_ownfast/28_slope_legs_discussion.md.
Measured on r7t2 @70: on the climb the legs do ~0 W net against 300 - 370 W from the wheels; r8s (cap curriculum)
left the climb speeds unchanged and its caps stuck at ~3.1.

Changes on top of r8 (both arms):
  command    moving slope rows draw vx from {3, 4, 5} m/s (XT_R8L_VX), straight; the r8 cap curriculum is not used.
  grade      ``slope_grade(env)``: the pyramid geometry of the env's own tile (mjlab HfPyramidSlopedTerrain: height
             H (1 - |dx| / c)(1 - |dy| / c), clipped at the platform level) gives the grade along the body heading.
             A step is on a ramp when |grade| >= tan(10 deg) and the robot is inside its tile; ascent / descent by
             the sign.
  rewards    ``r8l_ascent`` (weight XT_R8L_W_ASC = 2): min(v_h, cmd) / cmd on ascent steps, v_h = horizontal speed
             along the heading. ``r8l_descent`` (weight -XT_R8L_W_DESC = -2): ((|v_h - cmd| - 0.15)+ / 0.5)^2 on
             descent steps. r8_progress is kept only off the ramps (platform, tile edge) and r6b_over only off the
             descent.
Leg arm (XT_R8L_POSE < 1): joint_pos_penalty, a20g_fore_aft, d_calf, d_tuckx multiplied by XT_R8L_POSE on moving
ramp steps. The leg / wheel BC split is in rl/r8l_bc.py (XT_R8L_BC_LEG; wheels keep XT_R6B_BC).
Logs (r2_stats, ``r8l_*``): ramp step counts by direction and command, ramp falls by direction, horizontal speed and
error, leg + / net power, wheel power, wheel target / actual speed, wheel torque, slip per contacting wheel, body
pitch minus grade, step counts by grade band, and the weighted mean of each new reward. Reset causes: Episode_Termination/*.
"""

from __future__ import annotations

import math
import os

import torch
from mjlab.managers import CurriculumTermCfg, RewardTermCfg

from . import phase4_r6b_env_cfg as r6b
from . import phase4_r8_env_cfg as r8
from .phase4_r2_env_cfg import _joint_ids

R8L_VX = tuple(float(v) for v in os.environ.get("XT_R8L_VX", "3,4,5").split(","))
R8L_W_ASC = float(os.environ.get("XT_R8L_W_ASC", 2.0))
R8L_W_DESC = float(os.environ.get("XT_R8L_W_DESC", 2.0))
R8L_POSE = float(os.environ.get("XT_R8L_POSE", 1.0))
R8L_DEADBAND = 0.15
R8L_ERR_SCALE = 0.5
R8L_MIN_GRADE = math.tan(math.radians(10.0))
POSE_TERMS = ("joint_pos_penalty", "a20g_fore_aft", "d_calf", "d_tuckx")
WHEEL_R = 0.086


def _geom(env):
    """Per env: (inverted [N] bool, slope gradient [N], half tile c, half platform p); cached."""
    g = env.__dict__.get("_xt_r8l_geom")
    if g is None:
        gen = env.cfg.scene.terrain.terrain_generator
        names = list(gen.sub_terrains)
        types = env.scene.terrain.terrain_types.to(env.device)
        inv = types == names.index("r6_slope_up")
        sub = gen.sub_terrains["r6_slope_down"]
        lo, hi = gen.difficulty_range
        g = env._xt_r8l_geom = (inv, sub.slope_range, lo, hi, gen.num_rows, gen.size[0] / 2.0, sub.platform_width / 2.0)
    return g


def slope_grade(env) -> tuple[torch.Tensor, torch.Tensor]:
    """(grade along the body heading [N] (rise / run, + = uphill), ramp mask [N] bool); 0 / False off the slope envs."""
    inv, (s0, s1), lo, hi, rows, c, p = _geom(env)
    sl = r6b._mask(env)
    robot = env.scene["robot"]
    lvl = env.scene.terrain.terrain_levels.to(env.device).float()
    t = lo + (hi - lo) * lvl / max(rows - 1, 1)
    s = s0 + t * (s1 - s0)                                  # gradient magnitude of the tile
    H = torch.where(inv, -s, s) * c                         # centre height relative to the edge
    d = robot.data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
    ax, ay = d[:, 0].abs(), d[:, 1].abs()
    fx, fy = (1.0 - ax / c).clamp_min(0.0), (1.0 - ay / c).clamp_min(0.0)
    plat = (1.0 - p / c) ** 2
    on_face = (fx * fy < plat) & (ax < c) & (ay < c)        # below the platform clip, inside the tile
    gx = -torch.sign(d[:, 0]) * H / c * fy                  # dh/dx, dh/dy
    gy = -torch.sign(d[:, 1]) * H / c * fx
    q = robot.data.root_link_quat_w
    yaw = torch.atan2(2.0 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1.0 - 2.0 * (q[:, 2] ** 2 + q[:, 3] ** 2))
    grade = torch.where(sl & on_face, gx * torch.cos(yaw) + gy * torch.sin(yaw), torch.zeros_like(gx))
    return grade, grade.abs() >= R8L_MIN_GRADE


def _ramp_state(env):
    """Cached per policy step: (moving slope [N], ascent [N], descent [N], v_h [N], cmd [N], grade [N])."""
    key = int(env.common_step_counter)
    st = env.__dict__.get("_xt_r8l_state")
    if st is not None and st[0] == key:
        return st[1]
    mv, _, c = r8._moving(env)
    grade, ramp = slope_grade(env)
    robot = env.scene["robot"]
    q = robot.data.root_link_quat_w
    yaw = torch.atan2(2.0 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1.0 - 2.0 * (q[:, 2] ** 2 + q[:, 3] ** 2))
    vw = robot.data.root_link_lin_vel_w
    vh = vw[:, 0] * torch.cos(yaw) + vw[:, 1] * torch.sin(yaw)
    asc = mv & ramp & (grade > 0)
    desc = mv & ramp & (grade < 0)
    out = (mv, asc, desc, vh, c, grade)
    env._xt_r8l_state = (key, out)
    return out


def _r8l_ascent(env):
    mv, asc, desc, vh, c, grade = _ramp_state(env)
    r = torch.minimum(vh.clamp_min(0.0), c) / c.clamp_min(0.3)
    return torch.where(asc, r, torch.zeros_like(r))


def _r8l_descent(env):
    mv, asc, desc, vh, c, grade = _ramp_state(env)
    e = (((vh - c).abs() - R8L_DEADBAND).clamp_min(0.0) / R8L_ERR_SCALE).square()
    return torch.where(desc, e, torch.zeros_like(e))


def _masked(func, which: str, scale: float):
    """Wrap a reward func: multiply by ``scale`` on moving ramp steps (``which`` = 'ramp') or descent steps ('desc')."""
    assert which in ("ramp", "desc")

    def wrapped(env, **kw):
        v = func(env, **kw)
        mv, asc, desc, *_ = _ramp_state(env)
        m = (asc | desc) if which == "ramp" else desc
        return torch.where(m, v * scale, v)
    wrapped.__name__ = f"r8l_{which}_{getattr(func, '__name__', 'term')}"
    return wrapped


def _r8l_logs(env):
    """Every policy step (termination slot, terminates nothing): slope-row statistics for r2_stats."""
    mv, asc, desc, vh, c, grade = _ramp_state(env)
    s = env.__dict__.setdefault("_xt_r8l_sum", {})

    def add(key, mask, val):
        a = s.get(key)
        if a is None:
            a = s[key] = torch.zeros(2, device=env.device)
        a += torch.stack((mask.float().sum(), torch.where(mask, val, torch.zeros_like(val)).sum()))

    robot = env.scene["robot"]
    d = robot.data
    legs, wheels = _joint_ids(env)
    P = d.qfrc_actuator * d.joint_vel
    pl = P[:, legs]
    leg_pos, leg_net, wheel_net = pl.clamp_min(0.0).sum(1), pl.sum(1), P[:, wheels].sum(1)
    wv = d.joint_vel[:, wheels]
    wt = env.action_manager.action[:, [3, 7, 11, 15]] * 5.0
    tau_w = d.qfrc_actuator[:, wheels]
    # slip per contacting wheel: rim speed minus the wheel centre speed along the heading on the grade
    q = d.root_link_quat_w
    yaw = torch.atan2(2.0 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1.0 - 2.0 * (q[:, 2] ** 2 + q[:, 3] ** 2))
    tdir = torch.stack((torch.cos(yaw), torch.sin(yaw), grade), dim=1)
    tdir = tdir / tdir.norm(dim=1, keepdim=True)
    if "_xt_r8l_wb" not in env.__dict__:
        env._xt_r8l_wb = robot.find_bodies([f"{l}_wheel" for l in ("FL", "FR", "RL", "RR")], preserve_order=True)[0]
    vc = (d.body_link_lin_vel_w[:, env._xt_r8l_wb] * tdir.unsqueeze(1)).sum(-1)     # [N, 4]
    slip = wv * WHEEL_R - vc
    found = env.scene["wheels_ground_contact"].data.found
    contact = (found.reshape(found.shape[0], -1)[:, :4] > 0) if found is not None else torch.ones_like(slip, dtype=torch.bool)
    pitch = torch.asin((2.0 * (q[:, 0] * q[:, 2] - q[:, 3] * q[:, 1])).clamp(-1.0, 1.0))
    for name, m in (("asc", asc), ("desc", desc)):
        add(f"{name}_steps", m, torch.ones_like(vh))
        for v in R8L_VX:
            add(f"{name}_steps_c{v:g}", m & ((c - v).abs() < 0.01), torch.ones_like(vh))
        deg = torch.rad2deg(torch.atan(grade.abs()))
        for lo, hi in ((10.0, 22.5), (22.5, 90.0)):
            add(f"{name}_steps_g{lo:g}_{hi:g}", m & (deg >= lo) & (deg < hi), torch.ones_like(vh))
        add(f"{name}_vh", m, vh)
        add(f"{name}_err", m, vh - c)
        add(f"{name}_abs_err", m, (vh - c).abs())
        add(f"{name}_leg_pos_w", m, leg_pos)
        add(f"{name}_leg_net_w", m, leg_net)
        add(f"{name}_wheel_net_w", m, wheel_net)
        add(f"{name}_wheel_target", m, wt.mean(1))
        add(f"{name}_wheel_actual", m, wv.mean(1))
        add(f"{name}_wheel_tau", m, tau_w.mean(1))
        cs = contact.float().sum(1)
        add(f"{name}_slip", m & (cs > 0), (slip * contact.float()).sum(1) / cs.clamp_min(1.0))
        add(f"{name}_pitch_minus_grade_deg", m, torch.rad2deg(-pitch - torch.atan(grade)))
        add(f"{name}_r_weighted", m, R8L_W_ASC * _r8l_ascent(env) if name == "asc" else -R8L_W_DESC * _r8l_descent(env))
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def _r8l_stats(env, env_ids):
    out = r6b._r6b_stats(env, env_ids)
    s = env.__dict__.get("_xt_r8l_sum", {})
    for k, a in s.items():
        n = float(a[0])
        if k.endswith("_steps") or "_steps_c" in k:
            out[f"r8l_{k}"] = n
        elif n > 0:
            out[f"r8l_{k}"] = float(a[1]) / n
        a.zero_()
    # ramp falls by direction: terminated (not timed out) slope envs that reset now, split by tile type
    if env_ids is not None and env_ids.numel():
        inv = _geom(env)[0]
        sl = r6b._mask(env)
        term = env.termination_manager.terminated
        for name, m in (("down", sl & ~inv), ("up", sl & inv)):
            ids = env_ids[m[env_ids]]
            if ids.numel():
                out[f"r8l_fail_frac_{name}"] = float(term[ids].float().mean())
    return out


def _r8l_cmd_cfg(base):
    from dataclasses import dataclass

    @dataclass(kw_only=True)
    class R8lCommandCfg(type(base)):
        def build(self, env):
            cmd = super().build(env)
            cls = type(cmd)

            class R8lCommand(cls):
                def _resample_command(self, env_ids):
                    super()._resample_command(env_ids)       # r8 / r6b: slope rows straight, standing draws kept
                    if env_ids.numel() == 0:
                        return
                    ids = env_ids[r6b._mask(self._env)[env_ids] & ~self.is_standing_env[env_ids]]
                    m = ids.numel()
                    if m == 0:
                        return
                    dev = self.device
                    vals = torch.tensor(R8L_VX, device=dev)
                    vx = vals[torch.randint(0, len(R8L_VX), (m,), device=dev)]
                    self._r1_set(ids, vx, torch.zeros(m, device=dev), self.time_left[ids].clone(), 0)

            cmd.__class__ = R8lCommand
            return cmd

    return R8lCommandCfg


def r8l_env_cfg(play: bool = False):
    cfg = r8.r8_env_cfg(play)
    if play:
        return cfg
    from mjlab.managers import TerminationTermCfg
    tw = cfg.commands["twist"]
    cfg.commands["twist"] = _r8l_cmd_cfg(tw)(**vars(tw))       # the r8 cap draw is overwritten
    cfg.terminations.pop("r8_acc", None)
    rw = cfg.rewards
    if "r8_progress" in rw:
        rw["r8_progress"].func = _masked(rw["r8_progress"].func, "ramp", 0.0)
    if "r6b_over" in rw:
        rw["r6b_over"].func = _masked(rw["r6b_over"].func, "desc", 0.0)
    rw["r8l_ascent"] = RewardTermCfg(func=_r8l_ascent, weight=R8L_W_ASC)
    rw["r8l_descent"] = RewardTermCfg(func=_r8l_descent, weight=-R8L_W_DESC)
    if R8L_POSE != 1.0:
        for n in POSE_TERMS:
            assert n in rw, f"r8l: reward term {n} not in the env"
            rw[n].func = _masked(rw[n].func, "ramp", R8L_POSE)
    cfg.terminations["r8l_logs"] = TerminationTermCfg(func=_r8l_logs)
    cfg.curriculum.pop("r2_stats", None)
    cfg.curriculum["r2_stats"] = CurriculumTermCfg(func=_r8l_stats)
    return cfg


def r8l_runner_cfg():
    cfg = r8.r8s_runner_cfg()
    cfg.algorithm.class_name = "xterra_loco.mjlab.rl.r8l_bc:R8lBCPPO"
    cfg.run_name = "r8l"
    return cfg
