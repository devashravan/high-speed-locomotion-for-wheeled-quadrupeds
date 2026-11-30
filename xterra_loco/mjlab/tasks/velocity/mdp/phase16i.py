"""Phase16i terms: p16h_1400 continued -- legs at every speed and in turns, no stance lock at launch,
quiet legs before the run, trunk parallel to the ground. See ``docs/phase16i.md``.

* ``gait_ref16i``: 16h's stride reference extended down to walking speed; gated by an effective
  speed that counts turning (``|vx| + k_yaw |wz|``), so turns are stepped, not only rolled.
* ``wheel_share16i``: at low speed the wheels may give only part of the speed (soft cap, squared
  cost above it), so the legs have to stroke -- the p16d behaviour that made its yaw good.
* ``leg_quiet16i``: before the run (zero command, no launch yet) and for a short window after the
  launch, leg TARGET changes cost: no instant calf command at the start (the downward-force
  imbalance seen on p16h_1400).
* ``launch_damp16i``: vertical speed and pitch / roll rate after a launch (no joint lock).
* ``surface_level16i``: trunk tilt against the ground's mean normal (terrain scan), beyond a deadband.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply

from .phase16h import _interp

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

# Stride reference by effective speed. 3.5-6 m/s = 16h's (member A's) table; below it a walking
# trot that grows with speed instead of p16h_1400's still legs (thigh / calf std ~0.005 at 3 m/s).
REF_V_16I = (0.3, 1.0, 2.0, 3.0, 3.5, 4.0, 5.0, 6.0)
REF_F_16I = (2.4, 2.8, 3.1, 3.4, 3.6, 3.8, 4.0, 4.2)
REF_THIGH_F_16I = (0.05, 0.07, 0.08, 0.09, 0.09, 0.10, 0.15, 0.20)
REF_THIGH_R_16I = (0.05, 0.06, 0.07, 0.08, 0.08, 0.08, 0.12, 0.13)
REF_CALF_F_16I = (0.04, 0.06, 0.07, 0.08, 0.085, 0.09, 0.14, 0.21)
REF_CALF_R_16I = (0.05, 0.07, 0.09, 0.10, 0.11, 0.12, 0.17, 0.26)
LEG_ACTION_TERMS = ("Pos_FL", "Pos_FR", "Pos_RL", "Pos_RR")


def gait_reference16i(v: torch.Tensor) -> dict[str, torch.Tensor]:
    return {"f": _interp(v, REF_V_16I, REF_F_16I), "thigh_f": _interp(v, REF_V_16I, REF_THIGH_F_16I),
            "thigh_r": _interp(v, REF_V_16I, REF_THIGH_R_16I), "calf_f": _interp(v, REF_V_16I, REF_CALF_F_16I),
            "calf_r": _interp(v, REF_V_16I, REF_CALF_R_16I)}


def effective_speed16i(cmd: torch.Tensor, k_yaw: float) -> torch.Tensor:
    """|vx| + k_yaw |wz| (m/s): a 1.5 rad/s turn on the spot counts as k_yaw x 1.5 m/s of walking."""
    return cmd[:, 0].abs() + float(k_yaw) * cmd[:, 2].abs()


def gait_ref16i(env: "ManagerBasedRlEnv", joint_cfg: SceneEntityCfg, command_name: str = "twist_target",
                k_yaw: float = 0.6, v_on: float = 0.2, v_full: float = 0.5, tau_s: float = 0.5,
                f_sigma: float = 0.6, w_freq: float = 0.3) -> torch.Tensor:
    """As ``gait_ref16h`` (swing std against the reference, stride frequency from thigh crossings)
    with the extended table and the effective speed, on from ``v_on`` to ``v_full`` m/s. Its own EMA
    state (``_p16i_*``). ``joint_cfg`` = FL, FR, RL, RR thigh, then FL, FR, RL, RR calf."""
    q = env.scene[joint_cfg.name].data.joint_pos[:, joint_cfg.joint_ids]
    a = float(env.step_dt) / max(float(tau_s), 1e-6)
    m1 = getattr(env, "_p16i_m1", None)
    if m1 is None or m1.shape != q.shape:
        m1, m2 = q.clone(), q.square()
        fr = torch.zeros(q.shape[0], 4, device=q.device)
        side = torch.zeros(q.shape[0], 4, device=q.device)
    else:
        m2, fr, side = env._p16i_m2, env._p16i_fr, env._p16i_side
    reset = env.episode_length_buf <= 1
    m1 = torch.where(reset.unsqueeze(-1), q, m1 + a * (q - m1))
    m2 = torch.where(reset.unsqueeze(-1), q.square(), m2 + a * (q.square() - m2))
    dq = q[:, :4] - m1[:, :4]
    s = torch.where(dq.abs() > 0.01, torch.sign(dq), torch.zeros_like(dq))
    cross = ((s * side) < 0).float()
    rate = cross / (2.0 * float(env.step_dt))
    fr = torch.where(reset.unsqueeze(-1), torch.zeros_like(fr), fr + a * (rate - fr))
    side = torch.where(s == 0, side, s)
    env._p16i_m1, env._p16i_m2, env._p16i_fr, env._p16i_side = m1, m2, fr, side
    std = (m2 - m1.square()).clamp(min=0.0).sqrt()
    v = effective_speed16i(env.command_manager.get_command(command_name), k_yaw)
    ref = gait_reference16i(v)
    parts = torch.stack([
        (std[:, 0:2].mean(1) / ref["thigh_f"]).clamp(max=1.0), (std[:, 2:4].mean(1) / ref["thigh_r"]).clamp(max=1.0),
        (std[:, 4:6].mean(1) / ref["calf_f"]).clamp(max=1.0), (std[:, 6:8].mean(1) / ref["calf_r"]).clamp(max=1.0)], dim=1)
    freq = torch.exp(-((fr.mean(1) - ref["f"]) / float(f_sigma)).square())
    gate = ((v - float(v_on)) / max(float(v_full) - float(v_on), 1e-6)).clamp(0.0, 1.0)
    return torch.nan_to_num(gate * ((1.0 - float(w_freq)) * parts.mean(1) + float(w_freq) * freq), nan=0.0)


def wheel_cap16i(v: torch.Tensor, w0: float, share_lo: float, v_lo: float, v_hi: float,
                 radius: float = 0.086) -> torch.Tensor:
    """Allowed |wheel speed| (rad/s) at forward command ``v``: w0 + share(v) |v| / R, share rising
    from ``share_lo`` at ``v_lo`` to 1 at ``v_hi`` (no limit from there: the 39.5 cap rules)."""
    k = ((v.abs() - float(v_lo)) / max(float(v_hi) - float(v_lo), 1e-6)).clamp(0.0, 1.0)
    share = float(share_lo) + (1.0 - float(share_lo)) * k
    cap = float(w0) + share * v.abs() / float(radius)
    return torch.where(v.abs() >= float(v_hi), torch.full_like(cap, 1e3), cap)


def wheel_share16i(env: "ManagerBasedRlEnv", wheel_cfg: SceneEntityCfg, command_name: str = "twist_target",
                   w0: float = 2.5, share_lo: float = 0.6, v_lo: float = 1.0, v_hi: float = 3.5,
                   scale: float = 5.0) -> torch.Tensor:
    """Mean over wheels of ((|omega| - cap) / scale)^2 above the low-speed cap. At 1 m/s the wheels
    may roll 60 % of the speed (9.5 rad/s), at 0 (turning on the spot) 2.5 rad/s, so a turn needs the
    legs. Soft (a cost, not a cap in the network): 16c's hard walking cap cost speed and reverse."""
    v = env.command_manager.get_command(command_name)[:, 0]
    cap = wheel_cap16i(v, w0, share_lo, v_lo, v_hi).unsqueeze(-1)
    w = env.scene[wheel_cfg.name].data.joint_vel[:, wheel_cfg.joint_ids].abs()
    pen = ((w - cap).clamp(min=0.0) / float(scale)).square().mean(dim=1)
    return torch.nan_to_num(pen.clamp(max=25.0), nan=0.0)


def _leg_targets(env) -> torch.Tensor:
    """Leg joint targets relative to the default pose (rad): raw action x scale, 12 per env."""
    out = []
    for name in LEG_ACTION_TERMS:
        t = env.action_manager.get_term(name)
        sc = t._scale if isinstance(t._scale, torch.Tensor) else torch.as_tensor(t._scale, device=env.device)
        out.append(t.raw_action * sc)
    return torch.cat(out, dim=1)


def leg_quiet16i(env: "ManagerBasedRlEnv", command_name: str = "twist", after_s: float = 0.15,
                 rate_scale: float = 0.02, cmd_zero: float = 0.05) -> torch.Tensor:
    """Before the run (zero command; no launch yet, or the launch lane holding before its step) and for ``after_s`` after the launch: sum over the
    12 leg joints of (target change per step / ``rate_scale`` rad)^2. The previous target is 0 (the
    default stance) at a reset, so a calf command on the first step costs in full; a slow change (a
    payload stance reached over ~0.5 s) costs little. After ``after_s`` the legs are free."""
    term = env.command_manager.get_term(command_name)
    cmd = env.command_manager.get_command(command_name)
    t = term.since_launch() if hasattr(term, "since_launch") else torch.full((env.num_envs,), 1e3, device=env.device)
    # before the run: no launch yet (t >= 999), or the launch lane's hold before its step (t < 0)
    pre = (cmd[:, :3].abs().amax(dim=1) < float(cmd_zero)) & ((t >= 999.0) | (t < 0.0))
    early = (t >= 0.0) & (t < float(after_s))
    q = _leg_targets(env)
    prev = getattr(env, "_p16i_prev_q", None)
    if prev is None or prev.shape != q.shape:
        prev = torch.zeros_like(q)
    prev = torch.where((env.episode_length_buf <= 1).unsqueeze(-1), torch.zeros_like(q), prev)
    env._p16i_prev_q = q.detach().clone()
    pen = ((q - prev) / float(rate_scale)).square().sum(dim=1).clamp(max=100.0)
    return torch.nan_to_num(pen * (pre | early).float(), nan=0.0)


def launch_damp16i(env: "ManagerBasedRlEnv", command_name: str = "twist", window_s: float = 1.0,
                   vz_scale: float = 0.15, w_scale: float = 0.5) -> torch.Tensor:
    """For ``window_s`` after a launch (fading 1 -> 0): (vz / vz_scale)^2 + (pitch rate^2 + roll rate^2)
    / w_scale^2. The body may not bob or pitch; the legs are not held to their launch angles (16h's
    ``launch_lock``), so they can start the stride at once."""
    term = env.command_manager.get_term(command_name)
    if not hasattr(term, "since_launch"):
        return torch.zeros(env.num_envs, device=env.device)
    t = term.since_launch()
    g = ((t >= 0.0) & (t < float(window_s))).float() * (1.0 - t / max(float(window_s), 1e-6)).clamp(0.0, 1.0)
    d = env.scene["robot"].data
    vz = (d.root_link_lin_vel_b[:, 2] / float(vz_scale)).square().clamp(max=10.0)
    w = (d.root_link_ang_vel_b[:, :2] / float(w_scale)).square().sum(dim=1).clamp(max=20.0)
    return torch.nan_to_num((vz + w) * g, nan=0.0)


def surface_level16i(env: "ManagerBasedRlEnv", sensor_name: str = "terrain_scan", deadband_deg: float = 2.0,
                     max_tilt_deg: float = 20.0) -> torch.Tensor:
    """Angle (rad) between the trunk's up axis and the ground's mean normal under it beyond the
    deadband: level on flat, parallel to the surface on a slope. The mean normal comes from the
    terrain scan's hits (1.6 x 1.0 m); it is tilted by at most ``max_tilt_deg`` from vertical (a riser
    edge is not a slope), and taken as vertical where nothing was hit."""
    s = env.scene[sensor_name].data
    n = s.normals_w
    hit = (s.distances >= 0.0).float().unsqueeze(-1)
    m = (n * hit).sum(dim=1)
    up = torch.zeros_like(m)
    up[:, 2] = 1.0
    norm = m.norm(dim=1, keepdim=True)
    m = torch.where(norm > 1e-3, m / norm.clamp(min=1e-6), up)
    cos_max = torch.cos(torch.deg2rad(torch.tensor(float(max_tilt_deg), device=m.device)))
    flat_ok = m[:, 2:3] >= cos_max
    m = torch.where(flat_ok, m, up)
    z_b = quat_apply(env.scene["robot"].data.root_link_quat_w, up)
    ang = torch.acos((z_b * m).sum(dim=1).clamp(-1.0, 1.0))
    db = float(torch.deg2rad(torch.tensor(float(deadband_deg))))
    return torch.nan_to_num((ang - db).clamp(min=0.0), nan=0.0)


__all__ = ["gait_ref16i", "gait_reference16i", "effective_speed16i", "wheel_cap16i", "wheel_share16i",
           "leg_quiet16i", "launch_damp16i", "surface_level16i"]
