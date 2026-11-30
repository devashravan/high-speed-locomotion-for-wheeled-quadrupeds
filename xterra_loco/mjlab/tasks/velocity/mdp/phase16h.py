"""Phase16h terms: baseline B1 (p1_2159) continued. See ``docs/phase16h.md``.

* ``gait_ref16h``: member A's stride as a reference by speed (frequency, thigh and calf swing).
* ``stand_lock16h``: the stance before the run may not move (legs, wheels, body).
* ``wheel_ramp16h``: wheels spin up gently after a launch.
* ``touchdown_rim_match16h``: member A's touchdown term -- the cause of the wheel-joint spikes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

# p1_2159 on the flat ladder (DOD, latest evaluator), steady state at each command:
#   cmd  vx    f_Hz  thigh std F/R   calf std F/R
#   3   2.86   3.00  .003 / .007     .006 / .022    (rolling, legs still)
#   4   3.52   3.67  .055 / .059     .029 / .090    (half-started stride: its 4 m/s dip)
#   5   4.90   4.00  .148 / .120     .142 / .166
#   6   5.80   4.17  .196 / .127     .210 / .264
#   7   5.99   4.17  .199 / .122     .225 / .283
# Reference = its 5-6 m/s stride, started fully by 4 m/s (no half-started band).
REF_V = (3.5, 4.0, 5.0, 6.0)
REF_F = (3.4, 3.8, 4.0, 4.2)
REF_THIGH_F = (0.03, 0.10, 0.15, 0.20)
REF_THIGH_R = (0.03, 0.08, 0.12, 0.13)
REF_CALF_F = (0.03, 0.09, 0.14, 0.21)
REF_CALF_R = (0.04, 0.12, 0.17, 0.26)
LEGS_16H = (".*_hip_joint", ".*_thigh_joint", ".*_calf_joint")


def _interp(v: torch.Tensor, xs, ys) -> torch.Tensor:
    x = torch.tensor(xs, device=v.device, dtype=v.dtype)
    y = torch.tensor(ys, device=v.device, dtype=v.dtype)
    vc = v.clamp(float(xs[0]), float(xs[-1]))
    i = torch.searchsorted(x, vc.contiguous(), right=True).clamp(1, len(xs) - 1)
    x0, x1, y0, y1 = x[i - 1], x[i], y[i - 1], y[i]
    return y0 + (y1 - y0) * (vc - x0) / (x1 - x0).clamp(min=1e-6)


def gait_reference16h(v: torch.Tensor) -> dict[str, torch.Tensor]:
    return {"f": _interp(v, REF_V, REF_F), "thigh_f": _interp(v, REF_V, REF_THIGH_F),
            "thigh_r": _interp(v, REF_V, REF_THIGH_R), "calf_f": _interp(v, REF_V, REF_CALF_F),
            "calf_r": _interp(v, REF_V, REF_CALF_R)}


def gait_ref16h(env: "ManagerBasedRlEnv", joint_cfg: SceneEntityCfg, command_name: str = "twist_target",
                v_on: float = 3.5, v_full: float = 4.0, tau_s: float = 0.5, f_sigma: float = 0.6,
                w_freq: float = 0.3) -> torch.Tensor:
    """member A's stride at the commanded speed: (1 - w_freq) x mean over (front thigh, rear thigh,
    front calf, rear calf) of min(swing std / reference, 1) + w_freq x exp(-((f - f_ref)/f_sigma)^2),
    gated from ``v_on`` to ``v_full`` m/s. ``joint_cfg`` = 8 joints in the order FL, FR, RL, RR thigh,
    then FL, FR, RL, RR calf. Swing std from an EMA (``tau_s``); stride frequency from the rate of
    the thighs crossing their own EMA mean (two crossings per stride)."""
    q = env.scene[joint_cfg.name].data.joint_pos[:, joint_cfg.joint_ids]
    a = float(env.step_dt) / max(float(tau_s), 1e-6)
    m1 = getattr(env, "_p16h_m1", None)
    if m1 is None or m1.shape != q.shape:
        m1, m2 = q.clone(), q.square()
        fr = torch.zeros(q.shape[0], 4, device=q.device)
        side = torch.zeros(q.shape[0], 4, device=q.device)
    else:
        m2, fr, side = env._p16h_m2, env._p16h_fr, env._p16h_side
    reset = env.episode_length_buf <= 1
    m1 = torch.where(reset.unsqueeze(-1), q, m1 + a * (q - m1))
    m2 = torch.where(reset.unsqueeze(-1), q.square(), m2 + a * (q.square() - m2))
    dq = q[:, :4] - m1[:, :4]
    s = torch.where(dq.abs() > 0.01, torch.sign(dq), torch.zeros_like(dq))   # 0.01 rad deadband: no jitter crossings
    cross = ((s * side) < 0).float()
    rate = cross / (2.0 * float(env.step_dt))                     # strides per second, per step
    fr = torch.where(reset.unsqueeze(-1), torch.zeros_like(fr), fr + a * (rate - fr))
    side = torch.where(s == 0, side, s)
    env._p16h_m1, env._p16h_m2, env._p16h_fr, env._p16h_side = m1, m2, fr, side
    std = (m2 - m1.square()).clamp(min=0.0).sqrt()
    v = env.command_manager.get_command(command_name)[:, 0]
    ref = gait_reference16h(v)
    parts = torch.stack([
        (std[:, 0:2].mean(1) / ref["thigh_f"]).clamp(max=1.0), (std[:, 2:4].mean(1) / ref["thigh_r"]).clamp(max=1.0),
        (std[:, 4:6].mean(1) / ref["calf_f"]).clamp(max=1.0), (std[:, 6:8].mean(1) / ref["calf_r"]).clamp(max=1.0)], dim=1)
    freq = torch.exp(-((fr.mean(1) - ref["f"]) / float(f_sigma)).square())
    gate = ((v - float(v_on)) / max(float(v_full) - float(v_on), 1e-6)).clamp(0.0, 1.0)
    return torch.nan_to_num(gate * ((1.0 - float(w_freq)) * parts.mean(1) + float(w_freq) * freq), nan=0.0)


def stand_lock16h(env: "ManagerBasedRlEnv", leg_cfg: SceneEntityCfg, wheel_cfg: SceneEntityCfg,
                  command_name: str = "twist", q_free: float = 0.10, q_scale: float = 0.10,
                  qd_scale: float = 0.5, w_scale: float = 2.0, vz_scale: float = 0.05, wy_scale: float = 0.2,
                  cmd_zero: float = 0.05, settle_s: float = 0.5) -> torch.Tensor:
    """Before the run (zero command, no launch yet this episode) the stance may not MOVE: leg joint
    speed, wheel spin, vertical speed and pitch rate cost (squared, scaled), and so does drifting more
    than ``q_free`` rad from the default stance (p1_2159 stands 0.06-0.11 rad off it, 0.32 with 20 kg
    on the front calves). Applies to every env, payload ones included: the evaluator's dash, payload
    and every other run start from this stance. The first ``settle_s`` after a reset (the drop onto
    the wheels from the spawn height) is free."""
    term = env.command_manager.get_term(command_name)
    cmd = env.command_manager.get_command(command_name)
    still = cmd[:, :3].abs().amax(dim=1) < float(cmd_zero)
    if hasattr(term, "since_launch"):
        still = still & (term.since_launch() >= 999.0)
    still = still & (env.episode_length_buf.float() * float(env.step_dt) > float(settle_s))
    d = env.scene[leg_cfg.name].data
    dev = (d.joint_pos[:, leg_cfg.joint_ids] - d.default_joint_pos[:, leg_cfg.joint_ids]).abs()
    pen_q = ((dev - float(q_free)).clamp(min=0.0) / float(q_scale)).square().sum(dim=1)
    pen_q = pen_q + (d.joint_vel[:, leg_cfg.joint_ids] / float(qd_scale)).square().mean(dim=1)
    w = env.scene[wheel_cfg.name].data.joint_vel[:, wheel_cfg.joint_ids]
    pen_w = (w / float(w_scale)).square().mean(dim=1)
    pen_b = (d.root_link_lin_vel_b[:, 2] / float(vz_scale)).square() + (d.root_link_ang_vel_b[:, 1] / float(wy_scale)).square()
    return torch.nan_to_num((pen_q + pen_w + pen_b).clamp(max=50.0) * still.float(), nan=0.0)


def wheel_ramp16h(env: "ManagerBasedRlEnv", wheel_cfg: SceneEntityCfg, command_name: str = "twist",
                  w0: float = 4.0, rate: float = 60.0, window_s: float = 0.8, scale: float = 5.0) -> torch.Tensor:
    """Inside the launch window: mean over wheels of ((|omega| - (w0 + rate * t)) / scale)^2 above the
    allowed ramp (0 below it). p1_2159 has 3-4 rad/s 0.1 s after a step to 6-7 m/s and squats
    0.6-3.7 cm; p16g_700 has 29 rad/s and squats 4-17 cm (rear calves fold up to 0.63 rad)."""
    term = env.command_manager.get_term(command_name)
    if not hasattr(term, "since_launch"):
        return torch.zeros(env.num_envs, device=env.device)
    t = term.since_launch()
    inside = ((t >= 0.0) & (t < float(window_s))).float()
    w = env.scene[wheel_cfg.name].data.joint_vel[:, wheel_cfg.joint_ids].abs()
    allowed = (float(w0) + float(rate) * t.clamp(min=0.0)).unsqueeze(-1)
    pen = ((w - allowed).clamp(min=0.0) / float(scale)).square().mean(dim=1)
    return torch.nan_to_num(pen.clamp(max=25.0) * inside, nan=0.0)


def touchdown_rim_match16h(env: "ManagerBasedRlEnv", sensor_name: str, site_cfg: SceneEntityCfg,
                           wheel_body_cfg: SceneEntityCfg, wheel_radius: float = 0.086,
                           max_slip: float = 5.0) -> torch.Tensor:
    """member A's ``touchdown_rim_match`` (p1_2159's env, weight -0.5): braking slip of the wheels that
    touch down this step, sum of relu(v_patch_fwd)^2. ``v_patch = v_axle + omega_wheel x (-R z)`` uses
    the wheel BODY's absolute spin (wheel joint + the leg's rotation), so a rim that lands spinning
    the wrong way for the ground -- what makes the wheel joint spike above 40 rad/s when the calf
    swings fast -- costs, while stance propulsion by leg sweep stays free (first-contact step only).
    Site and body orders must match the sensor's (FL, FR, RL, RR)."""
    asset = env.scene[site_cfg.name]
    sensor = env.scene[sensor_name]
    first = sensor.compute_first_contact(env.step_dt)
    v_axle = asset.data.site_lin_vel_w[:, site_cfg.site_ids, :]
    omega = asset.data.body_link_ang_vel_w[:, wheel_body_cfg.body_ids, :]
    down = torch.zeros_like(v_axle)
    down[..., 2] = -float(wheel_radius)
    v_patch = v_axle + torch.cross(omega, down, dim=-1)
    yaw = asset.data.heading_w
    fwd = torch.stack((torch.cos(yaw), torch.sin(yaw)), dim=-1)
    v_fwd = (v_patch[..., :2] * fwd[:, None, :]).sum(-1)
    brake = torch.clamp(v_fwd, min=0.0, max=float(max_slip))
    return torch.nan_to_num((first.float() * brake.square()).sum(dim=1), nan=0.0)


__all__ = ["gait_ref16h", "gait_reference16h", "stand_lock16h", "wheel_ramp16h", "touchdown_rim_match16h"]
