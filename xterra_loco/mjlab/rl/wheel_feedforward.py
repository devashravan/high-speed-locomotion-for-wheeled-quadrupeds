"""Torque-compensated skid-steer wheel feed-forward (ported from Deva, ``deva-split-arch``).

Used by :class:`.velocity_estimator.VelocityEstimatorMLPModel` when its
``wheel_ff`` dict has ``compensated: True``; the wheel outputs of the policy are
then residuals on this target. Per wheel (side s = -1 left, +1 right):

    v_nom  = clamp((vx_cmd + s * d * wz_cmd) / R, -v_max, v_max)                    (1)
    w_roll = sign(v_nom) * min(|v_nom| / w_fade, 1) * (tau_r + b |v_nom|) / kd      (2)
    w_turn = s * tau_turn * tanh(wz_cmd / wz_ref) / kd                              (3)
    a_wheel = alpha * clamp(v_nom + w_roll + w_turn, -w_tot, w_tot) / action_scale

(1) is the skid-steer kinematics (Yang et al., arXiv 2601.10723, Eq. 3).
(2) and (3) exist because the wheel actuator is a velocity loop with gain kd
(0.5 N m s/rad): it only pushes by lagging its target, so a wheel that needs
torque tau settles tau / kd below it. (2): joint friction 0.2 N m + rolling
resistance ~0.56 N m; without it the wheel sat ~1.5 rad/s short (0.3 m/s at a
0.5 m/s command). (3): skid-steer turning drags the wheels sideways against a
Coulomb-like moment; Deva measured tau_turn 5 N m to start a turn in place.

``vx_cmd`` and ``wz_cmd`` are the mean over the newest ``window`` frames of the
actor's command history, so a command step becomes a ramp. Every term is
mirror-equivariant (left/right swap, wz flips), so it is exact under the mirror
actor. The constants are folded into buffers so the TorchScript export carries
the whole feed-forward.
"""

from __future__ import annotations

import torch

# Order of the scalars in the ``comp`` tensor.
COMP_FIELDS = (
    "max_speed",        # v_max: clamp on the kinematic speed (rad/s)
    "total_max_speed",  # w_tot: clamp on the compensated target (rad/s)
    "kd",               # wheel velocity-loop gain (N m s/rad)
    "roll_torque",      # tau_r (N m)
    "roll_damping",     # b (N m s/rad)
    "fade_speed",       # w_fade (rad/s)
    "turn_torque",      # tau_turn (N m)
    "turn_wz_ref",      # wz_ref (rad/s)
)

DEFAULT_COMP = {
    "max_speed": 40.0,
    "total_max_speed": 45.0,
    "kd": 0.5,
    "roll_torque": 0.76,
    "roll_damping": 0.0,
    "fade_speed": 1.0,
    "turn_torque": 5.0,
    "turn_wz_ref": 0.5,
    "window": 25,
}


def command_window_cols(actor_terms, history: int, window: int) -> list[int]:
    """Columns of the newest ``window`` command frames in the term-major actor
    vector: ``[vx (oldest -> newest)..., wz (oldest -> newest)...]``."""
    if not 1 <= window <= history:
        raise ValueError(f"wheel feed-forward window {window} must be in [1, history {history}]")
    start = 0
    for name, dim in actor_terms:
        if name == "command":
            frames = [start + h * dim for h in range(history - window, history)]
            return [f + 0 for f in frames] + [f + 2 for f in frames]
        start += dim * history
    raise ValueError("actor terms have no 'command' term")


def ff_buffers(output_dim: int, wheel_cols, wheel_side, half_track: float, radius: float,
               action_scale: float, comp: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(weight [2, O], side [O], out_gain [O], comp [8])`` for :func:`wheel_ff_actions`."""
    weight = torch.zeros(2, output_dim)
    side_vec = torch.zeros(output_dim)
    out_gain = torch.zeros(output_dim)
    for col, side in zip(wheel_cols, wheel_side):
        weight[0, col] = 1.0 / radius
        weight[1, col] = side * half_track / radius
        side_vec[col] = side
        out_gain[col] = 1.0 / action_scale
    c = {**DEFAULT_COMP, **comp}
    if c["kd"] <= 0.0 or c["fade_speed"] <= 0.0 or c["turn_wz_ref"] <= 0.0:
        raise ValueError("wheel feed-forward kd, fade_speed and turn_wz_ref must be > 0")
    comp_t = torch.tensor([float(c[k]) for k in COMP_FIELDS], dtype=torch.float32)
    return weight, side_vec, out_gain, comp_t


def wheel_ff_actions(cmd: torch.Tensor, weight: torch.Tensor, side: torch.Tensor,
                     out_gain: torch.Tensor, comp: torch.Tensor) -> torch.Tensor:
    """Feed-forward actions (B, O) from the window-mean command ``cmd`` (B, 2) =
    (vx, wz); zero on the leg columns. Shared by training and the TorchScript export."""
    v_max = float(comp[0])
    w_tot = float(comp[1])
    kd = comp[2]
    v = (cmd @ weight).clamp(-v_max, v_max)                                                  # (1)
    speed = v.abs()
    roll = torch.sign(v) * (speed / comp[5]).clamp(max=1.0) * (comp[3] + comp[4] * speed) / kd  # (2)
    turn = side * comp[6] * torch.tanh(cmd[:, 1:2] / comp[7]) / kd                           # (3)
    return (v + roll + turn).clamp(-w_tot, w_tot) * out_gain
