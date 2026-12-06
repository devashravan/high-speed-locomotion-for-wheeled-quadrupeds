"""VPIES actor with a torque-compensated skid-steer wheel feed-forward,
trained from scratch.

The VPIES actor (``vpies.py``) plus a wheel speed target computed from the
velocity command, so the head's wheel outputs are residuals on it. Per wheel
(side s = -1 left, +1 right):

    v_nom  = clamp((vx_cmd + s * d * wz_cmd) / R, -v_max, v_max)        (1)
    w_roll = sign(v_nom) * min(|v_nom| / w_fade, 1) * (tau_r + b |v_nom|) / kd   (2)
    w_turn = s * tau_turn * tanh(wz_cmd / wz_ref) / kd                    (3)
    action_wheel = head_wheel
                   + gain * clamp(v_nom + w_roll + w_turn, -w_tot, w_tot) / action_scale

(1) is the skid-steer kinematics (Yang et al., arXiv 2601.10723, Eq. 3;
the Phase3 stage 7 recipe). (2) and (3) are there because the wheel is not a
speed source: its actuator is a velocity loop with gain kd = 0.5 N m s/rad,
``tau = kd (w_target - w)``, so it only pushes by lagging its target. A wheel
that needs torque tau settles tau / kd below the target:

  (2) Rolling: joint friction (0.2 N m) + rolling resistance (0.01 m x the
      ~56 N a wheel carries) = tau_r ~0.76 N m, plus joint damping b w. With
      the bare (1) the wheel sat ~1.5-1.7 rad/s short: 0.26-0.34 m/s at a
      0.5 m/s command, which held the speed curriculum at 0.5 m/s. Faded in
      over |v_nom| < w_fade so a zero command stays zero.
  (3) Skid-steer turning drags the front and rear wheels sideways; the
      resisting moment is Coulomb (it hardly depends on the turn rate), so the
      torque is a saturating function of wz. With the bare (1) (+-2.3 rad/s at
      wz = 1) a turn in place never broke away. MuJoCo, legs held at the
      stance, nominal friction 0.8: tau_turn 5 N m starts a turn in place,
      8 N m reaches wz ~1.0; while driving at 1-2 m/s, 4 N m gives ~0.5
      rad/s. tau_turn is a middle value: the head corrects the rest, and
      friction (0.25-1.5 under randomisation) moves the answer by ~6x either
      way, which only the history can tell.

``vx_cmd`` and ``wz_cmd`` are the MEAN command over the newest
``wheel_ff_window`` frames (25 = 0.5 s) of the raw actor vector, so a command
step becomes a ramp over the window instead of a one-step jump of the wheel
target. On reset the history is backfilled with the first frame (mjlab's
CircularBuffer, and sim2sim with ``history_backfill_first_frame``). ``v_max``
(40 rad/s) is the speed the wheel can reach; the compensated target is clamped
at ``w_tot`` (45 rad/s, the no-load speed and the env's wheel clip). The leg
outputs are untouched.

``gain`` is fixed (no 0 -> 1 ramp): from scratch the head starts near zero, so
the feed-forward is the whole wheel command from the first step.

The feed-forward is added inside ``_mean``, so under ``mirror`` both branches
get it; every term is mirror-equivariant (left and right swap, wz flips), so
the averaged mean carries it exactly.

Its coefficients are SAVED buffers (``wheel_ff_weight``, ``wheel_ff_side``,
``wheel_ff_out_gain``, ``wheel_ff_comp``): a checkpoint loads only into the
feed-forward it was trained with (a plain VPIES or an uncompensated one fails
the strict load). The deploy contract is unchanged: same input vector, same 16
raw actions; the TorchScript export (``as_jit``) contains the feed-forward.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from tensordict import TensorDict

from .velocity_estimator import ACTOR_TERMS, WHEEL_ACTION_COLS, WHEEL_SIDE
from .vpies import VpiesActor, _JitVpiesActor

# Order of the scalars in the ``wheel_ff_comp`` buffer.
_COMP_FIELDS = (
    "max_speed",  # v_max, clamp on the kinematic speed (rad/s)
    "total_max_speed",  # w_tot, clamp on the compensated target (rad/s)
    "kd",  # wheel velocity-loop gain (N m s/rad)
    "roll_torque",  # tau_r (N m)
    "roll_damping",  # b (N m s/rad)
    "fade_speed",  # w_fade (rad/s)
    "turn_torque",  # tau_turn (N m)
    "turn_wz_ref",  # wz_ref (rad/s)
)


def command_window_cols(term_dims: tuple[int, ...], history: int, window: int) -> list[int]:
    """Columns of the newest ``window`` command frames in the term-major actor
    vector: ``[vx (oldest -> newest)..., wz (oldest -> newest)...]``."""
    if not 1 <= window <= history:
        raise ValueError(f"wheel_ff_window {window} must be in [1, history_long {history}]")
    if tuple(term_dims) != tuple(d for _, d in ACTOR_TERMS):
        raise ValueError(
            f"the wheel feed-forward needs the dhav1w actor layout {list(ACTOR_TERMS)}; got term_dims {list(term_dims)}"
        )
    start = 0
    for name, dim in ACTOR_TERMS:
        if name == "command":
            frames = [start + h * dim for h in range(history - window, history)]
            return [f + 0 for f in frames] + [f + 2 for f in frames]
        start += dim * history
    raise ValueError("ACTOR_TERMS has no 'command' term")


def wheel_ff_actions(
    cmd: torch.Tensor,
    weight: torch.Tensor,
    side: torch.Tensor,
    out_gain: torch.Tensor,
    comp: torch.Tensor,
) -> torch.Tensor:
    """Feed-forward actions (B, O) from the window-mean command ``cmd`` (B, 2) =
    (vx, wz). Zero on the leg columns (their weight, side and gain are 0).
    Shared by the training model and its TorchScript export."""
    v_max = float(comp[0])
    w_tot = float(comp[1])
    kd = comp[2]
    v = (cmd @ weight).clamp(-v_max, v_max)  # (1), rad/s
    speed = v.abs()
    roll = torch.sign(v) * (speed / comp[5]).clamp(max=1.0) * (comp[3] + comp[4] * speed) / kd  # (2)
    turn = side * comp[6] * torch.tanh(cmd[:, 1:2] / comp[7]) / kd  # (3)
    return (v + roll + turn).clamp(-w_tot, w_tot) * out_gain


def register_wheel_ff_buffers(
    module: nn.Module,
    output_dim: int,
    *,
    gain: float,
    half_track: float,
    radius: float,
    action_scale: float,
    max_speed: float,
    total_max_speed: float,
    kd: float,
    roll_torque: float,
    roll_damping: float,
    fade_speed: float,
    turn_torque: float,
    turn_wz_ref: float,
) -> None:
    """Register the feed-forward coefficients :func:`wheel_ff_actions` reads
    as saved buffers of ``module``: ``wheel_ff_weight`` (2, O),
    ``wheel_ff_side`` (O), ``wheel_ff_out_gain`` (O), ``wheel_ff_comp`` (the
    scalars, in ``_COMP_FIELDS`` order). Zero on the leg columns. Shared by
    every actor with the feed-forward."""
    if output_dim <= max(WHEEL_ACTION_COLS):
        raise ValueError(f"output_dim {output_dim} has no wheel columns {WHEEL_ACTION_COLS}")
    if kd <= 0.0 or fade_speed <= 0.0 or turn_wz_ref <= 0.0:
        raise ValueError("wheel_ff_kd, wheel_ff_fade_speed and wheel_ff_turn_wz_ref must be > 0")
    # v_nom = cmd @ weight (rad/s), cmd = (vx, wz); zero on the leg columns.
    weight = torch.zeros(2, output_dim)
    side_vec = torch.zeros(output_dim)
    out_gain = torch.zeros(output_dim)
    for col, side in zip(WHEEL_ACTION_COLS, WHEEL_SIDE):
        weight[0, col] = 1.0 / radius
        weight[1, col] = side * half_track / radius
        side_vec[col] = side
        out_gain[col] = gain / action_scale
    comp = torch.tensor(
        [max_speed, total_max_speed, kd, roll_torque, roll_damping, fade_speed, turn_torque, turn_wz_ref],
        dtype=torch.float32,
    )
    module.register_buffer("wheel_ff_weight", weight)
    module.register_buffer("wheel_ff_side", side_vec)
    module.register_buffer("wheel_ff_out_gain", out_gain)
    module.register_buffer("wheel_ff_comp", comp)


class WheelFFVpiesActor(VpiesActor):
    """``VpiesActor`` whose wheel outputs are residuals on a skid-steer feed-forward."""

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        wheel_ff_gain: float = 1.0,
        wheel_half_track: float = 0.1976,
        wheel_radius: float = 0.086,
        wheel_action_scale: float = 5.0,
        wheel_ff_max_speed: float = 40.0,
        wheel_ff_window: int = 25,
        wheel_ff_total_max_speed: float = 45.0,
        wheel_ff_kd: float = 0.5,
        wheel_ff_roll_torque: float = 0.0,
        wheel_ff_roll_damping: float = 0.0,
        wheel_ff_fade_speed: float = 1.0,
        wheel_ff_turn_torque: float = 0.0,
        wheel_ff_turn_wz_ref: float = 0.5,
        **kwargs,
    ) -> None:
        super().__init__(obs, obs_groups, obs_set, output_dim, **kwargs)
        register_wheel_ff_buffers(
            self,
            output_dim,
            gain=wheel_ff_gain,
            half_track=wheel_half_track,
            radius=wheel_radius,
            action_scale=wheel_action_scale,
            max_speed=wheel_ff_max_speed,
            total_max_speed=wheel_ff_total_max_speed,
            kd=wheel_ff_kd,
            roll_torque=wheel_ff_roll_torque,
            roll_damping=wheel_ff_roll_damping,
            fade_speed=wheel_ff_fade_speed,
            turn_torque=wheel_ff_turn_torque,
            turn_wz_ref=wheel_ff_turn_wz_ref,
        )
        self.wheel_ff_window = int(wheel_ff_window)
        cols = command_window_cols(self.term_dims, self.history_long, self.wheel_ff_window)
        self.register_buffer("wheel_ff_cmd_idx", torch.tensor(cols), persistent=False)

    def wheel_feedforward(self, x: torch.Tensor) -> torch.Tensor:
        """Feed-forward actions (B, output_dim) from the raw flat actor vector."""
        cmd = x.index_select(-1, self.wheel_ff_cmd_idx).view(x.shape[0], 2, self.wheel_ff_window).mean(-1)
        return wheel_ff_actions(cmd, self.wheel_ff_weight, self.wheel_ff_side, self.wheel_ff_out_gain, self.wheel_ff_comp)

    def _mean(self, x: torch.Tensor) -> torch.Tensor:
        return super()._mean(x) + self.wheel_feedforward(x)

    def as_jit(self) -> nn.Module:
        return _JitWheelFFVpiesActor(self)


class _JitWheelFFVpiesActor(_JitVpiesActor):
    """Deployment policy: ``_JitVpiesActor`` + the wheel feed-forward."""

    def __init__(self, m: WheelFFVpiesActor) -> None:
        super().__init__(m)
        self.register_buffer("wheel_ff_cmd_idx", m.wheel_ff_cmd_idx.clone())
        self.register_buffer("wheel_ff_weight", m.wheel_ff_weight.clone())
        self.register_buffer("wheel_ff_side", m.wheel_ff_side.clone())
        self.register_buffer("wheel_ff_out_gain", m.wheel_ff_out_gain.clone())
        self.register_buffer("wheel_ff_comp", m.wheel_ff_comp.clone())
        self.wheel_ff_window: int = m.wheel_ff_window

    def _mean(self, x: torch.Tensor) -> torch.Tensor:
        # _JitVpiesActor._mean in full (TorchScript has no super() calls) + feed-forward.
        cmd = x.index_select(1, self.wheel_ff_cmd_idx).view(x.shape[0], 2, self.wheel_ff_window).mean(-1)
        ff = wheel_ff_actions(cmd, self.wheel_ff_weight, self.wheel_ff_side, self.wheel_ff_out_gain, self.wheel_ff_comp)
        x = self.obs_normalizer(x)
        b = x.shape[0]
        seq = x.index_select(1, self.frame_index).view(b, self.history_long, self.frame_dim)
        h_short = self.short_encoder(seq[:, seq.shape[1] - self.history_short :].flatten(1))
        h_long = self.long_encoder(seq)
        v_hat = self.velocity_estimator(h_long)
        return self.mlp(torch.cat([h_short, h_long, seq[:, -1], v_hat], dim=-1)) + ff
