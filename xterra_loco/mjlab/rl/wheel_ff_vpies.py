"""VPIES actor with a skid-steer wheel feed-forward, trained from scratch.

The VPIES actor (``vpies.py``) plus a nominal wheel speed computed from the
velocity command (Yang et al., arXiv 2601.10723, Eq. 3; soumil's Phase3
stage 7), so the head's wheel outputs are residuals on it:

    v_nom(left)  = (vx_cmd - d * wz_cmd) / R
    v_nom(right) = (vx_cmd + d * wz_cmd) / R
    action_wheel = head_wheel + gain * clamp(v_nom, -v_max, v_max) / action_scale

``vx_cmd`` and ``wz_cmd`` are the MEAN command over the newest
``wheel_ff_window`` frames (25 = 0.5 s) of the raw actor vector, so a command
step becomes a linear ramp over the window instead of a one-step jump of the
wheel target (up to 35 rad/s at a 0 -> 3 m/s step, which saturates the 14 N.m
wheel and pitches the trunk). 0.5 s is about how fast the wheels can bring the
robot to 3 m/s on grip (~6-8 m/s^2); the head can still react at once. The
window uses the history the actor already gets, so there is no extra state and
training, the JIT file, sim2sim and hardware behave the same. On reset the
history is backfilled with the first frame (mjlab's CircularBuffer, and
sim2sim with ``history_backfill_first_frame``), so an episode that starts on
a moving command gets the full feed-forward at once; a step from a zero
command (standing -> dash) ramps. ``v_max`` is the speed the wheel can reach (40 rad/s): above
3.44 m/s the feed-forward stops asking for more and the head decides what the
wheels do. The leg outputs are untouched.

Unlike soumil's version, ``gain`` is fixed (no 0 -> 1 ramp): his ramp only
kept a warm-started policy that already drove the wheels from getting double
the speed. From scratch the head starts near zero, so the feed-forward is the
whole wheel command from the first step.

The feed-forward is added inside ``_mean``, so under ``mirror`` both branches
get it; it is itself mirror-equivariant (left and right swap, wz flips), so
the averaged mean carries it exactly.

Its coefficients are SAVED buffers (``wheel_ff_weight``, ``wheel_ff_out_gain``):
a plain VPIES checkpoint fails the strict load into this model (and back),
which blocks warm-starting a policy that already outputs full wheel speeds.
The deploy contract is unchanged: same input vector, same 16 raw actions; the
TorchScript export (``as_jit``) contains the feed-forward.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from tensordict import TensorDict

from .velocity_estimator import ACTOR_TERMS, WHEEL_ACTION_COLS, WHEEL_SIDE
from .vpies import VpiesActor, _JitVpiesActor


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
        **kwargs,
    ) -> None:
        super().__init__(obs, obs_groups, obs_set, output_dim, **kwargs)
        if output_dim <= max(WHEEL_ACTION_COLS):
            raise ValueError(f"output_dim {output_dim} has no wheel columns {WHEEL_ACTION_COLS}")
        self.wheel_ff_window = int(wheel_ff_window)
        cols = command_window_cols(self.term_dims, self.history_long, self.wheel_ff_window)
        self.register_buffer("wheel_ff_cmd_idx", torch.tensor(cols), persistent=False)

        # v_nom = cmd @ weight (rad/s), cmd = (vx, wz); zero on the leg columns.
        weight = torch.zeros(2, output_dim)
        out_gain = torch.zeros(output_dim)
        for col, side in zip(WHEEL_ACTION_COLS, WHEEL_SIDE):
            weight[0, col] = 1.0 / wheel_radius
            weight[1, col] = side * wheel_half_track / wheel_radius
            out_gain[col] = wheel_ff_gain / wheel_action_scale
        self.register_buffer("wheel_ff_weight", weight)
        self.register_buffer("wheel_ff_out_gain", out_gain)
        self.wheel_ff_max_speed = float(wheel_ff_max_speed)

    def wheel_feedforward(self, x: torch.Tensor) -> torch.Tensor:
        """Feed-forward actions (B, output_dim) from the raw flat actor vector."""
        cmd = x.index_select(-1, self.wheel_ff_cmd_idx).view(x.shape[0], 2, self.wheel_ff_window).mean(-1)
        v_nom = cmd @ self.wheel_ff_weight
        return v_nom.clamp(-self.wheel_ff_max_speed, self.wheel_ff_max_speed) * self.wheel_ff_out_gain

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
        self.register_buffer("wheel_ff_out_gain", m.wheel_ff_out_gain.clone())
        self.wheel_ff_max_speed: float = m.wheel_ff_max_speed
        self.wheel_ff_window: int = m.wheel_ff_window

    def _mean(self, x: torch.Tensor) -> torch.Tensor:
        # _JitVpiesActor._mean in full (TorchScript has no super() calls) + feed-forward.
        cmd = x.index_select(1, self.wheel_ff_cmd_idx).view(x.shape[0], 2, self.wheel_ff_window).mean(-1)
        v_nom = cmd @ self.wheel_ff_weight
        ff = v_nom.clamp(-self.wheel_ff_max_speed, self.wheel_ff_max_speed) * self.wheel_ff_out_gain
        x = self.obs_normalizer(x)
        b = x.shape[0]
        seq = x.index_select(1, self.frame_index).view(b, self.history_long, self.frame_dim)
        h_short = self.short_encoder(seq[:, seq.shape[1] - self.history_short :].flatten(1))
        h_long = self.long_encoder(seq)
        v_hat = self.velocity_estimator(h_long)
        return self.mlp(torch.cat([h_short, h_long, seq[:, -1], v_hat], dim=-1)) + ff
