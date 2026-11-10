"""VPIES actor with a skid-steer wheel feed-forward, trained from scratch.

The VPIES actor (``vpies.py``) plus a nominal wheel speed computed from the
velocity command (Yang et al., arXiv 2601.10723, Eq. 3; soumil's Phase3
stage 7), so the head's wheel outputs are residuals on it:

    v_nom(left)  = (vx_cmd - d * wz_cmd) / R
    v_nom(right) = (vx_cmd + d * wz_cmd) / R
    action_wheel = head_wheel + gain * clamp(v_nom, -v_max, v_max) / action_scale

``vx_cmd`` and ``wz_cmd`` are read from the newest command frame of the raw
actor vector. ``v_max`` is the speed the wheel can reach (40 rad/s): above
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


def newest_command_cols(term_dims: tuple[int, ...], history: int) -> tuple[int, int]:
    """(vx, wz) columns of the newest ``command`` frame in the term-major actor vector."""
    if tuple(term_dims) != tuple(d for _, d in ACTOR_TERMS):
        raise ValueError(
            f"the wheel feed-forward needs the dhav1w actor layout {list(ACTOR_TERMS)}; got term_dims {list(term_dims)}"
        )
    start = 0
    for name, dim in ACTOR_TERMS:
        if name == "command":
            newest = start + (history - 1) * dim
            return newest + 0, newest + 2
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
        **kwargs,
    ) -> None:
        super().__init__(obs, obs_groups, obs_set, output_dim, **kwargs)
        if output_dim <= max(WHEEL_ACTION_COLS):
            raise ValueError(f"output_dim {output_dim} has no wheel columns {WHEEL_ACTION_COLS}")
        vx_col, wz_col = newest_command_cols(self.term_dims, self.history_long)
        self.register_buffer("wheel_ff_cmd_idx", torch.tensor([vx_col, wz_col]), persistent=False)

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
        v_nom = x.index_select(-1, self.wheel_ff_cmd_idx) @ self.wheel_ff_weight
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

    def _mean(self, x: torch.Tensor) -> torch.Tensor:
        # _JitVpiesActor._mean in full (TorchScript has no super() calls) + feed-forward.
        v_nom = x.index_select(1, self.wheel_ff_cmd_idx) @ self.wheel_ff_weight
        ff = v_nom.clamp(-self.wheel_ff_max_speed, self.wheel_ff_max_speed) * self.wheel_ff_out_gain
        x = self.obs_normalizer(x)
        b = x.shape[0]
        seq = x.index_select(1, self.frame_index).view(b, self.history_long, self.frame_dim)
        h_short = self.short_encoder(seq[:, seq.shape[1] - self.history_short :].flatten(1))
        h_long = self.long_encoder(seq)
        v_hat = self.velocity_estimator(h_long)
        return self.mlp(torch.cat([h_short, h_long, seq[:, -1], v_hat], dim=-1)) + ff
