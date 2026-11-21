"""Split-head VPIES actor: a leg head and a wheel head, each with its own
dual-timescale encoders and velocity estimator.

The forward command is split between the wheels and the legs on every frame of
the history (R = wheel radius, cap = ``split_cap`` rad/s):

    v_wheels = sign(vx) * min(|vx|, cap * R)                               (1)
    v_legs   = vx - v_wheels                                               (2)

A non-slipping stance wheel moves the robot at its rolling speed w R plus the
speed its leg sweeps the axle backward, so (1) is what the wheels can carry
and (2) is what the legs must add. At 34 rad/s a trot with 10 kg on top still
has positive net wheel thrust; above ~35 it has none.

Wheel path (the VPIES encoders f_S, f_L and estimator f_V of ``vpies.py``):
    frames:  the full 60-d frame, command vx replaced by v_wheels
    head:    MLP([h_short, h_long, o_t, v_body_hat]) -> 4 wheel residuals
             + the skid-steer feed-forward of ``wheel_ff_vpies.py`` on the
             window mean of (v_wheels, wz), the sum soft-limited to
             ``wheel_target_max`` (:func:`soft_limit`)
    f_V:     body velocity (vx, vy, vz), label group ``vel_target``

Leg path (its own encoders and estimator):
    frames:  48-d, leg columns only: command (v_legs, vy, wz), gyro, gravity,
             12 leg joint positions, 12 velocities, 12 last actions, pose cmd
    head:    MLP([h_short, h_long, o_t, v_legs_hat]) -> 12 leg actions
    f_V:     (vx - mean wheel speed x R, vy, vz), label ``leg_vel_target``.
             Without slip that is the axle sweep speed, the same quantity
             with the wheels locked (stage 1) or rolling (stage 2).

The leg path never sees a wheel joint, a wheel action or v_wheels, so its
inputs do not jump when the wheels unlock.

Stages (``wheels_locked``, a cfg flag; parameter shapes are identical, so a
stage 1 checkpoint warm-starts stage 2 under the strict load):
  - Stage 1 (True): cap 0, so v_legs = vx; the wheel outputs are exactly 0
    (no head, no feed-forward), sampled wheel actions are replaced by the mean,
    the wheel std gets no gradient and the wheel encoders and head are frozen.
    The env holds the wheels still.
  - Stage 2 (False): cap ``split_cap``; the wheel head's last layer was
    initialised to zero and never trained, so the wheel targets start as the
    feed-forward alone. The runner resets the wheel std on the warm start.
``wheels_locked`` and the cap are non-persistent buffers, so a warm start
never overwrites them with the donor's values.

Mirror: ``VpiesActor.forward`` combines f(s) and M_a f(M_s s); the split and
the masking are inside f, and both commute with the mirror (vx and the wheel
speeds are mirror-invariant, the leg columns permute among themselves).
``mirror_bias`` b weights them (0.5 + b) / (0.5 - b) instead of 0.5 / 0.5. An
exactly equivariant mean maps a left/right symmetric state (standing at the
default pose, command (vx, 0, 0), no noise) to a symmetric action, so it
cannot pick a first diagonal: it bowed both front legs together until the
fall grew numerical noise into a trot (stage 1 run 2026-11-16_15-46-19,
+13 deg pitch on a noise-free 3 m/s start; 0.005 rad of encoder bias was
enough to start cleanly). b = 0.05 leaves f's anti-symmetric part in the
mean as that seed. Training never shows it (action noise breaks the
symmetry), so b is a fixed constant, not learned.
A constant b also biases the running gait: run 2026-11-16_19-10-23 (b 0.05)
yawed +14 deg in 13 s at 3 m/s on flat, -0.3 deg with b set to 0, which in
turn held the legs mirror-identical for 0.9 s after a step command. So b is
gated on motion (``mirror_bias_gate_speed``): b(s) = b exp(-(v / gate)^2),
v the mean leg joint-speed norm over the last ``mirror_bias_window`` frames.
At 4 rad/s: standing (v ~0.7) ~0.97 b, trotting (11-15 rad/s) ~0. b(s) is
mirror-invariant, so the running policy is exactly equivariant.

Diagonal offset (``diagonal_obs_offset`` d, rad), the soft-lock ladder's
symmetry breaker in place of ``mirror_bias``: d is added to the FL and RR
thigh and calf ``joint_pos`` inputs of every history frame BEFORE the mirror,

    a(s) = 0.5 [f(s + d) + M_a f(M_s (s + d))].

M_s d (FR / RL offset) != d, so a symmetric state no longer maps to a
symmetric action. Added after the mirror, to each branch, it would cancel.
At 0.005 rad it is half the actor's joint_pos noise (+-0.01) and a third of
the encoder-bias range (+-0.015), so the policy never sees an input it was
not trained on, and nothing has to be gated: it is on in training, play and
deploy alike (a buffer in the JIT). model_4500 (b 0.05) re-run with b 0 and
d 0.005: clean noise-free start, -1.6 deg of yaw in 10.5 s at 3 m/s.

Wheel target limit: the cap bounds only the feed-forward's speed input; its
loss compensation and the head's residual come on top, and the env clips
only at +-45 rad/s. Stage 2 run 2026-11-17_22-12-58 (cap 34) commanded
40-43 rad/s, so the wheels spun near no-load with their torque saturated and
gave the legs nothing to push against. ``wheel_target_max`` (rad/s, 0 = off)
bends the wheel targets smoothly above ``wheel_target_knee`` towards it: a
hard clamp would pass no gradient to a head output above it.

Export: ``as_jit`` -> ``_JitSplitVpiesActor``, the whole network. Input is
the term-major actor vector deploy.yaml describes, output the 16 raw actions.
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.modules import MLP, HiddenState

from .velocity_estimator import ACTOR_TERMS, WHEEL_ACTION_COLS
from .vpies import LongEncoder
from .wheel_ff_vpies import WheelFFVpiesActor, wheel_ff_actions

NUM_ACTIONS = 16
LEG_ACTION_COLS = tuple(c for c in range(NUM_ACTIONS) if c not in WHEEL_ACTION_COLS)
# FL and RR thigh and calf in the 16-joint order ([hip, thigh, calf, wheel] x
# FL FR RL RR): the joints ``diagonal_obs_offset`` is added to.
DIAGONAL_OFFSET_COLS = (1, 2, 13, 14)


def _frame_offsets() -> dict[str, int]:
    """Offset of each actor term inside one frame-major frame."""
    off, out = 0, {}
    for name, dim in ACTOR_TERMS:
        out[name] = off
        off += dim
    return out


def leg_frame_index() -> list[int]:
    """Columns of a 60-d frame kept in the 48-d leg frame (command first)."""
    o = _frame_offsets()
    idx = [o["command"] + i for i in range(3)]
    idx += [o["base_ang_vel"] + i for i in range(3)]
    idx += [o["projected_gravity"] + i for i in range(3)]
    for term in ("joint_pos", "joint_vel", "actions"):
        idx += [o[term] + c for c in LEG_ACTION_COLS]
    idx += [o["pose_commands"] + i for i in range(3)]
    return idx


def soft_limit(t: torch.Tensor, knee: float, limit: float) -> torch.Tensor:
    """Identity for |t| <= knee; above, sign(t) (knee + w u / sqrt(1 + u^2)),
    u = (|t| - knee) / w, w = limit - knee: slope 1 at the knee, approaching
    ``limit``. The slope (1 + u^2)^-1.5 falls off polynomially, not like
    tanh's exponential tail (float32 tanh is flat ~5 widths out), so an
    output pushed far past the limit still gets pulled back."""
    width = limit - knee
    a = t.abs()
    u = (a - knee) / width
    bent = torch.sign(t) * (knee + width * u * torch.rsqrt(1.0 + u * u))
    return torch.where(a > knee, bent, t)


def split_forward_command(vx: torch.Tensor, cap_speed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(v_wheels, v_legs) from vx (any shape), ``cap_speed`` = cap x R (m/s), Eqs. (1)-(2)."""
    v_wheels = torch.sign(vx) * torch.minimum(vx.abs(), cap_speed)
    return v_wheels, vx - v_wheels


class SplitVpiesActor(WheelFFVpiesActor):
    """``WheelFFVpiesActor`` split into a leg head and a wheel head."""

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        wheels_locked: bool = False,
        split_cap: float = 34.0,
        wheel_hidden_dims: tuple[int, ...] = (256, 128, 64),
        leg_short_hidden_dims: tuple[int, ...] = (128,),
        leg_short_out_dim: int = 64,
        leg_long_frame_hidden_dims: tuple[int, ...] = (64,),
        leg_long_channels: int = 32,
        leg_long_out_dim: int = 64,
        leg_est_hidden_dims: tuple[int, ...] = (128, 64, 32),
        leg_vel_target_group: str = "leg_vel_target",
        unlock_wheel_std: float = 0.2,
        mirror_bias: float = 0.0,
        mirror_bias_gate_speed: float = 0.0,
        mirror_bias_window: int = 5,
        joint_vel_obs_scale: float = 0.05,
        diagonal_obs_offset: float = 0.0,
        wheel_target_max: float = 0.0,
        wheel_target_knee: float = 0.0,
        **kwargs,
    ) -> None:
        super().__init__(obs, obs_groups, obs_set, output_dim, **kwargs)
        if wheel_target_max < 0.0 or (wheel_target_max > 0.0 and not 0.0 < wheel_target_knee < wheel_target_max):
            raise ValueError(
                f"need wheel_target_max = 0 (off) or 0 < wheel_target_knee < wheel_target_max, "
                f"got {wheel_target_knee}, {wheel_target_max}"
            )
        # In action units (rad/s / wheel action scale), as the head and the
        # feed-forward produce them.
        wheel_scale = float(kwargs.get("wheel_action_scale", 5.0))
        self.wheel_target_max = float(wheel_target_max) / wheel_scale
        self.wheel_target_knee = float(wheel_target_knee) / wheel_scale
        if output_dim != NUM_ACTIONS:
            raise ValueError(f"SplitVpiesActor needs {NUM_ACTIONS} actions, got {output_dim}")
        if self.obs_normalization:
            raise ValueError("SplitVpiesActor needs obs_normalization=False: the split reads raw vx")
        if split_cap <= 0.0:
            raise ValueError("split_cap must be > 0 (stage 1 locks the wheels with wheels_locked)")
        if not 0.0 <= mirror_bias < 0.5:
            raise ValueError(f"mirror_bias must be in [0, 0.5), got {mirror_bias}")
        if mirror_bias > 0.0 and not self.mirror:
            raise ValueError("mirror_bias needs mirror=True")
        self.mirror_bias = float(mirror_bias)
        if mirror_bias_gate_speed < 0.0:
            raise ValueError(f"mirror_bias_gate_speed must be >= 0, got {mirror_bias_gate_speed}")
        if not 1 <= int(mirror_bias_window) <= self.history_long:
            raise ValueError(f"mirror_bias_window must be in [1, {self.history_long}]")
        # Gate width in actor-obs units (the joint_vel term is scaled by
        # joint_vel_obs_scale; the runner checks it against the env).
        self.mirror_bias_gate_speed = float(mirror_bias_gate_speed)
        self.joint_vel_obs_scale = float(joint_vel_obs_scale)
        self.mirror_bias_gate_obs = self.mirror_bias_gate_speed * self.joint_vel_obs_scale
        self.mirror_bias_window = int(mirror_bias_window)
        activation = kwargs.get("activation", "elu")
        hidden_dims = tuple(kwargs.get("hidden_dims", (512, 256, 128)))
        long_kernels = tuple(kwargs.get("long_kernels", (8, 5, 5)))
        long_strides = tuple(kwargs.get("long_strides", (4, 1, 1)))
        radius = float(kwargs.get("wheel_radius", 0.086))

        self.wheels_locked = bool(wheels_locked)
        self.leg_vel_target_group = leg_vel_target_group
        self.unlock_wheel_std = float(unlock_wheel_std)
        cap_speed = 0.0 if self.wheels_locked else float(split_cap) * radius
        self.register_buffer("split_cap_speed", torch.tensor(cap_speed), persistent=False)

        # Frame columns: the leg frame keeps the command first so v_legs can
        # replace column 0; ``leg_rest_idx`` is everything after it.
        leg_idx = leg_frame_index()
        self.leg_frame_dim = len(leg_idx)
        self.register_buffer("leg_rest_idx", torch.tensor(leg_idx[1:], dtype=torch.long), persistent=False)
        o = _frame_offsets()
        self.wz_col = o["command"] + 2
        self.register_buffer(
            "leg_jv_idx", torch.tensor([o["joint_vel"] + c for c in LEG_ACTION_COLS], dtype=torch.long),
            persistent=False,
        )

        # Diagonal offset on the flat term-major input (frame_index maps it to
        # frame-major, so frame column f of every frame gets frame_off[f]).
        if diagonal_obs_offset != 0.0 and self.term_dims != tuple(d for _, d in ACTOR_TERMS):
            raise ValueError(f"diagonal_obs_offset needs the dhav1w actor layout {list(ACTOR_TERMS)}")
        self.diagonal_obs_offset = float(diagonal_obs_offset)
        frame_off = torch.zeros(self.frame_dim)
        frame_off[[o["joint_pos"] + c for c in DIAGONAL_OFFSET_COLS]] = self.diagonal_obs_offset
        obs_offset = torch.zeros(self.obs_dim)
        obs_offset[self.frame_index] = frame_off.repeat(self.history_long)
        self.register_buffer("obs_offset", obs_offset, persistent=False)

        # Output assembly: out = leg @ P_leg + wheel @ P_wheel.
        p_leg = torch.zeros(len(LEG_ACTION_COLS), NUM_ACTIONS)
        for i, c in enumerate(LEG_ACTION_COLS):
            p_leg[i, c] = 1.0
        p_wheel = torch.zeros(len(WHEEL_ACTION_COLS), NUM_ACTIONS)
        for i, c in enumerate(WHEEL_ACTION_COLS):
            p_wheel[i, c] = 1.0
        self.register_buffer("leg_scatter", p_leg, persistent=False)
        self.register_buffer("wheel_scatter", p_wheel, persistent=False)
        wheel_mask = torch.zeros(NUM_ACTIONS, dtype=torch.bool)
        wheel_mask[list(WHEEL_ACTION_COLS)] = True
        self.register_buffer("wheel_action_mask", wheel_mask, persistent=False)

        # Heads. MLPModel built one 16-output ``mlp``; it is replaced by two.
        del self.mlp
        wheel_latent = self.short_out_dim + self.long_out_dim + self.frame_dim + 3
        self.wheel_mlp = MLP(wheel_latent, len(WHEEL_ACTION_COLS), wheel_hidden_dims, activation)
        last = self.wheel_mlp[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

        self.leg_short_out_dim = int(leg_short_out_dim)
        self.leg_long_out_dim = int(leg_long_out_dim)
        self.leg_short_encoder = MLP(
            self.history_short * self.leg_frame_dim, self.leg_short_out_dim, leg_short_hidden_dims, activation
        )
        self.leg_long_encoder = LongEncoder(
            self.leg_frame_dim,
            self.history_long,
            tuple(leg_long_frame_hidden_dims),
            int(leg_long_channels),
            long_kernels,
            long_strides,
            self.leg_long_out_dim,
            activation,
        )
        self.leg_velocity_estimator = MLP(self.leg_long_out_dim, 3, leg_est_hidden_dims, activation)
        leg_latent = self.leg_short_out_dim + self.leg_long_out_dim + self.leg_frame_dim + 3
        self.leg_mlp = MLP(leg_latent, len(LEG_ACTION_COLS), hidden_dims, activation)

        if self.wheels_locked:
            for module in (self.short_encoder, self.long_encoder, self.wheel_mlp):
                for p in module.parameters():
                    p.requires_grad_(False)
            # The sampled wheel actions are the mean (0), so their log-prob
            # depends on the wheel std alone; with no gradient it stays fixed
            # and the wheels drop out of the PPO ratio.
            self._std_tensor().register_hook(self._zero_wheel_std_grad)

    # ------------------------------------------------------------ helpers
    def _std_tensor(self) -> nn.Parameter:
        dist = self.distribution
        if getattr(dist, "std_type", None) == "scalar":
            return dist.std_param
        if getattr(dist, "std_type", None) == "log":
            return dist.log_std_param
        raise ValueError("SplitVpiesActor needs a GaussianDistribution with a learned std vector")

    def _actor_input(self, obs: TensorDict) -> torch.Tensor:
        """Flat actor vector plus the diagonal offset, before the mirror."""
        return super()._actor_input(obs) + self.obs_offset

    def _zero_wheel_std_grad(self, grad: torch.Tensor) -> torch.Tensor:
        return grad.masked_fill(self.wheel_action_mask, 0.0)

    def set_wheel_std(self, std: float) -> None:
        """Set the wheel action std (used by the runner when the wheels unlock)."""
        p = self._std_tensor()
        value = float(std) if self.distribution.std_type == "scalar" else float(torch.log(torch.tensor(std)))
        with torch.no_grad():
            p[self.wheel_action_mask] = value

    def split_frames(self, seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(leg_seq (B, H, 48), wheel_seq (B, H, 60)) from a frame-major history."""
        v_wheels, v_legs = split_forward_command(seq[..., 0], self.split_cap_speed)
        wheel_seq = torch.cat([v_wheels.unsqueeze(-1), seq[..., 1:]], dim=-1)
        leg_seq = torch.cat([v_legs.unsqueeze(-1), seq.index_select(-1, self.leg_rest_idx)], dim=-1)
        return leg_seq, wheel_seq

    def encode_legs(self, leg_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h_short = self.leg_short_encoder(leg_seq[:, -self.history_short :].flatten(1))
        h_long = self.leg_long_encoder(leg_seq[:, -self.history_long :])
        return h_short, h_long

    # ---------------------------------------------------------- estimators
    def estimate_velocity(self, obs: TensorDict, mirrored: bool = False) -> torch.Tensor:
        """Body velocity f_V(sg(h_long)) of the wheel path; gradient reaches f_V only."""
        with torch.no_grad():
            _, wheel_seq = self.split_frames(self.frames(obs, mirrored))
            _, h_long = self.encode(wheel_seq)
        return self.velocity_estimator(h_long)

    def estimate_leg_velocity(self, obs: TensorDict, mirrored: bool = False) -> torch.Tensor:
        """(vx - mean wheel speed x R, vy, vz) from the leg path; gradient reaches its f_V only."""
        with torch.no_grad():
            leg_seq, _ = self.split_frames(self.frames(obs, mirrored))
            _, h_long = self.encode_legs(leg_seq)
        return self.leg_velocity_estimator(h_long)

    # ------------------------------------------------------------- forward
    def mirror_bias_weight(self, x: torch.Tensor) -> torch.Tensor:
        """(B, 1) mirror bias b(s) = mirror_bias * exp(-(v / gate)^2), v the
        mean over the last ``mirror_bias_window`` frames of the leg joint-speed
        norm (actor-obs units). Mirror-invariant (the mirror permutes and
        flips joint speeds), so b(s) = b(M_s s). No gate: the constant."""
        if self.mirror_bias_gate_obs <= 0.0:
            return torch.full((x.shape[0], 1), self.mirror_bias, device=x.device, dtype=x.dtype)
        seq = self._frames_flat(x)[:, -self.mirror_bias_window :]
        v = seq.index_select(-1, self.leg_jv_idx).square().sum(dim=-1).sqrt().mean(dim=-1, keepdim=True)
        return self.mirror_bias * torch.exp(-torch.square(v / self.mirror_bias_gate_obs))

    def _mirror_combine(self, x: torch.Tensor, f_s: torch.Tensor, f_ms: torch.Tensor) -> torch.Tensor:
        """``(0.5 + b) f(s) + (0.5 - b) M_a f(M_s s)``, b = :meth:`mirror_bias_weight`."""
        b = self.mirror_bias_weight(x)
        return (0.5 + b) * f_s + (0.5 - b) * f_ms.index_select(-1, self.mirror_act_idx) * self.mirror_act_sgn

    def forward(
        self,
        obs: TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state: HiddenState = None,
        stochastic_output: bool = False,
    ) -> torch.Tensor:
        out = super().forward(obs, masks, hidden_state, stochastic_output)
        if stochastic_output and self.wheels_locked:
            # No exploration on locked wheels: the action is the mean, 0.
            out = out.masked_fill(self.wheel_action_mask, 0.0)
        return out

    def leg_actions(self, leg_seq: torch.Tensor) -> torch.Tensor:
        h_short, h_long = self.encode_legs(leg_seq)
        with torch.no_grad():
            v_hat = self.leg_velocity_estimator(h_long)  # detached: PPO never trains f_V
        return self.leg_mlp(torch.cat([h_short, h_long, leg_seq[:, -1], v_hat], dim=-1))

    def wheel_actions(self, wheel_seq: torch.Tensor) -> torch.Tensor:
        """Wheel head residuals scattered into 16 columns, plus the feed-forward."""
        h_short, h_long = self.encode(wheel_seq)
        with torch.no_grad():
            v_hat = self.velocity_estimator(h_long)
        res = self.wheel_mlp(torch.cat([h_short, h_long, wheel_seq[:, -1], v_hat], dim=-1))
        window = wheel_seq[:, -self.wheel_ff_window :]
        cmd = torch.stack([window[..., 0].mean(-1), window[..., self.wz_col].mean(-1)], dim=-1)
        ff = wheel_ff_actions(cmd, self.wheel_ff_weight, self.wheel_ff_side, self.wheel_ff_out_gain, self.wheel_ff_comp)
        out = res @ self.wheel_scatter + ff  # leg columns are 0 and stay 0
        if self.wheel_target_max > 0.0:
            out = soft_limit(out, self.wheel_target_knee, self.wheel_target_max)
        return out

    def _mean(self, x: torch.Tensor) -> torch.Tensor:
        """16 mean actions for flat actor vectors (no mirror)."""
        leg_seq, wheel_seq = self.split_frames(self._frames_flat(x))
        out = self.leg_actions(leg_seq) @ self.leg_scatter
        if not self.wheels_locked:
            out = out + self.wheel_actions(wheel_seq)
        return out

    def get_latent(
        self, obs: TensorDict, masks: torch.Tensor | None = None, hidden_state: HiddenState = None
    ) -> torch.Tensor:
        """Leg head input (the wheel head's is built in ``wheel_actions``)."""
        leg_seq, _ = self.split_frames(self.frames(obs))
        h_short, h_long = self.encode_legs(leg_seq)
        with torch.no_grad():
            v_hat = self.leg_velocity_estimator(h_long)
        return torch.cat([h_short, h_long, leg_seq[:, -1], v_hat], dim=-1)

    # ------------------------------------------------------------- export
    def as_jit(self) -> nn.Module:
        return _JitSplitVpiesActor(self)


class _JitSplitVpiesActor(nn.Module):
    """Deployment policy. Input: the flat term-major actor vector (B, Wl*F)
    exactly as deploy.yaml describes it; output: 16 raw actions."""

    def __init__(self, m: SplitVpiesActor) -> None:
        super().__init__()
        self.obs_normalizer = copy.deepcopy(m.obs_normalizer)
        self.short_encoder = copy.deepcopy(m.short_encoder)
        self.long_encoder = copy.deepcopy(m.long_encoder)
        self.velocity_estimator = copy.deepcopy(m.velocity_estimator)
        self.wheel_mlp = copy.deepcopy(m.wheel_mlp)
        self.leg_short_encoder = copy.deepcopy(m.leg_short_encoder)
        self.leg_long_encoder = copy.deepcopy(m.leg_long_encoder)
        self.leg_velocity_estimator = copy.deepcopy(m.leg_velocity_estimator)
        self.leg_mlp = copy.deepcopy(m.leg_mlp)
        self.deterministic_output = m.distribution.as_deterministic_output_module()
        self.register_buffer("frame_index", m.frame_index.clone())
        self.register_buffer("split_cap_speed", m.split_cap_speed.clone())
        self.register_buffer("leg_rest_idx", m.leg_rest_idx.clone())
        self.register_buffer("leg_scatter", m.leg_scatter.clone())
        self.register_buffer("wheel_scatter", m.wheel_scatter.clone())
        self.register_buffer("wheel_ff_weight", m.wheel_ff_weight.clone())
        self.register_buffer("wheel_ff_side", m.wheel_ff_side.clone())
        self.register_buffer("wheel_ff_out_gain", m.wheel_ff_out_gain.clone())
        self.register_buffer("wheel_ff_comp", m.wheel_ff_comp.clone())
        self.history_long: int = m.history_long
        self.history_short: int = m.history_short
        self.frame_dim: int = m.frame_dim
        self.wheel_ff_window: int = m.wheel_ff_window
        self.wz_col: int = m.wz_col
        self.wheels_locked: bool = m.wheels_locked
        self.mirror_bias: float = m.mirror_bias
        self.mirror_bias_gate_obs: float = m.mirror_bias_gate_obs
        self.mirror_bias_window: int = m.mirror_bias_window
        self.wheel_target_max: float = m.wheel_target_max
        self.wheel_target_knee: float = m.wheel_target_knee
        self.register_buffer("leg_jv_idx", m.leg_jv_idx.clone())
        self.register_buffer("obs_offset", m.obs_offset.clone())
        self.has_mirror: bool = bool(getattr(m, "mirror", False))
        if self.has_mirror:
            oi, os_, ai, as_ = m.mirror_obs_idx, m.mirror_obs_sgn, m.mirror_act_idx, m.mirror_act_sgn
        else:
            oi = ai = torch.zeros(0, dtype=torch.long)
            os_ = as_ = torch.zeros(0)
        self.register_buffer("mirror_obs_idx", oi.clone())
        self.register_buffer("mirror_obs_sgn", os_.clone())
        self.register_buffer("mirror_act_idx", ai.clone())
        self.register_buffer("mirror_act_sgn", as_.clone())

    def _mean(self, x: torch.Tensor) -> torch.Tensor:
        x = self.obs_normalizer(x)
        b = x.shape[0]
        seq = x.index_select(1, self.frame_index).view(b, self.history_long, self.frame_dim)
        vx = seq[:, :, 0]
        v_wheels = torch.sign(vx) * torch.minimum(vx.abs(), self.split_cap_speed)
        v_legs = vx - v_wheels

        # Leg path.
        leg_seq = torch.cat([v_legs.unsqueeze(-1), seq.index_select(2, self.leg_rest_idx)], dim=-1)
        h = leg_seq.shape[1]
        hs = self.leg_short_encoder(leg_seq[:, h - self.history_short :].flatten(1))
        hl = self.leg_long_encoder(leg_seq)
        v_hat = self.leg_velocity_estimator(hl)
        out = self.leg_mlp(torch.cat([hs, hl, leg_seq[:, -1], v_hat], dim=-1)) @ self.leg_scatter
        if self.wheels_locked:
            return out

        # Wheel path.
        wheel_seq = torch.cat([v_wheels.unsqueeze(-1), seq[:, :, 1:]], dim=-1)
        ws = self.short_encoder(wheel_seq[:, h - self.history_short :].flatten(1))
        wl = self.long_encoder(wheel_seq)
        vb_hat = self.velocity_estimator(wl)
        res = self.wheel_mlp(torch.cat([ws, wl, wheel_seq[:, -1], vb_hat], dim=-1))
        window = wheel_seq[:, h - self.wheel_ff_window :]
        cmd = torch.stack([window[:, :, 0].mean(-1), window[:, :, self.wz_col].mean(-1)], dim=-1)
        ff = wheel_ff_actions(cmd, self.wheel_ff_weight, self.wheel_ff_side, self.wheel_ff_out_gain, self.wheel_ff_comp)
        wheel = res @ self.wheel_scatter + ff
        if self.wheel_target_max > 0.0:
            wheel = soft_limit(wheel, self.wheel_target_knee, self.wheel_target_max)
        return out + wheel

    def _mirror_bias_weight(self, x: torch.Tensor) -> torch.Tensor:
        if self.mirror_bias_gate_obs <= 0.0:
            return torch.full((x.shape[0], 1), self.mirror_bias, device=x.device, dtype=x.dtype)
        h = self.history_long
        seq = x.index_select(1, self.frame_index).view(x.shape[0], h, self.frame_dim)
        jv = seq[:, h - self.mirror_bias_window :].index_select(2, self.leg_jv_idx)
        v = jv.square().sum(dim=2).sqrt().mean(dim=1, keepdim=True)
        return self.mirror_bias * torch.exp(-torch.square(v / self.mirror_bias_gate_obs))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.obs_offset  # before the mirror, as in training
        if self.has_mirror:
            n = x.shape[0]
            x_m = x.index_select(1, self.mirror_obs_idx) * self.mirror_obs_sgn
            both = self._mean(torch.cat([x, x_m], dim=0))
            b = self._mirror_bias_weight(x)
            out = (0.5 + b) * both[:n] + (0.5 - b) * both[n:].index_select(1, self.mirror_act_idx) * self.mirror_act_sgn
        else:
            out = self._mean(x)
        return self.deterministic_output(out)

    @torch.jit.export
    def reset(self) -> None:
        pass
