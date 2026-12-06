"""Split-head actor: a leg estimator, a leg head and a wheel head, no encoders.

The lighter successor of the split-head VPIES (``split_vpies.py``): the
long / short encoders are gone, each head reads a short flat history, and only
the leg path has an estimator. Each part sees only what it can learn from or
act on.

Input: the deploy-contract actor vector, 7 terms x 60 values per frame,
``history`` frames, term-major, oldest first (``ACTOR_TERMS``). The command
term is read raw. On every frame the forward command splits between the wheels
and the legs (``split_forward_command``, cap = ``split_cap`` rad/s x R):

    v_wheels = sign(vx) min(|vx|, cap R),   v_legs = vx - v_wheels

Leg estimator (newest ``est_history`` frames x 42: gyro, gravity, 12 leg joint
positions, 12 velocities, 12 last actions; no command, no wheel column):
    MLP -> 9 = (vx_leg, vy, h, g_x, g_y, 4 contact logits FL FR RL RR)
    labels: ``leg_est_target`` (vx - R w_ground, vy; height above terrain
    minus nominal; gravity relative to the terrain plane, x, y) and
    ``wheel_contact_target`` (1 / 0 per wheel). Trained by its own loss only:
    both heads read its outputs detached.

Leg head (newest ``leg_history`` frames x 48: v_legs, vy, wz, the 42 leg-path
columns, pose command; plus the 5 estimates and the 4 contact probabilities):
    MLP(``hidden_dims``) -> 12 leg actions

Wheel head (newest ``wheel_history`` frames x 11: v_wheels, wz, yaw rate, 4
wheel speeds, 4 wheel last actions; plus the 4 contact probabilities and the
delivered speed R sum(p w) / max(sum(p), 1), w = wheel speed obs / its scale):
    MLP(``wheel_hidden_dims``) -> 4 residuals, last layer initialised to 0,
    plus the skid-steer feed-forward (``wheel_ff_vpies.py``) on the mean of
    (v_wheels, wz) over the newest ``wheel_ff_window`` frames, the sum
    soft-limited to ``wheel_target_max`` (``soft_limit``).
    vy goes to the legs only: the wheels can't push sideways.

Stages (``wheels_locked``, a cfg flag; parameter shapes are identical, so a
stage 1 checkpoint warm-starts stage 2 under the strict load):
  - Stage 1 (True): cap 0, so v_legs = vx; the wheel outputs are exactly 0,
    sampled wheel actions are replaced by the mean, the wheel std gets no
    gradient and the wheel head is frozen.
  - Stage 2 (False): cap ``split_cap``; the wheel head starts at zero, so the
    wheel targets start as the feed-forward alone. The runner resets the wheel
    std on the warm start (``unlock_wheel_std``; None keeps the donor's).
``wheels_locked`` and the cap are not saved, so a warm start never overwrites
them with the donor's values.

Mirror: the mean action is f(s) and M_a f(M_s s) averaged, exactly left / right
equivariant (``mirror_maps``). The estimator's mirrored labels: vy and g_y flip
sign, the contacts swap FL <-> FR and RL <-> RR (``mirror_est_idx / _sgn``).

All of the math is in :class:`SplitHeadPolicy`, a TorchScript-compatible
module; the training actor wraps it with the action distribution, and
``as_jit`` exports a copy of it, so the two can't diverge. Input of the export
is the flat term-major actor vector deploy.yaml describes, output the 16 raw
actions.
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.models import MLPModel
from rsl_rl.modules import MLP, HiddenState
from rsl_rl.utils import unpad_trajectories

from .split_vpies import LEG_ACTION_COLS, NUM_ACTIONS, leg_frame_index, soft_limit
from .velocity_estimator import ACTOR_TERMS, ONE_STEP_WIDTH, WHEEL_ACTION_COLS, mirror_maps
from .vpies import term_major_to_frame_major_index
from .wheel_ff_vpies import register_wheel_ff_buffers, wheel_ff_actions

# Leg estimator outputs: vx_leg, vy, height, g_x, g_y, then 4 contact logits.
EST_REGRESSION_DIM = 5
EST_CONTACT_DIM = len(WHEEL_ACTION_COLS)
EST_OUTPUT_DIM = EST_REGRESSION_DIM + EST_CONTACT_DIM
# Mirror of the estimator outputs: vy and g_y flip; contacts FL<->FR, RL<->RR.
EST_MIRROR_IDX = (0, 1, 2, 3, 4, 6, 5, 8, 7)
EST_MIRROR_SGN = (1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0)


def _frame_offsets() -> dict[str, int]:
    """Offset of each actor term inside one frame-major frame."""
    off, out = 0, {}
    for name, dim in ACTOR_TERMS:
        out[name] = off
        off += dim
    return out


def estimator_frame_index() -> list[int]:
    """Columns of a 60-d frame the leg estimator reads (42): gyro, gravity and
    the leg columns of joint positions, velocities and last actions."""
    o = _frame_offsets()
    idx = [o["base_ang_vel"] + i for i in range(3)]
    idx += [o["projected_gravity"] + i for i in range(3)]
    for term in ("joint_pos", "joint_vel", "actions"):
        idx += [o[term] + c for c in LEG_ACTION_COLS]
    return idx


def wheel_frame_rest_index() -> list[int]:
    """Columns of a 60-d frame in the wheel frame after v_wheels (10): wz, yaw
    rate, the 4 wheel speeds, the 4 wheel last actions."""
    o = _frame_offsets()
    idx = [o["command"] + 2, o["base_ang_vel"] + 2]
    idx += [o["joint_vel"] + c for c in WHEEL_ACTION_COLS]
    idx += [o["actions"] + c for c in WHEEL_ACTION_COLS]
    return idx


class SplitHeadPolicy(nn.Module):
    """The split-head network on flat actor vectors: estimator, both heads,
    the feed-forward and the mirror. TorchScript-compatible."""

    def __init__(
        self,
        history: int,
        est_history: int,
        leg_history: int,
        wheel_history: int,
        est_hidden_dims: tuple[int, ...],
        leg_hidden_dims: tuple[int, ...],
        wheel_hidden_dims: tuple[int, ...],
        activation: str,
        wheels_locked: bool,
        cap_speed: float,
        wheel_radius: float,
        joint_vel_obs_scale: float,
        wheel_ff_window: int,
        wheel_ff: dict,
        wheel_target_knee: float,
        wheel_target_max: float,
        mirror: bool,
    ) -> None:
        super().__init__()
        for name, h in (("est_history", est_history), ("leg_history", leg_history),
                        ("wheel_history", wheel_history), ("wheel_ff_window", wheel_ff_window)):
            if not 1 <= h <= history:
                raise ValueError(f"{name} {h} must be in [1, history {history}]")
        if joint_vel_obs_scale <= 0.0:
            raise ValueError("joint_vel_obs_scale must be > 0")
        self.history: int = int(history)
        self.est_history: int = int(est_history)
        self.leg_history: int = int(leg_history)
        self.wheel_history: int = int(wheel_history)
        self.wheel_ff_window: int = int(wheel_ff_window)
        self.wheels_locked: bool = bool(wheels_locked)
        self.wheel_radius: float = float(wheel_radius)
        self.joint_vel_obs_scale: float = float(joint_vel_obs_scale)
        self.wheel_target_knee: float = float(wheel_target_knee)
        self.wheel_target_max: float = float(wheel_target_max)
        self.has_mirror: bool = bool(mirror)
        # TorchScript reads no module globals: the estimator layout as attributes.
        self.est_reg_dim: int = EST_REGRESSION_DIM
        self.est_contact_dim: int = EST_CONTACT_DIM

        term_dims = tuple(d for _, d in ACTOR_TERMS)
        self.frame_dim: int = ONE_STEP_WIDTH
        self.register_buffer("frame_index", term_major_to_frame_major_index(term_dims, self.history), persistent=False)
        self.register_buffer("split_cap_speed", torch.tensor(float(cap_speed)), persistent=False)
        est_idx = estimator_frame_index()
        leg_idx = leg_frame_index()  # command first; column 0 becomes v_legs
        wheel_rest = wheel_frame_rest_index()
        self.register_buffer("est_idx", torch.tensor(est_idx, dtype=torch.long), persistent=False)
        self.register_buffer("leg_rest_idx", torch.tensor(leg_idx[1:], dtype=torch.long), persistent=False)
        self.register_buffer("wheel_rest_idx", torch.tensor(wheel_rest, dtype=torch.long), persistent=False)
        # Wheel speed columns inside the wheel frame: after v_wheels, wz, yaw rate.
        self.wheel_speed_start: int = 3
        self.leg_frame_dim: int = len(leg_idx)
        self.wheel_frame_dim: int = 1 + len(wheel_rest)

        # Output assembly: out = leg @ leg_scatter + wheel @ wheel_scatter.
        p_leg = torch.zeros(len(LEG_ACTION_COLS), NUM_ACTIONS)
        for i, c in enumerate(LEG_ACTION_COLS):
            p_leg[i, c] = 1.0
        p_wheel = torch.zeros(len(WHEEL_ACTION_COLS), NUM_ACTIONS)
        for i, c in enumerate(WHEEL_ACTION_COLS):
            p_wheel[i, c] = 1.0
        self.register_buffer("leg_scatter", p_leg, persistent=False)
        self.register_buffer("wheel_scatter", p_wheel, persistent=False)
        # Saved: a checkpoint loads only into the feed-forward it trained with.
        register_wheel_ff_buffers(self, NUM_ACTIONS, **wheel_ff)

        if self.has_mirror:
            oi, os_, ai, as_ = mirror_maps(self.history * self.frame_dim)
        else:
            oi = ai = torch.zeros(0, dtype=torch.long)
            os_ = as_ = torch.zeros(0)
        self.register_buffer("mirror_obs_idx", oi, persistent=False)
        self.register_buffer("mirror_obs_sgn", os_, persistent=False)
        self.register_buffer("mirror_act_idx", ai, persistent=False)
        self.register_buffer("mirror_act_sgn", as_, persistent=False)

        self.leg_estimator = MLP(self.est_history * len(est_idx), EST_OUTPUT_DIM, est_hidden_dims, activation)
        self.leg_mlp = MLP(
            self.leg_history * self.leg_frame_dim + EST_OUTPUT_DIM, len(LEG_ACTION_COLS), leg_hidden_dims, activation
        )
        self.wheel_mlp = MLP(
            self.wheel_history * self.wheel_frame_dim + EST_CONTACT_DIM + 1,
            len(WHEEL_ACTION_COLS),
            wheel_hidden_dims,
            activation,
        )
        last = self.wheel_mlp[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def mirror_obs(self, x: torch.Tensor) -> torch.Tensor:
        """M_s on flat term-major actor vectors."""
        return x.index_select(1, self.mirror_obs_idx) * self.mirror_obs_sgn

    def frames(self, x: torch.Tensor) -> torch.Tensor:
        """(B, history, 60) frame-major, oldest first, from flat actor vectors."""
        return x.index_select(1, self.frame_index).view(x.shape[0], self.history, self.frame_dim)

    def estimate_seq(self, seq: torch.Tensor) -> torch.Tensor:
        """Raw estimator output (B, 9) from frames; contacts are logits."""
        est_in = seq[:, self.history - self.est_history :].index_select(2, self.est_idx)
        return self.leg_estimator(est_in.flatten(1))

    def estimate(self, x: torch.Tensor) -> torch.Tensor:
        """Raw estimator output (B, 9) from flat actor vectors."""
        return self.estimate_seq(self.frames(x))

    def mean(self, x: torch.Tensor) -> torch.Tensor:
        """16 mean actions for flat actor vectors (no mirror)."""
        seq = self.frames(x)
        v_wheels = torch.sign(seq[:, :, 0]) * torch.minimum(seq[:, :, 0].abs(), self.split_cap_speed)
        v_legs = seq[:, :, 0] - v_wheels

        est = self.estimate_seq(seq).detach()  # the heads never train the estimator
        contact = torch.sigmoid(est[:, self.est_reg_dim:])

        # Leg path.
        leg_seq = torch.cat([v_legs.unsqueeze(-1), seq.index_select(2, self.leg_rest_idx)], dim=-1)
        leg_in = torch.cat(
            [leg_seq[:, self.history - self.leg_history :].flatten(1), est[:, :self.est_reg_dim], contact], dim=-1
        )
        out = self.leg_mlp(leg_in) @ self.leg_scatter
        if self.wheels_locked:
            return out

        # Wheel path.
        wheel_seq = torch.cat([v_wheels.unsqueeze(-1), seq.index_select(2, self.wheel_rest_idx)], dim=-1)
        w = wheel_seq[:, -1, self.wheel_speed_start : self.wheel_speed_start + self.est_contact_dim] / self.joint_vel_obs_scale
        delivered = self.wheel_radius * (contact * w).sum(-1, keepdim=True) / contact.sum(-1, keepdim=True).clamp(min=1.0)
        wheel_in = torch.cat([wheel_seq[:, self.history - self.wheel_history :].flatten(1), contact, delivered], dim=-1)
        res = self.wheel_mlp(wheel_in)
        window = wheel_seq[:, self.history - self.wheel_ff_window :]
        cmd = torch.stack([window[:, :, 0].mean(-1), window[:, :, 1].mean(-1)], dim=-1)
        ff = wheel_ff_actions(cmd, self.wheel_ff_weight, self.wheel_ff_side, self.wheel_ff_out_gain, self.wheel_ff_comp)
        wheel = res @ self.wheel_scatter + ff  # leg columns are 0 and stay 0
        if self.wheel_target_max > 0.0:
            wheel = soft_limit(wheel, self.wheel_target_knee, self.wheel_target_max)
        return out + wheel

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """16 mean actions, mirror-averaged when ``has_mirror``."""
        if self.has_mirror:
            n = x.shape[0]
            both = self.mean(torch.cat([x, self.mirror_obs(x)], dim=0))
            return 0.5 * (both[:n] + both[n:].index_select(1, self.mirror_act_idx) * self.mirror_act_sgn)
        return self.mean(x)


class SplitHeadActor(MLPModel):
    """rsl-rl actor model around :class:`SplitHeadPolicy`."""

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        hidden_dims: tuple[int, ...] | list[int] = (256, 128, 64),
        activation: str = "elu",
        obs_normalization: bool = False,
        distribution_cfg: dict | None = None,
        term_dims: tuple[int, ...] = (3, 3, 3, 16, 16, 16, 3),
        history: int = 20,
        est_history: int = 20,
        leg_history: int = 5,
        wheel_history: int = 3,
        est_hidden_dims: tuple[int, ...] = (128, 64),
        wheel_hidden_dims: tuple[int, ...] = (64, 32),
        wheels_locked: bool = False,
        split_cap: float = 32.0,
        wheel_target_max: float = 0.0,
        wheel_target_knee: float = 0.0,
        unlock_wheel_std: float | None = 0.2,
        joint_vel_obs_scale: float = 0.05,
        leg_est_target_group: str = "leg_est_target",
        wheel_contact_target_group: str = "wheel_contact_target",
        mirror: bool = False,
        wheel_ff_gain: float = 1.0,
        wheel_half_track: float = 0.1976,
        wheel_radius: float = 0.086,
        wheel_action_scale: float = 5.0,
        wheel_ff_max_speed: float = 40.0,
        wheel_ff_window: int = 20,
        wheel_ff_total_max_speed: float = 45.0,
        wheel_ff_kd: float = 0.5,
        wheel_ff_roll_torque: float = 0.0,
        wheel_ff_roll_damping: float = 0.0,
        wheel_ff_fade_speed: float = 1.0,
        wheel_ff_turn_torque: float = 0.0,
        wheel_ff_turn_wz_ref: float = 0.5,
    ) -> None:
        if obs_normalization:
            raise ValueError("SplitHeadActor needs obs_normalization=False: the split reads raw vx and the mirror point is 0")
        if tuple(term_dims) != tuple(d for _, d in ACTOR_TERMS):
            raise ValueError(f"SplitHeadActor needs the dhav1w actor layout {list(ACTOR_TERMS)}; got term_dims {list(term_dims)}")
        if output_dim != NUM_ACTIONS:
            raise ValueError(f"SplitHeadActor needs {NUM_ACTIONS} actions, got {output_dim}")
        if split_cap <= 0.0:
            raise ValueError("split_cap must be > 0 (stage 1 locks the wheels with wheels_locked)")
        if wheel_target_max < 0.0 or (wheel_target_max > 0.0 and not 0.0 < wheel_target_knee < wheel_target_max):
            raise ValueError(
                f"need wheel_target_max = 0 (off) or 0 < wheel_target_knee < wheel_target_max, "
                f"got {wheel_target_knee}, {wheel_target_max}"
            )
        # MLPModel builds a throwaway 1-wide ``mlp`` (see _get_latent_dim); it is deleted below.
        super().__init__(obs, obs_groups, obs_set, output_dim, (1,), activation, obs_normalization, distribution_cfg)
        del self.mlp
        if self.obs_dim != ONE_STEP_WIDTH * history:
            raise ValueError(
                f"actor obs width {self.obs_dim} != {ONE_STEP_WIDTH} x history {history}; the env's actor "
                f"history_length and term layout must match the model cfg."
            )
        # Read by the runner's layout check.
        self.term_dims = tuple(int(d) for d in term_dims)
        self.history_long = int(history)

        self.wheels_locked = bool(wheels_locked)
        self.unlock_wheel_std = None if unlock_wheel_std is None else float(unlock_wheel_std)
        self.leg_est_target_group = leg_est_target_group
        self.wheel_contact_target_group = wheel_contact_target_group
        self.mirror = bool(mirror)
        # In action units (rad/s / wheel action scale), as the head and the
        # feed-forward produce them.
        wheel_scale = float(wheel_action_scale)
        self.policy = SplitHeadPolicy(
            history=history,
            est_history=est_history,
            leg_history=leg_history,
            wheel_history=wheel_history,
            est_hidden_dims=tuple(est_hidden_dims),
            leg_hidden_dims=tuple(hidden_dims),
            wheel_hidden_dims=tuple(wheel_hidden_dims),
            activation=activation,
            wheels_locked=self.wheels_locked,
            cap_speed=0.0 if self.wheels_locked else float(split_cap) * float(wheel_radius),
            wheel_radius=wheel_radius,
            joint_vel_obs_scale=joint_vel_obs_scale,
            wheel_ff_window=wheel_ff_window,
            wheel_ff={
                "gain": wheel_ff_gain,
                "half_track": wheel_half_track,
                "radius": wheel_radius,
                "action_scale": wheel_action_scale,
                "max_speed": wheel_ff_max_speed,
                "total_max_speed": wheel_ff_total_max_speed,
                "kd": wheel_ff_kd,
                "roll_torque": wheel_ff_roll_torque,
                "roll_damping": wheel_ff_roll_damping,
                "fade_speed": wheel_ff_fade_speed,
                "turn_torque": wheel_ff_turn_torque,
                "turn_wz_ref": wheel_ff_turn_wz_ref,
            },
            wheel_target_knee=float(wheel_target_knee) / wheel_scale,
            wheel_target_max=float(wheel_target_max) / wheel_scale,
            mirror=self.mirror,
        )

        wheel_mask = torch.zeros(NUM_ACTIONS, dtype=torch.bool)
        wheel_mask[list(WHEEL_ACTION_COLS)] = True
        self.register_buffer("wheel_action_mask", wheel_mask, persistent=False)
        self.register_buffer("mirror_est_idx", torch.tensor(EST_MIRROR_IDX, dtype=torch.long), persistent=False)
        self.register_buffer("mirror_est_sgn", torch.tensor(EST_MIRROR_SGN), persistent=False)

        if self.wheels_locked:
            for p in self.policy.wheel_mlp.parameters():
                p.requires_grad_(False)
            # The sampled wheel actions are the mean (0), so their log-prob
            # depends on the wheel std alone; with no gradient it stays fixed
            # and the wheels drop out of the PPO ratio.
            self._std_tensor().register_hook(self._zero_wheel_std_grad)

    # ------------------------------------------------------------ helpers
    def _get_latent_dim(self) -> int:
        return 1  # only sizes MLPModel's throwaway ``mlp``

    def _std_tensor(self) -> nn.Parameter:
        dist = self.distribution
        if getattr(dist, "std_type", None) == "scalar":
            return dist.std_param
        if getattr(dist, "std_type", None) == "log":
            return dist.log_std_param
        raise ValueError("SplitHeadActor needs a GaussianDistribution with a learned std vector")

    def _zero_wheel_std_grad(self, grad: torch.Tensor) -> torch.Tensor:
        return grad.masked_fill(self.wheel_action_mask, 0.0)

    def set_wheel_std(self, std: float) -> None:
        """Set the wheel action std (used by the runner when the wheels unlock)."""
        p = self._std_tensor()
        value = float(std) if self.distribution.std_type == "scalar" else float(torch.log(torch.tensor(std)))
        with torch.no_grad():
            p[self.wheel_action_mask] = value

    def _actor_vector(self, obs: TensorDict) -> torch.Tensor:
        return torch.cat([obs[g] for g in self.obs_groups], dim=-1)

    # ---------------------------------------------------------- estimator
    def estimate(self, obs: TensorDict, mirrored: bool = False) -> torch.Tensor:
        """Raw leg estimator output (B, 9), contacts as logits. ``mirrored``
        estimates from M_s of the history; its labels are the true ones
        permuted and signed by ``mirror_est_idx`` / ``mirror_est_sgn``."""
        x = self._actor_vector(obs)
        if mirrored:
            x = self.policy.mirror_obs(x)
        return self.policy.estimate(x)

    # ------------------------------------------------------------ forward
    def forward(
        self,
        obs: TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state: HiddenState = None,
        stochastic_output: bool = False,
    ) -> torch.Tensor:
        obs = unpad_trajectories(obs, masks) if masks is not None and not self.is_recurrent else obs
        mean = self.policy(self._actor_vector(obs))
        if self.distribution is None:
            return mean
        if stochastic_output:
            self.distribution.update(mean)
            out = self.distribution.sample()
            if self.wheels_locked:
                # No exploration on locked wheels: the action is the mean, 0.
                out = out.masked_fill(self.wheel_action_mask, 0.0)
            return out
        return self.distribution.deterministic_output(mean)

    def get_latent(
        self, obs: TensorDict, masks: torch.Tensor | None = None, hidden_state: HiddenState = None
    ) -> torch.Tensor:
        raise NotImplementedError("SplitHeadActor has no single latent; see SplitHeadPolicy.mean")

    # ------------------------------------------------------------- export
    def as_jit(self) -> nn.Module:
        return _JitSplitHeadActor(self)

    def as_onnx(self, verbose: bool) -> nn.Module:
        raise NotImplementedError("split-head export is TorchScript only (as_jit)")


class _JitSplitHeadActor(nn.Module):
    """Deployment policy. Input: the flat term-major actor vector (B, H*60)
    exactly as deploy.yaml describes it; output: 16 raw actions."""

    def __init__(self, m: SplitHeadActor) -> None:
        super().__init__()
        self.policy = copy.deepcopy(m.policy)
        self.deterministic_output = m.distribution.as_deterministic_output_module()
        # Top-level copy: scripts/time_policy_dhav1w.py reads the input width from it.
        self.register_buffer("frame_index", m.policy.frame_index.clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.deterministic_output(self.policy(x))

    @torch.jit.export
    def reset(self) -> None:
        pass
