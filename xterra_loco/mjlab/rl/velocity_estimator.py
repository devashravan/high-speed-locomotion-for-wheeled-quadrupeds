"""Concurrent body-velocity estimator for the actor (Phase2).

Velocity-estimation part of Zhou, Liu & Wang, "Learning Robust and Flexible
Locomotion of Wheel-Legged Quadruped Robots in Complex Terrains" (IROS 2025):
an MLP reads a short proprioceptive history -- body angular velocity, gravity
vector, joint angles, joint velocities (wheels included), previous action --
and regresses the body-frame linear velocity (vx, vy, vz) against the
simulator's ground truth with an MSE loss, trained concurrently with PPO. The
actor receives the estimate alongside its own observation.

Differences from the paper, on purpose:

* The estimator reads the actor's own term-major history (6 frames here,
  10 in the paper) with the COMMAND terms sliced out, so it cannot learn
  "velocity ~= command" and be wrong exactly when tracking fails.
* The actor keeps its history (the paper's actor sees one frame).
* The estimate is detached before it enters the actor: only the MSE loss
  trains the estimator, PPO never pushes it away from the true velocity.

SELF-CONTAINED BY DESIGN. Nothing about the estimator appears in
``deploy.yaml``: the evaluator's contract is xTerra's schema (input = the
360-d actor vector it describes, output = 16 joint targets). The model derives
its internal column layout from that fixed actor layout (``ACTOR_TERMS``), its
widths from ``agent.yaml``, and keeps every runtime value it needs (the wheel
feed-forward blend ``wheel_ff_alpha``) in its own state dict. So
``agent.yaml`` + ``actor_state_dict`` rebuild the exact policy.

Wiring: ``VelocityEstimatorMLPModel`` is the actor class and
``velocity_estimator_ppo.VelocityEstimatorPPO`` the algorithm class
(``config/dhav1w/velocity_estimator_rl_cfg.py``); the runner
(``runner.XTerraVelocityEstimatorRunner``) checks that the env's actor
layout matches ``ACTOR_TERMS``.

Optional wheel feed-forward (``wheel_ff``, Phase3 stage 4; from Yang et al.,
arXiv 2601.10723, Eq. 3): the network's wheel outputs become residuals on a
nominal wheel speed computed from the command, treating the robot as a
skid-steer vehicle,

    v_nom(left)  = (vx_cmd - d * wz_cmd) / R
    v_nom(right) = (vx_cmd + d * wz_cmd) / R
    action_wheel = mlp_wheel + alpha * v_nom / action_scale

read from the newest command frame of the actor vector. ``alpha`` ramps
0 -> 1 over ``ramp_updates`` PPO updates (so a warm start from a policy that
already outputs full wheel speeds is not knocked off) and is stored as the
``wheel_ff_alpha`` buffer in the actor's state dict.

Optional left/right mirror symmetry (``mirror``, Phase3 stage 4): the mean
action is made exactly equivariant under the robot's x-z mirror,

    mu(s) = 0.5 * [ f(s) + M_a f(M_s s) ]

where f is the estimator + MLP (+ feed-forward) and M_s / M_a swap the left
and right legs (hip sign flipped: x-axis joint; thigh, calf, wheel kept:
y-axis joints) and flip vy, wz, gyro roll and yaw, gravity y and pose roll.
Then mu(M_s s) = M_a mu(s) for any weights, so the policy cannot carry a
built-in turn: model_7299 drove +0.089 rad/s left on a straight 3 m/s command
in MuJoCo from a lopsided rear stance. The construction follows the
odd/even split of RMSSummerProject exp 14 (parity-equivariant Neural ODE).
The maps are buffers that are not saved (rebuilt from ``ACTOR_TERMS``), so a
checkpoint loads with or without ``mirror``; with no observation normaliser
the mirror point is the zero vector (the default pose is symmetric).
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.models import MLPModel
from rsl_rl.modules import MLP, HiddenState
from rsl_rl.utils import unpad_trajectories

from .wheel_feedforward import DEFAULT_COMP, command_window_cols, ff_buffers, wheel_ff_actions

ESTIMATOR_OUTPUT_DIM = 3  # body-frame (vx, vy, vz)

# The dhav1w actor frame, in deploy.yaml order (term-major history: each term
# holds its own H frames contiguously, oldest first).
ACTOR_TERMS: tuple[tuple[str, int], ...] = (
    ("command", 3),
    ("base_ang_vel", 3),
    ("projected_gravity", 3),
    ("joint_pos", 16),
    ("joint_vel", 16),
    ("actions", 16),
    ("pose_commands", 3),
)
ONE_STEP_WIDTH = sum(d for _, d in ACTOR_TERMS)  # 60
# Terms the estimator must NOT see: given the command it would learn
# "velocity ~= command" and be wrong exactly when tracking fails.
ESTIMATOR_EXCLUDED_TERMS = frozenset({"command", "pose_commands"})

# Interleaved action order FL, FR, RL, RR x (hip, thigh, calf, wheel).
WHEEL_ACTION_COLS = (3, 7, 11, 15)
WHEEL_SIDE = (-1.0, 1.0, -1.0, 1.0)  # +1 right wheels (y < 0), -1 left
DEFAULT_WHEEL_FF = {"half_track": 0.1976, "radius": 0.086, "scale": 5.0, "ramp_updates": 500}


def actor_layout(obs_dim: int) -> tuple[list[tuple[int, int]], tuple[int, int]]:
    """(estimator input slices, (vx, wz) columns of the newest command frame).

    Derived from ``ACTOR_TERMS`` for an actor vector of ``obs_dim`` columns.
    """
    if obs_dim % ONE_STEP_WIDTH:
        raise ValueError(
            f"actor width {obs_dim} is not a multiple of the {ONE_STEP_WIDTH}-d dhav1w frame."
        )
    hist = obs_dim // ONE_STEP_WIDTH
    slices: list[tuple[int, int]] = []
    start = 0
    cmd_cols = (0, 0)
    for name, dim in ACTOR_TERMS:
        n = dim * hist
        if name == "command":
            newest = start + (hist - 1) * dim
            cmd_cols = (newest + 0, newest + 2)
        if name not in ESTIMATOR_EXCLUDED_TERMS:
            if slices and slices[-1][1] == start:
                slices[-1] = (slices[-1][0], start + n)
            else:
                slices.append((start, start + n))
        start += n
    return slices, cmd_cols


# Left/right mirror, per term: (permutation, sign) within one frame.
_LEG_PERM = (4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11)  # FL<->FR, RL<->RR
_LEG_SIGN = (-1.0, 1.0, 1.0, 1.0) * 4                                # hip flips
_TERM_MIRROR = {
    "command": ((0, 1, 2), (1.0, -1.0, -1.0)),          # vx, vy, wz
    "base_ang_vel": ((0, 1, 2), (-1.0, 1.0, -1.0)),     # roll, pitch, yaw rate
    "projected_gravity": ((0, 1, 2), (1.0, -1.0, 1.0)),
    "joint_pos": (_LEG_PERM, _LEG_SIGN),
    "joint_vel": (_LEG_PERM, _LEG_SIGN),
    "actions": (_LEG_PERM, _LEG_SIGN),
    "pose_commands": ((0, 1, 2), (1.0, 1.0, -1.0)),     # height, pitch, roll
}
_EST_TARGET_SIGN = (1.0, -1.0, 1.0)                       # body (vx, vy, vz)


def mirror_maps(obs_dim: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(obs index, obs sign, action index, action sign): mirrored = x[..., idx] * sign."""
    hist = obs_dim // ONE_STEP_WIDTH
    idx: list[int] = []
    sgn: list[float] = []
    off = 0
    for name, dim in ACTOR_TERMS:
        perm, sign = _TERM_MIRROR[name]
        for f in range(hist):
            idx += [off + f * dim + p for p in perm]
            sgn += list(sign)
        off += dim * hist
    assert sorted(idx) == list(range(obs_dim))
    return (torch.tensor(idx, dtype=torch.long), torch.tensor(sgn),
            torch.tensor(_LEG_PERM, dtype=torch.long), torch.tensor(_LEG_SIGN))


def _gather(x: torch.Tensor, slices: list[tuple[int, int]]) -> torch.Tensor:
    return torch.cat([x[..., a:b] for a, b in slices], dim=-1)


def _wheel_ff_add(x: torch.Tensor, out_dim: int, ff: dict, alpha: torch.Tensor,
                  cmd_cols: tuple[int, int]) -> torch.Tensor:
    """``alpha * v_nom / scale`` scattered into the wheel action columns."""
    add = torch.zeros(x.shape[:-1] + (out_dim,), device=x.device, dtype=x.dtype)
    vx, wz = x[..., cmd_cols[0]], x[..., cmd_cols[1]]
    for col, side in zip(WHEEL_ACTION_COLS, WHEEL_SIDE):
        v_nom = (vx + side * float(ff["half_track"]) * wz) / float(ff["radius"])
        add[..., col] = v_nom / float(ff["scale"])
    return alpha * add


def _register_compensated_ff(module: nn.Module, ff: dict, obs_dim: int, output_dim: int) -> None:
    """Buffers of the compensated feed-forward (non-persistent: rebuilt from the cfg)."""
    hist = obs_dim // ONE_STEP_WIDTH
    window = int(ff.get("window", DEFAULT_COMP["window"]))
    cols = command_window_cols(ACTOR_TERMS, hist, window)
    w, side, gain, comp = ff_buffers(output_dim, WHEEL_ACTION_COLS, WHEEL_SIDE, float(ff["half_track"]),
                                     float(ff["radius"]), float(ff["scale"]), ff)
    module.ff_window = window
    module.register_buffer("ff_cmd_idx", torch.tensor(cols, dtype=torch.long), persistent=False)
    module.register_buffer("ff_weight", w, persistent=False)
    module.register_buffer("ff_side", side, persistent=False)
    module.register_buffer("ff_out_gain", gain, persistent=False)
    module.register_buffer("ff_comp", comp, persistent=False)


def _compensated_ff(x: torch.Tensor, cmd_idx: torch.Tensor, window: int, weight: torch.Tensor,
                    side: torch.Tensor, out_gain: torch.Tensor, comp: torch.Tensor) -> torch.Tensor:
    flat = x.reshape(-1, x.shape[-1])
    cmd = flat.index_select(1, cmd_idx).view(flat.shape[0], 2, window).mean(-1)
    out = wheel_ff_actions(cmd, weight, side, out_gain, comp)
    return out.view(x.shape[:-1] + (out.shape[-1],))


class VelocityEstimatorMLPModel(MLPModel):
    """MLP actor whose input is ``[actor_obs, v_hat]``, ``v_hat = est(actor_obs[slices])``."""

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        hidden_dims: tuple[int, ...] | list[int] = (256, 256, 256),
        activation: str = "elu",
        obs_normalization: bool = False,
        distribution_cfg: dict | None = None,
        estimator_hidden_dims: tuple[int, ...] | list[int] = (256, 128),
        estimator_activation: str = "elu",
        estimator_target_group: str = "estimator_target",
        wheel_ff: dict | None = None,
        mirror: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(
            obs, obs_groups, obs_set, output_dim, hidden_dims, activation,
            obs_normalization, distribution_cfg,
        )
        self.estimator_input_slices, self._cmd_cols = actor_layout(self.obs_dim)
        self.estimator_target_group = estimator_target_group
        est_in = sum(b - a for a, b in self.estimator_input_slices)
        self.estimator = MLP(est_in, ESTIMATOR_OUTPUT_DIM, estimator_hidden_dims, estimator_activation)
        # Wheel feed-forward; its blend lives in the state dict (VelocityEstimatorPPO ramps it).
        self.wheel_ff = {**DEFAULT_WHEEL_FF, **dict(wheel_ff)} if wheel_ff else None
        if self.wheel_ff is not None:
            self.register_buffer("wheel_ff_alpha", torch.zeros(()))
        # Deva's torque-compensated, window-averaged variant (rl/wheel_feedforward.py).
        self.ff_compensated = bool(self.wheel_ff is not None and self.wheel_ff.get("compensated", False))
        if self.ff_compensated:
            _register_compensated_ff(self, self.wheel_ff, self.obs_dim, output_dim)
        self.mirror = bool(mirror)
        if self.mirror:
            if obs_normalization:
                raise ValueError("mirror=True needs obs_normalization=False (the mirror point must be 0)")
            oi, os_, ai, as_ = mirror_maps(self.obs_dim)
            self.register_buffer("mirror_obs_idx", oi, persistent=False)
            self.register_buffer("mirror_obs_sgn", os_, persistent=False)
            self.register_buffer("mirror_act_idx", ai, persistent=False)
            self.register_buffer("mirror_act_sgn", as_, persistent=False)

    @property
    def ff_alpha(self) -> float:
        return float(self.wheel_ff_alpha) if self.wheel_ff is not None else 0.0

    def set_ff_alpha(self, value: float) -> None:
        if self.wheel_ff is not None:
            self.wheel_ff_alpha.fill_(float(value))

    def wheel_feedforward(self, actor_obs: torch.Tensor) -> torch.Tensor:
        out_dim = self.mlp[-1].out_features
        if self.wheel_ff is None:
            return torch.zeros(actor_obs.shape[:-1] + (out_dim,), device=actor_obs.device)
        if self.ff_compensated:
            return self.wheel_ff_alpha * _compensated_ff(
                actor_obs, self.ff_cmd_idx, self.ff_window, self.ff_weight, self.ff_side, self.ff_out_gain, self.ff_comp)
        return _wheel_ff_add(actor_obs, out_dim, self.wheel_ff, self.wheel_ff_alpha, self._cmd_cols)

    def forward(
        self,
        obs: TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state: HiddenState = None,
        stochastic_output: bool = False,
    ) -> torch.Tensor:
        # MLPModel.forward with the wheel feed-forward added to the mean and,
        # with ``mirror``, the mean made left/right equivariant.
        obs = unpad_trajectories(obs, masks) if masks is not None and not self.is_recurrent else obs
        actor_obs = torch.cat([obs[g] for g in self.obs_groups], dim=-1)
        if self.mirror:
            x_m = actor_obs.index_select(-1, self.mirror_obs_idx) * self.mirror_obs_sgn
            both = self._mean(torch.cat([actor_obs, x_m], dim=0))
            n = actor_obs.shape[0]
            mlp_output = 0.5 * (both[:n] + both[n:].index_select(-1, self.mirror_act_idx) * self.mirror_act_sgn)
        else:
            mlp_output = self._mean(actor_obs)
        if self.distribution is not None:
            if stochastic_output:
                self.distribution.update(mlp_output)
                return self.distribution.sample()
            return self.distribution.deterministic_output(mlp_output)
        return mlp_output

    def _mean(self, actor_obs: torch.Tensor) -> torch.Tensor:
        v_hat = self.estimate(actor_obs).detach()
        out = self.mlp(torch.cat((self.obs_normalizer(actor_obs), v_hat), dim=-1))
        if self.wheel_ff is not None:
            out = out + self.wheel_feedforward(actor_obs)
        return out

    def _get_latent_dim(self) -> int:
        # Called inside MLPModel.__init__ to size the actor MLP.
        return self.obs_dim + ESTIMATOR_OUTPUT_DIM

    def estimate(self, actor_obs: torch.Tensor) -> torch.Tensor:
        return self.estimator(_gather(actor_obs, self.estimator_input_slices))

    def get_latent(
        self, obs: TensorDict, masks: torch.Tensor | None = None, hidden_state: HiddenState = None
    ) -> torch.Tensor:
        actor_obs = torch.cat([obs[g] for g in self.obs_groups], dim=-1)
        v_hat = self.estimate(actor_obs).detach()
        return torch.cat((self.obs_normalizer(actor_obs), v_hat), dim=-1)

    def estimator_loss(self, obs: TensorDict) -> torch.Tensor:
        actor_obs = torch.cat([obs[g] for g in self.obs_groups], dim=-1)
        target = obs[self.estimator_target_group]
        loss = nn.functional.mse_loss(self.estimate(actor_obs), target)
        if self.mirror:
            # The mirrored branch feeds the estimator mirrored histories; teach
            # it those too (mirrored velocity = vy flipped).
            x_m = actor_obs.index_select(-1, self.mirror_obs_idx) * self.mirror_obs_sgn
            t_m = target * target.new_tensor(_EST_TARGET_SIGN)
            loss = 0.5 * (loss + nn.functional.mse_loss(self.estimate(x_m), t_m))
        return loss

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        # A checkpoint from before the wheel feed-forward has no blend buffer:
        # start that blend at 0 instead of failing a strict load.
        if self.wheel_ff is not None and "wheel_ff_alpha" not in state_dict:
            state_dict = {**state_dict, "wheel_ff_alpha": torch.zeros(())}
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def as_jit(self) -> nn.Module:
        return _ExportVelocityEstimatorModel(self)

    def as_onnx(self, verbose: bool) -> nn.Module:
        return _ExportVelocityEstimatorModel(self, onnx=True)


class _ExportVelocityEstimatorModel(nn.Module):
    """Deterministic actor + estimator on the raw actor vector (JIT/ONNX, sim2sim).

    This is the deployment policy: input the flat term-major actor vector
    exactly as deploy.yaml describes it, output the 16 actions. Everything
    the architecture needs (estimator, slices, wheel feed-forward constants
    and blend) is inside the module, so ``torch.jit.script`` of it is a
    self-contained file that xTerra's stock loader accepts as-is.
    """

    is_recurrent: bool = False

    def __init__(self, model: VelocityEstimatorMLPModel, onnx: bool = False) -> None:
        super().__init__()
        self.obs_normalizer = copy.deepcopy(model.obs_normalizer)
        self.mlp = copy.deepcopy(model.mlp)
        self.estimator = copy.deepcopy(model.estimator)
        self.slices = [(int(a), int(b)) for a, b in model.estimator_input_slices]
        self.input_size = int(model.obs_dim)
        out_dim = int(model.mlp[-1].out_features)
        # Wheel feed-forward as a (2 -> out_dim) linear map on [vx_cmd, wz_cmd]:
        # column c gets (vx + side*d*wz) / (R*scale). TorchScript cannot hold
        # the mixed-type dict, so the constants are folded into one buffer.
        self.has_ff: bool = model.wheel_ff is not None
        ff_w = torch.zeros(out_dim, 2)
        if model.wheel_ff is not None:
            ff = model.wheel_ff
            k = 1.0 / (float(ff["radius"]) * float(ff["scale"]))
            for col, side in zip(WHEEL_ACTION_COLS, WHEEL_SIDE):
                ff_w[col, 0] = k
                ff_w[col, 1] = side * float(ff["half_track"]) * k
        self.register_buffer("ff_weight", ff_w)
        self.register_buffer("cmd_cols", torch.tensor(list(model._cmd_cols), dtype=torch.long))
        self.register_buffer("ff_alpha", torch.tensor(float(model.ff_alpha)))
        # Compensated variant: replaces the linear map above.
        self.ff_compensated: bool = bool(getattr(model, "ff_compensated", False))
        self.ff_window: int = int(getattr(model, "ff_window", 1))
        if self.ff_compensated:
            self.register_buffer("ffc_cmd_idx", model.ff_cmd_idx.clone())
            self.register_buffer("ffc_weight", model.ff_weight.clone())
            self.register_buffer("ffc_side", model.ff_side.clone())
            self.register_buffer("ffc_out_gain", model.ff_out_gain.clone())
            self.register_buffer("ffc_comp", model.ff_comp.clone())
        else:
            for name in ("ffc_cmd_idx", "ffc_weight", "ffc_side", "ffc_out_gain", "ffc_comp"):
                self.register_buffer(name, torch.zeros(1, dtype=torch.long if name == "ffc_cmd_idx" else torch.float32))
        self.has_mirror: bool = bool(getattr(model, "mirror", False))
        oi, os_, ai, as_ = mirror_maps(int(model.obs_dim))
        self.register_buffer("mirror_obs_idx", oi)
        self.register_buffer("mirror_obs_sgn", os_)
        self.register_buffer("mirror_act_idx", ai)
        self.register_buffer("mirror_act_sgn", as_)
        if model.distribution is not None:
            self.deterministic_output = model.distribution.as_deterministic_output_module()
        else:
            self.deterministic_output = nn.Identity()

    def _mean(self, x: torch.Tensor) -> torch.Tensor:
        parts: list[torch.Tensor] = []
        for a, b in self.slices:
            parts.append(x[..., a:b])
        v_hat = self.estimator(torch.cat(parts, dim=-1))
        out = self.mlp(torch.cat((self.obs_normalizer(x), v_hat), dim=-1))
        if self.has_ff:
            if self.ff_compensated:
                cmd_w = x.index_select(-1, self.ffc_cmd_idx).view(x.shape[0], 2, self.ff_window).mean(-1)
                out = out + self.ff_alpha * wheel_ff_actions(
                    cmd_w, self.ffc_weight, self.ffc_side, self.ffc_out_gain, self.ffc_comp)
            else:
                cmd = x.index_select(-1, self.cmd_cols)
                out = out + self.ff_alpha * torch.matmul(cmd, self.ff_weight.t())
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.has_mirror:
            x_m = x.index_select(-1, self.mirror_obs_idx) * self.mirror_obs_sgn
            n = x.shape[0]
            both = self._mean(torch.cat([x, x_m], dim=0))
            out = 0.5 * (both[:n] + both[n:].index_select(-1, self.mirror_act_idx) * self.mirror_act_sgn)
        else:
            out = self._mean(x)
        return self.deterministic_output(out)

    @torch.jit.export
    def reset(self) -> None:
        pass

    def get_dummy_inputs(self) -> tuple[torch.Tensor]:
        return (torch.zeros(1, self.input_size),)

    @property
    def input_names(self) -> list[str]:
        return ["obs"]

    @property
    def output_names(self) -> list[str]:
        return ["actions"]
