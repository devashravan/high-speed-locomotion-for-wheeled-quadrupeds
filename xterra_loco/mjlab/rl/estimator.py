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

Wiring: ``EstimatorMLPModel`` is the actor class and ``EstimatorPPO`` the
algorithm class (``rl_cfg.dhav1w_phase2_ppo_runner_cfg``); the runner only
checks that the env's actor layout matches ``ACTOR_TERMS``.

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
import os

import torch
import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel
from rsl_rl.modules import MLP, HiddenState
from rsl_rl.utils import unpad_trajectories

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


class EstimatorMLPModel(MLPModel):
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
        # Wheel feed-forward; its blend lives in the state dict (EstimatorPPO ramps it).
        self.wheel_ff = {**DEFAULT_WHEEL_FF, **dict(wheel_ff)} if wheel_ff else None
        if self.wheel_ff is not None:
            self.register_buffer("wheel_ff_alpha", torch.zeros(()))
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
        return _ExportEstimatorModel(self)

    def as_onnx(self, verbose: bool) -> nn.Module:
        return _ExportEstimatorModel(self, onnx=True)


class _ExportEstimatorModel(nn.Module):
    """Deterministic actor + estimator on the raw actor vector (JIT/ONNX, sim2sim).

    This is the deployment policy: input the flat term-major actor vector
    exactly as deploy.yaml describes it, output the 16 actions. Everything
    the architecture needs (estimator, slices, wheel feed-forward constants
    and blend) is inside the module, so ``torch.jit.script`` of it is a
    self-contained file that xTerra's stock loader accepts as-is.
    """

    is_recurrent: bool = False

    def __init__(self, model: EstimatorMLPModel, onnx: bool = False) -> None:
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


def weighted_anchor_dev(mu, mu_ref, sd_ref, weights=None):
    """0.5 * mean(w * ((mu - mu_ref) / sd_ref)^2) over batch and actions; no renormalisation by the weights (arm 20a)."""
    z2 = ((mu - mu_ref) / sd_ref) ** 2
    if weights is not None:
        z2 = z2 * weights
    return 0.5 * z2.mean()


def stand_bc_loss(mu):
    """Arm 20d: mean(mu^2) over masked standing samples and all actions (zero raw action = the default joint pose)."""
    return mu.square().mean()


def launch_bc_loss(mu, target, w):
    """Arm 20f: mean over masked samples and all actions of w * (mu - target)^2 (w = launch fade weight per sample)."""
    return (w[:, None] * (mu - target).square()).mean()


def dilate_back(mask, dones, k):
    """Arm 20h-R: extend each flagged transition ``k`` steps back in time within its episode. ``mask`` and ``dones``
    are [T, N] booleans; dones[t] means the episode ended after transition t, so nothing is carried across it."""
    out = mask.clone()
    cur = mask
    for _ in range(int(k)):
        prev = torch.zeros_like(cur)
        prev[:-1] = cur[1:] & ~dones[:-1]
        cur = prev
        out |= cur
    return out


def risk_loss(mu, ref):
    """Arm 20h-R: mean over risk samples and all actions of (mu - mu_ref)^2."""
    return (mu - ref).square().mean()


def load_anchor_reference(actor, path, device):
    """A frozen copy of ``actor`` with the actor weights of checkpoint ``path`` (the anchor donor)."""
    # Outputs cached on the actor during an update (output_distribution_params, a distribution object, ...) are graph
    # tensors that deepcopy refuses; this happens when the first copy is made mid-update (a resume past the critic
    # warm-up). Pre-seed deepcopy's memo with detached copies of them; the live actor is not touched.
    memo, seen = {}, set()

    def _seed(o, depth):
        if id(o) in seen or depth > 8:
            return
        seen.add(id(o))
        if torch.is_tensor(o):
            if not o.is_leaf:
                memo[id(o)] = o.detach().clone()
            return
        if isinstance(o, dict):
            items = list(o.values())
        elif isinstance(o, (list, tuple, set)):
            items = list(o)
        elif hasattr(o, "__dict__") and not isinstance(o, type):
            items = list(vars(o).values())
        else:
            return
        for v in items:
            _seed(v, depth + 1)

    _seed(actor, 0)
    ref = copy.deepcopy(actor, memo)
    sd = torch.load(os.path.expanduser(str(path)), map_location=device, weights_only=False)["actor_state_dict"]
    ref.load_state_dict(sd)
    ref.eval()
    for q in ref.parameters():
        q.requires_grad_(False)
    return ref


def per_category_mean(values, cats, keys):
    """Arm 20h: mean of ``values`` per category id in ``keys`` (categories with no sample are omitted)."""
    out = {}
    for k in keys:
        m = cats == k
        if bool(m.any()):
            out[k] = float(values[m].mean())
    return out


# Action order (deploy.yaml action_joint_order): FL, FR, RL, RR x (hip, thigh, calf, wheel).
LAUNCH_JOINT_GROUPS = {"hip": [0, 4, 8, 12], "thigh": [1, 5, 9, 13], "calf": [2, 6, 10, 14], "wheel": [3, 7, 11, 15]}


class TeacherHistory:
    """Arm 20f: a longer observation history for a frozen teacher, built from the newest frame of the student's own
    (noisy) term-major observation, so teacher and student see the same noise realisation. ``reset`` envs are
    backfilled with their first frame, as mjlab's history buffer does. Layout in and out: term-major, oldest first."""

    def __init__(self, dims, history: int) -> None:
        self.dims = tuple(int(d) for d in dims)
        self.h = int(history)
        self.buf = None                                   # [num_envs, history, frame], oldest first

    @staticmethod
    def newest(obs, dims):
        width = sum(dims)
        hist = obs.shape[1] // width
        parts, off = [], 0
        for w in dims:
            parts.append(obs[:, off + (hist - 1) * w: off + hist * w])
            off += hist * w
        return torch.cat(parts, dim=1)

    def push(self, frame, reset) -> None:
        if self.buf is None or self.buf.shape[0] != frame.shape[0]:
            self.buf = frame[:, None].repeat(1, self.h, 1)
            return
        self.buf = torch.cat([self.buf[:, 1:], frame[:, None]], dim=1)
        r = reset.to(frame.device).bool().view(-1)
        if r.any():
            self.buf[r] = frame[r][:, None].expand(-1, self.h, -1)

    def input(self):
        n = self.buf.shape[0]
        out, off = [], 0
        for w in self.dims:
            out.append(self.buf[:, :, off:off + w].reshape(n, -1))
            off += w
        return torch.cat(out, dim=1)


class EstimatorPPO(PPO):
    """Stock PPO plus a supervised pass that trains ``actor.estimator``.

    The estimate is detached inside the actor, so the PPO loss never reaches
    the estimator; it gets its own Adam and its own epochs over the same
    rollout mini-batches, run before PPO's update clears the storage.
    """

    # Codex round 25: on Mars (98k-sample batches) the adaptive schedule raised the LR 1e-5 -> 5e-5. rsl-rl
    # assigns ``self.learning_rate`` on every minibatch and then copies it into the optimizer, so a
    # clamping property caps it everywhere without touching the library. None = no ceiling.
    max_learning_rate: float | None = None

    @property
    def learning_rate(self) -> float:
        return self._lr

    @learning_rate.setter
    def learning_rate(self, value: float) -> None:
        cap = self.max_learning_rate
        self._lr = float(value) if cap is None else min(float(value), float(cap))

    def __init__(self, actor, critic, storage, *, estimator_learning_rate: float = 1e-3,
                 actor_freeze_updates: int = 0, estimator_before_ppo: bool = False,
                 max_learning_rate: float | None = None, anchor_lambda: float = 0.0,
                 anchor_lambda_end: float = 0.0, anchor_decay_updates: int = 1000,
                 live_learning_epochs: int | None = None, anchor_mask_key: str | None = None,
                 anchor_learning_rate: float = 3e-5, anchor_epochs: int = 1,
                 anchor_action_weights=None, anchor_weights_from_update: int = 0,
                 stand_bc_mask_key: str | None = None, stand_bc_learning_rate: float = 1e-5,
                 stand_bc_lambda: float | None = None, stand_bc_min_samples: int = 0, stand_bc_epochs: int = 1,
                 launch_bc_weight_key: str | None = None, launch_bc_teacher: str | None = None,
                 launch_bc_learning_rate: float = 1e-5, launch_bc_term_dims=(3, 3, 3, 16, 16, 16, 3),
                 launch_bc_teacher_history: int = 12, launch_bc_obs_group: str = "actor",
                 anchor2_mask_key: str | None = None, anchor2_learning_rate: float = 1e-5,
                 anchor2_cat_key: str | None = None, anchor_ref_path: str | None = None,
                 risk_mask_key: str | None = None, risk_dilate_steps: int = 10, risk_min_samples: int = 64,
                 **kwargs) -> None:
        self.max_learning_rate = max_learning_rate
        # PPO passes per update after the warm-up (24 Nov, Codex rounds 54-55): the clipped objective, not the
        # rate, sets how far one update moves the policy, so fewer passes is the honest small step.
        self._live_epochs = None if live_learning_epochs is None else int(live_learning_epochs)
        # Reference anchor (round 32, option B; kickstarting, Schmitt et al. 2018): after each PPO update,
        # one pass of minibatch steps on lam * mean(((mu - mu_ref) / sd_ref)^2) / 2 toward a frozen copy of
        # the START policy (taken at the first update); lam decays anchor_lambda -> anchor_lambda_end over
        # anchor_decay_updates. 0 = off.
        self._anchor = (float(anchor_lambda), float(anchor_lambda_end), max(int(anchor_decay_updates), 1))
        self._anchor_ref = None
        super().__init__(actor, critic, storage, **kwargs)
        for g in self.optimizer.param_groups:          # the optimizer was built before any clamp
            g["lr"] = self.learning_rate
        self.estimator_before_ppo = bool(estimator_before_ppo)
        # Critic warm-up after a warm start into a CHANGED task (Claude, 23 Nov): for the first
        # ``actor_freeze_updates`` PPO updates only the critic (and the estimator) learn; the actor,
        # its action std included, stays exactly the donor. Every warm start of this lineage into a
        # new reward set lost its gait within ~5-15 updates (Track run 1, Phase4 runs) while the
        # untrained donor ran fine in the same env: advantages from a mismatched critic.
        self._actor_freeze = int(actor_freeze_updates)
        # XT_UPDATES_DONE0: updates already done before a resume, so update-counted schedules continue.
        self._updates_done = int(os.environ.get("XT_UPDATES_DONE0", "0"))
        if not isinstance(self._raw_actor, EstimatorMLPModel):
            raise TypeError("EstimatorPPO requires an EstimatorMLPModel actor.")
        self.estimator_optimizer = torch.optim.Adam(
            self._raw_actor.estimator.parameters(), lr=estimator_learning_rate
        )
        ff = self._raw_actor.wheel_ff
        self._ff_ramp = max(1, int(ff.get("ramp_updates", 500))) if ff else 0
        self._ff_updates = 0
        self._raw_actor.set_ff_alpha(0.0)
        self._anchor_mask_key = None
        # Arm 20a (ChatGPT round 16): per-action weights on the masked anchor from update `anchor_weights_from_update` of
        # this run (front thigh / calf at 25 % so the tucked front-leg swing may change, wheels and rear legs at 100 %).
        self._anchor_w = None if anchor_action_weights is None else torch.tensor(
            [float(x) for x in anchor_action_weights], device=self.device)
        self._anchor_w_from = int(anchor_weights_from_update)
        if anchor_mask_key is not None:
            self._setup_masked_anchor(anchor_mask_key, anchor_learning_rate, anchor_epochs)
        # Arm 20d (ChatGPT round 22): standing-posture imitation. Transitions the env flags in extras[stand_bc_mask_key]
        # (unloaded sprinters standing at zero command) pull the actor mean toward zero raw action = the default joint
        # pose, which the attribution showed earns ~3.5x the policy's standing reward and holds 0.41 m without creep.
        self._stand_key = stand_bc_mask_key
        # CleanScratch-1 (ChatGPT rounds 39-40): with ``stand_bc_lambda`` the standing imitation runs on its own (no
        # reference anchor needed), after PPO and the estimator, with at least ``stand_bc_min_samples`` flagged samples.
        self._stand_lambda = None if stand_bc_lambda is None else float(stand_bc_lambda)
        self._stand_min = int(stand_bc_min_samples)
        self._stand_epochs = max(int(stand_bc_epochs), 1)
        if stand_bc_mask_key is not None:
            st = self.storage
            self._stand_buf = torch.zeros(st.num_transitions_per_env, st.num_envs, dtype=torch.bool, device=self.device)
            params = [p for n, p in self._raw_actor.named_parameters()
                      if not n.startswith("estimator") and "std" not in n and "distribution" not in n]
            self._stand_params = params
            self.stand_optimizer = torch.optim.Adam(params, lr=float(stand_bc_learning_rate))
        # Arm 20f (ChatGPT rounds 25-26): launch imitation of a frozen teacher (teammate A's Robust3) on the student-visited
        # states. The env writes the fade weight m(t) in extras[launch_bc_weight_key]; the teacher's target for each
        # stored transition is computed at act() time from a 12-frame history of the actor's own observation frames.
        self._launch_key = launch_bc_weight_key
        if launch_bc_weight_key is not None:
            st = self.storage
            self._launch_w_buf = torch.zeros(st.num_transitions_per_env, st.num_envs, device=self.device)
            self._launch_t_buf = torch.zeros(st.num_transitions_per_env, st.num_envs, st.actions.shape[-1],
                                             device=self.device)
            self._teacher = torch.jit.load(os.path.expanduser(str(launch_bc_teacher)), map_location=self.device).eval()
            self._thist = TeacherHistory(launch_bc_term_dims, launch_bc_teacher_history)
            self._launch_group = launch_bc_obs_group
            self._launch_reset = None
            self._launch_params = [p for n, p in self._raw_actor.named_parameters()
                                   if not n.startswith("estimator") and "std" not in n and "distribution" not in n]
            self.launch_optimizer = torch.optim.Adam(self._launch_params, lr=float(launch_bc_learning_rate))
        # Arm 20g (ChatGPT round 27): a second masked anchor toward the same frozen start policy for the transitions the
        # env flags in extras[anchor2_mask_key] (obstacle / uneven terrain and payload, launches included, standing
        # excluded), with its own Adam, all 16 actions, same lambda and epochs as the sprint anchor. Exclusive with the
        # sprint anchor, standing and launch masks.
        self._anchor2_key = anchor2_mask_key
        if anchor2_mask_key is not None:
            st = self.storage
            self._anchor2_buf = torch.zeros(st.num_transitions_per_env, st.num_envs, dtype=torch.bool, device=self.device)
            self._anchor2_params = [p for n, p in self._raw_actor.named_parameters()
                                    if not n.startswith("estimator") and "std" not in n and "distribution" not in n]
            self.anchor2_optimizer = torch.optim.Adam(self._anchor2_params, lr=float(anchor2_learning_rate))
        # Arm 20h-R (ChatGPT round 32): the anchor donor can be a checkpoint other than the resumed one (20d @370 while
        # resuming 20h @380), and a risk-weighted term on dangerous obstacle states (extras[risk_mask_key], dilated
        # back in time) joins the anchor2 loss with the same optimizer.
        self._anchor_ref_path = anchor_ref_path
        self._risk_key = risk_mask_key
        self._risk_k = int(risk_dilate_steps)
        self._risk_min = int(risk_min_samples)
        if risk_mask_key is not None:
            st = self.storage
            self._risk_buf = torch.zeros(st.num_transitions_per_env, st.num_envs, dtype=torch.bool, device=self.device)
        # Arm 20h (ChatGPT round 30): per-category anchor deviation logging (env category ids in extras[key]).
        self._anchor2_cat_key = anchor2_cat_key
        if anchor2_cat_key is not None:
            st = self.storage
            self._anchor2_cat_buf = torch.zeros(st.num_transitions_per_env, st.num_envs, dtype=torch.long,
                                                device=self.device)

    # Masked anchor (Claude, 24 Nov; arm 9). Every fine-tune of Stab2-250 lost its 6 m/s sprint, the matched
    # control with nothing changed included (rounds 50-55). The old anchor above shares PPO's Adam, so its weight
    # does not set the pull (Codex round 53), and it pulls EVERY state back, which would also undo what the
    # fine-tune is for. This one pulls only the transitions the env flags in ``extras[key]`` (arm 9: unloaded
    # flat sprints) toward the start policy, with its own Adam on the actor mean MLP (no estimator, no std), and
    # keeps PPO's random stream untouched. Literature: Schmitt et al. 2018 (kickstarting); Wolczyk et al.,
    # ICML 2024 (fine-tuning forgets pre-trained behaviour in states it does not visit early; retention methods help).
    def _setup_masked_anchor(self, key: str, lr: float, epochs: int = 1) -> None:
        self._anchor_mask_key = key
        self._anchor_epochs = max(int(epochs), 1)
        st = self.storage
        self._anchor_mask_buf = torch.zeros(st.num_transitions_per_env, st.num_envs, dtype=torch.bool,
                                            device=self.device)
        self._anchor_params = [p for n, p in self._raw_actor.named_parameters()
                               if not n.startswith("estimator") and "std" not in n and "distribution" not in n]
        self.anchor_optimizer = torch.optim.Adam(self._anchor_params, lr=float(lr))

    def _record_anchor_mask(self, extras, dones) -> None:
        """The env computes the mask after its step, i.e. for the state the NEXT stored observation comes from
        (Codex round 68 b). So this step's transition gets the mask carried from the previous step, and the new
        mask waits for the next transition; a robot reset in this step gets none (its next observation starts
        a new episode the mask did not see)."""
        if self._anchor_mask_key is None:
            return
        buf = self._anchor_mask_buf
        pending = getattr(self, "_anchor_pending", None)
        row = buf[self.storage.step]
        if pending is None:
            row.zero_()
        else:
            row.copy_(pending)
        m = extras.get(self._anchor_mask_key) if extras else None
        if m is None:
            self._anchor_pending = None
        else:
            self._anchor_pending = m.to(buf.device).bool().view(-1) & ~dones.to(buf.device).bool().view(-1)

    def _record_stand_mask(self, extras, dones) -> None:
        """Same carry-over as the sprint anchor mask: this transition gets the mask computed after the previous step."""
        if getattr(self, "_stand_key", None) is None:
            return
        row = self._stand_buf[self.storage.step]
        pending = getattr(self, "_stand_pending", None)
        if pending is None:
            row.zero_()
        else:
            row.copy_(pending)
        m = extras.get(self._stand_key) if extras else None
        self._stand_pending = (None if m is None else
                               m.to(row.device).bool().view(-1) & ~dones.to(row.device).bool().view(-1))

    def _stand_bc_pass(self, lam: float) -> dict[str, float]:
        mask = self._stand_buf
        if getattr(self, "_anchor_mask_key", None) is not None:
            mask = mask & ~self._anchor_mask_buf                # the two cloning targets never share a sample
        flat = mask.flatten().nonzero().squeeze(1)
        out = {"stand_frac": flat.numel() / max(mask.numel(), 1)}
        if flat.numel() == 0 or flat.numel() < getattr(self, "_stand_min", 0):
            return out
        obs_all = self.storage.observations.flatten(0, 1)
        dev_t = torch.device(self.device)
        with torch.random.fork_rng(devices=[dev_t] if dev_t.type == "cuda" else []):
            probe_obs = obs_all[flat[torch.randperm(flat.numel(), device=flat.device)[:4096]]]

            def rms(o):
                with torch.no_grad():
                    self.actor(o, stochastic_output=True)
                    return float(self.actor.output_distribution_params[0].square().mean().sqrt())

            out["stand_rms_pre"] = rms(probe_obs)
            total, n = 0.0, 0
            for _ in range(getattr(self, "_anchor_epochs", None) or self._stand_epochs):
                perm = flat[torch.randperm(flat.numel(), device=flat.device)]
                for chunk in perm.chunk(self.num_mini_batches):
                    self.stand_optimizer.zero_grad(set_to_none=True)
                    self.actor(obs_all[chunk], stochastic_output=True)
                    loss = stand_bc_loss(self.actor.output_distribution_params[0])
                    (lam * loss).backward()
                    nn.utils.clip_grad_norm_(self._stand_params, self.max_grad_norm)
                    self.stand_optimizer.step()
                    total += float(loss.detach())
                    n += 1
            self.stand_optimizer.zero_grad(set_to_none=True)
            out["stand_rms_post"] = rms(probe_obs)
        out["stand_bc"] = total / max(n, 1)
        return out

    def act(self, obs):
        if getattr(self, "_launch_key", None) is not None:
            with torch.no_grad():
                frame = TeacherHistory.newest(obs[self._launch_group], self._thist.dims)
                reset = self._launch_reset
                if reset is None:
                    reset = torch.ones(frame.shape[0], dtype=torch.bool, device=frame.device)
                self._thist.push(frame, reset)
                self._launch_reset = torch.zeros_like(reset)
                self._launch_t_buf[self.storage.step] = self._teacher(self._thist.input())
        return super().act(obs)

    def _record_launch_w(self, extras, dones) -> None:
        """Same carry-over as the masks: this transition gets the weight computed after the previous step."""
        if getattr(self, "_launch_key", None) is None:
            return
        row = self._launch_w_buf[self.storage.step]
        pending = getattr(self, "_launch_pending", None)
        if pending is None:
            row.zero_()
        else:
            row.copy_(pending)
        d = dones.to(row.device).bool().view(-1)
        m = extras.get(self._launch_key) if extras else None
        self._launch_pending = None if m is None else m.to(row.device).float().view(-1) * (~d).float()
        self._launch_reset = d                    # those envs start a new episode: backfill the teacher history

    def _record_anchor2_mask(self, extras, dones) -> None:
        """Same carry-over as the other masks."""
        if getattr(self, "_anchor2_key", None) is None:
            return
        row = self._anchor2_buf[self.storage.step]
        pending = getattr(self, "_anchor2_pending", None)
        if pending is None:
            row.zero_()
        else:
            row.copy_(pending)
        m = extras.get(self._anchor2_key) if extras else None
        self._anchor2_pending = (None if m is None else
                                 m.to(row.device).bool().view(-1) & ~dones.to(row.device).bool().view(-1))
        if getattr(self, "_anchor2_cat_key", None) is not None:
            crow = self._anchor2_cat_buf[self.storage.step]
            cp = getattr(self, "_anchor2_cat_pending", None)
            if cp is None:
                crow.zero_()
            else:
                crow.copy_(cp)
            c = extras.get(self._anchor2_cat_key) if extras else None
            self._anchor2_cat_pending = None if c is None else c.to(crow.device).long().view(-1)

    def _record_risk_mask(self, extras, dones) -> None:
        if getattr(self, "_risk_key", None) is None:
            return
        row = self._risk_buf[self.storage.step]
        pending = getattr(self, "_risk_pending", None)
        if pending is None:
            row.zero_()
        else:
            row.copy_(pending)
        m = extras.get(self._risk_key) if extras else None
        self._risk_pending = (None if m is None else
                              m.to(row.device).bool().view(-1) & ~dones.to(row.device).bool().view(-1))

    def _risk_indices(self):
        st = self.storage
        dones = st.dones.view(st.num_transitions_per_env, st.num_envs).bool()
        m = dilate_back(self._risk_buf, dones, self._risk_k)
        if getattr(self, "_stand_key", None) is not None:
            m = m & ~self._stand_buf
        if getattr(self, "_launch_key", None) is not None:
            m = m & ~(self._launch_w_buf > 0)
        return m.flatten().nonzero().squeeze(1), m.numel()

    def _anchor2_mask(self):
        mask = self._anchor2_buf
        if getattr(self, "_anchor_mask_key", None) is not None:
            mask = mask & ~self._anchor_mask_buf
        if getattr(self, "_stand_key", None) is not None:
            mask = mask & ~self._stand_buf
        if getattr(self, "_launch_key", None) is not None:
            mask = mask & ~(self._launch_w_buf > 0)
        return mask

    def _masked_anchor2_pass(self, lam: float) -> dict[str, float]:
        mask = self._anchor2_mask()
        flat = mask.flatten().nonzero().squeeze(1)
        out = {"anchor2_frac": flat.numel() / max(mask.numel(), 1)}
        if flat.numel() == 0:
            return out
        obs_all = self.storage.observations.flatten(0, 1)
        dev_t = torch.device(self.device)

        def dev_of(obs, tgt):
            self.actor(obs, stochastic_output=True)
            return weighted_anchor_dev(self.actor.output_distribution_params[0], tgt[0], tgt[1], None)

        def dev_per_sample(obs, tgt):
            with torch.no_grad():
                self.actor(obs, stochastic_output=True)
                z = (self.actor.output_distribution_params[0] - tgt[0]) / tgt[1]
                return 0.5 * z.square().mean(dim=1)

        cats_on = getattr(self, "_anchor2_cat_key", None) is not None
        with torch.random.fork_rng(devices=[dev_t] if dev_t.type == "cuda" else []):
            probe = flat[torch.randperm(flat.numel(), device=flat.device)[:4096]]
            probe_obs = obs_all[probe]
            probe_tgt = self._anchor_target(probe_obs)
            with torch.no_grad():
                out["anchor2_dev_pre"] = float(dev_of(probe_obs, probe_tgt))
            if cats_on:
                pc = self._anchor2_cat_buf.flatten()[probe]
                for k, v in per_category_mean(dev_per_sample(probe_obs, probe_tgt), pc, (1, 2, 3, 4)).items():
                    out[f"anchor2_pre_c{k}"] = v
                cnt = self._anchor2_cat_buf.flatten()[flat]
                for k in (1, 2, 3, 4):
                    out[f"anchor2_frac_c{k}"] = float((cnt == k).float().mean())
            risk_idx = None
            if getattr(self, "_risk_key", None) is not None:
                risk_idx, tot = self._risk_indices()
                out["risk_frac"] = risk_idx.numel() / max(tot, 1)
                if risk_idx.numel() < self._risk_min:
                    risk_idx = None
                else:
                    rprobe = risk_idx[torch.randperm(risk_idx.numel(), device=risk_idx.device)[:4096]]
                    rp_obs = obs_all[rprobe]
                    rp_ref = self._anchor_target(rp_obs)[0]
                    with torch.no_grad():
                        self.actor(rp_obs, stochastic_output=True)
                        d = self.actor.output_distribution_params[0] - rp_ref
                    out["risk_loss_pre"] = float(d.square().mean())
                    for g, cols in LAUNCH_JOINT_GROUPS.items():
                        out[f"risk_err_{g}"] = float(d[:, cols].square().mean().sqrt())
            total, n, rtotal = 0.0, 0, 0.0
            for _ in range(self._anchor_epochs):
                perm = flat[torch.randperm(flat.numel(), device=flat.device)]
                for chunk in perm.chunk(self.num_mini_batches):
                    obs = obs_all[chunk]
                    tgt = self._anchor_target(obs)
                    self.anchor2_optimizer.zero_grad(set_to_none=True)
                    dev = dev_of(obs, tgt)
                    loss = dev
                    if risk_idx is not None:          # L_anchor2 + L_risk, same optimizer and donor
                        pick = risk_idx[torch.randint(risk_idx.numel(), (min(risk_idx.numel(), chunk.numel()),),
                                                      device=risk_idx.device)]
                        r_obs = obs_all[pick]
                        r_ref = self._anchor_target(r_obs)[0]
                        self.actor(r_obs, stochastic_output=True)
                        rl_ = risk_loss(self.actor.output_distribution_params[0], r_ref)
                        loss = loss + rl_
                        rtotal += float(rl_.detach())
                    (lam * loss).backward()
                    nn.utils.clip_grad_norm_(self._anchor2_params, self.max_grad_norm)
                    self.anchor2_optimizer.step()
                    total += float(dev.detach())
                    n += 1
            self.anchor2_optimizer.zero_grad(set_to_none=True)
            if risk_idx is not None:
                out["risk_loss"] = rtotal / max(n, 1)
                with torch.no_grad():
                    self.actor(rp_obs, stochastic_output=True)
                    out["risk_loss_post"] = float((self.actor.output_distribution_params[0] - rp_ref).square().mean())
            with torch.no_grad():
                out["anchor2_dev_post"] = float(dev_of(probe_obs, probe_tgt))
            if cats_on:
                for k, v in per_category_mean(dev_per_sample(probe_obs, probe_tgt), pc, (1, 2, 3, 4)).items():
                    out[f"anchor2_post_c{k}"] = v
        out["anchor2_dev"] = total / max(n, 1)
        return out

    def _launch_bc_pass(self, lam: float) -> dict[str, float]:
        w = self._launch_w_buf
        mask = w > 0
        if getattr(self, "_stand_key", None) is not None:
            mask = mask & ~self._stand_buf
        if getattr(self, "_anchor_mask_key", None) is not None:
            mask = mask & ~self._anchor_mask_buf
        flat = mask.flatten().nonzero().squeeze(1)
        out = {"launch_frac": flat.numel() / max(mask.numel(), 1)}
        if flat.numel() == 0:
            return out
        obs_all = self.storage.observations.flatten(0, 1)
        w_all = w.flatten()
        t_all = self._launch_t_buf.flatten(0, 1)
        dev_t = torch.device(self.device)
        with torch.random.fork_rng(devices=[dev_t] if dev_t.type == "cuda" else []):
            probe = flat[torch.randperm(flat.numel(), device=flat.device)[:4096]]

            def err(idx):
                with torch.no_grad():
                    self.actor(obs_all[idx], stochastic_output=True)
                    return self.actor.output_distribution_params[0] - t_all[idx]

            d = err(probe)
            out["launch_err_pre"] = float(d.square().mean().sqrt())
            for g, cols in LAUNCH_JOINT_GROUPS.items():
                out[f"launch_err_{g}"] = float(d[:, cols].square().mean().sqrt())
            total, n = 0.0, 0
            for _ in range(self._anchor_epochs):
                perm = flat[torch.randperm(flat.numel(), device=flat.device)]
                for chunk in perm.chunk(self.num_mini_batches):
                    self.launch_optimizer.zero_grad(set_to_none=True)
                    self.actor(obs_all[chunk], stochastic_output=True)
                    loss = launch_bc_loss(self.actor.output_distribution_params[0], t_all[chunk], w_all[chunk])
                    (lam * loss).backward()
                    nn.utils.clip_grad_norm_(self._launch_params, self.max_grad_norm)
                    self.launch_optimizer.step()
                    total += float(loss.detach())
                    n += 1
            self.launch_optimizer.zero_grad(set_to_none=True)
            out["launch_err_post"] = float(err(probe).square().mean().sqrt())
        out["launch_bc"] = total / max(n, 1)
        return out

    def process_env_step(self, obs, rewards, dones, extras) -> None:
        self._record_anchor_mask(extras, dones)   # before the storage cursor advances
        self._record_stand_mask(extras, dones)
        self._record_launch_w(extras, dones)
        self._record_anchor2_mask(extras, dones)
        self._record_risk_mask(extras, dones)
        super().process_env_step(obs, rewards, dones, extras)

    def _anchor_target(self, obs):
        with torch.no_grad():
            self._anchor_ref(obs, stochastic_output=True)
            mu_ref, sd_ref = self._anchor_ref.output_distribution_params[:2]
            return mu_ref.detach(), sd_ref.detach().clamp_min(1e-3)

    def _anchor_dev(self, obs, target, sample_w=None) -> torch.Tensor:
        self.actor(obs, stochastic_output=True)
        mu = self.actor.output_distribution_params[0]
        w = self._anchor_w if (getattr(self, "_anchor_w", None) is not None
                               and self._updates_done >= self._anchor_w_from) else None
        if sample_w is not None:                         # per-sample release weight; denominator stays the full chunk
            w = sample_w[:, None] * (w if w is not None else 1.0)
        return weighted_anchor_dev(mu, target[0], target[1], w)

    def _release_w(self, obs):
        """Selective sprint-anchor release (ChatGPT Round 78), opt-in XT_ANCHOR_RELEASE="v0,width" (e.g. "6.0,0.75"):
        weight 1 - clip((vx_cmd - v0) / width, 0, 1) from the newest command frame of the actor observation."""
        spec = os.environ.get("XT_ANCHOR_RELEASE")
        if not spec:
            return None
        v0, width = (float(s) for s in spec.split(","))
        a = obs["actor"]
        _, cmd_cols = actor_layout(a.shape[-1])
        return 1.0 - ((a[:, cmd_cols[0]] - v0) / width).clamp(0.0, 1.0)

    def _masked_anchor_pass(self, lam: float) -> dict[str, float]:
        flat = self._anchor_mask_buf.flatten().nonzero().squeeze(1)
        out = {"anchor_frac": flat.numel() / max(self._anchor_mask_buf.numel(), 1)}
        if flat.numel() == 0:
            return out
        obs_all = self.storage.observations.flatten(0, 1)
        dev_t = torch.device(self.device)
        with torch.random.fork_rng(devices=[dev_t] if dev_t.type == "cuda" else []):
            probe = flat[torch.randperm(flat.numel(), device=flat.device)[:4096]]
            probe_obs = obs_all[probe]
            probe_tgt = self._anchor_target(probe_obs)
            with torch.no_grad():
                out["anchor_dev_pre"] = float(self._anchor_dev(probe_obs, probe_tgt))
            total, n = 0.0, 0
            for _ in range(self._anchor_epochs):
                perm = flat[torch.randperm(flat.numel(), device=flat.device)]
                for chunk in perm.chunk(self.num_mini_batches):
                    obs = obs_all[chunk]
                    tgt = self._anchor_target(obs)
                    self.anchor_optimizer.zero_grad(set_to_none=True)
                    rw = self._release_w(obs)
                    if rw is not None:
                        out["anchor_release_mean_w"] = float(rw.mean())
                    dev = self._anchor_dev(obs, tgt, rw)
                    (lam * dev).backward()
                    nn.utils.clip_grad_norm_(self._anchor_params, self.max_grad_norm)
                    self.anchor_optimizer.step()
                    total += float(dev.detach())
                    n += 1
            self.anchor_optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                out["anchor_dev_post"] = float(self._anchor_dev(probe_obs, probe_tgt))
        out["anchor_dev"] = total / max(n, 1)
        return out

    def _advance_ff(self) -> None:
        if self._ff_ramp:
            self._ff_updates += 1
            self._raw_actor.set_ff_alpha(min(1.0, self._ff_updates / self._ff_ramp))

    def _estimator_pass(self) -> tuple[float, int]:
        est = self._raw_actor
        total, n = 0.0, 0
        for batch in self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs):
            loss = est.estimator_loss(batch.observations)
            self.estimator_optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(est.estimator.parameters(), self.max_grad_norm)
            self.estimator_optimizer.step()
            total += loss.item()
            n += 1
        return total, n

    def _ppo_epochs(self, frozen: bool) -> int:
        live = getattr(self, "_live_epochs", None)
        return self.num_learning_epochs if (frozen or not live) else int(live)

    def _probe_kl(self, idx: torch.Tensor) -> float:
        """Mean KL(rollout policy || current actor + estimator) on a fixed sample of this rollout."""
        obs = self.storage.observations.flatten(0, 1)[idx]
        old = tuple(p.flatten(0, 1)[idx] for p in self.storage.distribution_params)
        with torch.no_grad():
            self.actor(obs, stochastic_output=True)
            new = tuple(self.actor.output_distribution_params)
            return float(self.actor.get_kl_divergence(old, new).mean())

    def _anchor_pass(self, lam: float) -> float:
        ref = self._anchor_ref
        total, n = 0.0, 0
        for batch in self.storage.mini_batch_generator(self.num_mini_batches, 1):
            obs = batch.observations
            with torch.no_grad():
                ref(obs, stochastic_output=True)
                mu_ref, sd_ref = (t.detach() for t in ref.output_distribution_params[:2])
            self.actor(obs, stochastic_output=True)
            mu = self.actor.output_distribution_params[0]
            dev = 0.5 * (((mu - mu_ref) / sd_ref.clamp_min(1e-3)) ** 2).mean()
            self.optimizer.zero_grad()
            (lam * dev).backward()
            nn.utils.clip_grad_norm_(self._raw_actor.parameters(), self.max_grad_norm)
            self.optimizer.step()
            total += float(dev.detach())
            n += 1
        return total / max(n, 1)

    # Optimizer-stage diagnostics (ChatGPT Rounds 76-78), opt-in with XT_STAGE_DIAG=1, logging only: the actor mean on
    # fixed subsets of THIS rollout (newest command vx >= 6.75; 2.5-5.25; random) is read before PPO, after PPO, after
    # the estimator pass, after each imitation pass; RMS change per stage, cosine of the PPO change against the summed
    # imitation change, and the distance to the anchor reference. No optimizer step, RNG forked for every probe.
    def _diag_sets(self):
        obs_all = self.storage.observations.flatten(0, 1)
        a = obs_all["actor"]
        _, cmd_cols = actor_layout(a.shape[-1])
        vx = a[:, cmd_cols[0]]
        g = torch.Generator(device=a.device)
        g.manual_seed(1234)
        out = {}
        hi = vx >= 6.75
        anch = getattr(self, "_anchor_mask_buf", None)
        anch = anch.flatten() if anch is not None else torch.zeros_like(hi)
        subsets = [("vhigh", hi), ("vhigh_anch", hi & anch), ("vhigh_noanch", hi & ~anch),
                   ("mid", (vx >= 2.5) & (vx < 5.25)), ("all", torch.ones_like(vx, dtype=torch.bool))]
        for name, m in subsets:
            ids = m.nonzero().squeeze(1)
            if ids.numel() == 0:
                continue
            ids = ids[torch.randperm(ids.numel(), device=ids.device, generator=g)[:4096]]
            out[name] = obs_all[ids]
        if getattr(self, "_diag_fixed", None) is None and "vhigh" in out:
            self._diag_fixed = out["vhigh"].clone()         # fixed high-speed bank from the first rollout
        if getattr(self, "_diag_fixed", None) is not None:
            out["fixed"] = self._diag_fixed
        return out

    def _diag_mu(self, sets):
        dev_t = torch.device(self.device)
        out = {}
        with torch.random.fork_rng(devices=[dev_t] if dev_t.type == "cuda" else []), torch.no_grad():
            for k, o in sets.items():
                self.actor(o, stochastic_output=True)
                out[k] = self.actor.output_distribution_params[0].detach().clone()
        return out

    def _diag_log(self, loss_dict, snaps, sets):
        rms = lambda x: float(x.square().mean().sqrt())                                  # noqa: E731
        names = [n for n, _ in snaps]
        for k in sets:
            for (n0, s0), (n1, s1) in zip(snaps[:-1], snaps[1:]):
                loss_dict[f"diag_{k}_{n1}"] = rms(s1[k] - s0[k])
            d = dict(snaps)
            if "ppo" in d and "est" in d:
                dp = (d["ppo"][k] - d["start"][k]).flatten()
                di = (snaps[-1][1][k] - d["est"][k]).flatten()
                if names[-1] != "est":
                    loss_dict[f"diag_{k}_cos_ppo_imit"] = float(torch.dot(dp, di) / (dp.norm() * di.norm() + 1e-12))
                    # reversal coefficient rho = -dPPO . dX / |dPPO|^2 (ChatGPT Round 79): anchor1 alone and all imitation
                    loss_dict[f"diag_{k}_rho_imit"] = float(-torch.dot(dp, di) / (dp.square().sum() + 1e-12))
                    if "anchor1" in d:
                        da = (d["anchor1"][k] - d["est"][k]).flatten()
                        loss_dict[f"diag_{k}_rho_anchor1"] = float(-torch.dot(dp, da) / (dp.square().sum() + 1e-12))
            if self._anchor_ref is not None:
                dev_t = torch.device(self.device)
                with torch.random.fork_rng(devices=[dev_t] if dev_t.type == "cuda" else []), torch.no_grad():
                    self._anchor_ref(sets[k], stochastic_output=True)
                    ref = self._anchor_ref.output_distribution_params[0]
                loss_dict[f"diag_{k}_from_ref"] = rms(snaps[-1][1][k] - ref)

    def _apply_imit_lr(self, loss_dict: dict[str, float]) -> None:
        """Step 0 (25 Nov): opt-in learning rates for the standing-imitation and obstacle-anchor passes. Their losses go
        through Adam, which cancels a constant loss weight, so the rate is the knob that weakens them.
        XT_STANDBC_LR / XT_ANCHOR2_LR, unset = unchanged."""
        for env, attr, key in (("XT_STANDBC_LR", "stand_optimizer", "standbc_lr"),
                               ("XT_ANCHOR2_LR", "anchor2_optimizer", "anchor2_lr")):
            v, opt = os.environ.get(env), getattr(self, attr, None)
            if v and opt is not None:
                for g in opt.param_groups:
                    g["lr"] = float(v)
                loss_dict[key] = float(v)

    def update(self) -> dict[str, float]:
        diag = os.environ.get("XT_STAGE_DIAG", "0") == "1"
        if diag:
            dsets = self._diag_sets()
            dsnaps = [("start", self._diag_mu(dsets))]
        if self._anchor[0] > 0.0 and self._anchor_ref is None:
            if getattr(self, "_anchor_ref_path", None):
                self._anchor_ref = load_anchor_reference(self._raw_actor, self._anchor_ref_path, self.device)
            else:
                self._anchor_ref = copy.deepcopy(self.actor).eval()
                for q in self._anchor_ref.parameters():
                    q.requires_grad_(False)
        # Order (Claude, 23 Nov): the estimator used to be trained BEFORE PPO. Its output feeds the
        # actor mean, so every action mean had moved before PPO compared it with the rollout's: the
        # adaptive schedule read that drift as actor KL and the learning rate sat at its 1e-5 floor
        # in every run of this lineage (TB Loss/learning_rate). Now PPO first (KL = actor change
        # only), estimator after; the storage keeps its data after PPO's clear() (cursor reset only).
        m = self.storage.num_envs * self.storage.num_transitions_per_env
        idx = torch.randperm(m, device=self.device)[: min(m, 4096)]
        kl_pre = None
        if self.estimator_before_ppo:
            total, n = self._estimator_pass()
            kl_pre = self._probe_kl(idx)
        frozen = self._updates_done < self._actor_freeze
        lr0 = self.learning_rate
        kl0 = self.desired_kl
        if frozen:
            saved = [(q, q.requires_grad) for q in self._raw_actor.parameters()]
            for q, _ in saved:
                q.requires_grad_(False)
            # Codex round 21: rsl-rl adapts the LR per minibatch (x1.5 on small KL, up to 1e-2); with the
            # actor frozen KL ~ 0, so the critic ran at an inflated rate. Pin it for frozen updates.
            self.desired_kl = None
        ep0 = self.num_learning_epochs
        self.num_learning_epochs = self._ppo_epochs(frozen)
        try:
            loss_dict = super().update()
        finally:
            self.num_learning_epochs = ep0                 # the estimator pass below keeps its own count
            self.desired_kl = kl0
            if frozen:
                for q, rg in saved:
                    q.requires_grad_(rg)
                # The actor did not move, so the adaptive schedule saw KL ~ 0 and raised the learning
                # rate; keep the starting rate for the first real actor update.
                self.learning_rate = lr0
                for g in self.optimizer.param_groups:
                    g["lr"] = lr0
        self._updates_done += 1
        loss_dict["kl_ppo"] = self._probe_kl(idx)          # rollout policy vs actor after PPO
        self._apply_imit_lr(loss_dict)
        if diag:
            dsnaps.append(("ppo", self._diag_mu(dsets)))
        if not self.estimator_before_ppo:
            # Codex round 20: during the critic warm-up the estimator is frozen too. Its output feeds the
            # actor mean, so training it there moved the policy (kl_total 0.011-0.012 with the actor
            # frozen, stab1 23 Nov).
            total, n = (0.0, 0) if frozen else self._estimator_pass()
        if diag:
            dsnaps.append(("est", self._diag_mu(dsets)))
        if self._anchor_ref is not None and not frozen:
            a0, a1, nd = self._anchor
            f = min(1.0, max(self._updates_done - self._actor_freeze, 0) / nd)
            lam = a0 + (a1 - a0) * f
            if lam > 0.0:
                if os.environ.get("XT_DISABLE_ANCHOR1", "0") == "1":
                    # Branch V0A (ChatGPT Round 80): no sprint-anchor (anchor1) pass at all, no optimizer step;
                    # anchor2, stand BC and launch BC below are unchanged.
                    loss_dict["anchor1_disabled"] = 1.0
                elif self._anchor_mask_key is not None:
                    loss_dict.update(self._masked_anchor_pass(lam))
                else:
                    loss_dict["anchor_dev"] = self._anchor_pass(lam)
                if diag:
                    dsnaps.append(("anchor1", self._diag_mu(dsets)))
                if getattr(self, "_stand_key", None) is not None:
                    loss_dict.update(self._stand_bc_pass(lam))
                    if diag:
                        dsnaps.append(("standbc", self._diag_mu(dsets)))
                if getattr(self, "_launch_key", None) is not None:
                    loss_dict.update(self._launch_bc_pass(lam))
                if getattr(self, "_anchor2_key", None) is not None:
                    loss_dict.update(self._masked_anchor2_pass(lam))
                    if diag:
                        dsnaps.append(("anchor2", self._diag_mu(dsets)))
                loss_dict["anchor_lambda"] = lam
        if diag:
            self._diag_log(loss_dict, dsnaps, dsets)
        if (getattr(self, "_stand_key", None) is not None and getattr(self, "_stand_lambda", None) is not None
                and self._anchor_ref is None and not frozen):
            kl0 = self._probe_kl(idx)
            loss_dict.update(self._stand_bc_pass(self._stand_lambda))
            loss_dict["stand_bc_kl"] = self._probe_kl(idx) - kl0        # KL the imitation step alone added
        loss_dict["kl_total"] = self._probe_kl(idx)        # ... and after the estimator update too
        if kl_pre is not None:
            loss_dict["kl_pre"] = kl_pre                   # old order: estimator drift alone
        loss_dict["actor_frozen"] = float(frozen)
        loss_dict["ppo_epochs"] = float(self._ppo_epochs(frozen))
        loss_dict["estimator"] = total / max(n, 1)
        # Alpha changes only BETWEEN updates, so a rollout and its PPO update see
        # the same feed-forward.
        self._advance_ff()
        if self._ff_ramp:
            loss_dict["wheel_ff_alpha"] = self._raw_actor.ff_alpha
        return loss_dict

    def save(self) -> dict:
        saved = super().save()
        saved["estimator_optimizer_state_dict"] = self.estimator_optimizer.state_dict()
        if getattr(self, "_stand_key", None) is not None:       # CleanScratch-1: the standing imitation's own Adam
            saved["stand_optimizer_state_dict"] = self.stand_optimizer.state_dict()
        if self._ff_ramp:
            saved["wheel_ff_updates"] = int(self._ff_updates)
        return saved

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        resume = super().load(loaded_dict, load_cfg, strict)
        # Arm21 revised recipe (ChatGPT Round 75): a full resume restores Adam's param_groups, including the donor's
        # learning rate, and a fixed schedule never rewrites it. Opt-in only: force the configured rate afterwards.
        if os.environ.get("XT_FORCE_LR_AFTER_LOAD", "0") == "1":
            for g in self.optimizer.param_groups:
                g["lr"] = self.learning_rate
            print(f"[INFO] learning rate forced after load: {[g['lr'] for g in self.optimizer.param_groups]}")
        want_opt = load_cfg is None or load_cfg.get("optimizer")
        if want_opt and "estimator_optimizer_state_dict" in loaded_dict:
            self.estimator_optimizer.load_state_dict(loaded_dict["estimator_optimizer_state_dict"])
        if want_opt and getattr(self, "_stand_key", None) is not None and "stand_optimizer_state_dict" in loaded_dict:
            self.stand_optimizer.load_state_dict(loaded_dict["stand_optimizer_state_dict"])
        # The ramp follows the iteration counter: a resume continues it (alpha
        # comes back with the actor state dict), a warm start begins at 0.
        if self._ff_ramp:
            if resume:
                self._ff_updates = int(loaded_dict.get("wheel_ff_updates", 0))
            else:
                self._ff_updates = 0
                self._raw_actor.set_ff_alpha(0.0)
        return resume
