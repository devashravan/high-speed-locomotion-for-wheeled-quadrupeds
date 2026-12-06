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
"""

from __future__ import annotations

import copy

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
        # MLPModel.forward with the wheel feed-forward added to the mean.
        obs = unpad_trajectories(obs, masks) if masks is not None and not self.is_recurrent else obs
        latent = self.get_latent(obs, masks, hidden_state)
        mlp_output = self.mlp(latent)
        if self.wheel_ff is not None:
            actor_obs = torch.cat([obs[g] for g in self.obs_groups], dim=-1)
            mlp_output = mlp_output + self.wheel_feedforward(actor_obs)
        if self.distribution is not None:
            if stochastic_output:
                self.distribution.update(mlp_output)
                return self.distribution.sample()
            return self.distribution.deterministic_output(mlp_output)
        return mlp_output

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
        return nn.functional.mse_loss(self.estimate(actor_obs), target)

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
        if model.distribution is not None:
            self.deterministic_output = model.distribution.as_deterministic_output_module()
        else:
            self.deterministic_output = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        parts: list[torch.Tensor] = []
        for a, b in self.slices:
            parts.append(x[..., a:b])
        v_hat = self.estimator(torch.cat(parts, dim=-1))
        out = self.mlp(torch.cat((self.obs_normalizer(x), v_hat), dim=-1))
        if self.has_ff:
            cmd = x.index_select(-1, self.cmd_cols)
            out = out + self.ff_alpha * torch.matmul(cmd, self.ff_weight.t())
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


class EstimatorPPO(PPO):
    """Stock PPO plus a supervised pass that trains ``actor.estimator``.

    The estimate is detached inside the actor, so the PPO loss never reaches
    the estimator; it gets its own Adam and its own epochs over the same
    rollout mini-batches, run before PPO's update clears the storage.
    """

    def __init__(self, actor, critic, storage, *, estimator_learning_rate: float = 1e-3, **kwargs) -> None:
        super().__init__(actor, critic, storage, **kwargs)
        # Duck-typed so the Phase4 teacher/student models (teacher_student.py),
        # which carry the same estimator / wheel feed-forward API, reuse this.
        if not all(hasattr(self._raw_actor, a) for a in ("estimator", "estimator_loss", "set_ff_alpha", "wheel_ff")):
            raise TypeError("EstimatorPPO requires an actor with the EstimatorMLPModel estimator API.")
        self.estimator_optimizer = torch.optim.Adam(
            self._raw_actor.estimator.parameters(), lr=estimator_learning_rate
        )
        ff = self._raw_actor.wheel_ff
        self._ff_ramp = max(1, int(ff.get("ramp_updates", 500))) if ff else 0
        self._ff_updates = 0
        self._raw_actor.set_ff_alpha(0.0)

    def _advance_ff(self) -> None:
        if self._ff_ramp:
            self._ff_updates += 1
            self._raw_actor.set_ff_alpha(min(1.0, self._ff_updates / self._ff_ramp))

    def _estimator_pass(self) -> float:
        """Supervised epochs for the velocity estimator over the stored rollout."""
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
        return total / max(n, 1)

    def update(self) -> dict[str, float]:
        est_loss = self._estimator_pass()
        loss_dict = super().update()
        loss_dict["estimator"] = est_loss
        # Alpha changes only BETWEEN updates, so a rollout and its PPO update see
        # the same feed-forward.
        self._advance_ff()
        if self._ff_ramp:
            loss_dict["wheel_ff_alpha"] = self._raw_actor.ff_alpha
        return loss_dict

    def save(self) -> dict:
        saved = super().save()
        saved["estimator_optimizer_state_dict"] = self.estimator_optimizer.state_dict()
        if self._ff_ramp:
            saved["wheel_ff_updates"] = int(self._ff_updates)
        return saved

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        resume = super().load(loaded_dict, load_cfg, strict)
        want_opt = load_cfg is None or load_cfg.get("optimizer")
        if want_opt and "estimator_optimizer_state_dict" in loaded_dict:
            self.estimator_optimizer.load_state_dict(loaded_dict["estimator_optimizer_state_dict"])
        # The ramp follows the iteration counter: a resume continues it (alpha
        # comes back with the actor state dict), a warm start begins at 0.
        if self._ff_ramp:
            if resume:
                self._ff_updates = int(loaded_dict.get("wheel_ff_updates", 0))
            else:
                self._ff_updates = 0
                self._raw_actor.set_ff_alpha(0.0)
        return resume
