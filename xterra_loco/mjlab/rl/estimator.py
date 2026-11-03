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
  "velocity ~= command" and be wrong exactly when tracking fails. The deploy
  input therefore stays the single actor vector described by deploy.yaml.
* The actor keeps its history (the paper's actor sees one frame).
* The estimate is detached before it enters the actor: only the MSE loss
  trains the estimator, PPO never pushes it away from the true velocity.

Wiring: ``EstimatorMLPModel`` is the actor class and ``EstimatorPPO`` the
algorithm class (``rl_cfg.dhav1w_phase2_ppo_runner_cfg``). The runner injects
``estimator_input_slices`` from the env's actor obs layout.

Optional wheel feed-forward (``wheel_ff``, Phase3 stage 4; from Yang et al.,
arXiv 2601.10723, Eq. 3): the network's wheel outputs become residuals on a
nominal wheel speed computed from the command, treating the robot as a
skid-steer vehicle,

    v_nom(left)  = (vx_cmd - d * wz_cmd) / R
    v_nom(right) = (vx_cmd + d * wz_cmd) / R
    action_wheel = mlp_wheel + alpha * v_nom / action_scale

read from the newest command frame of the actor vector, so the deploy input
and the 16-d output are unchanged. ``alpha`` ramps 0 -> 1 over
``ramp_updates`` PPO updates so a warm start from a policy that already
outputs full wheel speeds is not knocked off; its value is checkpointed
(``wheel_ff_alpha``) and recorded for deploy consumers.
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


def _gather(x: torch.Tensor, slices: list[tuple[int, int]]) -> torch.Tensor:
    return torch.cat([x[..., a:b] for a, b in slices], dim=-1)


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
        estimator_input_slices: list[tuple[int, int]] | None = None,
        estimator_target_group: str = "estimator_target",
        wheel_ff: dict | None = None,
        **kwargs,
    ) -> None:
        if not estimator_input_slices:
            raise ValueError(
                "EstimatorMLPModel needs estimator_input_slices (the runner "
                "injects them from the env's actor obs layout)."
            )
        super().__init__(
            obs, obs_groups, obs_set, output_dim, hidden_dims, activation,
            obs_normalization, distribution_cfg,
        )
        self.estimator_input_slices = [(int(a), int(b)) for a, b in estimator_input_slices]
        self.estimator_target_group = estimator_target_group
        est_in = sum(b - a for a, b in self.estimator_input_slices)
        self.estimator = MLP(est_in, ESTIMATOR_OUTPUT_DIM, estimator_hidden_dims, estimator_activation)
        # Wheel feed-forward (ff_alpha is not a parameter: EstimatorPPO sets it).
        self.wheel_ff = dict(wheel_ff) if wheel_ff else None
        self.ff_alpha = 0.0
        if self.wheel_ff is not None:
            for k in ("cmd_cols", "wheel_cols", "side", "half_track", "radius", "scale"):
                if k not in self.wheel_ff:
                    raise ValueError(f"wheel_ff missing '{k}' (the runner injects the columns).")

    def wheel_feedforward(self, actor_obs: torch.Tensor) -> torch.Tensor:
        """``alpha * v_nom / scale`` scattered into the wheel action columns."""
        ff = self.wheel_ff
        out = torch.zeros(actor_obs.shape[:-1] + (self.mlp[-1].out_features,),
                          device=actor_obs.device, dtype=actor_obs.dtype)
        if ff is None or self.ff_alpha == 0.0:
            return out
        vx = actor_obs[..., ff["cmd_cols"][0]]
        wz = actor_obs[..., ff["cmd_cols"][1]]
        for col, side in zip(ff["wheel_cols"], ff["side"]):
            v_nom = (vx + float(side) * float(ff["half_track"]) * wz) / float(ff["radius"])
            out[..., col] = self.ff_alpha * v_nom / float(ff["scale"])
        return out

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
        if self.wheel_ff is not None and self.ff_alpha != 0.0:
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

    def as_jit(self) -> nn.Module:
        return _ExportEstimatorModel(self)

    def as_onnx(self, verbose: bool) -> nn.Module:
        return _ExportEstimatorModel(self, onnx=True)


class _ExportEstimatorModel(nn.Module):
    """Deterministic actor + estimator on the raw actor vector (JIT/ONNX)."""

    is_recurrent: bool = False

    def __init__(self, model: EstimatorMLPModel, onnx: bool = False) -> None:
        super().__init__()
        self.obs_normalizer = copy.deepcopy(model.obs_normalizer)
        self.mlp = copy.deepcopy(model.mlp)
        self.estimator = copy.deepcopy(model.estimator)
        self.slices = list(model.estimator_input_slices)
        self.input_size = model.obs_dim
        self.wheel_ff = dict(model.wheel_ff) if model.wheel_ff else None
        self.ff_alpha = float(model.ff_alpha)
        if model.distribution is not None:
            self.deterministic_output = model.distribution.as_deterministic_output_module()
        else:
            self.deterministic_output = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v_hat = self.estimator(torch.cat([x[..., a:b] for a, b in self.slices], dim=-1))
        out = self.mlp(torch.cat((self.obs_normalizer(x), v_hat), dim=-1))
        if self.wheel_ff is not None and self.ff_alpha != 0.0:
            ff = self.wheel_ff
            vx, wz = x[..., ff["cmd_cols"][0]], x[..., ff["cmd_cols"][1]]
            add = torch.zeros_like(out)
            for col, side in zip(ff["wheel_cols"], ff["side"]):
                add[..., col] = self.ff_alpha * (
                    vx + float(side) * float(ff["half_track"]) * wz
                ) / float(ff["radius"]) / float(ff["scale"])
            out = out + add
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
        if not isinstance(self._raw_actor, EstimatorMLPModel):
            raise TypeError("EstimatorPPO requires an EstimatorMLPModel actor.")
        self.estimator_optimizer = torch.optim.Adam(
            self._raw_actor.estimator.parameters(), lr=estimator_learning_rate
        )
        ff = self._raw_actor.wheel_ff
        self._ff_ramp = max(1, int(ff.get("ramp_updates", 500))) if ff else 0
        self._ff_updates = 0
        if ff:
            self._raw_actor.ff_alpha = 0.0

    def _advance_ff(self) -> None:
        if self._ff_ramp:
            self._ff_updates += 1
            self._raw_actor.ff_alpha = min(1.0, self._ff_updates / self._ff_ramp)

    def update(self) -> dict[str, float]:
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
        loss_dict = super().update()
        loss_dict["estimator"] = total / max(n, 1)
        # Alpha changes only BETWEEN updates, so a rollout and its PPO update see
        # the same feed-forward.
        self._advance_ff()
        if self._ff_ramp:
            loss_dict["wheel_ff_alpha"] = float(self._raw_actor.ff_alpha)
        return loss_dict

    def save(self) -> dict:
        saved = super().save()
        saved["estimator_optimizer_state_dict"] = self.estimator_optimizer.state_dict()
        if self._ff_ramp:
            saved["wheel_ff_alpha"] = float(self._raw_actor.ff_alpha)
            saved["wheel_ff_updates"] = int(self._ff_updates)
        return saved

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        resume = super().load(loaded_dict, load_cfg, strict)
        want_opt = load_cfg is None or load_cfg.get("optimizer")
        if want_opt and "estimator_optimizer_state_dict" in loaded_dict:
            self.estimator_optimizer.load_state_dict(loaded_dict["estimator_optimizer_state_dict"])
        # The ramp follows the iteration counter: a resume continues it, a warm
        # start (iteration not restored) begins again at alpha = 0.
        if self._ff_ramp and resume and "wheel_ff_updates" in loaded_dict:
            self._ff_updates = int(loaded_dict["wheel_ff_updates"])
            self._raw_actor.ff_alpha = float(loaded_dict.get("wheel_ff_alpha", 0.0))
        return resume
