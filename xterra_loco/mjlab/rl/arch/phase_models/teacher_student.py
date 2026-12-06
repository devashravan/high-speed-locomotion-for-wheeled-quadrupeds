"""Phase4: privileged teacher -> blind student distillation for dhav1w.

Two-stage scheme in the RMA / "learning by cheating" family, built on the
Phase3 estimator actor so the existing runner, deploy.yaml, curriculum resume,
warm start and TorchScript export keep working unchanged.

Both models share one policy head::

    latent = [ newest 6 frames of the actor vector (360),
               v_hat = velocity estimator(those frames)   (3, detached),
               z     = latent descriptor                  (latent_dim) ]
    action = MLP[512, 256, 128](latent)  (+ optional wheel feed-forward)

The first 363 columns are exactly ``EstimatorMLPModel``'s input, so a Phase3
checkpoint (e.g. ``runs/p3_s3/model_7299.pt``) warm-starts either model: its
weights load as-is and the z columns of the first layer start at ZERO, i.e.
the warm-started model initially IS the Phase3 policy.

* :class:`TeacherModel` -- z = MLP(privileged obs): the critic group (true
  velocity, height scan, wheel contacts, per-wheel terrain patches) plus the
  ``privileged`` group (payload, wheel friction, external push / yaw wrench).
  Trained with PPO. Not deployable (it reads simulator-only state).

* :class:`StudentModel` -- z_hat = temporal-conv encoder over a LONGER blind
  history (``XT_STUDENT_HISTORY`` frames, default 24; command terms excluded,
  like the estimator, so it cannot shortcut through the command). Its policy
  head and estimator start as copies of the teacher's. Stateless, so the
  exported TorchScript keeps the evaluator contract: flat term-major vector of
  ``60 x history`` in, 16 actions out.

* :class:`DistillPPO` -- trains the student. Stage A (``policy_gradient=False``)
  is DAgger: rollouts are driven by the student (mixed with teacher actions at
  probability beta, decaying to 0), the frozen teacher labels every visited
  state, and the student minimises
  ``bc_coef * |a_s - a_t|^2 + latent_coef * |z_hat - z|^2`` while the critic
  keeps fitting values. Stage B (``policy_gradient=True``) is PPO fine-tuning of
  the student with the BC term decaying to 0, closing the gap between what the
  teacher can see and what the blind student can infer.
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
from rsl_rl.utils import resolve_callable, resolve_nn_activation, unpad_trajectories

from xterra_loco.mjlab.rl.arch.phase_models.estimator import (
    ACTOR_TERMS,
    DEFAULT_WHEEL_FF,
    ESTIMATOR_EXCLUDED_TERMS,
    ESTIMATOR_OUTPUT_DIM,
    ONE_STEP_WIDTH,
    WHEEL_ACTION_COLS,
    WHEEL_SIDE,
    EstimatorPPO,
    _wheel_ff_add,
    actor_layout,
)

POLICY_FRAMES = 6  # frames the policy head reads (= the Phase3 actor history)
TEACHER_ENV = "XTERRA_TEACHER"


# --------------------------------------------------------------- index helpers
def newest_frames_index(hist_in: int, frames: int) -> torch.Tensor:
    """Columns of a term-major ``hist_in``-frame actor vector that form the
    term-major ``frames``-frame vector of its newest frames (oldest first)."""
    idx: list[int] = []
    start = 0
    for _, dim in ACTOR_TERMS:
        idx.extend(range(start + (hist_in - frames) * dim, start + hist_in * dim))
        start += hist_in * dim
    return torch.tensor(idx, dtype=torch.long)


def frame_major_index(hist: int, exclude=ESTIMATOR_EXCLUDED_TERMS) -> torch.Tensor:
    """``[hist, C]`` columns: row t = frame t (oldest first), the non-excluded terms."""
    rows = []
    for t in range(hist):
        row: list[int] = []
        start = 0
        for name, dim in ACTOR_TERMS:
            if name not in exclude:
                row.extend(range(start + t * dim, start + (t + 1) * dim))
            start += hist * dim
        rows.append(row)
    return torch.tensor(rows, dtype=torch.long)


def _slices_to_index(slices: list[tuple[int, int]]) -> torch.Tensor:
    return torch.cat([torch.arange(a, b, dtype=torch.long) for a, b in slices])


# ---------------------------------------------------------------- base model
class LatentPolicyModel(MLPModel):
    """Policy head over ``[newest 6 frames, v_hat, z]``; subclasses define ``encode``."""

    deployable: bool = True
    encoder_prefix: str = "encoder."

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        hidden_dims: tuple[int, ...] | list[int] = (512, 256, 128),
        activation: str = "elu",
        obs_normalization: bool = False,
        distribution_cfg: dict | None = None,
        latent_dim: int = 32,
        policy_frames: int = POLICY_FRAMES,
        estimator_hidden_dims: tuple[int, ...] | list[int] = (256, 128),
        estimator_activation: str = "elu",
        estimator_target_group: str = "estimator_target",
        wheel_ff: dict | None = None,
        **kwargs,
    ) -> None:
        if obs_normalization:
            # The layout slicing below indexes raw columns; a normalizer would
            # also have to be exported. Phase3 trains without one.
            raise ValueError("LatentPolicyModel does not support obs_normalization.")
        # Read by _get_latent_dim() inside MLPModel.__init__.
        self.latent_dim = int(latent_dim)
        self.policy_frames = int(policy_frames)
        super().__init__(obs, obs_groups, obs_set, output_dim, hidden_dims, activation, False, distribution_cfg)

        if self.obs_dim % ONE_STEP_WIDTH:
            raise ValueError(f"actor width {self.obs_dim} is not a multiple of the {ONE_STEP_WIDTH}-d dhav1w frame")
        self.history = self.obs_dim // ONE_STEP_WIDTH
        if self.history < self.policy_frames:
            raise ValueError(f"actor history {self.history} < policy_frames {self.policy_frames}")
        self.register_buffer("policy_idx", newest_frames_index(self.history, self.policy_frames), persistent=False)
        est_slices, self._cmd_cols = actor_layout(self.policy_frames * ONE_STEP_WIDTH)
        self.register_buffer("estimator_idx", _slices_to_index(est_slices), persistent=False)
        self.estimator = MLP(int(self.estimator_idx.numel()), ESTIMATOR_OUTPUT_DIM,
                             estimator_hidden_dims, estimator_activation)
        self.estimator_target_group = estimator_target_group
        self.wheel_ff = {**DEFAULT_WHEEL_FF, **dict(wheel_ff)} if wheel_ff else None
        if self.wheel_ff is not None:
            self.register_buffer("wheel_ff_alpha", torch.zeros(()))

    # ---- pieces
    def _get_latent_dim(self) -> int:
        return self.policy_frames * ONE_STEP_WIDTH + ESTIMATOR_OUTPUT_DIM + self.latent_dim

    def actor_obs(self, obs: TensorDict) -> torch.Tensor:
        return torch.cat([obs[g] for g in self.obs_groups], dim=-1)

    def policy_obs(self, actor_obs: torch.Tensor) -> torch.Tensor:
        return actor_obs.index_select(-1, self.policy_idx)

    def estimate(self, actor_obs: torch.Tensor) -> torch.Tensor:
        return self.estimator(self.policy_obs(actor_obs).index_select(-1, self.estimator_idx))

    def encode(self, obs: TensorDict, actor_obs: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def latent(self, obs: TensorDict) -> torch.Tensor:
        """The z (teacher) / z_hat (student) descriptor."""
        return self.encode(obs, self.actor_obs(obs))

    def get_latent(self, obs: TensorDict, masks: torch.Tensor | None = None,
                   hidden_state: HiddenState = None) -> torch.Tensor:
        actor_obs = self.actor_obs(obs)
        v_hat = self.estimate(actor_obs).detach()
        z = self.encode(obs, actor_obs)
        return torch.cat((self.policy_obs(actor_obs), v_hat, z), dim=-1)

    # ---- wheel feed-forward (same contract as EstimatorMLPModel)
    @property
    def ff_alpha(self) -> float:
        return float(self.wheel_ff_alpha) if self.wheel_ff is not None else 0.0

    def set_ff_alpha(self, value: float) -> None:
        if self.wheel_ff is not None:
            self.wheel_ff_alpha.fill_(float(value))

    def forward(self, obs: TensorDict, masks: torch.Tensor | None = None,
                hidden_state: HiddenState = None, stochastic_output: bool = False) -> torch.Tensor:
        obs = unpad_trajectories(obs, masks) if masks is not None and not self.is_recurrent else obs
        mlp_output = self.mlp(self.get_latent(obs, masks, hidden_state))
        if self.wheel_ff is not None:
            p = self.policy_obs(self.actor_obs(obs))
            mlp_output = mlp_output + _wheel_ff_add(
                p, self.mlp[-1].out_features, self.wheel_ff, self.wheel_ff_alpha, self._cmd_cols)
        if self.distribution is not None:
            if stochastic_output:
                self.distribution.update(mlp_output)
                return self.distribution.sample()
            return self.distribution.deterministic_output(mlp_output)
        return mlp_output

    def estimator_loss(self, obs: TensorDict) -> torch.Tensor:
        return nn.functional.mse_loss(self.estimate(self.actor_obs(obs)), obs[self.estimator_target_group])

    # ---- loading: accept Phase3 EstimatorMLPModel checkpoints
    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        sd = dict(state_dict)
        if self.wheel_ff is not None and "wheel_ff_alpha" not in sd:
            sd["wheel_ff_alpha"] = torch.zeros(())
        w = sd.get("mlp.0.weight")
        want = self.mlp[0].weight.shape[1]
        if w is not None and w.shape[1] == want - self.latent_dim:
            # Phase3 donor (no z): zero the z columns so the model starts as
            # the donor policy, keep this model's fresh encoder weights.
            sd["mlp.0.weight"] = torch.cat([w, w.new_zeros(w.shape[0], self.latent_dim)], dim=1)
            for k, v in self.state_dict().items():
                if k not in sd and k.startswith(self.encoder_prefix):
                    sd[k] = v.detach().clone()
            print(f"[INFO] {type(self).__name__}: loaded a {w.shape[1]}-wide donor; "
                  f"{self.latent_dim} latent columns start at zero")
        return super().load_state_dict(sd, strict=strict, assign=assign)

    def as_jit(self) -> nn.Module:
        if not self.deployable:
            raise RuntimeError(f"{type(self).__name__} reads privileged observations and cannot be deployed")
        return _ExportLatentModel(self)

    def as_onnx(self, verbose: bool) -> nn.Module:
        return self.as_jit()


# -------------------------------------------------------------------- teacher
class TeacherModel(LatentPolicyModel):
    """z = MLP(privileged groups). Simulator-only; trained with PPO."""

    deployable = False
    encoder_prefix = "priv_encoder."

    def __init__(self, obs: TensorDict, obs_groups, obs_set, output_dim, *,
                 privileged_groups: tuple[str, ...] | list[str] = ("critic", "privileged"),
                 encoder_hidden_dims: tuple[int, ...] | list[int] = (256, 128),
                 encoder_activation: str = "elu", **kwargs) -> None:
        self.privileged_groups = tuple(privileged_groups)
        super().__init__(obs, obs_groups, obs_set, output_dim, **kwargs)
        missing = [g for g in self.privileged_groups if g not in obs.keys()]
        if missing:
            raise KeyError(f"TeacherModel: privileged obs groups {missing} are not produced by the env")
        priv_dim = sum(int(obs[g].shape[-1]) for g in self.privileged_groups)
        self.priv_encoder = MLP(priv_dim, self.latent_dim, encoder_hidden_dims, encoder_activation)

    def encode(self, obs: TensorDict, actor_obs: torch.Tensor) -> torch.Tensor:
        return self.priv_encoder(torch.cat([obs[g] for g in self.privileged_groups], dim=-1))


# -------------------------------------------------------------------- student
class StudentModel(LatentPolicyModel):
    """z_hat = temporal conv over the blind history. Deployable."""

    encoder_prefix = "history_encoder."

    def __init__(self, obs: TensorDict, obs_groups, obs_set, output_dim, *,
                 conv_channels: tuple[int, ...] | list[int] = (64, 64),
                 conv_kernels: tuple[int, ...] | list[int] = (5, 3),
                 conv_strides: tuple[int, ...] | list[int] = (2, 1),
                 encoder_activation: str = "elu", **kwargs) -> None:
        super().__init__(obs, obs_groups, obs_set, output_dim, **kwargs)
        grid = frame_major_index(self.history)
        self.enc_channels = int(grid.shape[1])
        self.register_buffer("frame_idx", grid.reshape(-1), persistent=False)
        layers: list[nn.Module] = []
        c_in, length = self.enc_channels, self.history
        for c, k, s in zip(conv_channels, conv_kernels, conv_strides):
            length = (length - int(k)) // int(s) + 1
            if length < 1:
                raise ValueError(f"student history {self.history} too short for the conv stack "
                                 f"{list(conv_kernels)}/{list(conv_strides)}")
            layers += [nn.Conv1d(c_in, int(c), int(k), int(s)), resolve_nn_activation(encoder_activation)]
            c_in = int(c)
        layers += [nn.Flatten(), nn.Linear(c_in * length, self.latent_dim)]
        self.history_encoder = nn.Sequential(*layers)
        # 1 once DistillPPO has copied the teacher's head into this model; it
        # rides in the state dict so a resume / warm start never re-copies.
        self.register_buffer("init_from_teacher", torch.zeros(()))

    def encode(self, obs: TensorDict, actor_obs: torch.Tensor) -> torch.Tensor:
        x = actor_obs.index_select(-1, self.frame_idx)
        x = x.reshape(-1, self.history, self.enc_channels).transpose(1, 2)
        return self.history_encoder(x).reshape(*actor_obs.shape[:-1], self.latent_dim)


class _ExportLatentModel(nn.Module):
    """Deterministic student on the flat deploy vector (TorchScript / ONNX)."""

    is_recurrent: bool = False

    def __init__(self, model: StudentModel) -> None:
        super().__init__()
        self.mlp = copy.deepcopy(model.mlp)
        self.estimator = copy.deepcopy(model.estimator)
        self.history_encoder = copy.deepcopy(model.history_encoder)
        self.register_buffer("policy_idx", model.policy_idx.detach().clone().cpu())
        self.register_buffer("estimator_idx", model.estimator_idx.detach().clone().cpu())
        self.register_buffer("frame_idx", model.frame_idx.detach().clone().cpu())
        self.history: int = int(model.history)
        self.enc_channels: int = int(model.enc_channels)
        self.input_size: int = int(model.obs_dim)
        out_dim = int(model.mlp[-1].out_features)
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
        p = x.index_select(-1, self.policy_idx)
        v_hat = self.estimator(p.index_select(-1, self.estimator_idx))
        h = x.index_select(-1, self.frame_idx).reshape(-1, self.history, self.enc_channels).transpose(1, 2)
        z = self.history_encoder(h)
        out = self.mlp(torch.cat((p, v_hat, z), dim=-1))
        if self.has_ff:
            out = out + self.ff_alpha * torch.matmul(p.index_select(-1, self.cmd_cols), self.ff_weight.t())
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


# ---------------------------------------------------------------- algorithm
def _strip_none_optionals(cfg: dict) -> dict:
    """What MjlabOnPolicyRunner does for actor/critic cfgs, for the teacher cfg."""
    for opt in ("cnn_cfg", "distribution_cfg"):
        if cfg.get(opt) is None:
            cfg.pop(opt, None)
    if cfg.get("rnn_type") is None:
        for opt in ("rnn_type", "rnn_hidden_dim", "rnn_num_layers"):
            cfg.pop(opt, None)
    return cfg


class DistillPPO(EstimatorPPO):
    """DAgger distillation (``policy_gradient=False``) or BC-regularised PPO
    fine-tuning (``policy_gradient=True``) of a :class:`StudentModel`.

    The teacher checkpoint comes from ``XTERRA_TEACHER`` (env var, wins) or
    ``teacher_checkpoint``; ``teacher_cfg`` is the teacher's actor cfg. The
    teacher is built lazily at the first rollout step (it needs the obs
    TensorDict to size itself) and is never saved -- only its path matters.
    """

    def __init__(self, actor, critic, storage, *,
                 teacher_checkpoint: str | None = None,
                 teacher_cfg: dict | None = None,
                 policy_gradient: bool = False,
                 bc_coef: float = 1.0,
                 bc_coef_end: float | None = None,
                 bc_decay_updates: int = 0,
                 latent_coef: float = 1.0,
                 dagger_beta_start: float = 0.0,
                 dagger_beta_updates: int = 0,
                 bc_learning_rate: float = 5.0e-4,
                 init_student_from_teacher: bool = True,
                 **kwargs) -> None:
        super().__init__(actor, critic, storage, **kwargs)
        if not isinstance(self._raw_actor, StudentModel):
            raise TypeError("DistillPPO trains a StudentModel actor")
        self.teacher_checkpoint = os.environ.get(TEACHER_ENV) or teacher_checkpoint
        if not self.teacher_checkpoint:
            raise ValueError(f"DistillPPO needs a teacher: set {TEACHER_ENV}=<teacher model_N.pt>")
        if not os.path.isfile(self.teacher_checkpoint):
            raise FileNotFoundError(f"teacher checkpoint not found: {self.teacher_checkpoint}")
        if teacher_cfg is None:
            raise ValueError("DistillPPO needs teacher_cfg (the teacher's actor cfg)")
        self.teacher_cfg = copy.deepcopy(dict(teacher_cfg))
        self.teacher: LatentPolicyModel | None = None
        self.policy_gradient = bool(policy_gradient)
        self.bc_coef = float(bc_coef)
        self.bc_coef_end = float(bc_coef if bc_coef_end is None else bc_coef_end)
        self.bc_decay_updates = int(bc_decay_updates)
        self.latent_coef = float(latent_coef)
        # Mixing teacher actions into PPO rollouts would corrupt the ratio.
        self.dagger_beta_start = 0.0 if self.policy_gradient else float(dagger_beta_start)
        self.dagger_beta_updates = int(dagger_beta_updates)
        self.init_student_from_teacher = bool(init_student_from_teacher)
        self.bc_optimizer = torch.optim.Adam(
            [p for n, p in self._raw_actor.named_parameters() if not n.startswith("estimator.")],
            lr=bc_learning_rate,
        )
        self.distill_updates = 0

    # ---- schedules
    def _frac(self, n: int) -> float:
        return min(1.0, self.distill_updates / n) if n > 0 else 1.0

    def current_bc_coef(self) -> float:
        return self.bc_coef + (self.bc_coef_end - self.bc_coef) * self._frac(self.bc_decay_updates)

    def current_beta(self) -> float:
        if self.dagger_beta_updates <= 0:
            return self.dagger_beta_start
        return self.dagger_beta_start * (1.0 - self._frac(self.dagger_beta_updates))

    # ---- teacher
    def _ensure_teacher(self, obs: TensorDict) -> None:
        if self.teacher is not None:
            return
        cfg = _strip_none_optionals(copy.deepcopy(self.teacher_cfg))
        cls = resolve_callable(cfg.pop("class_name"))
        num_actions = int(self.storage.actions.shape[-1])
        teacher = cls(obs, {"teacher": list(self._raw_actor.obs_groups)}, "teacher", num_actions, **cfg)
        ckpt = torch.load(self.teacher_checkpoint, map_location="cpu", weights_only=False)
        teacher.load_state_dict(ckpt["actor_state_dict"], strict=True)
        teacher.to(self.device).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        self.teacher = teacher
        print(f"[INFO] DistillPPO: teacher loaded from {self.teacher_checkpoint}")

        student = self._raw_actor
        if self.init_student_from_teacher and float(student.init_from_teacher) == 0.0:
            t_sd = teacher.state_dict()
            s_sd = student.state_dict()
            copied = []
            for k, v in t_sd.items():
                if (k.startswith(("mlp.", "estimator.", "distribution.")) or k == "wheel_ff_alpha") \
                        and k in s_sd and s_sd[k].shape == v.shape:
                    s_sd[k] = v.detach().clone()
                    copied.append(k)
            s_sd["init_from_teacher"] = torch.ones(())
            student.load_state_dict(s_sd, strict=True)
            if self._ff_ramp and student.wheel_ff is not None:
                self._ff_updates = int(round(student.ff_alpha * self._ff_ramp))
            crit = ckpt.get("critic_state_dict")
            if crit is not None:
                try:
                    self._raw_critic.load_state_dict(crit, strict=True)
                    copied.append("critic")
                except RuntimeError as e:
                    print(f"[WARN] DistillPPO: teacher critic not copied ({e})")
            print(f"[INFO] DistillPPO: student initialised from teacher ({len(copied)} tensors incl. "
                  f"{'critic' if 'critic' in copied else 'no critic'}); history encoder starts fresh")

    # ---- rollout
    def act(self, obs: TensorDict) -> torch.Tensor:
        self._ensure_teacher(obs)
        actions = super().act(obs)
        beta = self.current_beta()
        if beta > 0.0:
            with torch.no_grad():
                t_act = self.teacher(obs)
            mask = torch.rand(actions.shape[0], 1, device=actions.device) < beta
            actions = torch.where(mask, t_act, actions)
            self.transition.actions = actions
        return actions

    # ---- update
    def _distill_pass(self) -> tuple[float, float]:
        coef, lat_coef = self.current_bc_coef(), self.latent_coef
        if coef <= 0.0 and lat_coef <= 0.0:
            return 0.0, 0.0
        student = self._raw_actor
        bc_sum = lat_sum = 0.0
        n = 0
        for batch in self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs):
            obs = batch.observations
            with torch.no_grad():
                t_act = self.teacher(obs)
                t_z = self.teacher.latent(obs)
            bc = nn.functional.mse_loss(student(obs), t_act)
            lat = nn.functional.mse_loss(student.latent(obs), t_z)
            loss = coef * bc + lat_coef * lat
            self.bc_optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(student.parameters(), self.max_grad_norm)
            self.bc_optimizer.step()
            bc_sum += bc.item()
            lat_sum += lat.item()
            n += 1
        return bc_sum / max(n, 1), lat_sum / max(n, 1)

    def _value_only_update(self) -> dict[str, float]:
        total, n = 0.0, 0
        for batch in self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs):
            values = self.critic(batch.observations)
            if self.use_clipped_value_loss:
                clipped = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
                value_loss = torch.max((values - batch.returns).pow(2), (clipped - batch.returns).pow(2)).mean()
            else:
                value_loss = (batch.returns - values).pow(2).mean()
            self.optimizer.zero_grad()
            (self.value_loss_coef * value_loss).backward()
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            self.optimizer.step()
            total += value_loss.item()
            n += 1
        self.storage.clear()
        return {"value": total / max(n, 1)}

    def update(self) -> dict[str, float]:
        est_loss = self._estimator_pass()
        bc, lat = self._distill_pass()
        beta, coef = self.current_beta(), self.current_bc_coef()
        if self.policy_gradient:
            loss_dict = PPO.update(self)
        else:
            loss_dict = self._value_only_update()
        loss_dict["estimator"] = est_loss
        loss_dict["distill/behavior"] = bc
        loss_dict["distill/latent"] = lat
        loss_dict["distill/bc_coef"] = coef
        loss_dict["distill/dagger_beta"] = beta
        self._advance_ff()
        if self._ff_ramp:
            loss_dict["wheel_ff_alpha"] = self._raw_actor.ff_alpha
        self.distill_updates += 1
        return loss_dict

    def train_mode(self) -> None:
        super().train_mode()
        if self.teacher is not None:
            self.teacher.eval()

    def save(self) -> dict:
        saved = super().save()
        saved["bc_optimizer_state_dict"] = self.bc_optimizer.state_dict()
        saved["distill_updates"] = int(self.distill_updates)
        saved["teacher_checkpoint"] = str(self.teacher_checkpoint)
        return saved

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        resume = super().load(loaded_dict, load_cfg, strict)
        if resume:
            self.distill_updates = int(loaded_dict.get("distill_updates", 0))
            if "bc_optimizer_state_dict" in loaded_dict:
                self.bc_optimizer.load_state_dict(loaded_dict["bc_optimizer_state_dict"])
        elif self._ff_ramp:
            # EstimatorPPO restarts the wheel feed-forward ramp at 0 on a warm
            # start; a distilled student must keep the blend it was trained with.
            alpha = loaded_dict.get("actor_state_dict", {}).get("wheel_ff_alpha")
            if alpha is not None:
                self._raw_actor.set_ff_alpha(float(alpha))
                self._ff_updates = int(round(float(alpha) * self._ff_ramp))
        return resume
