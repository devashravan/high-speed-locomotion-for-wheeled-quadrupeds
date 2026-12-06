"""TG teacher -> stage-5 student distillation (spec 8): rsl_rl ``Distillation`` + three extras.

1. **Two labellers, routed per env** by the commanded forward speed: the TG labeller
   (``tg.labeller.TeacherLabeller``: teacher MLP -> TG decoder -> decoded raw-16) where
   ``|vx_cmd| >= route_v`` (3.5 m/s, the gait clock's ``v_on``), and the low-speed labeller
   ``low_teacher`` (model_9799's actor: an ``EstimatorMLPModel`` of the student's own architecture,
   frozen, eval, deterministic, reading the student's ``actor`` group) below it. ``low_teacher`` is
   held by the algorithm, NOT a child of the TG labeller, so the teacher's state dict stays the PPO
   teacher's; it is saved as ``low_teacher_state_dict``.
2. **Beta-mixed rollouts** (DAgger-style): the env is stepped with the routed label with probability
   ``beta`` and the student's (stochastic) action otherwise, ``beta = max(0, 1 - num_updates /
   beta_iters)``. The regression target is ALWAYS the routed deterministic label of the same
   observation (``tg_label_frac`` in the update dict: the TG-routed share of the rollout's labels).
   ``num_updates`` is saved (``distill_num_updates``), so a resume keeps beta.
3. **Estimator loss**: the student's velocity estimator (``EstimatorMLPModel.estimator_loss``) is
   trained next to the behaviour loss (``estimator_coef``), through the same optimizer.

Everything else (storage, MSE, ``student_state_dict`` / ``teacher_state_dict``,
``get_policy() = student``) is rsl_rl's.
"""
from __future__ import annotations

import copy

import torch
import torch.nn as nn
from rsl_rl.algorithms import Distillation
from tensordict import TensorDict

LOW_TEACHER_KEY = "low_teacher_state_dict"
NUM_UPDATES_KEY = "distill_num_updates"


class MixedDistillation(Distillation):
    def __init__(self, *args, beta_iters: int = 300, estimator_coef: float = 1.0, route_v: float = 3.5,
                 **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.beta_iters = int(beta_iters)
        self.estimator_coef = float(estimator_coef)
        self.route_v = float(route_v)
        # The low-speed labeller has the student's architecture (the stage-5 actor cfg); its weights
        # come from model_9799 (``load_low_teacher``) or a distillation checkpoint (``load``).
        self.low_teacher = copy.deepcopy(self._raw_student)
        for p in self.low_teacher.parameters():
            p.requires_grad_(False)
        self.low_teacher.eval()
        self.low_teacher_loaded = False
        self._tg_labels = 0.0  # TG-routed / all labels of the current rollout (``tg_label_frac``)
        self._all_labels = 0

    # -- labels ------------------------------------------------------------------------------------

    @property
    def beta(self) -> float:
        """Probability that the env is stepped with the routed label."""
        if self.beta_iters <= 0:
            return 0.0
        return max(0.0, 1.0 - self.num_updates / self.beta_iters)

    def route_mask(self) -> torch.Tensor:
        """[B] bool: True where the TG labeller labels (|commanded vx| >= ``route_v``)."""
        return self._raw_teacher.command_vx().abs() >= self.route_v

    def label(self, obs: TensorDict) -> torch.Tensor:
        """[B, A] routed deterministic label: TG labeller at or above ``route_v``, else model_9799."""
        tg = self.teacher(obs)
        low = self.low_teacher(obs)
        use_tg = self.route_mask().to(tg.device)
        self._tg_labels = self._tg_labels + use_tg.sum()
        self._all_labels += int(use_tg.numel())
        return torch.where(use_tg.unsqueeze(-1), tg, low).detach()

    def act(self, obs: TensorDict) -> torch.Tensor:
        student_a = self.student(obs, stochastic_output=True).detach()
        label = self.label(obs)
        beta = self.beta
        if beta >= 1.0:
            env_a = label
        elif beta <= 0.0:
            env_a = student_a
        else:
            use_label = torch.rand(student_a.shape[0], device=student_a.device) < beta
            env_a = torch.where(use_label.unsqueeze(-1), label, student_a)
        self.transition.actions = env_a
        self.transition.privileged_actions = label
        self.transition.observations = obs
        return env_a

    # -- update ------------------------------------------------------------------------------------

    def update(self) -> dict[str, float]:
        self.num_updates += 1
        estimator_loss_fn = getattr(self.student, "estimator_loss", None)
        mean_behavior = 0.0
        mean_estimator = 0.0
        loss = 0
        cnt = 0

        def _step(loss):
            self.optimizer.zero_grad()
            loss.backward()
            if self.is_multi_gpu:
                self.reduce_parameters()
            if self.max_grad_norm:
                nn.utils.clip_grad_norm_(self.student.parameters(), self.max_grad_norm)
            self.optimizer.step()
            self.student.detach_hidden_state()

        for _ in range(self.num_learning_epochs):
            self.student.reset(hidden_state=self.last_hidden_states[0])
            self.teacher.reset(hidden_state=self.last_hidden_states[1])
            self.student.detach_hidden_state()
            pending = 0
            for batch in self.storage.generator():
                actions = self.student(batch.observations)
                behavior_loss = self.loss_fn(actions, batch.privileged_actions)
                total = behavior_loss
                mean_behavior += behavior_loss.item()
                if estimator_loss_fn is not None and self.estimator_coef > 0.0:
                    est = estimator_loss_fn(batch.observations)
                    total = total + self.estimator_coef * est
                    mean_estimator += est.item()
                loss = loss + total
                cnt += 1
                pending += 1
                if cnt % self.gradient_length == 0:
                    _step(loss)
                    loss = 0
                    pending = 0
                self.student.reset(batch.dones.view(-1))
                self.teacher.reset(batch.dones.view(-1))
                self.student.detach_hidden_state(batch.dones.view(-1))
            if pending:  # do not drop the tail of the rollout
                _step(loss)
                loss = 0

        cnt = max(cnt, 1)
        self.storage.clear()
        self.last_hidden_states = (self.student.get_hidden_state(), self.teacher.get_hidden_state())
        self.student.detach_hidden_state()
        tg_frac = float(self._tg_labels) / self._all_labels if self._all_labels else 0.0
        self._tg_labels, self._all_labels = 0.0, 0
        return {"behavior": mean_behavior / cnt, "estimator": mean_estimator / cnt, "beta": self.beta,
                "tg_label_frac": tg_frac}

    # -- modes -------------------------------------------------------------------------------------

    def train_mode(self) -> None:
        super().train_mode()
        self.low_teacher.eval()

    def eval_mode(self) -> None:
        super().eval_mode()
        self.low_teacher.eval()

    # -- checkpoints -------------------------------------------------------------------------------

    def load_low_teacher(self, state_dict: dict, strict: bool = True) -> None:
        """Load the low-speed labeller (an ``actor_state_dict`` of model_9799)."""
        self.low_teacher.load_state_dict(state_dict, strict=strict)
        self.low_teacher.eval()
        self.low_teacher_loaded = True

    def save(self) -> dict:
        # beta is a function of num_updates: a resume must not restart the label-driven phase.
        return {**super().save(), NUM_UPDATES_KEY: int(self.num_updates),
                LOW_TEACHER_KEY: self.low_teacher.state_dict()}

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        if load_cfg is None:  # rsl_rl's own resolution, made explicit to know whether this is a resume
            if any("actor_state_dict" in key for key in loaded_dict):
                load_cfg = {"teacher": True, "iteration": False}
            else:
                load_cfg = {"student": True, "teacher": True, "optimizer": True, "iteration": True,
                            "low_teacher": True}
        if load_cfg.get("low_teacher") and LOW_TEACHER_KEY not in loaded_dict:
            raise KeyError(f"{LOW_TEACHER_KEY} missing: a full resume must restore the low-speed labeller "
                           "(model_9799) too; this checkpoint was not written by MixedDistillation")
        resume = super().load(loaded_dict, load_cfg, strict)
        if load_cfg.get("low_teacher"):
            self.load_low_teacher(loaded_dict[LOW_TEACHER_KEY], strict=strict)
        if resume and NUM_UPDATES_KEY in loaded_dict:
            self.num_updates = int(loaded_dict[NUM_UPDATES_KEY])
        return resume
