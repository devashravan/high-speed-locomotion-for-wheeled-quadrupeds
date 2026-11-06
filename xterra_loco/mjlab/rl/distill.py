"""Teacher -> student distillation for stage 5c (rsl_rl ``Distillation`` + two extras).

1. **Beta-mixed rollouts** (DAgger-style): the env is stepped with the
   teacher's action with probability ``beta`` and the student's (stochastic)
   action otherwise, ``beta = max(0, 1 - num_updates / beta_iters)``. Early on
   the student sees the states the running gait visits; later it sees, and has
   to recover from, its own mistakes. The regression label is ALWAYS the
   teacher's deterministic action on the same observation.
2. **Estimator loss**: the student is an ``EstimatorMLPModel`` whose velocity
   estimator is otherwise only trained by ``EstimatorPPO``. Its loss is added
   (``estimator_coef``) so the estimate keeps tracking the running gait's
   dynamics instead of freezing at model_9799's.

Everything else (storage, loss, save/load keys ``student_state_dict`` /
``teacher_state_dict``, ``get_policy() = student``) is rsl_rl's.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from rsl_rl.algorithms import Distillation
from tensordict import TensorDict


class MixedDistillation(Distillation):
    def __init__(self, *args, beta_iters: int = 300, estimator_coef: float = 1.0, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.beta_iters = int(beta_iters)
        self.estimator_coef = float(estimator_coef)

    @property
    def beta(self) -> float:
        """Probability that the env is stepped with the teacher's action."""
        if self.beta_iters <= 0:
            return 0.0
        return max(0.0, 1.0 - self.num_updates / self.beta_iters)

    def act(self, obs: TensorDict) -> torch.Tensor:
        student_a = self.student(obs, stochastic_output=True).detach()
        teacher_a = self.teacher(obs).detach()
        beta = self.beta
        if beta >= 1.0:
            env_a = teacher_a
        elif beta <= 0.0:
            env_a = student_a
        else:
            use_teacher = torch.rand(student_a.shape[0], device=student_a.device) < beta
            env_a = torch.where(use_teacher.unsqueeze(-1), teacher_a, student_a)
        self.transition.actions = env_a
        self.transition.privileged_actions = teacher_a
        self.transition.observations = obs
        return env_a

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
        return {"behavior": mean_behavior / cnt, "estimator": mean_estimator / cnt, "beta": self.beta}

    def save(self) -> dict:
        # beta is a function of num_updates: a resume must not restart the
        # teacher-driven phase.
        return {**super().save(), "distill_num_updates": int(self.num_updates)}

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        resume = super().load(loaded_dict, load_cfg, strict)
        if resume and "distill_num_updates" in loaded_dict:
            self.num_updates = int(loaded_dict["distill_num_updates"])
        return resume
