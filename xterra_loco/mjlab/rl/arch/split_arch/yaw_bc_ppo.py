"""Split-head PPO plus behaviour cloning toward a yaw-corrected teacher (Phase 4a).

Approach B of the team's teacher / student notes (kickstarting, Schmitt et al.
2018): the student drives from the first update, PPO keeps training as in
:class:`.split_head_ppo.SplitHeadPPO`, and every transition of the rollout is
also labelled by a teacher.

* Teacher: a frozen copy of the actor's mean network (``SplitHeadPolicy``)
  taken at the first update, i.e. the warm-start donor, fed the observation
  corrected by :class:`.yaw_teacher.YawCommandCorrection` (gain, window, cap
  and ``uniform`` from the cfg). Where the correction's gate is off (turns,
  standing) the teacher is the donor itself, so those rows anchor the old
  behaviour.
* Target: ``alpha * teacher(corrected obs) + (1 - alpha) * teacher(raw obs)``,
  with ``alpha`` rising linearly from 1 / ``bc_blend_updates`` to 1 over the
  first ``bc_blend_updates`` updates, so the network does not jump.
* Loss: the MSE of the student's action mean against the target (16 actions,
  policy action space), stepped by its own Adam (``bc_learning_rate``) over the
  actor's mean network without the estimator and the action std, one step per
  minibatch, in a pass of its own after the PPO epochs and the estimator pass
  (same epochs and minibatch count). Kept out of the PPO optimizer for the
  reason the estimator is (``split_head_ppo.py``): a step inside the PPO loop
  moves the policy between minibatches and the adaptive rate's KL check
  charges it to PPO. The gradient is clipped at ``max_grad_norm``.
* ``bc_only``: no PPO step at all (W2A-style pure copying with the student
  driving): each update runs only the estimator pass and the BC pass, then
  projects the std into its range. The critic and the action std stay the
  donor's; ``learning_rate`` is held at 0, so ``Loss/learning_rate`` shows
  that PPO is off.

Logged under ``Loss/bc/``: ``mse`` (student vs target, before each step),
``mse_leg`` / ``mse_wheel``, ``alpha``, ``gap`` (teacher on the corrected vs
the raw observation: how much there is to learn), ``active_frac`` (share of
samples whose newest frame is corrected) and ``corr_abs`` (mean |correction|
of the newest frame on those samples, rad/s).

Checkpoints carry the teacher, the BC optimizer and the BC update count; a
``--resume`` restores them. A ``--warm_start`` does not: the teacher is taken
from the warm-started actor at its first update, so warm-start from the donor
the teacher should be (warm-starting from a Phase 4a checkpoint makes that
student the new teacher).
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn

from .split_head_ppo import SplitHeadPPO
from .split_vpies_ppo import project_std_into_range
from .yaw_teacher import YawCommandCorrection

_WHEEL_COLS = (3, 7, 11, 15)  # action order: [hip, thigh, calf, wheel] x 4


class YawBcSplitHeadPPO(SplitHeadPPO):
    def __init__(
        self,
        actor,
        critic,
        storage,
        yaw_bc_gain: float = 4.0,
        yaw_bc_window: int = 20,
        yaw_bc_max_corr: float = 0.2,
        yaw_bc_gyro_scale: float = 0.25,
        bc_learning_rate: float = 1.0e-4,
        bc_blend_updates: int = 30,
        yaw_bc_uniform: bool = False,
        bc_only: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(actor, critic, storage, **kwargs)
        raw = self._raw_actor
        if tuple(raw.term_dims[:2]) != (3, 3):
            raise ValueError(f"YawBcSplitHeadPPO needs the command and gyro terms first (3, 3), got {raw.term_dims}")
        if bc_blend_updates < 0:
            raise ValueError(f"bc_blend_updates must be >= 0, got {bc_blend_updates}")
        self.correction = YawCommandCorrection(
            yaw_bc_gain, yaw_bc_window, yaw_bc_max_corr, raw.policy.history, yaw_bc_gyro_scale,
            uniform=yaw_bc_uniform,
        ).to(self.device)
        self.bc_only = bool(bc_only)
        if self.bc_only:
            self.learning_rate = 0.0
            for g in self.optimizer.param_groups:
                g["lr"] = 0.0
        self.bc_blend_updates = int(bc_blend_updates)
        skip = {id(p) for p in raw.policy.leg_estimator.parameters()} | {id(raw._std_tensor())}
        self._bc_params = [p for p in raw.parameters() if p.requires_grad and id(p) not in skip]
        self.bc_optimizer = torch.optim.Adam(self._bc_params, lr=bc_learning_rate)
        self.teacher: nn.Module | None = None
        self.bc_updates = 0

    # ------------------------------------------------------------- teacher
    def _take_teacher(self) -> nn.Module:
        t = copy.deepcopy(self._raw_actor.policy)
        t.eval()
        for p in t.parameters():
            p.requires_grad_(False)
        return t

    def update(self) -> dict[str, float]:
        # Before PPO touches the weights: the first update's actor is the donor.
        if self.teacher is None:
            self.teacher = self._take_teacher()
        if not self.bc_only:
            return super().update()
        # Pure copying: the estimator pass and the BC pass, no PPO epochs.
        est_sums: dict[str, float] = {}
        num_est = 0
        for batch in self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs):
            num_est += 1
            for k, v in self._estimator_step(batch.observations).items():
                est_sums[k] = est_sums.get(k, 0.0) + v
        loss_dict = {f"estimator/{k}": v / max(num_est, 1) for k, v in est_sums.items()}
        loss_dict.update(self._extra_passes())
        self.storage.clear()
        project_std_into_range(self._raw_actor)
        self.num_updates += 1
        return loss_dict

    def bc_alpha(self) -> float:
        if self.bc_blend_updates == 0:
            return 1.0
        return min(1.0, (self.bc_updates + 1) / self.bc_blend_updates)

    # ------------------------------------------------------------ BC pass
    def _extra_passes(self) -> dict[str, float]:
        assert self.teacher is not None
        raw = self._raw_actor
        alpha = self.bc_alpha()
        h = raw.policy.history
        sums = {"mse": 0.0, "mse_leg": 0.0, "mse_wheel": 0.0, "gap": 0.0, "active_frac": 0.0, "corr_abs": 0.0}
        n = 0
        wheel = torch.zeros(16, dtype=torch.bool, device=self.device)
        wheel[list(_WHEEL_COLS)] = True
        for batch in self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs):
            n += 1
            x = raw._actor_vector(batch.observations)
            with torch.no_grad():
                corr = self.correction.correction(x)[:, h - 1]
                tgt_t = self.teacher(self.correction(x))
                tgt_d = self.teacher(x)
                tgt = alpha * tgt_t + (1.0 - alpha) * tgt_d if alpha < 1.0 else tgt_t
            err = (raw.policy(x) - tgt).square()
            loss = err.mean()
            self.bc_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if self.is_multi_gpu:
                for p in self._bc_params:
                    if p.grad is not None:
                        torch.distributed.all_reduce(p.grad, op=torch.distributed.ReduceOp.SUM)
                        p.grad /= self.gpu_world_size
            nn.utils.clip_grad_norm_(self._bc_params, self.max_grad_norm)
            self.bc_optimizer.step()
            with torch.no_grad():
                e = err.detach()
                active = corr != 0.0
                sums["mse"] += float(e.mean())
                sums["mse_leg"] += float(e[:, ~wheel].mean())
                sums["mse_wheel"] += float(e[:, wheel].mean())
                sums["gap"] += float((tgt_t - tgt_d).square().mean())
                sums["active_frac"] += float(active.float().mean())
                sums["corr_abs"] += float(corr.abs()[active].mean()) if bool(active.any()) else 0.0
        # The student's forward also ran the leg estimator; its optimizer owns
        # those gradients, so drop them here.
        raw.zero_grad(set_to_none=True)
        self.bc_updates += 1
        out = {f"bc/{k}": v / max(n, 1) for k, v in sums.items()}
        out["bc/alpha"] = alpha
        return out

    # ------------------------------------------------------ checkpointing
    def save(self) -> dict:
        saved = super().save()
        saved["yaw_bc_state"] = {
            "teacher_state_dict": None if self.teacher is None else self.teacher.state_dict(),
            "bc_optimizer_state_dict": self.bc_optimizer.state_dict(),
            "bc_updates": self.bc_updates,
        }
        return saved

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        load_iteration = super().load(loaded_dict, load_cfg, strict)
        state = loaded_dict.get("yaw_bc_state")
        cfg = load_cfg if load_cfg is not None else {"optimizer": True, "iteration": True}
        # A resume restores the teacher; a warm start (no optimizer) takes it
        # from the loaded actor at the first update.
        if self.bc_only:  # SplitHeadPPO.load may have restored the donor's PPO rate
            self.learning_rate = 0.0
            for g in self.optimizer.param_groups:
                g["lr"] = 0.0
        if state is None or not cfg.get("optimizer"):
            return load_iteration
        if state.get("teacher_state_dict") is not None:
            self.teacher = self._take_teacher()
            self.teacher.load_state_dict(state["teacher_state_dict"])
        self.bc_optimizer.load_state_dict(state["bc_optimizer_state_dict"])
        if cfg.get("iteration"):
            self.bc_updates = int(state["bc_updates"])
        return load_iteration
