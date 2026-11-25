"""W2A (25 Nov, ChatGPT Round 86, Soumil's go): command-relabelled behaviour cloning with DAgger.

Teacher = a frozen copy of a donor actor (Arm20g @395) that sees the FORWARD COMMAND REMAPPED through the static
calibration map f_inv (the inverse of @395's measured command -> speed curve, desired 4.0 -> internal 3.35 etc.).
@395 + map tracks within ~0.1 m/s from standing and when ramped, in @395's own gait. Student = the actor being trained
(full resume from the same donor), fed the RAW observation. No PPO step at all: every update is supervised BC of the
student's action mean toward the teacher's action mean on the rollout's observations; critic, estimator, action std
and normalisation stay frozen. So the student learns "@395's action for the command I would have needed", inside the
network, with the deploy contract unchanged.

Details (ChatGPT Round 86):
  * each of the history frames' forward command is remapped with ITS OWN value (not the newest); lateral, yaw and
    every other term (incl. the previous-action history = actions actually executed) untouched;
  * DAgger: whole episodes are driven by the teacher with probability beta (assigned at each env reset), else by the
    student; all samples are labelled by the teacher at the state actually visited. beta follows a schedule;
  * loss = mean squared error on the 16 action means (normalised action space), with leg / wheel parts logged apart;
  * Adam on the actor MLP only (estimator and std excluded), fresh, LR XT_W2A_LR.

Env vars: XT_W2A_TEACHER (checkpoint .pt of the donor, required), XT_W2A_BETA ("1.0:15,0.5:15,0.25:15,0:30" =
beta:updates segments, last one held), XT_W2A_LR (3e-5), XT_W2A_EPOCHS (3), XT_W2A_MB (8192 samples per minibatch).
"""
from __future__ import annotations

import os

import torch
from torch import nn

from .estimator import ONE_STEP_WIDTH, EstimatorPPO, load_anchor_reference

# desired actual speed -> internal command (inverse of @395's measured response; same table as collab/tools/cal_wrap.py)
CAL_X = (0.0, 0.5, 1.0, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0)
CAL_Y = (0.0, 0.5, 0.94, 1.74, 2.16, 2.61, 3.01, 3.35, 3.65, 4.06, 4.48, 5.24)
WHEEL_COLS = (3, 7, 11, 15)


def f_inv(c: torch.Tensor) -> torch.Tensor:
    """Piecewise-linear inverse calibration; < 0.5 m/s (incl. backward) passes through, >= 6.0 saturates at 5.24."""
    out = c.clone()
    for k in range(len(CAL_X) - 1):
        x0, x1, y0, y1 = CAL_X[k], CAL_X[k + 1], CAL_Y[k], CAL_Y[k + 1]
        m = (c >= x0) & (c < x1)
        out = torch.where(m, y0 + (c - x0) * (y1 - y0) / (x1 - x0), out)
    out = torch.where(c >= CAL_X[-1], torch.full_like(c, CAL_Y[-1]), out)
    return torch.where(c < 0.5, c, out)


def relabel(obs, group: str = "actor"):
    """Copy of the observation TensorDict with every history frame's forward command remapped by its own value."""
    a = obs[group]
    hist = a.shape[-1] // ONE_STEP_WIDTH
    cols = torch.arange(0, 3 * hist, 3, device=a.device)        # command term first, term-major, 3 values per frame
    b = a.clone()
    b[..., cols] = f_inv(a[..., cols])
    out = obs.clone()
    out[group] = b
    return out


def _beta_schedule(spec: str):
    seg = []
    for part in spec.split(","):
        b, n = part.split(":")
        seg.append((float(b), int(n)))
    return seg


class RelabelBCPPO(EstimatorPPO):
    def __init__(self, actor, critic, storage, **kwargs) -> None:
        super().__init__(actor, critic, storage, **kwargs)
        self._w2a_path = os.environ["XT_W2A_TEACHER"]
        self._w2a_lr = float(os.environ.get("XT_W2A_LR", "3e-5"))
        self._w2a_epochs = int(os.environ.get("XT_W2A_EPOCHS", "3"))
        self._w2a_mb = int(os.environ.get("XT_W2A_MB", "8192"))
        self._w2a_beta = _beta_schedule(os.environ.get("XT_W2A_BETA", "1.0:15,0.5:15,0.25:15,0:30"))
        self._w2a_teacher = None
        self._w2a_mask = None          # [num_envs] bool: this episode is driven by the teacher
        self._w2a_n = 0                # W2A updates done in this run
        self._w2a_opt = torch.optim.Adam(self._raw_actor.mlp.parameters(), lr=self._w2a_lr)

    # ---- schedule / masks ----
    def _beta(self) -> float:
        n = self._w2a_n
        for b, k in self._w2a_beta:
            if n < k:
                return b
            n -= k
        return self._w2a_beta[-1][0]

    def _draw(self, size, device):
        return torch.rand(size, device=device) < self._beta()

    # ---- rollout ----
    def act(self, obs):
        if self._w2a_teacher is None:
            self._w2a_teacher = load_anchor_reference(self._raw_actor, self._w2a_path, self.device)
        actions = super().act(obs)
        if self._w2a_mask is None:
            self._w2a_mask = self._draw(actions.shape[0], actions.device)
        if self._w2a_mask.any():
            with torch.no_grad():
                t_act = self._w2a_teacher(relabel(obs), stochastic_output=True)
            actions = torch.where(self._w2a_mask.unsqueeze(-1), t_act, actions)
            self.transition.actions = actions
        return actions

    def process_env_step(self, obs, rewards, dones, extras) -> None:
        super().process_env_step(obs, rewards, dones, extras)
        if self._w2a_mask is not None:
            d = dones.to(self._w2a_mask.device).bool().view(-1)
            if d.any():
                self._w2a_mask = torch.where(d, self._draw(d.numel(), d.device), self._w2a_mask)

    # ---- learning: BC only ----
    def update(self) -> dict[str, float]:
        obs_all = self.storage.observations.flatten(0, 1)
        m = obs_all.batch_size[0]
        beta = self._beta()
        out = {"w2a_beta": beta, "w2a_teacher_env_frac": float(self._w2a_mask.float().mean())}
        tot = leg = whl = 0.0
        n = 0
        for _ in range(self._w2a_epochs):
            perm = torch.randperm(m, device=self.device)
            for chunk in perm.split(self._w2a_mb):
                o = obs_all[chunk]
                with torch.no_grad():
                    self._w2a_teacher(relabel(o), stochastic_output=True)
                    tgt = self._w2a_teacher.output_distribution_params[0].detach()
                self.actor(o, stochastic_output=True)
                mu = self.actor.output_distribution_params[0]
                err = (mu - tgt).square()
                loss = err.mean()
                self._w2a_opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self._raw_actor.mlp.parameters(), self.max_grad_norm)
                self._w2a_opt.step()
                tot += float(loss.detach())
                w = err.detach()[:, list(WHEEL_COLS)].mean()
                whl += float(w)
                leg += float((err.detach().sum(-1) - err.detach()[:, list(WHEEL_COLS)].sum(-1)).mean() / 12.0)
                n += 1
        # held-out style probe on the mid-speed slice of this rollout (cmd 2.5-5.5), after the update
        with torch.no_grad():
            a = obs_all["actor"]
            hist = a.shape[-1] // ONE_STEP_WIDTH
            vx = a[:, 3 * (hist - 1)]
            ids = ((vx >= 2.5) & (vx <= 5.5)).nonzero().squeeze(1)[:8192]
            if ids.numel():
                o = obs_all[ids]
                self._w2a_teacher(relabel(o), stochastic_output=True)
                tgt = self._w2a_teacher.output_distribution_params[0]
                self.actor(o, stochastic_output=True)
                out["w2a_mse_mid_post"] = float((self.actor.output_distribution_params[0] - tgt).square().mean())
                self._w2a_teacher(o, stochastic_output=True)               # teacher WITHOUT relabel = @395 itself
                out["w2a_mse_mid_raw395"] = float((self.actor.output_distribution_params[0]
                                                   - self._w2a_teacher.output_distribution_params[0]).square().mean())
        self.storage.clear()
        self._w2a_n += 1
        self._updates_done += 1
        out.update({"w2a_bc": tot / max(n, 1), "w2a_bc_leg": leg / max(n, 1), "w2a_bc_wheel": whl / max(n, 1),
                    "w2a_minibatches": float(n)})
        return out
