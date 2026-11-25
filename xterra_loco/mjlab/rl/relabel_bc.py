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

import math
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


# ---------------------------------------------------------------------------------------------------------------------
# W3A (25 Nov, ChatGPT Round 88): posture distillation. Teacher = frozen W2A actor + the P1 hip posture layer
# (collab/tools/hip_wrap.py, batched): hip target q = 0.125 a_hip (default 0), u = sigma q (+ = outward),
# e = max(0, -3 deg - u), d_raw = G min(k e, dmax), d low-passed 100 ms with a 0.6 rad/s slew, a_hip += sigma d / 0.125;
# G = clip(v_hat - 3) * straight(|vy| < 0.2, |wz| < 0.3) * calm(|roll| 5 -> 12 deg) * settled(2 -> 2.5 s after the
# forward command rose above 0.1). The layer has per-robot state, so labels are recorded at act time (rollout state)
# and the update clones the student's action mean onto them. Env vars: XT_W3A_TEACHER (W2A checkpoint), XT_W3A_K
# ("kF,dF,kR,dR", e.g. "0,0,0.75,0.12"), XT_W2A_BETA / _LR / _EPOCHS / _MB as for W2A.

HIP_COLS = (0, 4, 8, 12)
HIP_SIGMA = (1.0, -1.0, 1.0, -1.0)
HIP_SCALE = 0.125
# launch layer (XT_W3A_LAUNCH="kp,cap_deg,zcap", e.g. "0.7,6,0.025"; empty = off)
LEG_TC = ((1, 2), (5, 6), (9, 10), (13, 14))            # (thigh, calf) action columns FL FR RL RR
LEG_DEF = ((0.65, -1.44), (0.65, -1.44), (0.87, -1.37528), (0.87, -1.37528))
LEG_XHIP = (0.2235, 0.2235, -0.2235, -0.2235)
TC_SCALE, L1, L2, LAM2 = 0.25, 0.25, 0.2209, 0.03 * 0.03


class PostureBCPPO(RelabelBCPPO):
    def __init__(self, actor, critic, storage, **kwargs) -> None:
        os.environ.setdefault("XT_W2A_TEACHER", os.environ.get("XT_W3A_TEACHER", ""))
        super().__init__(actor, critic, storage, **kwargs)
        self._w2a_path = os.environ["XT_W3A_TEACHER"]
        kf, df, kr, dr = (float(v) for v in os.environ.get("XT_W3A_K", "0,0,0.75,0.12").split(","))
        dev = self.device
        self._pk = torch.tensor([kf, kf, kr, kr], device=dev)
        self._pd = torch.tensor([df, df, dr, dr], device=dev)
        self._ps = torch.tensor(HIP_SIGMA, device=dev)
        self._p_d = None               # [N, 4] low-passed correction (rad)
        self._p_t = None               # [N] time since the forward command rose
        self._lab = None               # [T, N, 16] teacher labels recorded at act time
        self._p_active = None          # [T, N] gate > 0.05
        spec = os.environ.get("XT_W3A_LAUNCH", "").strip()
        self._launch = tuple(float(v) for v in spec.split(",")) if spec else None
        self._l_dq = None              # [N, 8] low-passed thigh / calf launch correction (rad)
        self._l_active = None          # [T, N] launch gate > 0.05
        self._last_launch_g = None

    def _posture_labels(self, obs):
        a = obs["actor"]
        n = a.shape[0]
        dev = a.device
        if self._p_d is None:
            self._p_d = torch.zeros(n, 4, device=dev)
            self._p_t = torch.zeros(n, device=dev)
        with torch.no_grad():
            self._w2a_teacher(obs, stochastic_output=True)
            mu, sd = self._w2a_teacher.output_distribution_params[:2]
            v = self._w2a_teacher.estimate(a)[:, 0]
        cx, cy, cw = a[:, 15], a[:, 16], a[:, 17]
        self._p_t = torch.where(cx > 0.1, self._p_t + 0.02, torch.zeros_like(self._p_t))
        roll = torch.rad2deg(torch.asin(a[:, 52].abs().clamp(0.0, 1.0)))
        g = ((v - 3.0).clamp(0.0, 1.0) * (1.0 - cy.abs() / 0.2).clamp(0.0, 1.0) * (1.0 - cw.abs() / 0.3).clamp(0.0, 1.0)
             * ((12.0 - roll) / 7.0).clamp(0.0, 1.0) * ((self._p_t - 2.0) / 0.5).clamp(0.0, 1.0))
        q = mu[:, list(HIP_COLS)] * HIP_SCALE
        e = (-math.radians(3.0) - self._ps * q).clamp(min=0.0)
        d_raw = g[:, None] * torch.minimum(self._pk * e, self._pd)
        self._p_d = self._p_d + ((d_raw - self._p_d) * (0.02 / 0.10)).clamp(-0.6 * 0.02, 0.6 * 0.02)
        lab = mu.clone()
        lab[:, list(HIP_COLS)] = mu[:, list(HIP_COLS)] + self._ps * self._p_d / HIP_SCALE
        self._last_launch_g = torch.zeros_like(g)
        if self._launch is not None:
            dq, gl = self._launch_layer(mu, a, cx)
            for n_ in range(4):
                lab[:, LEG_TC[n_][0]] = mu[:, LEG_TC[n_][0]] + dq[:, 2 * n_] / TC_SCALE
                lab[:, LEG_TC[n_][1]] = mu[:, LEG_TC[n_][1]] + dq[:, 2 * n_ + 1] / TC_SCALE
            self._last_launch_g = gl
        return lab, sd, g

    def _launch_layer(self, mu, a, cx):
        """Batched collab/tools/launch_teacher.py mode 'both' (front wheels forward + pitch feedback), first 2 s of a
        launch at forward command >= 4.5 m/s; planar leg FK / damped Jacobian; 80 ms low-pass. Returns (dq [N, 8], gate)."""
        kp, cap, zcap = self._launch
        n = a.shape[0]
        if self._l_dq is None:
            self._l_dq = torch.zeros(n, 8, device=a.device)
        t = self._p_t
        gl = ((2.0 - t) / 0.5).clamp(0.0, 1.0) * (t > 0.0).float() * (cx >= 4.5).float()
        pitch = torch.asin(a[:, 51].clamp(-1.0, 1.0))
        rate = a[:, 34] / 0.25
        dth = (kp * (pitch - math.radians(4.2)).clamp(min=0.0) + 0.04 * rate).clamp(0.0, math.radians(cap))
        target = torch.zeros(n, 8, device=a.device)
        for k in range(4):
            t1 = LEG_DEF[k][0] + TC_SCALE * mu[:, LEG_TC[k][0]]
            t2 = LEG_DEF[k][1] + TC_SCALE * mu[:, LEG_TC[k][1]]
            dx = torch.zeros_like(t1)
            if k < 2:
                xw = -L1 * torch.sin(t1) - L2 * torch.sin(t1 + t2)
                dx = (0.4 * (-0.05 - xw).clamp(min=0.0)).clamp(0.0, 0.03)
            dz = (-dth * LEG_XHIP[k]).clamp(-zcap, zcap)
            c1, s1, c12, s12 = torch.cos(t1), torch.sin(t1), torch.cos(t1 + t2), torch.sin(t1 + t2)
            j11, j12 = -L1 * c1 - L2 * c12, -L2 * c12
            j21, j22 = L1 * s1 + L2 * s12, L2 * s12
            p, b, d = j11 * j11 + j12 * j12 + LAM2, j11 * j21 + j12 * j22, j21 * j21 + j22 * j22 + LAM2
            det = p * d - b * b
            y1, y2 = (d * dx - b * dz) / det, (-b * dx + p * dz) / det
            target[:, 2 * k] = gl * (j11 * y1 + j21 * y2).clamp(-0.10, 0.10)
            target[:, 2 * k + 1] = gl * (j12 * y1 + j22 * y2).clamp(-0.10, 0.10)
        self._l_dq = self._l_dq + (target - self._l_dq) * (0.02 / 0.08)
        return self._l_dq, gl

    def act(self, obs):
        if self._w2a_teacher is None:
            self._w2a_teacher = load_anchor_reference(self._raw_actor, self._w2a_path, self.device)
        lab, sd, g = self._posture_labels(obs)
        step = self.storage.step
        if self._lab is None:
            t, n = self.storage.num_transitions_per_env, lab.shape[0]
            self._lab = torch.zeros(t, n, lab.shape[1], device=lab.device)
            self._p_active = torch.zeros(t, n, device=lab.device)
            self._l_active = torch.zeros(t, n, device=lab.device)
        self._lab[step] = lab
        self._p_active[step] = (g > 0.05).float()
        self._l_active[step] = (self._last_launch_g > 0.05).float()
        actions = EstimatorPPO.act(self, obs)
        if self._w2a_mask is None:
            self._w2a_mask = self._draw(actions.shape[0], actions.device)
        if self._w2a_mask.any():
            t_act = lab + sd * torch.randn_like(lab)
            actions = torch.where(self._w2a_mask.unsqueeze(-1), t_act, actions)
            self.transition.actions = actions
        return actions

    def process_env_step(self, obs, rewards, dones, extras) -> None:
        super().process_env_step(obs, rewards, dones, extras)
        if self._p_d is not None:
            d = dones.to(self._p_d.device).bool().view(-1)
            self._p_d[d] = 0.0
            self._p_t[d] = 0.0
            if self._l_dq is not None:
                self._l_dq[d] = 0.0

    def update(self) -> dict[str, float]:
        obs_all = self.storage.observations.flatten(0, 1)
        lab_all = self._lab.flatten(0, 1)
        act_all = self._p_active.flatten(0, 1)
        m = obs_all.batch_size[0]
        out = {"w3a_beta": self._beta(), "w3a_teacher_env_frac": float(self._w2a_mask.float().mean()),
               "w3a_posture_active": float(act_all.mean()),
               "w3a_launch_active": float(self._l_active.flatten(0, 1).mean())}
        tot = hip = 0.0
        n = 0
        for _ in range(self._w2a_epochs):
            for chunk in torch.randperm(m, device=self.device).split(self._w2a_mb):
                self.actor(obs_all[chunk], stochastic_output=True)
                err = (self.actor.output_distribution_params[0] - lab_all[chunk]).square()
                loss = err.mean()
                self._w2a_opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self._raw_actor.mlp.parameters(), self.max_grad_norm)
                self._w2a_opt.step()
                tot += float(loss.detach())
                hip += float(err.detach()[:, list(HIP_COLS)].mean())
                n += 1
        with torch.no_grad():                                  # how far the student's hips moved on active samples
            ids = act_all.nonzero().squeeze(1)[:8192]
            if ids.numel():
                self.actor(obs_all[ids], stochastic_output=True)
                mu = self.actor.output_distribution_params[0][:, list(HIP_COLS)]
                out["w3a_hip_err_active"] = float((mu - lab_all[ids][:, list(HIP_COLS)]).square().mean())
            lids = self._l_active.flatten(0, 1).nonzero().squeeze(1)[:8192]
            if lids.numel():
                self.actor(obs_all[lids], stochastic_output=True)
                tc = [c for pair in LEG_TC for c in pair]
                mu = self.actor.output_distribution_params[0][:, tc]
                out["w3a_launch_err_active"] = float((mu - lab_all[lids][:, tc]).square().mean())
        self.storage.clear()
        self._w2a_n += 1
        self._updates_done += 1
        out.update({"w3a_bc": tot / max(n, 1), "w3a_bc_hip": hip / max(n, 1)})
        return out
