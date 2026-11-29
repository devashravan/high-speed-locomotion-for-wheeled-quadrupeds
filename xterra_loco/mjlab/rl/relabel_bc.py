"""W2A (25 Nov, ChatGPT Round 86, the team lead's go): command-relabelled behaviour cloning with DAgger.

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


# ---------------------------------------------------------------------------------------------------------------------
# W4-Y (26 Nov, ChatGPT Rounds 92-93 Route B): stepping-turn distillation. Teacher = frozen W3B-587 actor + the scripted
# trot-in-place layer of collab/tools/turn_teacher.py (batched, same maths). Under the pure-yaw gate
# G = clip((0.15 - |v_cmd|) / 0.10) clip((|wz| - 0.15) / 0.15) (newest command frame, cols 15-17):
#   W3B sees every command frame scaled by (1 - G + G wc); with G > 0.5 its vx / vy command frames are replaced by
#   -kv * (0.2 s EMA of its own velocity estimate) (drift feedback through its own tracking), and joint offsets are added:
#   diagonal trot (FL+RR, FR+RL) with period T, lift dz = h sin(pi s) in swing, yaw sweep psi of each foot around the
#   trunk centre (swing -D/2 -> +D/2 cosine, stance +D/2 -> -D/2 linear, D = k wz T (1 - sw/2)), stance balance
#   dz = clip(-kb 0.35 (y gy / 0.1976 + x gx / 0.27), +-0.03); foot offsets -> joints by hip dy / 0.35 and the planar
#   thigh / calf Jacobian at the default pose; amplitude ramps in over 0.4 s; wheels x (1 - G wd).
# Everywhere else the label is W3B itself. Labels recorded at act time (per-robot clock); DAgger beta schedule as W3A.
# Loss = 2 x mean over non-yaw samples + 1 x mean over yaw samples (ChatGPT Round 93: protect W3B first).
# Env vars: XT_W3A_TEACHER (W3B checkpoint), XT_ST = "T,sw,h,k,kb,wd,wc,kv", XT_W2A_BETA / _LR / _EPOCHS / _MB.

ST_XN = (0.229, 0.229, -0.308, -0.308)
ST_YN = (0.1976, -0.1976, 0.1976, -0.1976)
ST_OFF = (0.0, 0.5, 0.5, 0.0)


def _st_jinv(t1, t2):
    s1, c1, s12, c12 = math.sin(t1), math.cos(t1), math.sin(t1 + t2), math.cos(t1 + t2)
    x = -L1 * s1 - L2 * s12
    z = -L1 * c1 - L2 * c12
    a, b, c, d = z, -L2 * c12, -x, L2 * s12
    det = a * d - b * c
    return (d / det, -b / det, -c / det, a / det)


ST_JI = tuple(_st_jinv(t1, t2) for t1, t2 in LEG_DEF)


class StepTurnBCPPO(PostureBCPPO):
    def __init__(self, actor, critic, storage, **kwargs) -> None:
        super().__init__(actor, critic, storage, **kwargs)
        (self._st_T, self._st_sw, self._st_h, self._st_k, self._st_kb, self._st_wd, self._st_wc,
         self._st_kv) = (float(v) for v in os.environ["XT_ST"].split(","))
        self._st_phi = self._st_amp = self._st_vf = self._st_eng = self._st_seed = None
        self._st_vmax = float(os.environ.get("XT_ST_VMAX", "0.5"))
        self._st_ir = float(os.environ.get("XT_ST_IR", "1.0"))    # inner-rear lift multiplier (RL for wz > 0)

    def _posture_labels(self, obs):
        a = obs["actor"]
        n, dev = a.shape[0], a.device
        if self._st_phi is None:
            self._st_phi = torch.zeros(n, device=dev)
            self._st_amp = torch.zeros(n, device=dev)
            self._st_vf = torch.zeros(n, 2, device=dev)
            self._st_eng = torch.zeros(n, dtype=torch.bool, device=dev)
            self._st_seed = torch.zeros(n, dtype=torch.bool, device=dev)
        eng_prev = self._st_eng.clone()
        c = a[:, 15:18]
        v = c[:, :2].norm(dim=1)
        g = ((0.15 - v) / 0.10).clamp(0.0, 1.0) * ((c[:, 2].abs() - 0.15) / 0.15).clamp(0.0, 1.0)
        gate = g > 0.5
        with torch.no_grad():
            vh = self._w2a_teacher.estimate(a)[:, :2]
            # engage only once the trunk has slowed below 0.3 m/s (latched while the pure-yaw command lasts); before
            # that W3B runs untouched and brakes. vf = 0.2 s EMA of W3B's velocity estimate, seeded on the first gated step
            vf = torch.where(self._st_seed[:, None], self._st_vf + 0.0952 * (vh - self._st_vf), vh)
            self._st_vf = torch.where(gate[:, None], vf, torch.zeros_like(vh))
            self._st_seed = gate.clone()
            self._st_eng = gate & (self._st_eng | (self._st_vf.norm(dim=1) < getattr(self, "_st_vmax", 0.3)))
            on = self._st_eng
            a2 = a.clone()
            a2[:, 0:18] = torch.where(on[:, None], a[:, 0:18] * (1.0 - g + g * self._st_wc)[:, None], a[:, 0:18])
            if self._st_kv > 0.0:
                for f in range(a.shape[-1] // ONE_STEP_WIDTH):
                    a2[:, 3 * f] = torch.where(on, -self._st_kv * self._st_vf[:, 0], a2[:, 3 * f])
                    a2[:, 3 * f + 1] = torch.where(on, -self._st_kv * self._st_vf[:, 1], a2[:, 3 * f + 1])
            o2 = obs.clone()
            o2["actor"] = a2
            self._w2a_teacher(o2, stochastic_output=True)
            mu, sd = self._w2a_teacher.output_distribution_params[:2]
            mu = mu.detach().clone()
        dt = 0.02
        if os.environ.get("XT_ST_SYNC", "0") == "1" and self._w2a_mask is not None:
            # YS3 phase sync (ChatGPT Round 93 11.2): re-anchor the teacher's clock to the gait the STUDENT is actually
            # producing, read from the last-action history in its own observation (noise-free, leads the PD lag):
            # s = dz(FL) + dz(RR) - dz(FR) - dz(RL) from the thigh / calf targets equals h sin(2 pi phi) for the teacher;
            # a least-squares sinusoid at the gait frequency over the 6 action frames gives phi_hat (phase of the newest
            # action = the previous step's clock) and its amplitude. Student-driven engaged envs that are visibly
            # stepping (amplitude > 0.3 h) take phi_hat; teacher-driven envs only log the estimator error.
            phi_hat, amp_hat = self._st_phase_from_actions(a)
            ok = on & eng_prev & (amp_hat > 0.3 * self._st_h)
            err = (torch.remainder(phi_hat - self._st_phi + 0.5, 1.0) - 0.5).abs()
            tdrv = self._w2a_mask
            st = getattr(self, "_st_sync_acc", None)
            if st is None:
                st = self._st_sync_acc = torch.zeros(5, device=dev)
            st += torch.stack(((ok & tdrv).float().sum(), (err * (ok & tdrv).float()).sum(), (ok & ~tdrv).float().sum(),
                               (on & eng_prev & ~tdrv).float().sum(), (amp_hat * (on & ~tdrv).float()).sum()))
            self._st_phi = torch.where(ok & ~tdrv, phi_hat, self._st_phi)
        self._st_phi = torch.where(on, torch.remainder(self._st_phi + dt / self._st_T, 1.0), torch.zeros_like(g))
        self._st_amp = torch.where(on, (self._st_amp + dt / 0.4).clamp(0.0, 1.0), torch.zeros_like(g))
        half = self._st_sw * 0.5
        wz = c[:, 2]
        D = self._st_k * wz * self._st_T * (1.0 - half)
        gx, gy = a[:, 51], a[:, 52]
        lab = mu.clone()
        am = self._st_amp
        gg = g * on.float()
        for k in range(4):
            u = torch.remainder(self._st_phi + ST_OFF[k], 1.0)
            swing = u < half
            s = (u / half).clamp(0.0, 1.0)
            r = ((u - half) / (1.0 - half)).clamp(0.0, 1.0)
            psi = torch.where(swing, -0.5 * D + D * (1.0 - torch.cos(math.pi * s)) * 0.5, 0.5 * D - D * r)
            lean = ST_YN[k] * gy / 0.1976 + ST_XN[k] * gx / 0.27
            inner = torch.where(wz > 0.0, torch.full_like(wz, 2.0), torch.full_like(wz, 3.0)) == float(k)
            hk = self._st_h * torch.where(inner, torch.full_like(wz, getattr(self, "_st_ir", 1.0)), torch.ones_like(wz))
            dz = torch.where(swing, hk * torch.sin(math.pi * s),
                             (-self._st_kb * 0.35 * lean).clamp(-0.03, 0.03))
            dz = dz * am
            dxf = -psi * ST_YN[k] * am
            dyf = psi * ST_XN[k] * am
            ji = ST_JI[k]
            dt1 = ji[0] * dxf + ji[1] * dz
            dt2 = ji[2] * dxf + ji[3] * dz
            lab[:, 4 * k] = mu[:, 4 * k] + gg * (dyf / 0.35) / HIP_SCALE
            lab[:, 4 * k + 1] = mu[:, 4 * k + 1] + gg * dt1 / TC_SCALE
            lab[:, 4 * k + 2] = mu[:, 4 * k + 2] + gg * dt2 / TC_SCALE
            lab[:, 4 * k + 3] = mu[:, 4 * k + 3] * (1.0 - gg * self._st_wd)
        self._last_launch_g = torch.zeros_like(g)
        return lab, sd, on.float()

    def _st_phase_from_actions(self, a):
        hist = a.shape[-1] // ONE_STEP_WIDTH
        start = 41 * hist                                    # (3 + 3 + 3 + 16 + 16) x H columns before the actions term
        if getattr(self, "_st_P", None) is None or self._st_P.shape[1] != hist:
            w = 2.0 * math.pi / self._st_T
            t = (torch.arange(hist, dtype=torch.float32, device=a.device) - (hist - 1)) * 0.02
            X = torch.stack((torch.sin(w * t), torch.cos(w * t)), dim=1)               # [H, 2]
            self._st_P = torch.linalg.pinv(X)                                        # [2, H]
            # dz of each foot per unit thigh / calf action (second Jacobian row x 0.25), signs: +A pair, -B pair
            cz = []
            for k, (t1, t2) in enumerate(LEG_DEF):
                x = -L1 * math.sin(t1) - L2 * math.sin(t1 + t2)
                sgn = 1.0 if k in (0, 3) else -1.0
                cz.append((sgn * (-x) * TC_SCALE, sgn * L2 * math.sin(t1 + t2) * TC_SCALE))
            self._st_cz = cz
        s = torch.zeros(a.shape[0], hist, device=a.device)
        for f in range(hist):
            base = start + 16 * f
            for k in range(4):
                s[:, f] = s[:, f] + self._st_cz[k][0] * a[:, base + 4 * k + 1] + self._st_cz[k][1] * a[:, base + 4 * k + 2]
        coef = s @ self._st_P.T                                                      # [N, 2] = (alpha, beta)
        phi = torch.remainder(torch.atan2(coef[:, 1], coef[:, 0]) / (2.0 * math.pi), 1.0)
        return phi, coef.norm(dim=1)

    def process_env_step(self, obs, rewards, dones, extras) -> None:
        super().process_env_step(obs, rewards, dones, extras)
        if self._st_phi is not None:
            d = dones.to(self._st_phi.device).bool().view(-1)
            self._st_phi[d] = 0.0
            self._st_amp[d] = 0.0
            self._st_vf[d] = 0.0
            self._st_eng[d] = False
            self._st_seed[d] = False

    def act(self, obs):
        actions = super().act(obs)
        if getattr(self, "_st_drv", None) is None:
            self._st_drv = torch.zeros(self.storage.num_transitions_per_env, actions.shape[0], dtype=torch.bool,
                                       device=actions.device)
        self._st_drv[self.storage.step] = self._w2a_mask
        return actions

    def update(self) -> dict[str, float]:
        obs_all = self.storage.observations.flatten(0, 1)
        lab_all = self._lab.flatten(0, 1)
        yaw_all = self._p_active.flatten(0, 1) > 0.5
        # YS2 (26 Nov): YS lost its stepping as soon as the student drove (beta 0.5 -> 0): the teacher's clock runs
        # independently of the student's legs, so its labels on student-visited stepping states contradict each other
        # and average to "no lift". XT_ST_YAWDRV=teacher keeps only teacher-driven yaw samples (pure BC on the teacher's
        # own stepping states); student-driven yaw samples are dropped. Non-yaw samples keep full DAgger.
        keep = torch.ones_like(yaw_all)
        if os.environ.get("XT_ST_YAWDRV", "all") == "teacher":
            keep = ~yaw_all | self._st_drv.flatten(0, 1)
        m = obs_all.batch_size[0]
        out = {"st_beta": self._beta(), "st_teacher_env_frac": float(self._w2a_mask.float().mean()),
               "st_yaw_frac": float(yaw_all.float().mean()), "st_yaw_kept_frac": float((yaw_all & keep).float().mean())}
        tot = ty = tp = 0.0
        n = 0
        for _ in range(self._w2a_epochs):
            for chunk in torch.randperm(m, device=self.device).split(self._w2a_mb):
                self.actor(obs_all[chunk], stochastic_output=True)
                err = (self.actor.output_distribution_params[0] - lab_all[chunk]).square().mean(-1)
                yw = (yaw_all[chunk] & keep[chunk]).float()
                pw = (~yaw_all[chunk]).float()
                ly = (err * yw).sum() / yw.sum().clamp_min(1.0)
                lp = (err * pw).sum() / pw.sum().clamp_min(1.0)
                loss = float(os.environ.get("XT_ST_LP", "2.0")) * lp + 1.0 * ly
                self._w2a_opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self._raw_actor.mlp.parameters(), self.max_grad_norm)
                self._w2a_opt.step()
                tot += float(loss.detach())
                ty += float(ly.detach())
                tp += float(lp.detach())
                n += 1
        self.storage.clear()
        self._w2a_n += 1
        self._updates_done += 1
        out.update({"st_bc": tot / max(n, 1), "st_bc_yaw": ty / max(n, 1), "st_bc_protected": tp / max(n, 1)})
        acc = getattr(self, "_st_sync_acc", None)
        if acc is not None:
            out["st_sync_err_teacher_cyc"] = float(acc[1] / acc[0].clamp_min(1.0))      # estimator check (teacher-driven)
            out["st_sync_frac_student"] = float(acc[2] / acc[3].clamp_min(1.0))         # student engaged steps synced
            out["st_sync_amp_student_mm"] = float(1000 * acc[4] / acc[3].clamp_min(1.0))
            self._st_sync_acc = None          # created in inference mode during act: drop it, act makes a new one
        return out


# ---------------------------------------------------------------------------------------------------------------------
# R3D (26 Nov, the team lead "Yes, switch", ChatGPT Round 99): sprint-donor distillation. Every PPO run from YS3 stayed in
# YS3's gait family (~5.9-6.0 m/s). Robust3 (teammate A, 12-frame history, same 60-dim frame and deploy contract) holds
# 7.0 m/s with its actions x 0.85, wider same-side wheel gaps than YS3, ~50 % all-wheel flight.
# Labels: the frozen YS3-620 actor mean everywhere (PostureBCPPO with XT_W3A_K = 0: no posture layer); under the sprint
# gate G (newest command vx >= XT_R3_VON, |vy| < 0.1, |wz| < 0.2; XT_R3_BAND > 0 = linear ramp over [VON - BAND, VON])
# label = (1 - G) YS3 + G XT_R3_SCALE * Robust3(obs12). obs12 = per-env 12-frame term-major history rebuilt from the
# student's newest frames (at a reset: the env's own backfilled 6 frames, older half = the oldest frame). Previous-action
# frames = the actions actually executed. DAgger beta schedule as W3A; teacher-driven episodes execute
# label + std noise. Loss = XT_R3_LP x MSE(protected) + XT_R3_LS x MSE(sprint).
# Env vars: XT_W3A_TEACHER (YS3-620 .pt), XT_R3_JIT (Robust3 jit, 720 inputs), XT_R3_SCALE (0.85), XT_R3_VON (6.25),
# XT_R3_BAND (0), XT_R3_LP (2.0), XT_R3_LS (1.0), XT_W2A_BETA / _LR / _EPOCHS / _MB.
_R3_DIMS = (3, 3, 3, 16, 16, 16, 3)


class R3SprintBCPPO(PostureBCPPO):
    def __init__(self, actor, critic, storage, **kwargs) -> None:
        os.environ["XT_W3A_K"] = "0,0,0,0"
        os.environ["XT_W3A_LAUNCH"] = ""
        super().__init__(actor, critic, storage, **kwargs)
        self._r3_path = os.environ["XT_R3_JIT"]
        self._r3_scale = float(os.environ.get("XT_R3_SCALE", "0.85"))
        self._r3_von = float(os.environ.get("XT_R3_VON", "6.25"))
        self._r3_band = float(os.environ.get("XT_R3_BAND", "0.0"))
        self._r3_lp = float(os.environ.get("XT_R3_LP", "2.0"))
        self._r3_ls = float(os.environ.get("XT_R3_LS", "1.0"))
        self._r3 = None
        self._r3_hist = None           # [N, 12, 60]
        self._r3_fill = None           # [N] rebuild the history at the next act (episode reset)

    @staticmethod
    def _frames(a: torch.Tensor, h: int) -> torch.Tensor:
        """Term-major [N, h * 60] -> [N, h, 60] (frames oldest first, each frame in ACTOR_TERMS order)."""
        n, parts, c = a.shape[0], [], 0
        for d in _R3_DIMS:
            parts.append(a[:, c:c + h * d].reshape(n, h, d))
            c += h * d
        return torch.cat(parts, dim=-1)

    @staticmethod
    def _flat(f: torch.Tensor) -> torch.Tensor:
        n, h, _ = f.shape
        out, c = [], 0
        for d in _R3_DIMS:
            out.append(f[:, :, c:c + d].reshape(n, h * d))
            c += d
        return torch.cat(out, dim=-1)

    def _r3_labels(self, a: torch.Tensor) -> torch.Tensor:
        if self._r3 is None:
            self._r3 = torch.jit.load(self._r3_path, map_location=a.device)
            self._r3.eval()
        h = a.shape[-1] // ONE_STEP_WIDTH
        f = self._frames(a, h)
        n = a.shape[0]
        full = torch.cat([f[:, :1].expand(n, 12 - h, f.shape[-1]), f], dim=1)
        if self._r3_hist is None:
            self._r3_hist = full.clone()
            self._r3_fill = torch.zeros(n, dtype=torch.bool, device=a.device)
        else:
            hist = torch.cat([self._r3_hist[:, 1:], f[:, -1:]], dim=1)
            self._r3_hist = torch.where(self._r3_fill[:, None, None], full, hist)
            self._r3_fill = torch.zeros_like(self._r3_fill)
        with torch.no_grad():
            return self._r3(self._flat(self._r3_hist)) * self._r3_scale

    def _r3_gate(self, a: torch.Tensor) -> torch.Tensor:
        h = a.shape[-1] // ONE_STEP_WIDTH
        cx, cy, cw = a[:, 3 * (h - 1)], a[:, 3 * (h - 1) + 1], a[:, 3 * (h - 1) + 2]
        straight = ((cy.abs() < 0.1) & (cw.abs() < 0.2)).float()
        if self._r3_band > 0.0:
            return straight * ((cx - (self._r3_von - self._r3_band)) / self._r3_band).clamp(0.0, 1.0)
        return straight * (cx >= self._r3_von).float()

    def _posture_labels(self, obs):
        lab, sd, _ = super()._posture_labels(obs)
        a = obs["actor"]
        r = self._r3_labels(a)
        g = self._r3_gate(a)
        return lab + g.unsqueeze(-1) * (r - lab), sd, g

    def process_env_step(self, obs, rewards, dones, extras) -> None:
        super().process_env_step(obs, rewards, dones, extras)
        if self._r3_fill is not None:
            self._r3_fill = self._r3_fill | dones.to(self._r3_fill.device).bool().view(-1)

    def update(self) -> dict[str, float]:
        obs_all = self.storage.observations.flatten(0, 1)
        lab_all = self._lab.flatten(0, 1)
        spr = self._p_active.flatten(0, 1) > 0.5
        m = obs_all.batch_size[0]
        out = {"r3_beta": self._beta(), "r3_teacher_env_frac": float(self._w2a_mask.float().mean()),
               "r3_sprint_frac": float(spr.float().mean())}
        tot = ts = tp = 0.0
        n = 0
        for _ in range(self._w2a_epochs):
            for chunk in torch.randperm(m, device=self.device).split(self._w2a_mb):
                self.actor(obs_all[chunk], stochastic_output=True)
                err = (self.actor.output_distribution_params[0] - lab_all[chunk]).square().mean(-1)
                sw = spr[chunk].float()
                pw = 1.0 - sw
                ls = (err * sw).sum() / sw.sum().clamp_min(1.0)
                lp = (err * pw).sum() / pw.sum().clamp_min(1.0)
                loss = self._r3_lp * lp + self._r3_ls * ls
                self._w2a_opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self._raw_actor.mlp.parameters(), self.max_grad_norm)
                self._w2a_opt.step()
                tot += float(loss.detach())
                ts += float(ls.detach())
                tp += float(lp.detach())
                n += 1
        with torch.no_grad():                       # sprint fit after the update, legs / wheels apart
            ids = spr.nonzero().squeeze(1)[:8192]
            if ids.numel():
                self.actor(obs_all[ids], stochastic_output=True)
                d = (self.actor.output_distribution_params[0] - lab_all[ids]).square()
                out["r3_fit_sprint_legs"] = float(d[:, [i for i in range(16) if i not in WHEEL_COLS]].mean())
                out["r3_fit_sprint_wheels"] = float(d[:, list(WHEEL_COLS)].mean())
        self.storage.clear()
        self._w2a_n += 1
        self._updates_done += 1
        out.update({"r3_bc": tot / max(n, 1), "r3_bc_sprint": ts / max(n, 1), "r3_bc_protected": tp / max(n, 1)})
        return out


# ---------------------------------------------------------------------------------------------------------------------
# TQ1 (26 Nov, the team lead's 95 % torque rule, ChatGPT Round 101): torque-projected distillation of YS3-620 onto itself.
# Label = the frozen YS3-620 action mean projected so the PD torque it requests, predicted from the newest observation
# frame (q_rel, omega = joint_vel_rel / 0.05), stays inside the signed torque-speed envelope shrunk by a margin:
#   legs (kp 40, kd 1, scales 0.125 / 0.25 / 0.25): judge's measured dyno curve (motoring: min(38.71, 53.34 - 0.9759 w
#     - 0.04997 w^2), zero at 24.33 rad/s motor side; knee 2:1 -> torque x2, speed / 2; braking at the plateau),
#     limits x (1 - XT_TQ_MARGIN);
#   wheels (kd 0.5 velocity, scale 5): deploy.yaml DC line (sat 14, v_nl 45), limits x (1 - XT_TQ_WMARGIN).
# tau = kp (s a - q) - kd w (legs), kd (s a - w) (wheels) -> a clamped to the feasible interval. Teacher-driven DAgger
# episodes execute the projected label (+ std noise). No PPO. Env vars: XT_W3A_TEACHER (YS3 .pt), XT_TQ_MARGIN (0.08),
# XT_TQ_WMARGIN (0.15), XT_W2A_BETA / _LR / _EPOCHS / _MB.
_TQ_KP = [40.0, 40.0, 40.0, 0.0] * 4
_TQ_KD = [1.0, 1.0, 1.0, 0.5] * 4
_TQ_S = [0.125, 0.25, 0.25, 5.0] * 4
_TQ_POS = [1.0, 1.0, 1.0, 0.0] * 4
_TQ_GEAR = [1.0, 1.0, 2.0, 1.0] * 4


def tq_project(a: torch.Tensor, x: torch.Tensor, m_leg: float, m_wheel: float):
    """Project actions a [N, 16] (policy order) into the margin-shrunk torque envelope at the state of obs x."""
    dev = a.device
    kp, kd, s, pos, gear = (torch.tensor(v, device=dev).unsqueeze(0) for v in (_TQ_KP, _TQ_KD, _TQ_S, _TQ_POS, _TQ_GEAR))
    h = x.shape[-1] // ONE_STEP_WIDTH
    jp0, jv0 = 9 * h + 16 * (h - 1), 25 * h + 16 * (h - 1)
    q = x[:, jp0:jp0 + 16]
    w = x[:, jv0:jv0 + 16] / 0.05
    # legs: measured curve
    wm = w.abs() * gear
    t = torch.minimum(torch.full_like(wm, 38.71), 53.34 - 0.9759 * wm - 0.04997 * wm * wm).clamp(min=0.0)
    t = torch.where(wm >= 24.33, torch.zeros_like(t), t)
    drive, brake = gear * t, 38.71 * gear
    hi_l = torch.where(w >= 0.0, drive, brake)
    lo_l = torch.where(w >= 0.0, -brake, -drive)
    # wheels: DC line, v_corner = 2 v_nl
    wc = w.clamp(-90.0, 90.0)
    hi_w = torch.minimum(14.0 * (1.0 - wc / 45.0), torch.full_like(wc, 14.0))
    lo_w = torch.maximum(14.0 * (-1.0 - wc / 45.0), torch.full_like(wc, -14.0))
    m = pos * m_leg + (1.0 - pos) * m_wheel
    hi = pos * hi_l + (1.0 - pos) * hi_w
    lo = pos * lo_l + (1.0 - pos) * lo_w
    hi = hi - m * hi.abs()
    lo = lo + m * lo.abs()
    kpc = kp.clamp(min=1e-6)
    a_hi = pos * (((hi + kd * w) / kpc + q) / s) + (1.0 - pos) * ((hi / kd + w) / s)
    a_lo = pos * (((lo + kd * w) / kpc + q) / s) + (1.0 - pos) * ((lo / kd + w) / s)
    a_hi, a_lo = torch.maximum(a_hi, a_lo), torch.minimum(a_hi, a_lo)
    out = torch.maximum(torch.minimum(a, a_hi), a_lo)
    return out, (out - a).abs()


class TorqueProjBCPPO(PostureBCPPO):
    def __init__(self, actor, critic, storage, **kwargs) -> None:
        os.environ["XT_W3A_K"] = "0,0,0,0"
        os.environ["XT_W3A_LAUNCH"] = ""
        super().__init__(actor, critic, storage, **kwargs)
        self._tq_m = float(os.environ.get("XT_TQ_MARGIN", "0.08"))
        self._tq_mw = float(os.environ.get("XT_TQ_WMARGIN", "0.15"))
        self._tq_acc = None

    def _posture_labels(self, obs):
        lab, sd, _ = super()._posture_labels(obs)
        proj, d = tq_project(lab, obs["actor"], self._tq_m, self._tq_mw)
        changed = (d > 1e-6).float()
        acc = torch.stack((changed[:, [i for i in range(16) if i % 4 != 3]].mean(), changed[:, 3::4].mean(),
                           d[:, [i for i in range(16) if i % 4 != 3]].mean(), d[:, 3::4].mean()))
        self._tq_acc = acc if self._tq_acc is None else self._tq_acc + acc
        self._tq_n = getattr(self, "_tq_n", 0) + 1
        return proj, sd, changed.max(dim=1)[0]

    def update(self) -> dict[str, float]:
        out = super().update()
        if self._tq_acc is not None:
            a = self._tq_acc / max(self._tq_n, 1)
            out.update({"tq_proj_frac_legs": float(a[0]), "tq_proj_frac_wheels": float(a[1]),
                        "tq_proj_mag_legs": float(a[2]), "tq_proj_mag_wheels": float(a[3])})
            self._tq_acc = None                     # created in inference mode during act: drop it
            self._tq_n = 0
        return out


# ---------------------------------------------------------------------------------------------------------------------
# TQW Stage A (26 Nov, ChatGPT Round 102): wheel-only projected imitation of the fast clone. Legs copy the frozen
# teacher exactly; wheel labels are the teacher's wheel actions projected so the requested wheel torque stays within
# (1 - XT_TQ_WMARGIN) of the DC line at the current wheel speed. Loss = legs MSE + XT_TQ_WWHEEL x wheels MSE.
class WheelProjBCPPO(TorqueProjBCPPO):
    def __init__(self, actor, critic, storage, **kwargs) -> None:
        super().__init__(actor, critic, storage, **kwargs)
        self._tq_m = 1e6                       # legs effectively unprojected (margin irrelevant: wheels-only below)
        self._tq_ww = float(os.environ.get("XT_TQ_WWHEEL", "2.0"))

    def _posture_labels(self, obs):
        lab, sd, _ = PostureBCPPO._posture_labels(self, obs)
        proj, d = tq_project(lab, obs["actor"], 0.0, self._tq_mw)
        out = lab.clone()
        out[:, 3::4] = proj[:, 3::4]
        changed = (d[:, 3::4] > 1e-6).float()
        acc = torch.stack((torch.zeros((), device=lab.device), changed.mean(), torch.zeros((), device=lab.device),
                           d[:, 3::4].mean()))
        self._tq_acc = acc if self._tq_acc is None else self._tq_acc + acc
        self._tq_n = getattr(self, "_tq_n", 0) + 1
        return out, sd, changed.max(dim=1)[0]

    def update(self) -> dict[str, float]:
        obs_all = self.storage.observations.flatten(0, 1)
        lab_all = self._lab.flatten(0, 1)
        m = obs_all.batch_size[0]
        wcols = [3, 7, 11, 15]
        lcols = [i for i in range(16) if i not in wcols]
        out = {"tqw_beta": self._beta(), "tqw_teacher_env_frac": float(self._w2a_mask.float().mean())}
        tl = tw = 0.0
        n = 0
        for _ in range(self._w2a_epochs):
            for chunk in torch.randperm(m, device=self.device).split(self._w2a_mb):
                self.actor(obs_all[chunk], stochastic_output=True)
                err = (self.actor.output_distribution_params[0] - lab_all[chunk]).square()
                ll, lw = err[:, lcols].mean(), err[:, wcols].mean()
                loss = ll + self._tq_ww * lw
                self._w2a_opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self._raw_actor.mlp.parameters(), self.max_grad_norm)
                self._w2a_opt.step()
                tl += float(ll.detach())
                tw += float(lw.detach())
                n += 1
        self.storage.clear()
        self._w2a_n += 1
        self._updates_done += 1
        out.update({"tqw_bc_legs": tl / max(n, 1), "tqw_bc_wheels": tw / max(n, 1)})
        if self._tq_acc is not None:
            a = self._tq_acc / max(self._tq_n, 1)
            out.update({"tqw_proj_frac_wheels": float(a[1]), "tqw_proj_mag_wheels": float(a[3])})
            self._tq_acc = None
            self._tq_n = 0
        return out


# ---------------------------------------------------------------------------------------------------------------------
# RTPD (26 Nov): distil the rear-thigh push (collab/tools/rtp.py; +0.07 m/s at a fixed 7 m/s with 4-6 N m as a wrapper)
# into the network, so the gait can co-adapt in a later fine-tune.
def rtp_labels(a: torch.Tensor, x: torch.Tensor, dtau: float, w_on: float, margin: float) -> torch.Tensor:
    out = a.clone()
    h = x.shape[-1] // ONE_STEP_WIDTH
    c0 = 3 * (h - 1)
    cx, cy, cw = x[:, c0], x[:, c0 + 1], x[:, c0 + 2]
    sprint = ((cx >= 5.5) & (cy.abs() < 0.2) & (cw.abs() < 0.3)).float()
    jp0, jv0 = 9 * h + 16 * (h - 1), 25 * h + 16 * (h - 1)
    for c in (9, 13):
        q, w = x[:, jp0 + c], x[:, jv0 + c] / 0.05
        g = sprint * (w - w_on).clamp(0.0, 1.0)
        ap = a[:, c] + g * dtau / 10.0
        wm = w.abs()
        t = torch.minimum(torch.full_like(wm, 38.71), 53.34 - 0.9759 * wm - 0.04997 * wm * wm).clamp(min=0.0)
        t = torch.where(wm >= 24.33, torch.zeros_like(t), t)
        hi = torch.where(w >= 0.0, t, torch.full_like(t, 38.71)) * (1.0 - margin)
        lo = -torch.where(w >= 0.0, torch.full_like(t, 38.71), t) * (1.0 - margin)
        a_hi, a_lo = ((hi + w) / 40.0 + q) / 0.25, ((lo + w) / 40.0 + q) / 0.25
        out[:, c] = torch.maximum(torch.minimum(ap, a_hi), a_lo)
    return out


class RearThighPushBCPPO(PostureBCPPO):
    def __init__(self, actor, critic, storage, **kwargs) -> None:
        os.environ["XT_W3A_K"] = "0,0,0,0"
        os.environ["XT_W3A_LAUNCH"] = ""
        super().__init__(actor, critic, storage, **kwargs)
        self._rtp = (float(os.environ.get("XT_RTP_DTAU", "6.0")), float(os.environ.get("XT_RTP_WON", "1.0")),
                     float(os.environ.get("XT_RTP_MARGIN", "0.08")))
        self._rtp_w = float(os.environ.get("XT_RTP_WTHIGH", "2.0"))

    def _posture_labels(self, obs):
        lab, sd, _ = super()._posture_labels(obs)
        out = rtp_labels(lab, obs["actor"], *self._rtp)
        d = (out - lab)[:, [9, 13]].abs()
        return out, sd, (d > 1e-6).float().max(dim=1)[0]

    def update(self) -> dict[str, float]:
        obs_all = self.storage.observations.flatten(0, 1)
        lab_all = self._lab.flatten(0, 1)
        act_all = self._p_active.flatten(0, 1)
        m = obs_all.batch_size[0]
        out = {"rtpd_beta": self._beta(), "rtpd_teacher_env_frac": float(self._w2a_mask.float().mean()),
               "rtpd_push_active": float(act_all.mean())}
        ta = tt = 0.0
        n = 0
        for _ in range(self._w2a_epochs):
            for chunk in torch.randperm(m, device=self.device).split(self._w2a_mb):
                self.actor(obs_all[chunk], stochastic_output=True)
                err = (self.actor.output_distribution_params[0] - lab_all[chunk]).square()
                la, lt = err.mean(), err[:, [9, 13]].mean()
                loss = la + self._rtp_w * lt
                self._w2a_opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self._raw_actor.mlp.parameters(), self.max_grad_norm)
                self._w2a_opt.step()
                ta += float(la.detach())
                tt += float(lt.detach())
                n += 1
        self.storage.clear()
        self._w2a_n += 1
        self._updates_done += 1
        out.update({"rtpd_bc_all": ta / max(n, 1), "rtpd_bc_rear_thigh": tt / max(n, 1)})
        return out


# ---------------------------------------------------------------------------------------------------------------------
# TQFit (26 Nov, ChatGPT Round 103): the clone holds 6.37 m/s under a 90 % APPLIED envelope but only 6.13 with a 90 %
# policy-rate wheel projection. Label the wheels with the single held target that best reproduces the torque the wheel
# actually received over the 4 physics substeps under the 90 % envelope (computed env-side, see phase4_arm21s_env_cfg
# _tqf_term), constrained to <= 95 % of the nominal limit at every substep. Legs keep the teacher (clone) labels.
TQFIT_SHARED: dict = {}


class TQFitBCPPO(WheelProjBCPPO):
    def __init__(self, actor, critic, storage, **kwargs) -> None:
        super().__init__(actor, critic, storage, **kwargs)
        self._tqf_noise = float(os.environ.get("XT_TQF_NOISE", "0.3"))
        self._tqf_n = 0
        self._tqf_dev = 0.0

    def _posture_labels(self, obs):
        lab, sd, _ = PostureBCPPO._posture_labels(self, obs)
        return lab, sd * self._tqf_noise, torch.ones(lab.shape[0], device=lab.device)

    def process_env_step(self, obs, rewards, dones, extras) -> None:
        lab = TQFIT_SHARED.get("label")
        if lab is not None and self._lab is not None and lab.shape[0] == self._lab.shape[1]:
            step = self.storage.step
            d = (self._lab[step][:, 3::4] - lab).abs().mean()
            self._lab[step][:, 3::4] = lab.to(self._lab.device)
            self._tqf_dev += float(d)
            self._tqf_n += 1
        super().process_env_step(obs, rewards, dones, extras)

    def update(self) -> dict[str, float]:
        out = super().update()
        out["tqf_label_shift_wheels"] = self._tqf_dev / max(self._tqf_n, 1)
        self._tqf_dev, self._tqf_n = 0.0, 0
        return out


# ---------------------------------------------------------------------------------------------------------------------
# Objective A1 (27 Nov): the rear knees of YS3 reach their straight stop (-0.86 rad) in swing at sprint speed (wheel
# inertia), which the judge says derates the joint on hardware. The no-training wrapper "s15" (collab/tools/gov95.py)
# fixes it: a swing brake on the calf torque near the stop + small leg-target offsets, both gated on the forward
# command. This distils it: labels = knee_labels(frozen YS3 mean, obs).
_KG_CALF_DEF = (-1.440000057220459, -1.440000057220459, -1.3752800226211548, -1.3752800226211548)   # FL FR RL RR


def knee_labels(a: torch.Tensor, x: torch.Tensor, guard, offs, gate) -> torch.Tensor:
    """a [N, 16] teacher actions, x [N, 60 h] actor obs. guard = (m0, m1, m2, tp, B); offs = (rear thigh, rear calf,
    front thigh, front calf) target offsets in rad; gate = (lo, hi) forward command in m/s (0 below lo, 1 above hi)."""
    dev = a.device
    h = x.shape[-1] // ONE_STEP_WIDTH
    jp0, jv0 = 9 * h + 16 * (h - 1), 25 * h + 16 * (h - 1)
    cols = [2, 6, 10, 14]
    q = x[:, jp0:jp0 + 16][:, cols]
    w = x[:, jv0:jv0 + 16][:, cols] / 0.05
    og = ((x[:, 3 * (h - 1)] - gate[0]) / (gate[1] - gate[0])).clamp(0.0, 1.0).unsqueeze(1)
    dth, dc, fth, fc = offs
    roff = torch.zeros(1, 16, device=dev)
    roff[0, 9] = roff[0, 13] = dth / 0.25
    roff[0, 10] = roff[0, 14] = dc / 0.25
    roff[0, 1] = roff[0, 5] = fth / 0.25
    roff[0, 2] = roff[0, 6] = fc / 0.25
    out = a + og * roff
    m0, m1, m2, tp, b = guard
    stop = torch.tensor([-0.86 - d for d in _KG_CALF_DEF], device=dev).unsqueeze(0)      # relative to the default pose
    m = stop - (q + w * tp)
    up = ((m - m1) / (m2 - m1)).clamp(0.0, 1.0)
    dn = ((m1 - m) / (m1 - m0)).clamp(0.0, 1.0)
    a_g = (q + (77.42 * up - b * dn + 1.0 * w) / 40.0) / 0.25
    cur = out[:, cols]
    gd = torch.minimum(cur, a_g)
    out[:, cols] = og * gd + (1.0 - og) * cur
    return out


class KneeGuardBCPPO(PostureBCPPO):
    def __init__(self, actor, critic, storage, **kwargs) -> None:
        os.environ["XT_W3A_K"] = "0,0,0,0"
        os.environ["XT_W3A_LAUNCH"] = ""
        super().__init__(actor, critic, storage, **kwargs)
        self._kg_guard = tuple(float(v) for v in os.environ.get("XT_KG_GUARD", "0.05,0.15,0.30,0.02,15").split(","))
        self._kg_offs = tuple(float(v) for v in os.environ.get("XT_KG_OFFS", "0.03,-0.08,0,0").split(","))
        self._kg_gate = tuple(float(v) for v in os.environ.get("XT_KG_GATE", "5.0,6.0").split(","))
        self._kg_w = float(os.environ.get("XT_KG_WLEG", "2.0"))
        self._kg_noise = float(os.environ.get("XT_KG_NOISE", "0.0"))
        self._kg_wchg = float(os.environ.get("XT_KG_WCHG", "1.0"))
        self._kg_ts, self._kg_tn = 0.0, 0
        assert len(self._kg_guard) == 5 and len(self._kg_offs) == 4 and len(self._kg_gate) == 2

    def _posture_labels(self, obs):
        lab, sd, _ = super()._posture_labels(obs)
        out = knee_labels(lab, obs["actor"], self._kg_guard, self._kg_offs, self._kg_gate)
        return out, sd * self._kg_noise, ((out - lab).abs() > 1e-6).float().max(dim=1)[0]

    def act(self, obs):
        if self._w2a_mask is not None and self._beta() <= 0.0 and bool(self._w2a_mask.any()):
            self._w2a_mask = torch.zeros_like(self._w2a_mask)     # beta 0: all envs student-driven
        actions = super().act(obs)
        self._kg_ts += float(self._w2a_mask.float().mean())
        self._kg_tn += 1
        return actions

    def update(self) -> dict[str, float]:
        obs_all = self.storage.observations.flatten(0, 1)
        lab_all = self._lab.flatten(0, 1)
        act_all = self._p_active.flatten(0, 1)
        m = obs_all.batch_size[0]
        legc = [1, 2, 5, 6, 9, 10, 13, 14]
        out = {"kg_beta": self._beta(), "kg_teacher_env_frac": float(self._w2a_mask.float().mean()),
               "kg_label_changed": float(act_all.mean())}
        out["kg_teacher_step_frac"] = self._kg_ts / max(self._kg_tn, 1)
        self._kg_ts, self._kg_tn = 0.0, 0
        ta = tl = 0.0
        n = 0
        for _ in range(self._w2a_epochs):
            for chunk in torch.randperm(m, device=self.device).split(self._w2a_mb):
                self.actor(obs_all[chunk], stochastic_output=True)
                err = (self.actor.output_distribution_params[0] - lab_all[chunk]).square()
                la, ll = err.mean(), err[:, legc].mean()
                wgt = 1.0 + (self._kg_wchg - 1.0) * act_all[chunk]
                per = err.mean(dim=1) + self._kg_w * err[:, legc].mean(dim=1)
                loss = (wgt * per).sum() / wgt.sum()
                self._w2a_opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self._raw_actor.mlp.parameters(), self.max_grad_norm)
                self._w2a_opt.step()
                ta += float(la.detach())
                tl += float(ll.detach())
                n += 1
        with torch.no_grad():                                   # error on the samples the wrapper actually changed
            ids = act_all.nonzero().squeeze(1)[:8192]
            if ids.numel():
                self.actor(obs_all[ids], stochastic_output=True)
                e = (self.actor.output_distribution_params[0] - lab_all[ids]).square()
                out["kg_bc_changed_legs"] = float(e[:, legc].mean())
        self.storage.clear()
        self._w2a_n += 1
        self._updates_done += 1
        out.update({"kg_bc_all": ta / max(n, 1), "kg_bc_thigh_calf": tl / max(n, 1)})
        return out


# ===== Objective C2 FrontShift (27 Nov, Codex 135) =====
# Distil the front-shift wrapper (collab/tools/offset_wrap.py) into the network. See collab/tools/patch_objc2.py.
C2_SCALE = (0.125, 0.25, 0.25, 1.0) * 4          # deploy.yaml action scales per joint (wheel entries unused)


class FrontShiftBCPPO(RelabelBCPPO):
    def __init__(self, actor, critic, storage, **kwargs) -> None:
        os.environ.setdefault("XT_W2A_BETA", "1.0:10,0.5:15,0.25:15,0:40")
        super().__init__(actor, critic, storage, **kwargs)
        dq = [float(v) for v in os.environ["XT_C2_DQ"].split(",")]
        assert len(dq) == 16 and all(dq[k] == 0.0 for k in WHEEL_COLS), "XT_C2_DQ: 16 values, wheels 0"
        self._c2_dq = torch.tensor(dq, device=self.device)
        self._c2_da = self._c2_dq / torch.tensor(C2_SCALE, device=self.device)
        self._c2_key = os.environ.get("XT_C2_KEY", "c2_front")
        self._c2_wg = float(os.environ.get("XT_C2_WGATE", "1.0"))
        st = self.storage
        self._c2_buf = torch.zeros(st.num_transitions_per_env, st.num_envs, dtype=torch.bool, device=self.device)
        self._c2_gate = torch.zeros(st.num_envs, dtype=torch.bool, device=self.device)   # gate of the NEXT observation
        self._c2_prev = None
        self._c2_la = [0.0, 0.0]
        print(f"[INFO] FrontShiftBCPPO: dq {dq}  key {self._c2_key}  gate weight {self._c2_wg}  beta {self._w2a_beta}")

    def _c2_shift(self, obs, g):
        """Copy of obs with the actor's joint_pos frames - g dq and last_action frames - g da (g: [B] float)."""
        a = obs["actor"]
        hist = a.shape[-1] // ONE_STEP_WIDTH
        assert a.shape[-1] == hist * ONE_STEP_WIDTH and hist >= 1
        jp0, la0 = 9 * hist, 41 * hist                    # term-major: command, ang_vel, gravity (3 each), then joint_pos
        b = a.clone()
        gg = g.unsqueeze(-1)
        for j in range(hist):
            b[..., jp0 + 16 * j:jp0 + 16 * (j + 1)] -= gg * self._c2_dq
            b[..., la0 + 16 * j:la0 + 16 * (j + 1)] -= gg * self._c2_da
        out = obs.clone()
        out["actor"] = b
        return out

    def act(self, obs):
        if self._w2a_teacher is None:
            self._w2a_teacher = load_anchor_reference(self._raw_actor, self._w2a_path, self.device)
        actions = EstimatorPPO.act(self, obs)             # the student's action (not RelabelBCPPO.act: no command remap)
        n = actions.shape[0]
        # layout self-check: the newest last_action frame of the observation is the action executed one step ago
        a = obs["actor"]
        hist = a.shape[-1] // ONE_STEP_WIDTH
        if self._c2_prev is not None:
            la = a[:, 41 * hist + 16 * (hist - 1):41 * hist + 16 * hist]
            self._c2_la[0] += float((la - self._c2_prev).abs().mean(-1).median())
            self._c2_la[1] += 1.0
        if self._w2a_mask is None:
            self._w2a_mask = self._draw(n, actions.device)
        if self._beta() == 0.0:                           # Codex 136: no teacher episode carries into the student-only phase
            self._w2a_mask.zero_()
        if self._w2a_mask.any():
            g = self._c2_gate.to(actions.device).float()
            with torch.no_grad():
                t_act = self._w2a_teacher(self._c2_shift(obs, g), stochastic_output=True) + g.unsqueeze(-1) * self._c2_da
            actions = torch.where(self._w2a_mask.unsqueeze(-1), t_act, actions)
            self.transition.actions = actions
        self._c2_prev = actions.detach().clone()
        return actions

    def process_env_step(self, obs, rewards, dones, extras) -> None:
        self._c2_buf[self.storage.step].copy_(self._c2_gate)          # gate of the observation stored in this transition
        super().process_env_step(obs, rewards, dones, extras)
        d = dones.to(self.device).bool().view(-1)
        m = extras.get(self._c2_key) if extras else None
        # the env's mask describes the episode that produced the NEXT observation; a reset env's new load is not known yet
        self._c2_gate = torch.zeros_like(d) if m is None else (m.to(self.device).bool().view(-1) & ~d)

    def update(self) -> dict[str, float]:
        obs_all = self.storage.observations.flatten(0, 1)
        g_all = self._c2_buf.flatten().float()
        m = obs_all.batch_size[0]
        assert g_all.shape[0] == m
        out = {"w2a_beta": self._beta(), "w2a_teacher_env_frac": float(self._w2a_mask.float().mean()),
               "c2_gate_frac": float(g_all.mean()),
               "c2_la_check": self._c2_la[0] / max(self._c2_la[1], 1.0)}
        self._c2_la = [0.0, 0.0]
        tot = eg = eu = 0.0
        ng = nu = n = 0
        for _ in range(self._w2a_epochs):
            perm = torch.randperm(m, device=self.device)
            for chunk in perm.split(self._w2a_mb):
                o, g = obs_all[chunk], g_all[chunk]
                with torch.no_grad():
                    self._w2a_teacher(self._c2_shift(o, g), stochastic_output=True)
                    tgt = self._w2a_teacher.output_distribution_params[0].detach() + g.unsqueeze(-1) * self._c2_da
                self.actor(o, stochastic_output=True)
                mu = self.actor.output_distribution_params[0]
                per = (mu - tgt).square().mean(-1)
                w = 1.0 + (self._c2_wg - 1.0) * g
                loss = (w * per).sum() / w.sum()
                self._w2a_opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self._raw_actor.mlp.parameters(), self.max_grad_norm)
                self._w2a_opt.step()
                tot += float(loss.detach())
                pd = per.detach()
                if bool((g > 0).any()):
                    eg += float(pd[g > 0].mean())
                    ng += 1
                if bool((g == 0).any()):
                    eu += float(pd[g == 0].mean())
                    nu += 1
                n += 1
        # after the update: how much of the shift the student has on gated samples (1 = the full offset, 0 = none),
        # measured against the UNSHIFTED teacher along the offset direction; and the same on ungated samples (want 0)
        with torch.no_grad():
            ids = torch.randperm(m, device=self.device)[:16384]
            o, g = obs_all[ids], g_all[ids]
            self._w2a_teacher(o, stochastic_output=True)
            base = self._w2a_teacher.output_distribution_params[0]
            self.actor(o, stochastic_output=True)
            proj = ((self.actor.output_distribution_params[0] - base) * self._c2_da).sum(-1) / self._c2_da.square().sum()
            if bool((g > 0).any()):
                out["c2_shift_learned_gated"] = float(proj[g > 0].mean())
            if bool((g == 0).any()):
                out["c2_shift_learned_ungated"] = float(proj[g == 0].mean())
        self.storage.clear()
        self._w2a_n += 1
        self._updates_done += 1
        out.update({"w2a_bc": tot / max(n, 1), "c2_bc_gated": eg / max(ng, 1), "c2_bc_ungated": eu / max(nu, 1),
                    "w2a_minibatches": float(n)})
        return out
# ===== end Objective C2 FrontShift =====


# ===== Plan M MergeBC (27 Nov, Codex 137 / 138) =====
class MergeBCPPO(RelabelBCPPO):
    def __init__(self, actor, critic, storage, **kwargs) -> None:
        os.environ.setdefault("XT_W2A_BETA", "1.0:5,0.5:10")
        super().__init__(actor, critic, storage, **kwargs)
        self._m_path = os.environ["XT_M_JIT"]
        self._m_cap = float(os.environ.get("XT_M_CAP", "3.0"))
        self._m_warm = int(os.environ.get("XT_M_WARM", "10"))
        self._m_ramp = int(os.environ.get("XT_M_RAMP", "25"))
        assert self._m_ramp > self._m_warm >= 0
        self._m_wu = float(os.environ.get("XT_M_WU", "2.0"))
        self._m_wl = float(os.environ.get("XT_M_WL", "1.0"))
        self._m_key = os.environ.get("XT_M_KEY", "m_loaded")
        st = self.storage
        t, n = st.num_transitions_per_env, st.num_envs
        self._m_lab = torch.zeros(t, n, 16, device=self.device)
        self._m_w = torch.zeros(t, n, device=self.device)
        self._m_gap = torch.zeros(t, n, device=self.device)        # |T1 - T0| at the visited state (logging)
        self._m_gate = torch.zeros(n, dtype=torch.bool, device=self.device)   # gate of the NEXT observation
        self._m_age = torch.zeros(n, dtype=torch.long, device=self.device)    # policy ticks since the env's reset
        self._m_jit = None
        self._m_hist = None           # [N, 12, 60]
        self._m_fill = None
        print(f"[INFO] MergeBCPPO: jit {self._m_path} cap {self._m_cap} warm {self._m_warm} ramp {self._m_ramp} "
              f"weights unloaded {self._m_wu} loaded {self._m_wl} beta {self._w2a_beta}")

    def act(self, obs):
        if self._w2a_teacher is None:
            self._w2a_teacher = load_anchor_reference(self._raw_actor, self._w2a_path, self.device)
        actions = EstimatorPPO.act(self, obs)
        mu = self.actor.output_distribution_params[0].detach()
        a = obs["actor"]
        n = a.shape[0]
        h = a.shape[-1] // ONE_STEP_WIDTH
        if self._m_jit is None:
            self._m_jit = torch.jit.load(self._m_path, map_location=a.device)
            self._m_jit.eval()
        f = R3SprintBCPPO._frames(a, h)                                  # [N, h, 60]
        full = torch.cat([f[:, :1].expand(n, 12 - h, f.shape[-1]), f], dim=1)
        if self._m_hist is None:
            self._m_hist = full.clone()
            self._m_fill = torch.zeros(n, dtype=torch.bool, device=a.device)
        else:
            hist = torch.cat([self._m_hist[:, 1:], f[:, -1:]], dim=1)
            self._m_hist = torch.where(self._m_fill[:, None, None], full, hist)
            self._m_fill = torch.zeros_like(self._m_fill)
        with torch.no_grad():
            x12 = R3SprintBCPPO._flat(self._m_hist).clone()
            x12[:, 0:36:3] = x12[:, 0:36:3].clamp(min=-0.5, max=self._m_cap)   # forward command of each of the 12 frames
            arp = self._m_jit(x12)
            self._w2a_teacher(obs, stochastic_output=True)
            base = self._w2a_teacher.output_distribution_params[0].detach()
        cy, cw = a[:, 3 * (h - 1) + 1], a[:, 3 * (h - 1) + 2]
        straight = (cy.abs() < 0.1) & (cw.abs() < 0.2)
        ramp = ((self._m_age.float() - self._m_warm) / float(self._m_ramp - self._m_warm)).clamp(0.0, 1.0)
        w = (self._m_gate & straight).float() * ramp
        label = base + w.unsqueeze(-1) * (arp - base)
        k = self.storage.step
        self._m_lab[k] = label
        self._m_w[k] = w
        self._m_gap[k] = (arp - base).abs().mean(-1)
        if self._w2a_mask is None:
            self._w2a_mask = self._draw(n, actions.device)
        if self._beta() == 0.0:
            self._w2a_mask.zero_()
        if self._w2a_mask.any():
            t_act = label + (actions - mu)
            actions = torch.where(self._w2a_mask.unsqueeze(-1), t_act, actions)
            self.transition.actions = actions
        self._m_age += 1
        return actions

    def process_env_step(self, obs, rewards, dones, extras) -> None:
        super().process_env_step(obs, rewards, dones, extras)
        dn = dones.to(self.device).bool().view(-1)
        m = extras.get(self._m_key) if extras else None
        self._m_gate = torch.zeros_like(dn) if m is None else (m.to(self.device).bool().view(-1) & ~dn)
        self._m_age[dn] = 0
        if self._m_fill is not None:
            self._m_fill = self._m_fill | dn

    def update(self) -> dict[str, float]:
        obs_all = self.storage.observations.flatten(0, 1)
        lab_all = self._m_lab.flatten(0, 1)
        w_all = self._m_w.flatten()
        m = obs_all.batch_size[0]
        assert lab_all.shape[0] == m
        out = {"w2a_beta": self._beta(), "w2a_teacher_env_frac": float(self._w2a_mask.float().mean()),
               "m_loaded_frac": float((w_all > 0.5).float().mean()), "m_ramp_frac": float(((w_all > 0) & (w_all <= 0.5)).float().mean()),
               "m_teacher_gap_loaded": float(self._m_gap.flatten()[w_all > 0.5].mean()) if bool((w_all > 0.5).any()) else 0.0}
        tot = tu = tl = gn = 0.0
        n = 0
        params = list(self._raw_actor.mlp.parameters())
        for _ in range(self._w2a_epochs):
            for chunk in torch.randperm(m, device=self.device).split(self._w2a_mb):
                self.actor(obs_all[chunk], stochastic_output=True)
                per = (self.actor.output_distribution_params[0] - lab_all[chunk]).square().mean(-1)
                w = w_all[chunk]
                lu = (per * (1.0 - w)).sum() / (1.0 - w).sum().clamp_min(1.0)
                ll = (per * w).sum() / w.sum().clamp_min(1.0)
                loss = self._m_wu * lu + self._m_wl * ll
                self._w2a_opt.zero_grad(set_to_none=True)
                loss.backward()
                gn += float(nn.utils.clip_grad_norm_(params, self.max_grad_norm))
                self._w2a_opt.step()
                tot += float(loss.detach())
                tu += float(lu.detach())
                tl += float(ll.detach())
                n += 1
        with torch.no_grad():                                  # fit after the update, by label set, legs / wheels apart
            ids = torch.randperm(m, device=self.device)[:32768]
            self.actor(obs_all[ids], stochastic_output=True)
            dd = (self.actor.output_distribution_params[0] - lab_all[ids]).abs()
            legs = [i for i in range(16) if i not in WHEEL_COLS]
            for name, sel in (("unl", w_all[ids] == 0), ("load", w_all[ids] > 0.5)):
                if bool(sel.any()):
                    out[f"m_abs_{name}_legs"] = float(dd[sel][:, legs].mean())
                    out[f"m_abs_{name}_wheels"] = float(dd[sel][:, list(WHEEL_COLS)].mean())
        b0 = self._beta()
        self.storage.clear()
        self._w2a_n += 1
        self._updates_done += 1
        if self._beta() != b0:        # schedule step: redraw EVERY env (the parent redraws only at resets, so in a
            self._w2a_mask = self._draw(self._w2a_mask.numel(), self._w2a_mask.device)   # short run beta would not bite)
        out.update({"w2a_bc": tot / max(n, 1), "m_bc_unl": tu / max(n, 1), "m_bc_load": tl / max(n, 1),
                    "m_grad_norm": gn / max(n, 1), "w2a_minibatches": float(n)})
        return out
# ===== end Plan M MergeBC =====


# ===== Objective D TurnBC (27 Nov, Codex 142) =====
class TurnBCPPO(RelabelBCPPO):
    def __init__(self, actor, critic, storage, **kwargs) -> None:
        os.environ.setdefault("XT_W2A_BETA", "1.0:5,0.5:10")
        super().__init__(actor, critic, storage, **kwargs)
        self._d_path = os.environ["XT_D_JIT"]
        self._d_selfpath = os.environ.get("XT_D_SELF_JIT", "")
        self._d_wz = (float(os.environ.get("XT_D_WZ_LO", "0.1")), float(os.environ.get("XT_D_WZ_HI", "0.3")))
        self._d_vx = (float(os.environ.get("XT_D_VX_FULL", "4.5")), float(os.environ.get("XT_D_VX_OFF", "5.0")))
        self._d_vy = float(os.environ.get("XT_D_VY_MAX", "0.05"))
        assert self._d_wz[1] > self._d_wz[0] >= 0 and self._d_vx[1] > self._d_vx[0]
        self._d_wp = float(os.environ.get("XT_D_WP", "4.0"))
        self._d_wt = float(os.environ.get("XT_D_WT", "1.0"))
        st = self.storage
        t, n = st.num_transitions_per_env, st.num_envs
        self._d_lab = torch.zeros(t, n, 16, device=self.device)
        self._d_w = torch.zeros(t, n, device=self.device)
        self._d_gap = torch.zeros(t, n, device=self.device)        # |T1 - T0| at the visited state (logging)
        self._d_par = torch.zeros(t, device=self.device)           # |student-parent jit - T0| (parity)
        self._d_jit = None
        self._d_self = None
        print(f"[INFO] TurnBCPPO: turn teacher {self._d_path} gate |wz| {self._d_wz} vx {self._d_vx} |vy| <= {self._d_vy} "
              f"weights protect {self._d_wp} turn {self._d_wt} beta {self._w2a_beta}")

    def _gate(self, a):
        h = a.shape[-1] // ONE_STEP_WIDTH
        cx, cy, cw = a[:, 3 * (h - 1)], a[:, 3 * (h - 1) + 1], a[:, 3 * (h - 1) + 2]
        wz = ((cw.abs() - self._d_wz[0]) / (self._d_wz[1] - self._d_wz[0])).clamp(0.0, 1.0)
        vx = ((self._d_vx[1] - cx) / (self._d_vx[1] - self._d_vx[0])).clamp(0.0, 1.0)
        return wz * vx * (cy.abs() <= self._d_vy).float() * (cx >= -0.05).float()

    def act(self, obs):
        if self._w2a_teacher is None:
            self._w2a_teacher = load_anchor_reference(self._raw_actor, self._w2a_path, self.device)
        actions = EstimatorPPO.act(self, obs)
        mu = self.actor.output_distribution_params[0].detach()
        a = obs["actor"]
        n = a.shape[0]
        if self._d_jit is None:
            self._d_jit = torch.jit.load(self._d_path, map_location=a.device)
            self._d_jit.eval()
            if self._d_selfpath:
                self._d_self = torch.jit.load(self._d_selfpath, map_location=a.device)
                self._d_self.eval()
        with torch.no_grad():
            turn = self._d_jit(a)
            self._w2a_teacher(obs, stochastic_output=True)
            base = self._w2a_teacher.output_distribution_params[0].detach()
            w = self._gate(a)
            k = self.storage.step
            if self._d_self is not None:
                self._d_par[k] = (self._d_self(a) - base).abs().mean()
        label = base + w.unsqueeze(-1) * (turn - base)
        self._d_lab[k] = label
        self._d_w[k] = w
        self._d_gap[k] = (turn - base).abs().mean(-1)
        if self._w2a_mask is None:
            self._w2a_mask = self._draw(n, actions.device)
        if self._beta() == 0.0:
            self._w2a_mask.zero_()
        if self._w2a_mask.any():
            t_act = label + (actions - mu)
            actions = torch.where(self._w2a_mask.unsqueeze(-1), t_act, actions)
            self.transition.actions = actions
        return actions

    def update(self) -> dict[str, float]:
        obs_all = self.storage.observations.flatten(0, 1)
        lab_all = self._d_lab.flatten(0, 1)
        w_all = self._d_w.flatten()
        m = obs_all.batch_size[0]
        assert lab_all.shape[0] == m
        on = w_all > 0.5
        out = {"w2a_beta": self._beta(), "w2a_teacher_env_frac": float(self._w2a_mask.float().mean()),
               "d_turn_frac": float(on.float().mean()), "d_blend_frac": float(((w_all > 0) & ~on).float().mean()),
               "d_teacher_gap_turn": float(self._d_gap.flatten()[on].mean()) if bool(on.any()) else 0.0,
               "d_teacher_gap_other": float(self._d_gap.flatten()[w_all == 0].mean()) if bool((w_all == 0).any()) else 0.0,
               "d_self_jit_parity": float(self._d_par.mean())}
        tot = tp = tt = gn = 0.0
        n = 0
        params = list(self._raw_actor.mlp.parameters())
        for _ in range(self._w2a_epochs):
            for chunk in torch.randperm(m, device=self.device).split(self._w2a_mb):
                self.actor(obs_all[chunk], stochastic_output=True)
                per = (self.actor.output_distribution_params[0] - lab_all[chunk]).square().mean(-1)
                w = w_all[chunk]
                lp = (per * (1.0 - w)).sum() / (1.0 - w).sum().clamp_min(1.0)
                lt = (per * w).sum() / w.sum().clamp_min(1.0)
                loss = self._d_wp * lp + self._d_wt * lt
                self._w2a_opt.zero_grad(set_to_none=True)
                loss.backward()
                gn += float(nn.utils.clip_grad_norm_(params, self.max_grad_norm))
                self._w2a_opt.step()
                tot += float(loss.detach())
                tp += float(lp.detach())
                tt += float(lt.detach())
                n += 1
        with torch.no_grad():                                  # fit after the update, by label set, legs / wheels apart
            ids = torch.randperm(m, device=self.device)[:32768]
            self.actor(obs_all[ids], stochastic_output=True)
            dd = (self.actor.output_distribution_params[0] - lab_all[ids]).abs()
            legs = [i for i in range(16) if i not in WHEEL_COLS]
            a = obs_all["actor"][ids]
            h = a.shape[-1] // ONE_STEP_WIDTH
            cx = a[:, 3 * (h - 1)]
            for name, sel in (("prot", w_all[ids] == 0), ("turn", w_all[ids] > 0.5), ("sprint", (w_all[ids] == 0) & (cx >= 5.5))):
                if bool(sel.any()):
                    out[f"d_abs_{name}_legs"] = float(dd[sel][:, legs].mean())
                    out[f"d_abs_{name}_wheels"] = float(dd[sel][:, list(WHEEL_COLS)].mean())
            out["d_sprint_frac"] = float((cx >= 5.5).float().mean())
        b0 = self._beta()
        self.storage.clear()
        self._w2a_n += 1
        self._updates_done += 1
        if self._beta() != b0:        # schedule step: redraw every env (the parent redraws only at resets)
            self._w2a_mask = self._draw(self._w2a_mask.numel(), self._w2a_mask.device)
        out.update({"w2a_bc": tot / max(n, 1), "d_bc_prot": tp / max(n, 1), "d_bc_turn": tt / max(n, 1),
                    "d_grad_norm": gn / max(n, 1), "w2a_minibatches": float(n)})
        return out
# ===== end Objective D TurnBC =====
