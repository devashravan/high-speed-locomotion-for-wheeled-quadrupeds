"""Joint PPO + BC (26 Nov, design review, Arm21Y): one loss, one backward, one optimizer step per minibatch,

    L = L_PPO + lambda * L_BC,   L_BC = sum_j m_j mean_i (mu_i(s_j) - mu_ref,i(s_j))^2 / max(1, sum_j m_j)

with mu_ref the frozen anchor policy (XT_Y_ANCHOR checkpoint, W3B-587) and m_j = 1 - G_yaw(s_j) from the newest
command frame of the actor observation: the anchor holds W3B everywhere except pure yaw-in-place. The earlier
sequential imitation passes (own Adam after PPO) cancelled 50-125 % of each PPO step; here the two gradients meet in
the same Adam step.

Injected through rsl-rl's symmetry hook (PPO.update adds ``symmetry.mirror_loss_coeff * symmetry.compute_loss(...)``
to the minibatch loss after the actor forward on that minibatch); ``augment_batch`` is a no-op. The anchor has its own
distribution object, so its forward pass cannot overwrite the student's cached distribution used by PPO.

During the critic warm-up (``actor_freeze_updates``) the BC term is 0. Logged per update: bc loss (as "symmetry"),
BC / PPO actor-gradient ratio and cosine on the first minibatch, rollout KL on yaw-lane and non-yaw samples, anchor
action RMSE (legs / wheels) on non-yaw samples, action std.
Env vars: XT_Y_ANCHOR (checkpoint .pt, required), XT_Y_BC (lambda, default 1.0).
"""
from __future__ import annotations

import os

import torch

from .estimator import ONE_STEP_WIDTH, EstimatorPPO, load_anchor_reference

WHEELS = (3, 7, 11, 15)
LEGS = tuple(i for i in range(16) if i not in WHEELS)


def obs_yaw_gate(a: torch.Tensor) -> torch.Tensor:
    """Same gate as the env (phase4_arm21y_env_cfg.yaw_gate) on the newest command frame (vx, vy, wz)."""
    hist = a.shape[-1] // ONE_STEP_WIDTH
    c = a[:, 3 * (hist - 1): 3 * hist]
    v = c[:, :2].norm(dim=1)
    return ((0.15 - v) / 0.10).clamp(0.0, 1.0) * ((c[:, 2].abs() - 0.15) / 0.15).clamp(0.0, 1.0)


class _JointBC:
    use_mirror_loss = True

    def __init__(self, algo, lam: float) -> None:
        self.algo = algo
        self.mirror_loss_coeff = lam

    def augment_batch(self, batch, original_batch_size) -> None:
        return None

    def compute_loss(self, actor, batch, original_batch_size):
        return self.algo._bc_loss(batch, original_batch_size)


class JointBCPPO(EstimatorPPO):
    def __init__(self, actor, critic, storage, **kw) -> None:
        super().__init__(actor, critic, storage, **kw)
        self._jbc_lam = float(os.environ.get("XT_Y_BC", "1.0"))
        self._jbc_path = os.environ.get("XT_Y_ANCHOR")
        if not self._jbc_path:
            raise RuntimeError("JointBCPPO needs XT_Y_ANCHOR (anchor checkpoint)")
        self._jbc_ref = None
        self._jbc_first = False
        self._jbc_diag: dict[str, float] = {}
        self.symmetry = _JointBC(self, self._jbc_lam)
        # Arm21S1 sprint mode (design review): PPO only on extras["sprint_mask"] samples (recorded per transition by
        # EstimatorPPO's masked-anchor recorder, anchor_mask_key="sprint_mask"; no anchor passes run, anchor_lambda 0).
        # Before PPO: advantages renormalised over sprint samples, zeroed elsewhere and scaled by 1 / sprint share (=
        # sum_m L / sum_m); BC (lambda) on every non-sprint sample through an extra observation key "xt_bc"; action std
        # frozen (entropy then has no actor-mean gradient). Critic on all samples.
        self._s_mode = os.environ.get("XT_S_MASK", "0") == "1"
        if self._s_mode:
            for name, p in self._raw_actor.named_parameters():
                if "std" in name:
                    p.requires_grad_(False)

    def act(self, obs):
        # Arm21S2 (design review): XT_STD sets the (frozen) action std once, after the checkpoint load, before the
        # first rollout; with XT_STD_FREEZE=1 it stays fixed.
        v = os.environ.get("XT_STD")
        if v and not getattr(self, "_std_set", False):
            self._std_set = True
            import math as _m
            with torch.no_grad():
                for name, p in self._raw_actor.named_parameters():
                    if "std" in name:
                        p.fill_(_m.log(float(v)) if "log" in name else float(v))
                        if os.environ.get("XT_STD_FREEZE", "1") == "1":
                            p.requires_grad_(False)
                        print(f"[INFO] action std {name} set to {v}")
        # Objective B1 (design review 116): XT_STD_KEEP=1 freezes the per-action std exactly as loaded (no overwrite)
        if os.environ.get("XT_STD_KEEP", "0") == "1" and not getattr(self, "_std_kept", False):
            self._std_kept = True
            for name, p in self._raw_actor.named_parameters():
                if "std" in name:
                    p.requires_grad_(False)
                    print(f"[INFO] action std {name} frozen as loaded: "
                          f"{[round(float(v), 4) for v in p.detach().flatten()]}")
        return super().act(obs)

    def _ref(self):
        if self._jbc_ref is None:
            self._jbc_ref = load_anchor_reference(self._raw_actor, self._jbc_path, self.device)
        return self._jbc_ref

    def _bc_loss(self, batch, n):
        if self._updates_done < self._actor_freeze:
            return torch.zeros((), device=self.device)
        mu = self.actor.output_distribution_params[0][:n]
        obs = batch.observations[:n]
        with torch.no_grad():
            ref = self._ref()
            ref(obs, stochastic_output=True)
            mu_ref = ref.output_distribution_params[0].detach()
            if "xt_bc" in obs.keys():
                m = obs["xt_bc"].reshape(-1).float()
            else:
                m = 1.0 - obs_yaw_gate(obs["actor"])
        per = (mu - mu_ref).square().mean(dim=-1)
        bc = (m * per).sum() / m.sum().clamp_min(1.0)
        if self._jbc_first:
            self._jbc_first = False
            self._grad_diag(batch, n, bc)
        return bc

    def _grad_diag(self, batch, n, bc) -> None:
        params = [p for p in self._raw_actor.parameters() if p.requires_grad]
        if not params or not bc.requires_grad:
            return
        logp = self.actor.get_output_log_prob(batch.actions[:n])
        ratio = torch.exp(logp - torch.squeeze(batch.old_actions_log_prob[:n]))
        adv = torch.squeeze(batch.advantages[:n])
        surr = torch.max(-adv * ratio, -adv * ratio.clamp(1.0 - self.clip_param, 1.0 + self.clip_param)).mean()
        gp = torch.autograd.grad(surr, params, retain_graph=True, allow_unused=True)
        gb = torch.autograd.grad(self._jbc_lam * bc, params, retain_graph=True, allow_unused=True)
        fp = torch.cat([(g if g is not None else torch.zeros_like(p)).flatten() for g, p in zip(gp, params)])
        fb = torch.cat([(g if g is not None else torch.zeros_like(p)).flatten() for g, p in zip(gb, params)])
        npn, nbn = float(fp.norm()), float(fb.norm())
        self._jbc_diag = {"jbc_grad_ratio": nbn / (npn + 1e-12), "jbc_grad_cos": float(fp @ fb) / (npn * nbn + 1e-12),
                          "jbc_grad_ppo": npn, "jbc_grad_bc": nbn}

    def update(self) -> dict[str, float]:
        self._jbc_first = True
        self._jbc_diag = {}
        s_info: dict[str, float] = {}
        if self._s_mode:
            ms = self._anchor_mask_buf.clone().bool()                          # [T, N] sprint transitions
            adv = self.storage.advantages
            a = adv.reshape(ms.shape)
            n_s = int(ms.sum())
            frac = n_s / max(ms.numel(), 1)
            if n_s > 1:
                mean, std = a[ms].mean(), a[ms].std().clamp_min(1e-8)
                new = torch.where(ms, (a - mean) / std, torch.zeros_like(a))
                # S-RL3: the 1 / share scaling (~x9) moved the WHOLE policy ~0.01 KL per update (protected samples
                # too, BC grad ratio only 0.07) and every run drifted slower; XT_S_ADVSCALE=0 keeps plain masking
                if os.environ.get("XT_S_ADVSCALE", "1") == "1":
                    new = new / max(frac, 0.05)
            else:
                new = torch.zeros_like(a)
            self.storage.advantages = new.reshape(adv.shape).clone()       # storage tensors are inference tensors
            self.storage.observations["xt_bc"] = (~ms).float().unsqueeze(-1)
            s_info = {"s_ppo_frac": frac, "s_adv_nonsprint_absmax": float(new[~ms].abs().max()) if n_s < ms.numel() else 0.0}
        # Objective B1c: BC only on the transitions the env flags (low-delay episodes); PPO on every sample
        if os.environ.get("XT_B_BCMASK", "0") == "1" and not self._s_mode:
            mb = self._anchor_mask_buf.clone().bool()                          # [T, N]
            self.storage.observations["xt_bc"] = mb.float().unsqueeze(-1)
            s_info = {"b1_bc_frac": float(mb.float().mean())}
        loss_dict = super().update()
        if "xt_bc" in self.storage.observations.keys():
            del self.storage.observations["xt_bc"]
        loss_dict.update(s_info)
        loss_dict.update(self._jbc_diag)
        loss_dict["jbc_lambda"] = self._jbc_lam
        obs_all = self.storage.observations.flatten(0, 1)
        g = obs_yaw_gate(obs_all["actor"])
        dev = torch.device(self.device)
        with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):
            for name, mask in (("yaw", g > 0.5), ("non", g <= 0.0)):
                ids = mask.nonzero().squeeze(1)
                loss_dict[f"jbc_frac_{name}"] = ids.numel() / max(g.numel(), 1)
                if ids.numel() == 0:
                    continue
                ids = ids[torch.randperm(ids.numel(), device=ids.device)[:4096]]
                loss_dict[f"jbc_kl_{name}"] = self._probe_kl(ids)
                with torch.no_grad():
                    o = obs_all[ids]
                    self.actor(o, stochastic_output=True)
                    mu = self.actor.output_distribution_params[0]
                    sd = self.actor.output_distribution_params[1]
                    ref = self._ref()
                    ref(o, stochastic_output=True)
                    d = mu - ref.output_distribution_params[0]
                loss_dict[f"jbc_rmse_{name}_legs"] = float(d[:, list(LEGS)].square().mean().sqrt())
                loss_dict[f"jbc_rmse_{name}_wheels"] = float(d[:, list(WHEELS)].square().mean().sqrt())
                loss_dict[f"jbc_std_{name}"] = float(sd.mean())
        return loss_dict



def _w8_teach(base, x, W, mode: int, r0: float, r1: float, k: float):
    """m28: W-aware teacher on the m22 jit `base` for a batch x [n, 360] with per-row wheel limit W [n] (wteach.py)."""
    h = x.shape[-1] // ONE_STEP_WIDTH
    n = x.shape[0]
    wh = [3, 7, 11, 15]
    jv = x[:, 25 * h:41 * h].reshape(n, h, 16).clone()
    w = jv[:, :, wh] * 20.0
    g = (40.0 / W.clamp(min=10.0)).view(n, 1, 1)
    Wv = W.clamp(min=10.0).view(n, 1, 1)
    if mode == 0:
        f = g.expand_as(w)
    else:
        f = 1.0 + (g - 1.0) * ((w.abs() / Wv - r0) / (r1 - r0)).clamp(0.0, 1.0)
    ws = w * f
    jv[:, :, wh] = ws / 20.0
    x2 = x.clone()
    x2[:, 25 * h:41 * h] = jv.reshape(n, -1)
    out = base(x2)
    if mode < 2:
        return out
    lim = lambda v: 14.0 * (1.0 - v / 45.0).clamp(0.05, 1.0)   # noqa: E731
    t = 5.0 * out[:, wh]
    wn = w[:, h - 1]
    if mode == 2:
        wsn = ws[:, h - 1]
        rho = 0.5 * (t - wsn) / lim(wsn)
        if k > 0.0:
            rho = rho.clamp(max=k)
        t2 = torch.where(rho > 0.0, wn + 2.0 * rho * lim(wn), t)
    else:
        t2 = torch.where(wn > 5.0, torch.minimum(t, wn + k * lim(wn) / 0.5), t)
    out2 = out.clone()
    out2[:, wh] = t2.clamp(-45.0, 45.0) / 5.0
    return out2


# ===== Objective D2 TrackBC (27 Nov, design review 144 / 145) =====
class TrackBCPPO(JointBCPPO):
    """PPO + BC in one loss (JointBCPPO) with a COMMAND-gated hold, read from the newest command frame of the actor
    observation (cx, cy, cw), at every action delay:
      zero command (all |c| < 0.05)                                  -> frozen parent (XT_Y_ANCHOR), weight XT_D2_WSTAND
      straight sprint (cx >= 5.5, |cy| < 0.05, |cw| < 0.1)           -> frozen parent, weight XT_D2_WSPRINT
      gentle turn (|cy| < 1e-3, 0 <= cx <= 4.5, |cw| >= 0.3)         -> XT_D2_TURN_JIT (a1e_919 TorchScript), weight XT_D2_WTURN
      free (weight 0): straight |cx| < 5.5 that is not zero, hard turns (cx >= 5.0, |cw| >= 0.3)
      everything else                                                -> frozen parent, weight XT_D2_WREST
    L_BC = sum_j w_j mse_j / max(1, number of rows with w_j > 0)   (design review 145: divide by the row count, not by sum w)."""

    def __init__(self, actor, critic, storage, **kw) -> None:
        super().__init__(actor, critic, storage, **kw)
        assert not self._s_mode and os.environ.get("XT_B_BCMASK", "0") != "1", "TrackBCPPO: inherited masks must be off"
        self._d2_path = os.environ["XT_D2_TURN_JIT"]
        self._d2_jit = None
        g = lambda k, d: float(os.environ.get(k, d))  # noqa: E731
        self._d2_w = {"stand": g("XT_D2_WSTAND", "1.0"), "sprint": g("XT_D2_WSPRINT", "1.0"),
                      "turn": g("XT_D2_WTURN", "0.1"), "rest": g("XT_D2_WREST", "0.01")}
        # Objective E1 (28 Nov): wheel request bound from the observation. XT_D2_E_WPROJ = alpha (0 = off): the wheel
        # action may ask at most alpha x the wheel's torque-speed line at the observed wheel speed (kd 0.5, scale 5,
        # line 14 N m / 45 rad/s), motoring faded out between XT_D2_E_WFADE and 39.8 rad/s. Applied (a) to the hold
        # targets and (b) as a hinge on the student's own mean on EVERY row, weight XT_D2_E_WPROJ_W (x lambda).
        self._e_alpha, self._e_fade = g("XT_D2_E_WPROJ", "0"), g("XT_D2_E_WFADE", "0")
        self._e_wproj_w = g("XT_D2_E_WPROJ_W", "1.0")
        # smoke 28 Nov: switched on at once the hinge moved the wheel means 0.8 action units in ONE update (KL 47, leg
        # outputs disturbed) -> the bound is RAMPED in over XT_D2_E_WRAMP actor updates (alpha 1.7 -> alpha, fade and
        # the 40 rad/s target cap fading in). design review 157: only rows commanded forward >= XT_D2_E_WPROJ_CX (stand, creep,
        # reverse, turning in place untouched); the sprint hold keeps the HIPS at XT_D2_WSPRINT_HIP.
        self._e_ramp, self._e_cxmin = max(g("XT_D2_E_WRAMP", "60"), 1.0), g("XT_D2_E_WPROJ_CX", "2.0")
        self._e_hipw = g("XT_D2_WSPRINT_HIP", str(self._d2_w["sprint"]))
        self._d2_wfree = g("XT_D2_WFREE", "0")
        self._d2_turn_parent = os.environ.get("XT_D2_TURN_PARENT", "0") == "1"
        ro = os.environ.get("XT_D2_E_ROFF", "")
        self._e_roff = tuple(float(v) for v in ro.split(",")) if ro else None
        assert self._e_roff is None or (len(self._e_roff) in (2, 4) and max(abs(v) for v in self._e_roff) <= 0.3), ro
        self._e_s0 = g("XT_D2_E_S0", "0")        # e3: ramp progress to start from when continuing a distilled student
        self._e_flat = os.environ.get("XT_D2_E_FLAT", "0") == "1"
        # s3c (29 Nov): with XT_D2_S3_ALL=1 the teacher labels every STRAIGHT row of the band (flat, rough, loaded);
        # only turning rows keep the parent. s3a / s3b showed the flat-only mask cannot be learnt: the actor does not
        # observe "flat, unloaded", so it settled at the row share (teacher rows 60 % of the band, copy 0.59).
        self._s3_all = os.environ.get("XT_D2_S3_ALL", "0") == "1"
        # m2a (29 Nov night, the team lead "Yes, two stages"; design review 190): with XT_D2_BAND_W >= 0 the rows of the band that are
        # NOT teacher rows (rough tile, payload, steering command) no longer take the parent at weight 1; they take
        # the TEACHER jit's own output at weight XT_D2_BAND_W (0 = free for PPO, so the contact termination on every
        # tile can act there). Needed when the hold target (p2) is not the policy the run starts from (m1).
        self._band_w = g("XT_D2_BAND_W", "-1")
        # m2a: |yaw command| below which a band row counts as straight (teacher row); launch rows, see _d2_target
        self._p_cw = g("XT_D2_P_CW", "0.1")
        self._launch_w = g("XT_D2_LAUNCH_W", "-1")
        self._launch_ws = g("XT_D2_LAUNCH_WS", "10")
        # e7: with XT_D2_E_FLAT_WHEEL=1 the wheel bound (label clamp + hinge) is also limited to flat, unloaded rows,
        # so on rough ground and under payload the target is the parent's own wheel command (limits there are
        # reported, not gated; the cap-only wrapper's battery showed the cap alone can cost obstacle cases).
        self._e_flat_wheel = os.environ.get("XT_D2_E_FLAT_WHEEL", "0") == "1"
        self._e_roff_straight = os.environ.get("XT_D2_E_ROFF_STRAIGHT", "0") == "1"
        # e4 (design review 160): the TEACHER label clamp may use its own bound (the exact wrapper, e.g. 0.90 / 38) while the
        # student hinge uses XT_D2_E_WPROJ / XT_D2_E_WFADE (e.g. 0.94 / 39). Defaults = the student's values.
        self._e_alpha_t = g("XT_D2_E_WPROJ_T", str(self._e_alpha))
        self._e_fade_t = g("XT_D2_E_WFADE_T", str(self._e_fade))
        self._e_last = (0.0, 0.0)
        # P1 (28 Nov, posture; the team lead "Yes, train"): XT_D2_P_JIT = a TEACHER TorchScript (tools/pwrap.py wrapper of
        # the start policy, e.g. ckpt/pkg_ps_em3w). Rows commanded forward > XT_D2_P_CX (default 5.0 = where the
        # wrapper's command gate opens) take the teacher's action as the label for all 16 outputs with weight
        # XT_D2_P_W, on every terrain / payload: the teacher is a function of the actor observation only (no
        # privileged flag, no conflicting labels) and passed the battery itself. The label is blended in from the
        # parent's target over XT_D2_P_RAMP actor updates (first-update jumps, see the wheel bound above).
        self._p_path = os.environ.get("XT_D2_P_JIT", "")
        self._p_jit = None
        self._p_cx, self._p_w = g("XT_D2_P_CX", "5.0"), g("XT_D2_P_W", "1.0")
        # p2 (mid / low speed posture teacher): the teacher rows are a command BAND, XT_D2_P_CX < cx < XT_D2_P_CXMAX
        self._p_cxmax = g("XT_D2_P_CXMAX", "1e9")
        self._p_ramp, self._p_diag = max(g("XT_D2_P_RAMP", "30"), 1.0), True
        if self._p_path:
            print(f"[INFO] TrackBCPPO: posture teacher {self._p_path} on rows {self._p_cx} < cx < {self._p_cxmax}, weight {self._p_w}, "
                  f"ramp {self._p_ramp}")
        print(f"[INFO] TrackBCPPO: lambda {self._jbc_lam} weights {self._d2_w} turn teacher {self._d2_path} "
              f"wheel bound alpha {self._e_alpha} fade {self._e_fade} weight {self._e_wproj_w} ramp {self._e_ramp} "
              f"cx >= {self._e_cxmin} sprint hip hold {self._e_hipw}")

    def _e_wheel_bounds(self, a, alpha0=None, fade0=None):
        """(lo, hi) [n, 4] bounds on the wheel ACTIONS from the newest observation frame (same law as tools/gov95.py),
        ramped in; rows commanded below XT_D2_E_WPROJ_CX are unbounded. alpha0 / fade0 override the student's
        XT_D2_E_WPROJ / XT_D2_E_WFADE (used for the TEACHER label clamp, design review 160)."""
        s = max(self._e_s0, min(max((self._updates_done - self._actor_freeze) / self._e_ramp, 0.0), 1.0))
        a_fin = self._e_alpha if alpha0 is None else alpha0
        fade = self._e_fade if fade0 is None else fade0
        alpha = a_fin + (1.7 - a_fin) * (1.0 - s)
        h = a.shape[-1] // ONE_STEP_WIDTH
        jv0 = h * 25 + 16 * (h - 1)      # joint_vel_rel block (terms 3 3 3 16 16 16 3: starts at 25), newest frame
        dq = a[:, jv0:jv0 + 16][:, list(WHEELS)] / 0.05
        wc = dq.clamp(-90.0, 90.0)
        hi = (14.0 * (1.0 - wc / 45.0)).clamp(max=14.0)
        lo = (14.0 * (-1.0 - wc / 45.0)).clamp(min=-14.0)
        anchor = torch.minimum(torch.maximum(torch.zeros_like(lo), lo), hi)
        hi = anchor + alpha * (hi - anchor)
        lo = anchor + alpha * (lo - anchor)
        if fade > 0.0:
            gf = 1.0 - s * (1.0 - ((39.8 - dq.abs()) / (39.8 - fade)).clamp(0.0, 1.0))
            hi = torch.where(dq >= 0.0, hi.clamp(min=0.0) * gf + hi.clamp(max=0.0), hi)
            lo = torch.where(dq < 0.0, lo.clamp(max=0.0) * gf + lo.clamp(min=0.0), lo)
        # smoke 4: the raw wheel actions sit ABOVE the 45 rad/s action clip (sprint rmse to the bound 1.2 action units),
        # so even alpha 1.7 pulled them down in one update (BC gradient 84 x PPO). Extra slack of 3 action units that
        # shrinks to 0 over the ramp: the bound comes down 0.05 units per update.
        slack = 3.0 * (1.0 - s)
        cap = (40.0 + 10.0 * (1.0 - s)) / 5.0 + slack            # explicit wheel target cap, -> 40 rad/s
        a_lo = ((lo / 0.5 + dq) / 5.0 - slack).clamp(min=-cap)
        a_hi = ((hi / 0.5 + dq) / 5.0 + slack).clamp(max=cap)
        off = (a[:, 3 * (h - 1)] < self._e_cxmin).unsqueeze(1)
        return torch.where(off, torch.full_like(a_lo, -1e6), a_lo), torch.where(off, torch.full_like(a_hi, 1e6), a_hi)

    def _d2_sets(self, a):
        h = a.shape[-1] // ONE_STEP_WIDTH
        cx, cy, cw = a[:, 3 * (h - 1)], a[:, 3 * (h - 1) + 1], a[:, 3 * (h - 1) + 2]
        straight = (cy.abs() < 0.05) & (cw.abs() < 0.1)
        stand = (cx.abs() < 0.05) & (cy.abs() < 0.05) & (cw.abs() < 0.05)      # design review 146: all three, not |wz| < 0.1
        sprint = straight & (cx >= 5.5)
        turn = (cy.abs() < 1e-3) & (cx >= 0.0) & (cx <= 4.5) & (cw.abs() >= 0.3)
        free = (straight & ~stand & ~sprint) | ((cx >= 5.0) & (cw.abs() >= 0.3))
        rest = ~(stand | sprint | turn | free)
        return {"stand": stand, "sprint": sprint, "turn": turn, "free": free, "rest": rest}

    def _d2_target(self, obs):
        """(weights [n], target means [n, 16], sets) for a batch of observations."""
        ref = self._ref()
        ref(obs, stochastic_output=True)
        tgt = ref.output_distribution_params[0].detach().clone()
        a = obs["actor"]
        sets = self._d2_sets(a)
        w = torch.zeros(a.shape[0], device=a.device)
        for k in ("rest", "turn", "sprint", "stand"):                # later entries take precedence
            w = torch.where(sets[k], torch.full_like(w, self._d2_w[k]), w)
        # e2 (28 Nov, design review 159: plain distillation of the wrapped parent): XT_D2_WFREE holds the BC-free rows to the
        # parent too (default 0 = free), XT_D2_TURN_PARENT=1 uses the parent instead of the a1e_919 turn teacher.
        w = torch.where(sets["free"] & ~sets["stand"] & ~sets["sprint"] & ~sets["turn"],
                        torch.full_like(w, self._d2_wfree), w)
        t = sets["turn"] & (not self._d2_turn_parent)
        if bool(t.any()):
            w8t = os.environ.get("XT_W8_TEACH", "")
            if os.environ.get("XT_W8_TURN", "0") == "1" and w8t and "xt_w8" in obs.keys():   # m28: W-aware turn labels
                if getattr(self, "_w8_base", None) is None:
                    self._w8_base = torch.jit.load(os.environ["XT_W8_BASE"], map_location=a.device)
                    self._w8_base.eval()
                md, r0, r1, kk = (float(v) for v in w8t.split(","))
                tgt[t] = _w8_teach(self._w8_base, a[t], obs["xt_w8"].reshape(-1)[t].to(a.dtype), int(md), r0, r1, kk).to(tgt.dtype)
            else:
                if self._d2_jit is None:
                    self._d2_jit = torch.jit.load(self._d2_path, map_location=a.device)
                    self._d2_jit.eval()
                tgt[t] = self._d2_jit(a[t]).to(tgt.dtype)
        m35_sets = {}
        if self._p_path:                             # P1: posture teacher labels on the sprint-command rows
            if self._p_jit is None:
                self._p_jit = torch.jit.load(self._p_path, map_location=a.device)
                self._p_jit.eval()
            hh = a.shape[-1] // ONE_STEP_WIDTH
            pm = (a[:, 3 * (hh - 1)] > self._p_cx) & (a[:, 3 * (hh - 1)] < self._p_cxmax)
            if self._p_diag and bool((~pm).any()):   # once: below its gate the teacher must BE the parent
                self._p_diag = False
                dd = (self._p_jit(a[~pm][:4096]).to(tgt.dtype) - tgt[~pm][:4096]).abs()
                print(f"[INFO] TrackBCPPO: teacher vs parent on rows below the gate: max |diff| {float(dd.max()):.5f}, "
                      f"99.9 % {float(torch.quantile(dd.flatten(), 0.999)):.5f} action units ({int((~pm).sum())} rows)")
            if self._e_flat:
                # speed plan stage 3 (29 Nov, design review 181): the teacher is a FLAT SPRINT teacher (as a wrapper it loses
                # obstacle cases). Its labels apply only on straight rows on a flat tile with no payload; every other
                # row of the high-command band keeps the parent as target, at weight 1.
                flat = obs["xt_flat"].reshape(-1).bool()
                m35_sets = {}
                if self._s3_all:
                    flat = torch.ones_like(flat)
                if os.environ.get("XT_W6_SLOPE_TEACH", "0") == "1":    # m26: climbing rows also get the teacher's labels
                    sin6 = float(os.environ.get("XT_D2_SLOPE_BC_SIN", "0.17"))
                    inc6 = -a[:, 6 * hh + 3 * (hh - 1)]
                    old6 = (inc6 > sin6) & (a[:, 3 * (hh - 1)] > 2.5)
                    if "xt_m35" in obs.keys():
                        # m35 (design review 254): climb = recorded slope column (unloaded, no push recovery) AND the least nose-up
                        # tilt over all stored frames (as VBias) above the gate; mild = admitted mild-rough tile, cmd > gate
                        c35 = obs["xt_m35"].reshape(-1).round().long()
                        incm = (-a[:, 6 * hh:9 * hh:3]).min(dim=1).values
                        climb35 = ((c35 & 1) > 0) & (incm > sin6) & (a[:, 3 * (hh - 1)] > 2.5)
                        mild35 = ((c35 & 2) > 0) & (a[:, 3 * (hh - 1)] > float(os.environ.get("XT_M35_MILD_CX", "3.0")))
                        m35_sets = {"m35_climb": climb35, "m35_mild": mild35, "m35_old_only": old6 & ~climb35,
                                    "m35_new_only": climb35 & ~old6}
                        flat = flat | climb35 | mild35
                    else:
                        flat = flat | old6
                if self._band_w >= 0.0:
                    if self._band_w > 0.0 and bool(pm.any()):
                        tgt[pm] = self._p_jit(a[pm]).to(tgt.dtype)
                    w = torch.where(pm, torch.full_like(w, self._band_w), w)
                else:
                    w = torch.where(pm, torch.ones_like(w), w)
                cy3, cw3 = a[:, 3 * (hh - 1) + 1], a[:, 3 * (hh - 1) + 2]
                sets = dict(sets)
                sets["pband"] = pm
                sets.update(m35_sets)
                pm = pm & flat & (cy3.abs() < 0.05) & (cw3.abs() < self._p_cw)
            if bool(pm.any()):
                sp = min(max((self._updates_done - self._actor_freeze + 1) / self._p_ramp, 0.0), 1.0)
                w8t = os.environ.get("XT_W8_TEACH", "")
                if w8t and "xt_w8" in obs.keys():           # m28: W-aware teacher with each row's recorded wheel limit
                    if getattr(self, "_w8_base", None) is None:
                        self._w8_base = torch.jit.load(os.environ["XT_W8_BASE"], map_location=a.device)
                        self._w8_base.eval()
                    md, r0, r1, kk = (float(v) for v in w8t.split(","))
                    tt = _w8_teach(self._w8_base, a[pm], obs["xt_w8"].reshape(-1)[pm].to(a.dtype), int(md), r0, r1, kk).to(tgt.dtype)
                else:
                    tt = self._p_jit(a[pm]).to(tgt.dtype)
                tgt[pm] = tgt[pm] + sp * (tt - tgt[pm])
                w = torch.where(pm, torch.full_like(w, self._p_w), w)
            m36w = os.environ.get("XT_M36_ROUGH_W", "")
            if m36w and "m35_mild" in m35_sets:
                v36 = [float(v) for v in m36w.split(",")]
                cx36 = v36[1] if len(v36) > 1 else 3.0
                sel36 = m35_sets["m35_mild"]
                if os.environ.get("XT_M36_REL", "") and "xt_m35" in obs.keys():   # released tiles only (bit 4)
                    sel36 = (obs["xt_m35"].reshape(-1).round().long() & 4) > 0
                r36 = pm & sel36 & (a[:, 3 * (hh - 1)] > cx36)
                w = torch.where(r36, w * v36[0], w)
                m35_sets["m36_rough"] = r36
            sets = dict(sets)
            sets["pteach"] = pm
            if "m36_rough" in m35_sets:
                sets["m36_rough"] = m35_sets["m36_rough"]
            if os.environ.get("XT_M16", "0") == "1":                # m16 (2 Dec): read-out of the rows held to the parent
                sets["m16_hold"] = ~pm
            if self._launch_w >= 0.0:
                # m2a: LAUNCH rows = commanded above the gate, straight, mean wheel speed (newest frame) still below
                # XT_D2_LAUNCH_WS rad/s, on any tile and with any load: the teacher jit (which carries the launch
                # correction) at its own weight XT_D2_LAUNCH_W, whatever the flat mask and the band weight say.
                jvl = hh * 25 + 16 * (hh - 1)
                wml = (a[:, jvl + 3] + a[:, jvl + 7] + a[:, jvl + 11] + a[:, jvl + 15]) / (4.0 * 0.05)
                c0l = 3 * (hh - 1)
                lm = ((a[:, c0l] > self._p_cx) & (a[:, c0l + 1].abs() < 0.05) & (a[:, c0l + 2].abs() < self._p_cw)
                      & (wml < self._launch_ws))
                if bool(lm.any()):
                    tgt[lm] = self._p_jit(a[lm]).to(tgt.dtype)
                    w = torch.where(lm, torch.full_like(w, self._launch_w), w)
                sets["plaunch"] = lm
        # Objective E1: rear-leg offsets of the wrapper search (tools/ws_w1 / w2: rear thigh back, rear knee more
        # bent, faded in with the forward command 5 -> 6 m/s as in tools/gov95.py) on the parent's hold targets,
        # ramped in with the wheel bound. XT_D2_E_ROFF = "dthigh,dcalf" in rad (thigh / calf action scale 0.25).
        if self._e_roff is not None:
            s = max(self._e_s0, min(max((self._updates_done - self._actor_freeze) / self._e_ramp, 0.0), 1.0))
            h = a.shape[-1] // ONE_STEP_WIDTH
            og = ((a[:, 3 * (h - 1)] - 5.0) / 1.0).clamp(0.0, 1.0) * (~t).to(tgt.dtype) * s
            if "xt_flat" in obs.keys():           # e5: trims only on flat tiles with an unloaded robot
                og = og * obs["xt_flat"].reshape(-1).to(tgt.dtype)
            if self._e_roff_straight:             # e8: trims only on straight commands (e6 @2000 lost yaw in sprint
                cy, cw = a[:, 3 * (h - 1) + 1], a[:, 3 * (h - 1) + 2]   # turns: 0.26 vs 0.32 rad/s at command 6, wz 0.5)
                og = og * ((cy.abs() < 0.05) & (cw.abs() < 0.1)).to(tgt.dtype)
            ro = self._e_roff                    # rear thigh, rear calf [, front thigh, front calf] (rad)
            cols = [(9, ro[0]), (13, ro[0]), (10, ro[1]), (14, ro[1])]
            if len(ro) == 4:
                cols += [(1, ro[2]), (5, ro[2]), (2, ro[3]), (6, ro[3])]
            for col, d in cols:
                tgt[:, col] = tgt[:, col] + og * (d / 0.25)
        hf32 = os.environ.get("XT_M32_HOLDFIX", "")
        if hf32 and "pteach" in sets:              # m32: straight held rows get the teacher's motor-rule / gap corrections
            v32 = [float(v) for v in hf32.split(",")]
            wa32, wt32, ta32, to32, rp32, cm32 = v32[:6]
            fa32 = v32[6] if len(v32) > 6 else 0.0     # m34: front-knee early-flexion trim amplitude (kfront.py, design review 253)
            s32 = min(max((self._updates_done - self._actor_freeze + 1) / max(rp32, 1.0), 0.0), 1.0)
            h32 = a.shape[-1] // ONE_STEP_WIDTH
            c032 = 3 * (h32 - 1)
            cx32, cy32, cw32 = a[:, c032], a[:, c032 + 1], a[:, c032 + 2]
            band32 = sets.get("pband", torch.ones_like(w, dtype=torch.bool))
            launch32 = sets.get("plaunch", torch.zeros_like(w, dtype=torch.bool))
            hold32 = (band32 & ~sets["pteach"] & ~launch32 & (cy32.abs() < 0.05) & (cw32.abs() < self._p_cw)
                      & (cx32 > cm32))
            jp32 = h32 * 9 + 16 * (h32 - 1)
            jv32 = h32 * 25 + 16 * (h32 - 1)
            g32 = hold32.to(tgt.dtype) * s32
            wn32 = a[:, jv32:jv32 + 16][:, list(WHEELS)] / 0.05
            hi32 = (wn32 + wa32 * 14.0 * (1.0 - wn32 / 45.0).clamp(0.0, 2.0) / 0.5) / 5.0
            tw32 = tgt[:, list(WHEELS)]
            capd32 = torch.where(wn32 > wt32, torch.minimum(tw32, hi32), tw32).clamp(-9.0, 9.0)
            tgt[:, list(WHEELS)] = tw32 + g32.unsqueeze(1) * (capd32 - tw32)
            trim_any = torch.zeros_like(hold32)
            for col in (10, 14):
                q32 = a[:, jp32 + col] - 1.37528
                dq32 = a[:, jv32 + col] / 0.05
                tr32 = ((-q32 - 1.45) / 0.20).clamp(0.0, 1.0) * ((-dq32 - 8.0) / 2.0).clamp(0.0, 1.0)
                tgt[:, col] = tgt[:, col] + g32 * ta32 * tr32 / 0.25
                trim_any = trim_any | (tr32 > 0.0)
            for col in (9, 13):
                tgt[:, col] = tgt[:, col] + g32 * to32 / 0.25
            if fa32 > 0.0:                         # front calves 2 / 6: delta_q = -A C((v-8)/2) C((q+0.08v+1.10)/0.24)
                for col in (2, 6):
                    qf32 = a[:, jp32 + col] - 1.44
                    vf32 = a[:, jv32 + col] / 0.05
                    gf32 = ((vf32 - 8.0) / 2.0).clamp(0.0, 1.0) * ((qf32 + 0.08 * vf32 + 1.10) / 0.24).clamp(0.0, 1.0)
                    tgt[:, col] = tgt[:, col] - g32 * fa32 * gf32 / 0.25
            sets = dict(sets)
            sets["m32_hold"] = hold32
            sets["m32_cap"] = hold32 & ((capd32 - tw32).abs() > 1e-6).any(dim=1)
            sets["m32_trim"] = hold32 & trim_any
        bcw = float(os.environ.get("XT_D2_SLOPE_BCW", "1.0"))
        if bcw != 1.0:                            # m18v: weaker copy pull on climbing rows, PPO decides more there
            hs = a.shape[-1] // ONE_STEP_WIDTH
            inc = -a[:, 6 * hs + 3 * (hs - 1)]
            climb = (inc > float(os.environ.get("XT_D2_SLOPE_BC_SIN", "0.17"))) & (a[:, 3 * (hs - 1)] > 2.5)
            w = torch.where(climb, w * bcw, w)
            sets = dict(sets)
            sets["slope_climb"] = climb
        if "xt_jit" in obs.keys():                 # m22: drifting-delay rows, weaker copy pull (PPO decides there)
            jm = obs["xt_jit"].reshape(-1) > 0.5
            w = torch.where(jm, w * float(os.environ.get("XT_B4_JIT_BCW", "0.1")), w)
            sets = dict(sets)
            sets["b4_jit"] = jm
        w = w * float(os.environ.get("XT_W5_BCW", "1.0"))   # m24: global copy-weight multiplier (objective 5 PPO arm)
        return w, tgt, sets

    def _bc_loss(self, batch, n):
        if self._updates_done < self._actor_freeze:
            return torch.zeros((), device=self.device)
        mu = self.actor.output_distribution_params[0][:n]
        with torch.no_grad():
            w, tgt, sets = self._d2_target(batch.observations[:n])
        ex = None
        if self._e_alpha > 0.0:
            with torch.no_grad():
                ao = batch.observations[:n]["actor"]
                lo, hi = self._e_wheel_bounds(ao)                                      # student hinge
                lo_t, hi_t = self._e_wheel_bounds(ao, self._e_alpha_t, self._e_fade_t)   # teacher label clamp
                ob = batch.observations[:n]
                if self._e_flat_wheel and "xt_flat" in ob.keys():   # e7: wheel bound only on flat, unloaded rows
                    nf = (ob["xt_flat"].reshape(-1) < 0.5).unsqueeze(1)
                    lo, hi = torch.where(nf, torch.full_like(lo, -1e6), lo), torch.where(nf, torch.full_like(hi, 1e6), hi)
                    lo_t = torch.where(nf, torch.full_like(lo_t, -1e6), lo_t)
                    hi_t = torch.where(nf, torch.full_like(hi_t, 1e6), hi_t)
                tgt[:, list(WHEELS)] = torch.maximum(torch.minimum(tgt[:, list(WHEELS)], hi_t), lo_t)
            mw = mu[:, list(WHEELS)]
            ex = (mw - hi).clamp(min=0.0) + (lo - mw).clamp(min=0.0)
        ex9 = None
        w9 = os.environ.get("XT_W9_WB", "")
        ob9 = batch.observations[:n]
        if w9 and "xt_w8" in ob9.keys():                # m29: wheel bound relative to the recorded wheel limit W
            v9 = [float(v) for v in w9.split(",")]
            al9, fr9, rp9, ww9 = v9[:4]
            wmin9 = v9[4] if len(v9) > 4 else 0.0        # m34 (4 Dec night): act only on rows with W >= wmin (m33's
            #   bound at W 28 starved the low-W stride: dash 36.5 s, no legs) - the rule's band is W 33-35
            s9 = min(max((self._updates_done - self._actor_freeze) / max(rp9, 1.0), 0.0), 1.0)
            alpha9 = 1.5 + (al9 - 1.5) * s9
            with torch.no_grad():
                a9 = ob9["actor"]
                h9 = a9.shape[-1] // ONE_STEP_WIDTH
                jv9 = h9 * 25 + 16 * (h9 - 1)
                wn9 = a9[:, jv9:jv9 + 16][:, list(WHEELS)] / 0.05
                W9 = ob9["xt_w8"].reshape(-1, 1).to(wn9.dtype)
                lim9 = 14.0 * (1.0 - wn9 / 45.0).clamp(0.05, 1.0)
                on9 = (wn9 > fr9 * W9) & (wn9 > 5.0) & (W9 >= wmin9)
                hi9 = torch.where(on9, (wn9 + alpha9 * lim9 / 0.5) / 5.0, torch.full_like(wn9, 1e6))
                if "m35_climb" in sets and "pteach" in sets and bool((sets["m35_climb"] & sets["pteach"]).any()):
                    cl5 = sets["m35_climb"] & sets["pteach"]
                    clip5 = (tgt[:, list(WHEELS)] - hi9).clamp(min=0.0)[cl5]
                    self._m35_w9 = (float((clip5 > 1e-4).any(dim=1).float().mean()), float(clip5.mean()))
                tgt[:, list(WHEELS)] = torch.minimum(tgt[:, list(WHEELS)], hi9)
            ex9 = (mu[:, list(WHEELS)] - hi9).clamp(min=0.0)
            self._w9_last = (float(on9.float().mean()), float(ex9.detach().mean()), alpha9)
        per = (mu - tgt).square().mean(dim=-1)
        bc = (w * per).sum() / (w > 0).float().sum().clamp_min(1.0)
        if ex9 is not None:
            bc = bc + ww9 * ex9.square().mean()
        if self._e_hipw != self._d2_w["sprint"]:                 # sprint rows: hips held at their own weight
            sp = sets["sprint"].float()
            hip = (mu - tgt)[:, [0, 4, 8, 12]].square().sum(dim=-1) / 16.0
            bc = bc + (self._e_hipw - self._d2_w["sprint"]) * (sp * hip).sum() / (w > 0).float().sum().clamp_min(1.0)
        if ex is not None:
            bc = bc + self._e_wproj_w * ex.square().mean()
            self._e_last = (float(ex.detach().mean()), float((ex.detach() > 1e-4).float().mean()))
        if self._jbc_first:
            self._jbc_first = False
            self._grad_diag(batch, n, bc)
        return bc

    def process_env_step(self, obs, rewards, dones, extras) -> None:
        if float(os.environ.get("XT_B4_JIT_FRAC", "0")) > 0.0:        # m22: record the drifting-delay flag
            st = self.storage
            if getattr(self, "_b4_buf", None) is None:
                self._b4_buf = torch.zeros(st.num_transitions_per_env, st.num_envs, dtype=torch.bool, device=self.device)
                self._b4_pending = None
            row = self._b4_buf[st.step]
            if self._b4_pending is None:
                row.zero_()
            else:
                row.copy_(self._b4_pending)
            m = extras.get("b4_jit_mask") if extras else None
            self._b4_pending = (None if m is None else
                                m.to(row.device).bool().view(-1) & ~dones.to(row.device).bool().view(-1))
        if os.environ.get("XT_W8", ""):                                # m28: record each transition's wheel limit W
            st8 = self.storage
            if getattr(self, "_w8_buf", None) is None:
                self._w8_buf = torch.full((st8.num_transitions_per_env, st8.num_envs), 40.0, device=self.device)
                self._w8_pending = None
            row8 = self._w8_buf[st8.step]
            if self._w8_pending is None:
                row8.fill_(40.0)
            else:
                row8.copy_(self._w8_pending)
            m8 = extras.get("w8_W") if extras else None
            self._w8_pending = None if m8 is None else m8.to(row8.device).float().view(-1).clone()
        if os.environ.get("XT_M35", "0") == "1":                       # m35: record each transition's terrain class
            st5 = self.storage
            if getattr(self, "_m35_buf", None) is None:
                self._m35_buf = torch.zeros(st5.num_transitions_per_env, st5.num_envs, dtype=torch.int8, device=self.device)
                self._m35_pending = None
            row5 = self._m35_buf[st5.step]
            if self._m35_pending is None:
                row5.zero_()
            else:
                row5.copy_(self._m35_pending)
            m5 = extras.get("m35_cls") if extras else None
            self._m35_pending = (None if m5 is None else
                                 (m5.to(row5.device).long().view(-1) * (~dones.to(row5.device).bool().view(-1)).long())
                                 .to(torch.int8))
        super().process_env_step(obs, rewards, dones, extras)

    def update(self) -> dict[str, float]:
        flat_on = self._e_flat and getattr(self, "_anchor_mask_buf", None) is not None
        if flat_on:                              # e5: per-transition "flat tile, unloaded" flag for _d2_target
            self.storage.observations["xt_flat"] = self._anchor_mask_buf.clone().float().unsqueeze(-1)
        jit_on = getattr(self, "_b4_buf", None) is not None
        if jit_on:
            self.storage.observations["xt_jit"] = self._b4_buf.clone().float().unsqueeze(-1)
        w8_on = getattr(self, "_w8_buf", None) is not None
        if w8_on:
            self.storage.observations["xt_w8"] = self._w8_buf.clone().unsqueeze(-1)
        m35_on = getattr(self, "_m35_buf", None) is not None
        if m35_on:
            self.storage.observations["xt_m35"] = self._m35_buf.clone().float().unsqueeze(-1)
        assert not (self._p_path and self._e_flat) or flat_on, "stage 3: the flat mask is missing (XT_D2_E_FLAT=1 needs the recorder)"
        out = super().update()
        if flat_on:
            out["e_flat_frac"] = float(self._anchor_mask_buf.float().mean())
        dev = torch.device(self.device)
        with torch.no_grad(), torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):   # design review 146
            obs_all = self.storage.observations.flatten(0, 1)
            m = obs_all.batch_size[0]
            ids = torch.randperm(m, device=self.device)[:32768]
            o = obs_all[ids]
            w, tgt, sets = self._d2_target(o)
            self.actor(o, stochastic_output=True)
            d = self.actor.output_distribution_params[0] - tgt
            for k, s in sets.items():
                out[f"d2_frac_{k}"] = float(s.float().mean())
                if bool(s.any()):
                    out[f"d2_rmse_{k}_legs"] = float(d[s][:, list(LEGS)].square().mean().sqrt())
                    out[f"d2_rmse_{k}_wheels"] = float(d[s][:, list(WHEELS)].square().mean().sqrt())
            out["d2_bc_rows"] = float((w > 0).float().mean())
            if "pteach" in sets and bool(sets["pteach"].any()):
                # s3b (29 Nov, design review 185): HOW MUCH of the teacher's correction has the student copied? On the teacher
                # rows: copy = <student - parent, label - parent> / |label - parent|^2 on the rear knees (1 = all of
                # it) and on the front knees; and the rear-knee label error split by the rear thigh speed (the fold
                # switches at -2 rad/s: error only near the switch = the switch is the problem, error everywhere =
                # the objective is).
                pm2 = sets["pteach"]
                ref2 = self._ref()
                ref2(o, stochastic_output=True)
                par = ref2.output_distribution_params[0].detach()
                stu = d + tgt
                for nm2, cols in (("rear_knee", [10, 14]), ("front_knee", [2, 6]), ("rear_thigh", [9, 13])):
                    dt2, ds2 = (tgt - par)[pm2][:, cols], (stu - par)[pm2][:, cols]
                    den = float((dt2 * dt2).sum())
                    if den > 1e-8:
                        out[f"s3_copy_{nm2}"] = float((ds2 * dt2).sum()) / den
                hh2 = o["actor"].shape[-1] // ONE_STEP_WIDTH
                jv2 = hh2 * 25 + 16 * (hh2 - 1)
                vth = o["actor"][pm2][:, [jv2 + 9, jv2 + 13]] / 0.05
                er2 = (stu - tgt)[pm2][:, [10, 14]]
                for nm2, m2 in (("fast", vth < -3.0), ("mid", (vth >= -3.0) & (vth <= -1.0)), ("slow", vth > -1.0)):
                    if bool(m2.any()):
                        out[f"s3_rk_rmse_{nm2}"] = float(er2[m2].square().mean().sqrt())
                # m3 (30 Nov): the teacher slows the command it shows the policy while the trunk is shaken (pwrap cq=L:C).
                # How often is a teacher row "shaken" in training (Q = largest |roll rate| + |pitch rate| over the
                # stored frames >= XT_M2_SHAKE_L), and how well does the student copy those rows against the quiet ones?
                m3l = float(os.environ.get("XT_M2_SHAKE_L", "0"))
                if m3l > 0.0:
                    av3 = o["actor"][pm2][:, 3 * hh2:6 * hh2] / 0.25
                    q3 = torch.amax(av3[:, 0::3].abs() + av3[:, 1::3].abs(), dim=1)
                    sh3 = q3 >= m3l
                    e3 = (stu - tgt)[pm2][:, list(LEGS)]
                    out["m3_shake_frac"] = float(sh3.float().mean())
                    out["m3_q_p50"] = float(torch.quantile(q3[:20000], 0.5))
                    out["m3_q_p95"] = float(torch.quantile(q3[:20000], 0.95))
                    if bool(sh3.any()):
                        out["m3_rmse_shake_legs"] = float(e3[sh3].square().mean().sqrt())
                        out["m3_label_shift_shake"] = float((tgt - par)[pm2][sh3][:, list(LEGS)].square().mean().sqrt())
                    if bool((~sh3).any()):
                        out["m3_rmse_quiet_legs"] = float(e3[~sh3].square().mean().sqrt())
                # s3c: the same copy fraction on the straight band rows that are NOT teacher rows (rough tile or
                # payload; label = parent). About the same value as on the teacher rows = the actor cannot tell the
                # two kinds of row apart; near 0 = it can.
                if "pband" in sets and self._p_jit is not None:
                    ca2 = o["actor"]
                    off2 = sets["pband"] & ~pm2 & (ca2[:, 3 * (hh2 - 1) + 1].abs() < 0.05) & (ca2[:, 3 * (hh2 - 1) + 2].abs() < 0.1)
                    out["s3_frac_off"] = float(off2.float().mean())
                    if bool(off2.any()):
                        dt3 = (self._p_jit(ca2[off2]).to(par.dtype) - par[off2])[:, [10, 14]]
                        ds3 = (stu - par)[off2][:, [10, 14]]
                        den3 = float((dt3 * dt3).sum())
                        if den3 > 1e-8:
                            out["s3_copy_rear_knee_off"] = float((ds3 * dt3).sum()) / den3
            if self._e_alpha > 0.0:
                out["e_wheel_excess_action"], out["e_wheel_over_bound_frac"] = self._e_last
        if m35_on:
            b5 = self._m35_buf.long()
            out["m35_buf_slope"] = float(((b5 & 1) > 0).float().mean())
            out["m35_buf_mild"] = float(((b5 & 2) > 0).float().mean())
            if getattr(self, "_m35_w9", None) is not None:
                out["m35_w9_climb_clip_frac"], out["m35_w9_climb_clip_mag"] = self._m35_w9
            if "xt_m35" in self.storage.observations.keys():
                del self.storage.observations["xt_m35"]
        if flat_on and "xt_flat" in self.storage.observations.keys():     # kept until after the diagnostics above
            del self.storage.observations["xt_flat"]
        if w8_on:
            out["w8_buf_mean"] = float(self._w8_buf.mean())
            if getattr(self, "_w9_last", None) is not None:
                out["w9_on_frac"], out["w9_excess"], out["w9_alpha"] = self._w9_last
            out["w8_buf_min"] = float(self._w8_buf.min())
            if "xt_w8" in self.storage.observations.keys():
                del self.storage.observations["xt_w8"]
        if jit_on:
            out["b4_jit_frac"] = float(self._b4_buf.float().mean())
            if "xt_jit" in self.storage.observations.keys():
                del self.storage.observations["xt_jit"]
        return out
# ===== end Objective D2 TrackBC =====
