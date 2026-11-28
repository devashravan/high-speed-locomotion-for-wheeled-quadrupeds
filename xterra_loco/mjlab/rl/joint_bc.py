"""Joint PPO + BC (26 Nov, ChatGPT Round 92, Arm21Y): one loss, one backward, one optimizer step per minibatch,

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
        # Arm21S1 sprint mode (ChatGPT Round 97): PPO only on extras["sprint_mask"] samples (recorded per transition by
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
        # Arm21S2 (ChatGPT Round 98): XT_STD sets the (frozen) action std once, after the checkpoint load, before the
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
        loss_dict = super().update()
        if self._s_mode and "xt_bc" in self.storage.observations.keys():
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
