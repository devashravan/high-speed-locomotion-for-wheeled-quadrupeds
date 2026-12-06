"""Phase7: single-stage adaptive policy (no teacher), PPO + CaT.

Replaces Phase4-6's teacher -> DAgger student -> fine-tune chain with one PPO
run on the DEPLOYED (blind) policy from the first iteration, so the policy
that is submitted is the one that experienced every fall in training.

Model, :class:`AdaptiveModel` (same policy path as Phase4-6's ``StudentModel``,
so Phase 6b students warm-start it)::

    history (24 frames, commands removed) --TCN--> z_hat (32) --+--> MLP head --> 16 actions
    newest 6 frames ------------------------------------------- +
    newest 6 frames --MLP--> v_hat (3, detached) ---------------+
                                  z_hat --decoder--> e_hat  (training only)

Training signals for the history encoder:

1. PPO, through the head (z_hat is not detached), as in the student fine-tune.
2. **Extrinsics regression (RMA, Kumar et al. 2021; "concurrent estimation", Ji
   et al. 2022):** ``e_hat = decoder(z_hat)`` regresses the ``extrinsics`` obs
   group (payload/COM/inertia, wheel friction, push wrench, wheel contacts,
   terrain height scan), normalised by running mean/std. RMA's environment
   factor encoder is replaced by this supervised target, so no teacher and no
   second phase are needed, and z_hat is pushed to carry the information a
   privileged teacher would have had.
3. The velocity estimator (Phase2 IROS-2025 estimator, kept).

The critic is asymmetric (it reads the privileged ``critic`` group: true
velocity, height scan, contact forces, terrain patches).

Algorithm, :class:`AdaptivePPO` = EstimatorPPO (+ symmetry) + extrinsics pass +
**CaT** (Constraints as Terminations, Chane-Sane et al. 2024): the env writes a
per-step constraint-violation probability ``delta`` to ``env._xt_cat_delta``
(``mdp/phase7_rewards.cat_constraints``), and the return uses it as a soft
termination::

    next_not_terminal = (1 - done) * (1 - delta)

so a step that breaks a safety rule loses (part of) all future reward, a
much stronger signal than a penalty PPO can trade against speed, while the
env is not reset (the speed exam and terrain curriculum are unaffected).
``Phase7Runner`` wires ``env._xt_cat_delta`` into the algorithm.

Deployment: unchanged contract. ``as_jit`` exports exactly the StudentModel
path (flat 60 x 24 actor vector in, 16 actions out); the decoder is not exported.
"""

from __future__ import annotations

import os
from typing import Callable

import torch
import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.algorithms import PPO
from rsl_rl.modules import MLP

from xterra_loco.mjlab.rl.arch.phase_models.estimator import EstimatorPPO
from xterra_loco.mjlab.rl.arch.phase_models.teacher_student import StudentModel


class AdaptiveModel(StudentModel):
    """``StudentModel`` + an extrinsics decoder on its history latent."""

    decoder_prefix = "extrinsics_decoder."

    def __init__(self, obs: TensorDict, obs_groups, obs_set, output_dim, *,
                 extrinsics_group: str = "extrinsics",
                 decoder_hidden_dims: tuple[int, ...] | list[int] = (128,),
                 decoder_activation: str = "elu",
                 **kwargs) -> None:
        super().__init__(obs, obs_groups, obs_set, output_dim, **kwargs)
        if extrinsics_group not in obs.keys():
            raise KeyError(f"AdaptiveModel: obs group {extrinsics_group!r} is not produced by the env")
        self.extrinsics_group = extrinsics_group
        tgt_dim = int(obs[extrinsics_group].shape[-1])
        self.extrinsics_decoder = MLP(self.latent_dim, tgt_dim, decoder_hidden_dims, decoder_activation)
        # Running target statistics: the targets mix kg, N, friction and metres.
        self.register_buffer("ext_mean", torch.zeros(tgt_dim))
        self.register_buffer("ext_var", torch.ones(tgt_dim))
        self.register_buffer("ext_count", torch.zeros(()))
        self.init_from_teacher.fill_(1.0)   # nothing to copy from: there is no teacher

    @torch.no_grad()
    def _update_ext_stats(self, t: torch.Tensor) -> None:
        t = t.reshape(-1, t.shape[-1])
        n = float(t.shape[0])
        if n == 0:
            return
        b_mean, b_var = t.mean(0), t.var(0, unbiased=False)
        c = float(self.ext_count)
        tot = c + n
        delta = b_mean - self.ext_mean
        self.ext_mean += delta * (n / tot)
        self.ext_var.copy_((self.ext_var * c + b_var * n + delta.square() * c * n / tot) / tot)
        self.ext_count.fill_(min(tot, 1.0e8))

    def extrinsics_loss(self, obs: TensorDict, update_stats: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        """(loss, per-dim normalised MSE)."""
        target = obs[self.extrinsics_group]
        if update_stats:
            self._update_ext_stats(target)
        std = self.ext_var.clamp(min=1e-4).sqrt()
        t_n = ((target - self.ext_mean) / std).clamp(-10.0, 10.0)
        pred = self.extrinsics_decoder(self.latent(obs))
        per_dim = (pred - t_n).square().reshape(-1, t_n.shape[-1]).mean(0)
        return per_dim.mean(), per_dim.detach()

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        # A Phase4-6 StudentModel donor has no decoder / target statistics: keep this
        # model's fresh ones so the strict load still checks everything else.
        sd = dict(state_dict)
        own = self.state_dict()
        added = [k for k in own if (k.startswith(self.decoder_prefix) or k.startswith("ext_")) and k not in sd]
        for k in added:
            sd[k] = own[k].detach().clone()
        if added:
            print(f"[INFO] AdaptiveModel: donor has no extrinsics decoder; {len(added)} tensors start fresh")
        return super().load_state_dict(sd, strict=strict, assign=assign)


class AdaptivePPO(EstimatorPPO):
    """EstimatorPPO (+ symmetry) + extrinsics regression + CaT soft terminations."""

    def __init__(self, actor, critic, storage, *,
                 extrinsics_coef: float = 1.0,
                 extrinsics_learning_rate: float = 5.0e-4,
                 extrinsics_epochs: int = 1,
                 cat_enabled: bool = True,
                 **kwargs) -> None:
        super().__init__(actor, critic, storage, **kwargs)
        model = self._raw_actor
        if not isinstance(model, AdaptiveModel):
            raise TypeError("AdaptivePPO trains an AdaptiveModel actor")
        self.extrinsics_coef = float(extrinsics_coef)
        self.extrinsics_epochs = max(1, int(extrinsics_epochs))
        params = list(model.history_encoder.parameters()) + list(model.extrinsics_decoder.parameters())
        self.extrinsics_optimizer = torch.optim.Adam(params, lr=extrinsics_learning_rate)
        self.cat_enabled = bool(cat_enabled)
        # XT7_AUX_AFTER=0 restores the old order (supervised passes before PPO), for A/B only.
        self.aux_after_ppo = os.environ.get("XT7_AUX_AFTER", "1") != "0"
        # Set by Phase7Runner: returns the env's current per-env delta, or None.
        self.cat_source: Callable[[], torch.Tensor | None] | None = None
        self._cat: torch.Tensor | None = None
        self._cat_hits = 0

    # ------------------------------------------------------------------ CaT
    def _cat_buffer(self) -> torch.Tensor:
        if self._cat is None:
            st = self.storage
            self._cat = torch.zeros(st.num_transitions_per_env, st.num_envs, 1, device=self.device)
        return self._cat

    def process_env_step(self, obs, rewards, dones, extras) -> None:
        step = int(self.storage.step)
        if self.cat_enabled:
            buf = self._cat_buffer()
            delta = self.cat_source() if self.cat_source is not None else None
            if delta is None:
                buf[step].zero_()
            else:
                buf[step].copy_(delta.to(self.device, torch.float32).view(-1, 1))
                self._cat_hits += 1
        super().process_env_step(obs, rewards, dones, extras)

    def compute_returns(self, obs: TensorDict) -> None:
        if not self.cat_enabled or self._cat is None:
            return super().compute_returns(obs)
        # rsl_rl 5.4 PPO.compute_returns with a soft "done": (1 - done) * (1 - delta).
        st = self.storage
        critic_hidden_state = self.critic.get_hidden_state()
        last_values = self.critic(obs).detach()
        self.critic.reset(hidden_state=critic_hidden_state)
        advantage = 0
        cat = self._cat
        for step in reversed(range(st.num_transitions_per_env)):
            next_values = last_values if step == st.num_transitions_per_env - 1 else st.values[step + 1]
            next_is_not_terminal = (1.0 - st.dones[step].float()) * (1.0 - cat[step])
            delta = st.rewards[step] + next_is_not_terminal * self.gamma * next_values - st.values[step]
            advantage = delta + next_is_not_terminal * self.gamma * self.lam * advantage
            st.returns[step] = advantage + st.values[step]
        st.advantages = st.returns - st.values
        if not self.normalize_advantage_per_mini_batch:
            st.advantages = (st.advantages - st.advantages.mean()) / (st.advantages.std() + 1e-8)

    # ------------------------------------------------------------ extrinsics
    def _extrinsics_pass(self) -> tuple[float, torch.Tensor | None]:
        if self.extrinsics_coef <= 0.0:
            return 0.0, None
        model = self._raw_actor
        params = list(model.history_encoder.parameters()) + list(model.extrinsics_decoder.parameters())
        total, n, per_dim = 0.0, 0, None
        for batch in self.storage.mini_batch_generator(self.num_mini_batches, self.extrinsics_epochs):
            loss, pd = model.extrinsics_loss(batch.observations)
            self.extrinsics_optimizer.zero_grad()
            (self.extrinsics_coef * loss).backward()
            nn.utils.clip_grad_norm_(params, self.max_grad_norm)
            self.extrinsics_optimizer.step()
            total += loss.item()
            per_dim = pd if per_dim is None else per_dim + pd
            n += 1
        return total / max(n, 1), (per_dim / max(n, 1)) if per_dim is not None else None

    def update(self) -> dict[str, float]:
        """PPO FIRST, then the supervised passes, on the same rollout.

        EstimatorPPO / DistillPPO ran their supervised passes BEFORE PPO. Those
        passes change the actor (v_hat and z feed the head), so PPO's ratio and
        KL were measured against a policy that no longer collected the data.
        Running them after PPO keeps both exact; the next rollout is collected
        with the updated networks anyway. (Measured effect on the KL is small:
        the first minibatch KL is 0 either way.)
        """
        cat_mean = float(self._cat.mean()) if (self.cat_enabled and self._cat is not None) else 0.0
        cat_frac = float((self._cat > 0.0).float().mean()) if (self.cat_enabled and self._cat is not None) else 0.0
        if self.aux_after_ppo:
            clear = self.storage.clear
            self.storage.clear = lambda: None          # keep the rollout for the supervised passes
            try:
                loss_dict = PPO.update(self)
            finally:
                self.storage.clear = clear
            est_loss = self._estimator_pass()
            ext_loss, per_dim = self._extrinsics_pass()
            self.storage.clear()
            loss_dict["estimator"] = est_loss
            self._advance_ff()
            if self._ff_ramp:
                loss_dict["wheel_ff_alpha"] = self._raw_actor.ff_alpha
        else:                                          # legacy order (A/B only)
            ext_loss, per_dim = self._extrinsics_pass()
            loss_dict = super().update()               # estimator pass + PPO + wheel ff ramp
        loss_dict["extrinsics"] = ext_loss
        if per_dim is not None:
            loss_dict["extrinsics_worst_dim"] = float(per_dim.max())
        loss_dict["cat/delta_mean"] = cat_mean
        loss_dict["cat/violation_frac"] = cat_frac
        if self.cat_enabled and self._cat_hits == 0:
            loss_dict["cat/no_source"] = 1.0
        self._cat_hits = 0
        return loss_dict

    def save(self) -> dict:
        saved = super().save()
        saved["extrinsics_optimizer_state_dict"] = self.extrinsics_optimizer.state_dict()
        return saved

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        resume = super().load(loaded_dict, load_cfg, strict)
        want_opt = load_cfg is None or load_cfg.get("optimizer")
        if resume and want_opt and "extrinsics_optimizer_state_dict" in loaded_dict:
            self.extrinsics_optimizer.load_state_dict(loaded_dict["extrinsics_optimizer_state_dict"])
        if not resume and self._ff_ramp:
            # EstimatorPPO.load restarts the wheel feed-forward blend at 0 on a warm
            # start. A donor trained with the blend at 1 then loses its nominal wheel
            # speed and collapses for ~500 updates (measured: a 3-iteration warm-started
            # run fell at 0.4 m in sim2sim). Keep the donor's blend.
            alpha = (loaded_dict.get("actor_state_dict") or {}).get("wheel_ff_alpha")
            if alpha is not None:
                self._raw_actor.set_ff_alpha(float(alpha))
                self._ff_updates = int(round(float(alpha) * self._ff_ramp))
                print(f"[INFO] AdaptivePPO: wheel feed-forward blend kept at the donor's {float(alpha):.2f}")
        return resume
