"""PPO for the MoE actor (He et al. 2026, Eq. 6-8).

``update()`` is rsl-rl 5.4.0's ``PPO.update`` (rsl-rl-lib==5.4.0 is pinned)
with one addition per minibatch:

    loss = L_clip + c1 L_value - c2 H + c_moe * L_aux        (Eq. 7)

``L_aux`` (Eq. 8, ``moe.moe_aux_loss``) is computed on the minibatch-mean gate
probabilities of the minibatch's own observations. It depends on the gate's
parameters only, so it never reaches the experts or the critic. The stock
optimizer already holds every actor parameter (gate + experts), and the stock
per-model gradient clip covers them.

Routing diagnostics are logged as ``Loss/moe/*`` (no grad, once per update):
expert routing frequency and mean gate probability, routing entropy, mean
per-sample gate entropy, dead experts, the fraction of the rollout whose
expert changed during this update ("rerouted": a re-routed state's mean jumps
to another expert, which inflates the PPO ratio), per-expert mean |action|
(legs / wheels), and routing per commanded-speed band and per terrain column.

With a velocity estimator in the actor (``MoeActor(estimator_hidden_dims=...)``)
it is trained by a supervised MSE pass with its own Adam, as in
``velocity_estimator_ppo.VelocityEstimatorPPO``, but AFTER the PPO epochs (the
rollout's v_hat is then exactly the one PPO re-evaluates, so the first
minibatch's ratio is 1). The PPO loss never reaches it (v_hat is detached).

With ``kl_on_kept_routes`` the adaptive learning rate is stepped on the KL of
the minibatch states that kept their rollout expert. A re-routed state's mean
is another expert's output, so its KL measures the switch, not the update
size; averaged in, it holds the KL above 2 x desired_kl and the LR at its 1e-5
floor. ``Loss/moe/kl_all`` (stock) and ``moe/kl_kept`` are both logged, with
``moe/kept_frac``. The PPO loss itself is unchanged (all samples, clipped).

With ``project_std`` the actor's std parameter is clamped into its
``std_range`` after every optimizer step. The distribution clamps the std in
its forward pass, and a clamp passes no gradient for a parameter outside its
range: a std parameter above the cap (the wheel dims at 1.02-1.04 since the
sprint stage set a 0.5 cap) is frozen there, and the policy can never lower
that noise. Projected onto the range, it sits at most at the cap, where the
gradient flows (``clamp`` is inclusive). ``wheel_std_max`` projects the
wheel dims (``wheel_action_ids``) onto a lower cap of their own, below the
distribution's ``std_range`` max, so the forward clamp never binds there and
they keep their gradient. ``leg_std_max`` does the same for the other dims.

Mean-action envs (``set_mean_action_envs``, wired by the runner when the speed
curriculum keeps an exam group): those envs act with the policy mean instead
of a sample, so the speed exam judges the policy that is deployed, not its
exploration noise. Their transitions get a zero advantage after
normalisation, so they add nothing to the surrogate loss (the behaviour policy
was not the stochastic one); value, entropy and estimator losses keep them.

``moe_gate_entropy_coef`` (0 = off) adds ``c_ent * mean_s H(g(s))``, the
per-state gate entropy (:func:`gate_entropy_loss`). ``L_aux`` asks only that
experts be used equally ON AVERAGE, which a gate saying 50/50 for every state
already satisfies: in SprintTrotExam the mean per-state gate entropy sat at
0.691 of a 0.693 maximum, 22-35 % of the rollout changed expert within one
update, and those states' KL was ~11.7 against 0.013 for the rest. With both
terms the minimum is a confident gate (H = 0) with balanced use (L_aux at
-ln N); a collapse onto one expert is not a minimum (L_aux is higher there).
Top-1 routing reads only the argmax, so sharpening a gate does not change any
state's action until its argmax would have flipped anyway.

Unsupported here (raises): recurrent actor/critic, RND, symmetry.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence

import torch
import torch.nn as nn

from rsl_rl.algorithms import PPO

from .moe import MoeActor, moe_aux_loss


_ROLLOUT_EXPERT_KEY = "_moe_rollout_expert"


def all_reduce_grads(params: Iterable[nn.Parameter], world_size: int) -> None:
    """Average the gradients of ``params`` over the ranks of the default process
    group (multi-GPU training), as rsl-rl's ``PPO.reduce_parameters`` does for
    the PPO step. Every rank must hold gradients for the same parameters."""
    params = [p for p in params if p.grad is not None]
    if not params:
        return
    flat = torch.cat([p.grad.view(-1) for p in params])
    torch.distributed.all_reduce(flat, op=torch.distributed.ReduceOp.SUM)
    flat /= world_size
    offset = 0
    for p in params:
        n = p.numel()
        p.grad.copy_(flat[offset : offset + n].view_as(p.grad))
        offset += n


def gate_entropy_loss(probs: torch.Tensor) -> torch.Tensor:
    """Mean per-state gate entropy ``-sum_i g_i ln g_i`` of ``probs`` [B, N];
    0 for a one-hot gate, ``ln N`` for a uniform one."""
    return -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1).mean()


class MoePPO(PPO):
    actor: MoeActor

    def __init__(
        self,
        actor: MoeActor,
        critic,
        storage,
        moe_aux_coef: float = 0.01,
        moe_dead_frac: float = 0.01,
        wheel_action_ids: tuple[int, ...] = (),
        speed_band_edges: tuple[float, ...] = (),
        estimator_learning_rate: float = 1.0e-3,
        phase_learning_rate: float = 1.0e-3,
        kl_on_kept_routes: bool = False,
        project_std: bool = False,
        wheel_std_max: float | None = None,
        leg_std_max: float | None = None,
        moe_gate_entropy_coef: float = 0.0,
        **kwargs,
    ) -> None:
        super().__init__(actor, critic, storage, **kwargs)
        if not isinstance(self._raw_actor, MoeActor):
            raise TypeError("MoePPO needs a MoeActor (actor.class_name)")
        if self.actor.is_recurrent or self.critic.is_recurrent:
            raise ValueError("MoePPO does not support recurrent models")
        if self.rnd is not None or self.symmetry is not None:
            raise ValueError("MoePPO does not support RND or symmetry")
        if moe_aux_coef < 0:
            raise ValueError("moe_aux_coef must be >= 0")
        self.moe_aux_coef = float(moe_aux_coef)
        if moe_gate_entropy_coef < 0:
            raise ValueError("moe_gate_entropy_coef must be >= 0")
        self.moe_gate_entropy_coef = float(moe_gate_entropy_coef)
        self.moe_dead_frac = float(moe_dead_frac)
        self.wheel_action_ids = tuple(int(i) for i in wheel_action_ids)
        self.speed_band_edges = tuple(float(e) for e in speed_band_edges)
        self.kl_on_kept_routes = bool(kl_on_kept_routes)
        self.project_std = bool(project_std)
        if self.project_std:
            dist = self._raw_actor.distribution
            if getattr(dist, "std_type", None) != "scalar":
                raise ValueError("project_std needs a scalar-std Gaussian distribution")
        self.wheel_std_max = None if wheel_std_max is None else float(wheel_std_max)
        if self.wheel_std_max is not None and not (self.project_std and self.wheel_action_ids):
            raise ValueError("wheel_std_max needs project_std and wheel_action_ids")
        self.leg_std_max = None if leg_std_max is None else float(leg_std_max)
        if self.leg_std_max is not None and not (self.project_std and self.wheel_action_ids):
            raise ValueError("leg_std_max needs project_std and wheel_action_ids")
        self._mean_action_envs: Callable[[], torch.Tensor | None] | None = None
        self._terrain_columns: Callable[[], torch.Tensor] | None = None
        self._terrain_names: list[str] = []
        est = self._raw_actor.estimator
        self.estimator_optimizer = (
            torch.optim.Adam(est.parameters(), lr=estimator_learning_rate) if est is not None else None
        )
        ph = getattr(self._raw_actor, "phase_estimator", None)
        self.phase_optimizer = (
            torch.optim.Adam(ph.parameters(), lr=phase_learning_rate) if ph is not None else None
        )

    def set_terrain_columns(self, get_columns: Callable[[], torch.Tensor], names: Sequence[str]) -> None:
        """Log routing per terrain column: ``get_columns()`` -> column id [num_envs]
        (set by the runner for curriculum terrains; one column per sub-terrain)."""
        self._terrain_columns = get_columns
        self._terrain_names = list(names)

    def set_mean_action_envs(self, get_mask: Callable[[], torch.Tensor | None]) -> None:
        """``get_mask()`` -> bool [num_envs] of envs that act with the policy mean
        (None while no mask exists yet)."""
        self._mean_action_envs = get_mask

    def _mean_mask(self) -> torch.Tensor | None:
        if self._mean_action_envs is None:
            return None
        m = self._mean_action_envs()
        if m is None or not bool(m.any()):
            return None
        if self.normalize_advantage_per_mini_batch:
            raise ValueError("mean-action envs need whole-batch advantage normalisation")
        return m

    # -------------------------------------------------------------- rollout
    def act(self, obs):
        actions = super().act(obs)
        m = self._mean_mask()
        if m is None:
            return actions
        actions = torch.where(m.unsqueeze(-1), self.actor.output_mean.detach(), actions)
        self.transition.actions = actions
        self.transition.actions_log_prob = self.actor.get_output_log_prob(actions).detach()
        return actions

    def compute_returns(self, obs) -> None:
        super().compute_returns(obs)
        m = self._mean_mask()
        if m is not None:
            self.storage.advantages[:, m] = 0.0

    # ------------------------------------------------------------- update
    def update(self) -> dict[str, float]:  # noqa: C901
        before = self._routing_stats()
        if self.kl_on_kept_routes:
            # The rollout's expert per sample rides along in the minibatches
            # (indexed with the observations); removed before the next rollout.
            obs = self.storage.observations
            obs[_ROLLOUT_EXPERT_KEY] = before["selected"].view(*obs.batch_size)

        mean_value_loss = 0.0
        mean_surrogate_loss = 0.0
        mean_entropy = 0.0
        mean_aux_loss = 0.0
        mean_gate_entropy = 0.0
        mean_kl_all = mean_kl_kept = mean_kept = 0.0

        generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        for batch in generator:
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    batch.advantages = (batch.advantages - batch.advantages.mean()) / (batch.advantages.std() + 1e-8)  # type: ignore

            # Stock PPO: recompute log-probs / entropy under the current params.
            self.actor(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[0], stochastic_output=True)
            actions_log_prob = self.actor.get_output_log_prob(batch.actions)  # type: ignore
            values = self.critic(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[1])
            distribution_params = tuple(self.actor.output_distribution_params)
            entropy = self.actor.output_entropy

            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = self.actor.get_kl_divergence(batch.old_distribution_params, distribution_params)  # type: ignore
                    kl_mean = torch.mean(kl)
                    mean_kl_all += kl_mean.item()
                    if self.kl_on_kept_routes:
                        # A state whose expert changed gets a different mean
                        # outright (top-1), so its KL measures the gate's switch,
                        # not the step size; on all samples it pins the LR at its
                        # floor. Step the LR on the states that kept their expert.
                        kept = self._raw_actor.selected_expert(batch.observations) == batch.observations[_ROLLOUT_EXPERT_KEY]
                        mean_kept += kept.float().mean().item()
                        if kept.any():
                            kl_mean = kl[kept].mean()
                        mean_kl_kept += kl_mean.item()
                    if self.is_multi_gpu:
                        torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                        kl_mean /= self.gpu_world_size
                    if self.gpu_global_rank == 0:
                        if kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                    if self.is_multi_gpu:
                        lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                        torch.distributed.broadcast(lr_tensor, src=0)
                        self.learning_rate = lr_tensor.item()
                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = self.learning_rate

            ratio = torch.exp(actions_log_prob - torch.squeeze(batch.old_actions_log_prob))  # type: ignore
            surrogate = -torch.squeeze(batch.advantages) * ratio  # type: ignore
            surrogate_clipped = -torch.squeeze(batch.advantages) * torch.clamp(  # type: ignore
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            if self.use_clipped_value_loss:
                value_clipped = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
                value_losses = (values - batch.returns).pow(2)
                value_losses_clipped = (value_clipped - batch.returns).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (batch.returns - values).pow(2).mean()

            loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy.mean()

            # Eq. 7-8: load balancing on this minibatch's mean gate probabilities
            # (still computed for the log when c_moe = 0, without a graph), plus
            # the optional per-state gate entropy (``moe_gate_entropy_coef``).
            with torch.set_grad_enabled(self.moe_aux_coef > 0.0 or self.moe_gate_entropy_coef > 0.0):
                probs = self._raw_actor.gate_probs(batch.observations)
                aux_loss = moe_aux_loss(probs.mean(dim=0))
                gate_entropy = gate_entropy_loss(probs)
            if self.moe_aux_coef > 0.0:
                loss = loss + self.moe_aux_coef * aux_loss
            if self.moe_gate_entropy_coef > 0.0:
                loss = loss + self.moe_gate_entropy_coef * gate_entropy
            # Subclass terms on this minibatch (``moe_route_ppo.MoeRoutePPO``).
            # Last use of the actor before the step: it may re-run the actor.
            extra = self._extra_actor_loss(batch)
            if extra is not None:
                loss = loss + extra

            self.optimizer.zero_grad()
            loss.backward()
            if self.is_multi_gpu:
                self.reduce_parameters()
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            self.optimizer.step()
            if self.project_std:
                self._project_std()

            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy.mean().item()
            mean_aux_loss += aux_loss.item()
            mean_gate_entropy += gate_entropy.item()

        num_updates = self.num_learning_epochs * self.num_mini_batches
        est_loss = self._update_estimator()
        phase_loss = self._update_phase()
        rerouted = (before["selected"] != self._rollout_selected()).float().mean().item()
        if self.kl_on_kept_routes:
            del self.storage.observations[_ROLLOUT_EXPERT_KEY]
        self.storage.clear()

        loss_dict = {
            "value": mean_value_loss / num_updates,
            "surrogate": mean_surrogate_loss / num_updates,
            "entropy": mean_entropy / num_updates,
            "moe/aux": mean_aux_loss / num_updates,
            "moe/rerouted_frac": rerouted,
        }
        if self.moe_gate_entropy_coef > 0.0:
            loss_dict["moe/gate_entropy_loss"] = mean_gate_entropy / num_updates
        if est_loss is not None:
            loss_dict["estimator"] = est_loss
        if phase_loss is not None:
            loss_dict.update(phase_loss)
        if self.desired_kl is not None and self.schedule == "adaptive":
            loss_dict["moe/kl_all"] = mean_kl_all / num_updates
            if self.kl_on_kept_routes:
                loss_dict["moe/kl_kept"] = mean_kl_kept / num_updates
                loss_dict["moe/kept_frac"] = mean_kept / num_updates
        loss_dict.update(before["log"])
        loss_dict.update(self._extra_logs(num_updates))
        return loss_dict

    def _extra_actor_loss(self, batch) -> torch.Tensor | None:
        """Extra loss on a PPO minibatch, added before the optimizer step (None = none)."""
        return None

    def _extra_logs(self, num_updates: int) -> dict[str, float]:
        """Extra ``Loss/*`` entries for this update (called once, after the epochs)."""
        return {}

    @torch.no_grad()
    def _project_std(self) -> None:
        """Clamp the std parameter into ``std_range``, the wheel dims into
        ``wheel_std_max`` and the leg dims into ``leg_std_max`` (see the module docstring)."""
        dist = self._raw_actor.distribution
        dist.std_param.clamp_(dist.std_range[0], dist.std_range[1])
        if self.wheel_std_max is not None:
            ids = list(self.wheel_action_ids)
            dist.std_param[ids] = dist.std_param[ids].clamp(max=self.wheel_std_max)
        if self.leg_std_max is not None:
            legs = [i for i in range(dist.std_param.shape[-1]) if i not in self.wheel_action_ids]
            dist.std_param[legs] = dist.std_param[legs].clamp(max=self.leg_std_max)

    def _update_estimator(self) -> float | None:
        """Supervised velocity-estimator pass over the rollout (its own Adam)."""
        if self.estimator_optimizer is None:
            return None
        est = self._raw_actor
        total, n = 0.0, 0
        for batch in self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs):
            loss = est.estimator_loss(batch.observations)
            self.estimator_optimizer.zero_grad()
            loss.backward()
            if self.is_multi_gpu:
                all_reduce_grads(est.estimator.parameters(), self.gpu_world_size)
            nn.utils.clip_grad_norm_(est.estimator.parameters(), self.max_grad_norm)
            self.estimator_optimizer.step()
            total += loss.item()
            n += 1
        return total / max(n, 1)

    def _update_phase(self) -> dict[str, float] | None:
        """Supervised gait-phase-estimator pass over the rollout (its own Adam).

        Logs the loss and, on the last minibatch, the contact accuracy (estimate
        thresholded at 0.5) and the mean absolute error of the time since
        touchdown, in target units (a fraction of ``mdp.gait_phase_target``'s
        ``tau_max``).
        """
        if self.phase_optimizer is None:
            return None
        a = self._raw_actor
        total, n = 0.0, 0
        acc = tau_err = 0.0
        for batch in self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs):
            loss = a.phase_loss(batch.observations)
            self.phase_optimizer.zero_grad()
            loss.backward()
            if self.is_multi_gpu:
                all_reduce_grads(a.phase_estimator.parameters(), self.gpu_world_size)
            nn.utils.clip_grad_norm_(a.phase_estimator.parameters(), self.max_grad_norm)
            self.phase_optimizer.step()
            total += loss.item()
            n += 1
        with torch.no_grad():
            obs = batch.observations
            x = torch.cat([obs[g] for g in a.obs_groups], dim=-1)
            est, tgt = a.estimate_phase(x), obs[a.phase_target_group]
            acc = ((est[:, :4] > 0.5) == (tgt[:, :4] > 0.5)).float().mean().item()
            tau_err = (est[:, 4:] - tgt[:, 4:]).abs().mean().item()
        return {"phase/loss": total / max(n, 1), "phase/contact_acc": acc, "phase/tau_abs_err": tau_err}

    # ---------------------------------------------------------- checkpoint
    def save(self) -> dict:
        saved = super().save()
        if self.estimator_optimizer is not None:
            saved["estimator_optimizer_state_dict"] = self.estimator_optimizer.state_dict()
        if self.phase_optimizer is not None:
            saved["phase_optimizer_state_dict"] = self.phase_optimizer.state_dict()
        return saved

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        resume = super().load(loaded_dict, load_cfg, strict)
        want_opt = load_cfg is None or load_cfg.get("optimizer")
        if self.estimator_optimizer is not None and want_opt and "estimator_optimizer_state_dict" in loaded_dict:
            self.estimator_optimizer.load_state_dict(loaded_dict["estimator_optimizer_state_dict"])
        # A checkpoint from before the phase estimator has no state for it: Adam starts fresh.
        if self.phase_optimizer is not None and want_opt and "phase_optimizer_state_dict" in loaded_dict:
            self.phase_optimizer.load_state_dict(loaded_dict["phase_optimizer_state_dict"])
        return resume

    # ---------------------------------------------------------- diagnostics
    _CHUNK = 16384  # rollout samples per no-grad forward (bounds diagnostic memory)

    def _rollout_chunks(self):
        obs = self.storage.observations.flatten(0, 1)
        for i in range(0, obs.batch_size[0], self._CHUNK):
            yield obs[i : i + self._CHUNK]

    @torch.no_grad()
    def _rollout_selected(self) -> torch.Tensor:
        """Argmax expert [T*N] of every rollout sample under the current gate."""
        return torch.cat([torch.argmax(self._raw_actor.gate_probs(o), dim=-1) for o in self._rollout_chunks()])

    @torch.no_grad()
    def _routing_stats(self) -> dict:
        parts = [self._raw_actor.routing_summary(o) for o in self._rollout_chunks()]
        s = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
        sel = s["selected"]
        n = self._raw_actor.num_experts
        probs = s["probs"]
        frac = torch.stack([(sel == i).float().mean() for i in range(n)])
        log: dict[str, float] = {}
        for i in range(n):
            log[f"moe/route_frac_{i}"] = frac[i].item()
            log[f"moe/gate_mean_{i}"] = probs[:, i].mean().item()
        log["moe/route_entropy"] = float(-(frac * torch.log(frac.clamp_min(1e-12))).sum().item())
        log["moe/gate_entropy"] = float(-(probs * torch.log(probs.clamp_min(1e-12))).sum(-1).mean().item())
        log["moe/dead_experts"] = float((frac < self.moe_dead_frac).sum().item())

        # Per-expert mean |action mean| over the samples routed to it.
        means = s["expert_means"]  # [B, N, A]
        wheel = torch.zeros(means.shape[-1], dtype=torch.bool, device=means.device)
        if self.wheel_action_ids:
            wheel[list(self.wheel_action_ids)] = True
        for i in range(n):
            mi = means[sel == i, i].abs()
            log[f"moe/act_leg_abs_{i}"] = mi[:, ~wheel].mean().item() if mi.shape[0] else 0.0
            if wheel.any():
                log[f"moe/act_wheel_abs_{i}"] = mi[:, wheel].mean().item() if mi.shape[0] else 0.0

        # Expert gap: mean |E_i - E_j| over expert pairs and action dims, per
        # sample (legs / wheels). How distinct the experts' outputs are on the
        # same states; it falling toward 0 means the experts merged.
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        gap = torch.stack([(means[:, i] - means[:, j]).abs() for i, j in pairs]).mean(0)  # [B, A]
        gap_leg = gap[:, ~wheel].mean(-1)
        gap_wheel = gap[:, wheel].mean(-1) if wheel.any() else None
        log["moe/expert_gap_leg"] = gap_leg.mean().item()
        if gap_wheel is not None:
            log["moe/expert_gap_wheel"] = gap_wheel.mean().item()

        # Routing per commanded forward-speed band (|vx_cmd| read from the obs).
        idx = self._raw_actor.speed_obs_index
        if idx is not None and self.speed_band_edges:
            vx = s["raw_obs"][:, idx].abs()
            band = torch.bucketize(vx, torch.tensor(self.speed_band_edges, device=vx.device))
            for b in range(len(self.speed_band_edges) + 1):
                mb = band == b
                cnt = mb.float().sum()
                log[f"moe/band{b}_share"] = (cnt / band.numel()).item()
                for i in range(n):
                    log[f"moe/band{b}_route_frac_{i}"] = (((sel == i) & mb).float().sum() / cnt.clamp_min(1.0)).item()
                    log[f"moe/band{b}_gate_mean_{i}"] = probs[mb, i].mean().item() if mb.any() else 0.0
                log[f"moe/band{b}_expert_gap_leg"] = gap_leg[mb].mean().item() if mb.any() else 0.0
                if gap_wheel is not None:
                    log[f"moe/band{b}_expert_gap_wheel"] = gap_wheel[mb].mean().item() if mb.any() else 0.0

        # Routing per terrain column. Rollout samples are [T, num_envs] flattened
        # step-major, so sample j belongs to env j % num_envs.
        if self._terrain_columns is not None:
            cols = self._terrain_columns().to(sel.device)
            col = cols.repeat(sel.shape[0] // cols.shape[0])
            for c, name in enumerate(self._terrain_names):
                mc = col == c
                cnt = mc.float().sum()
                log[f"moe/terrain_{name}_share"] = (cnt / col.numel()).item()
                for i in range(n):
                    log[f"moe/terrain_{name}_route_frac_{i}"] = (((sel == i) & mc).float().sum() / cnt.clamp_min(1.0)).item()
        return {"selected": sel, "log": log}
