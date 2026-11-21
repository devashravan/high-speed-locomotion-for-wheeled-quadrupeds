"""MoePPO with a speed-supervised gate, a one-shot expert copy and a mirror
loss.

Why (model_25699 / model_27198, SprintTrotStableRelax / SprintTrotStraight):

* The gate is a coin toss. Its margin |p1 - p0| is 0.001-0.011 for every
  state, the mean policy runs expert 0 on 98-100 % of steps (256 envs, flat and
  rough, 0.5-5 m/s), while on stochastic rollouts expert 1 takes 40-70 %: the
  sampled last action in the observation tips the argmax. 29-43 % of the rollout
  changes expert within one update; those states have KL 9-18 (0.013 for the
  rest) and a ratio ~ 0, so the clipped surrogate gives them no gradient.
* A straight command turns left (+0.106 rad/s at 3 m/s) and drifts (-0.17 m/s
  at 5 m/s), in the training env and in sim2sim, and the hips sit lopsided.

Three additions, all in the loss / at load (network, observations, actions and
the exported policy are unchanged):

1. ``upcycle_from`` (one-shot): on loading a checkpoint that has no
   ``moe_route_state`` (i.e. one from a stage before this algorithm), expert
   ``upcycle_from`` is copied into every other expert and the Adam moments of
   the copies and of the gate are dropped. A route flip then changes no action,
   so the gate can be moved without action jumps (Komatsuzaki et al.,
   arXiv:2212.05055; the deployed policy IS that expert).
2. Routing supervision by MEASURED forward speed (HANDOFF, arXiv:2606.06493;
   CoRe-MoE, arXiv:2606.04718 route by a speed label):

       y       = sigmoid((|v_x| - route_v0) / route_width)
       L_route = lambda(t) * BCE(p_high(s), y)

   ``v_x`` is the true body velocity from the actor's ``estimator_target_group``
   (in every minibatch); ``lambda`` goes ``route_coef_start`` ->
   ``route_coef_end`` on a cosine over ``route_anneal_iters`` updates, then
   stays. The label does not depend on the action noise, so the gate learns to
   ignore it. The gate reads the velocity estimate and the command, so the
   split is learnable by the blind actor; the label is used in the loss only.
3. ``symmetry_coef`` > 0: the mirror loss of Yu, Turk & Liu (arXiv:1801.08093),

       L_sym = symmetry_coef * mean_s || mu(s) - M_a mu(M_s s) ||^2

   with the left/right maps of ``velocity_estimator.mirror_maps`` (checked
   against the robot model in tests/test_moe_route.py). Mirrored samples in
   the PPO batch (Mittal et al., arXiv:2403.04359) were tried first: on
   model_25699 their probability ratio is ~ 0 (the policy is already lopsided
   by ~0.5 action units on the hips against a 0.25 std), so the clipped
   surrogate passes them no gradient (logged mirrored surrogate 0.29 =
   0.8 E|A-|); the mirror loss has a gradient at any distance.

4. ``tie_until_fast_share`` (from scratch): the high-speed side gets no samples
   until the speed curriculum reaches it, so a fresh run's second expert would
   take over the first fast states with its random init. Until this share of a
   batch moves faster than ``route_v0 - route_width``, expert ``upcycle_from``
   is copied into the others after every update (their Adam moments dropped),
   i.e. 1. done at the moment the fast regime appears; then never again
   (``moe/tied`` 1 -> 0, saved with the route state).

Logged as ``Loss/moe/route_*`` and ``Loss/moe/sym_loss`` (mean squared mirror
mismatch of the action mean, in action units).
"""

from __future__ import annotations

import math

import torch

from .moe_ppo import MoePPO
from .velocity_estimator import mirror_maps

_STATE_KEY = "moe_route_state"


def route_label(vx: torch.Tensor, v0: float, width: float) -> torch.Tensor:
    """Soft target for the high-speed expert: ``sigmoid((|vx| - v0) / width)``."""
    return torch.sigmoid((vx.abs() - v0) / width)


def route_coef(it: int, start: float, end: float, anneal_iters: int) -> float:
    """Cosine from ``start`` (update 0) to ``end`` (``anneal_iters``), then ``end``."""
    if anneal_iters <= 0 or it >= anneal_iters:
        return float(end)
    return float(end + 0.5 * (start - end) * (1.0 + math.cos(math.pi * it / anneal_iters)))


class MoeRoutePPO(MoePPO):
    def __init__(
        self,
        actor,
        critic,
        storage,
        route_v0: float = 3.8,
        route_width: float = 0.2,
        route_coef_start: float = 0.5,
        route_coef_end: float = 0.05,
        route_anneal_iters: int = 1500,
        route_high_expert: int = 1,
        upcycle_from: int | None = 0,
        symmetry_coef: float = 0.0,
        tie_until_fast_share: float | None = None,
        **kwargs,
    ) -> None:
        super().__init__(actor, critic, storage, **kwargs)
        a = self._raw_actor
        if a.num_experts != 2:
            raise ValueError("MoeRoutePPO supervises a 2-expert gate")
        if a.estimator is None:
            raise ValueError("MoeRoutePPO needs the actor's estimator target group (true body velocity)")
        if route_high_expert not in (0, 1):
            raise ValueError("route_high_expert must be 0 or 1")
        if upcycle_from is not None and upcycle_from not in (0, 1):
            raise ValueError("upcycle_from must be 0, 1 or None")
        if tie_until_fast_share is not None and (upcycle_from is None or not 0.0 < tie_until_fast_share < 1.0):
            raise ValueError("tie_until_fast_share needs upcycle_from and must be in (0, 1)")
        if route_width <= 0 or min(route_coef_start, route_coef_end, symmetry_coef) < 0:
            raise ValueError("route_width must be > 0; coefficients must be >= 0")
        self.route_v0, self.route_width = float(route_v0), float(route_width)
        self.route_coef_start, self.route_coef_end = float(route_coef_start), float(route_coef_end)
        self.route_anneal_iters = int(route_anneal_iters)
        self.route_high_expert = int(route_high_expert)
        self.upcycle_from = None if upcycle_from is None else int(upcycle_from)
        self.symmetry_coef = float(symmetry_coef)
        self._route_iter = 0
        self.tie_until_fast_share = tie_until_fast_share
        self._tied = tie_until_fast_share is not None
        self._acc: dict[str, float] = {}
        if self.symmetry_coef > 0.0:
            oi, os_, ai, as_ = mirror_maps(a.obs_dim)
            self._m_obs_idx, self._m_obs_sgn = oi.to(self.device), os_.to(self.device)
            self._m_act_idx, self._m_act_sgn = ai.to(self.device), as_.to(self.device)

    # ------------------------------------------------------------- update
    def update(self) -> dict[str, float]:
        self._acc = {}
        self._fast, self._seen = 0.0, 0
        out = super().update()
        self._route_iter += 1
        if self._tied:
            if self._seen and self._fast / self._seen >= self.tie_until_fast_share:
                self._tied = False
                print(f"[INFO] MoeRoutePPO: fast share {self._fast / self._seen:.4f} >= "
                      f"{self.tie_until_fast_share}; experts untied at update {self._route_iter}")
            else:
                self._copy_experts(reset_gate=False)
        if self.tie_until_fast_share is not None:
            out["moe/tied"] = float(self._tied)
        return out

    def _add(self, key: str, value: float) -> None:
        self._acc[key] = self._acc.get(key, 0.0) + float(value)

    def _extra_actor_loss(self, batch) -> torch.Tensor | None:
        a = self._raw_actor
        obs = batch.observations
        coef = route_coef(self._route_iter, self.route_coef_start, self.route_coef_end, self.route_anneal_iters)
        # 2. Routing supervision (gate only).
        with torch.set_grad_enabled(coef > 0.0):
            p_hi = a.gate_probs(obs)[:, self.route_high_expert].clamp(1e-6, 1.0 - 1e-6)
        vx = obs[a.estimator_target_group][:, 0]
        y = route_label(vx, self.route_v0, self.route_width)
        bce = -(y * torch.log(p_hi) + (1.0 - y) * torch.log(1.0 - p_hi)).mean()
        with torch.no_grad():
            hi, lo = y > 0.9, y < 0.1
            self._add("route_loss", bce)
            self._add("route_acc", ((p_hi > 0.5) == (y > 0.5)).float().mean())
            self._add("route_p_high_fast", p_hi[hi].mean() if hi.any() else 0.0)
            self._add("route_p_high_slow", p_hi[lo].mean() if lo.any() else 0.0)
            self._add("route_fast_share", hi.float().mean())
            self._fast += float((vx.abs() > self.route_v0 - self.route_width).float().sum())
            self._seen += vx.numel()
        loss = coef * bce if coef > 0.0 else None
        # 3. Mirror loss on the mean action (actor only). ``output_mean`` is this
        # minibatch's mean from the PPO pass; the mirrored pass comes last.
        if self.symmetry_coef > 0.0:
            mu = self.actor.output_mean
            obs_m = obs.clone(recurse=False)
            for g in a.obs_groups:
                obs_m[g] = obs[g].index_select(-1, self._m_obs_idx) * self._m_obs_sgn
            self.actor(obs_m, masks=batch.masks, hidden_state=batch.hidden_states[0], stochastic_output=True)
            mu_m = self.actor.output_mean.index_select(-1, self._m_act_idx) * self._m_act_sgn
            sym = torch.square(mu - mu_m).mean()
            self._add("sym_loss", sym.detach())
            loss = self.symmetry_coef * sym if loss is None else loss + self.symmetry_coef * sym
        return loss

    def _extra_logs(self, num_updates: int) -> dict[str, float]:
        log = {f"moe/{k}": v / max(num_updates, 1) for k, v in self._acc.items()}
        log["moe/route_coef"] = route_coef(
            self._route_iter, self.route_coef_start, self.route_coef_end, self.route_anneal_iters
        )
        return log

    # ---------------------------------------------------------- checkpoint
    def save(self) -> dict:
        saved = super().save()
        saved[_STATE_KEY] = {"iter": self._route_iter}
        if self.tie_until_fast_share is not None:
            saved[_STATE_KEY]["tied"] = self._tied
        return saved

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        resume = super().load(loaded_dict, load_cfg, strict)
        state = loaded_dict.get(_STATE_KEY)
        if state is not None:
            self._route_iter = int(state.get("iter", 0))
            self._tied = self._tied and bool(state.get("tied", False))
        elif self.upcycle_from is not None:
            self._upcycle()
        return resume

    @torch.no_grad()
    def _copy_experts(self, reset_gate: bool) -> None:
        """Copy expert ``upcycle_from`` into the others; fresh Adam moments for
        the copies (and the gate)."""
        head = self._raw_actor.mlp
        src = head.experts[self.upcycle_from]
        fresh = list(head.gate.parameters()) if reset_gate else []
        for i, expert in enumerate(head.experts):
            if i != self.upcycle_from:
                expert.load_state_dict(src.state_dict())
                fresh += list(expert.parameters())
        for p in fresh:
            self.optimizer.state.pop(p, None)

    @torch.no_grad()
    def _upcycle(self) -> None:
        """Copy expert ``upcycle_from`` into the others; fresh Adam moments for
        the copies and the gate."""
        self._copy_experts(reset_gate=True)
        self._route_iter = 0
        print(f"[INFO] MoeRoutePPO: checkpoint has no {_STATE_KEY!r}; copied expert {self.upcycle_from} "
              f"into the other expert(s) and reset their and the gate's optimizer state")
