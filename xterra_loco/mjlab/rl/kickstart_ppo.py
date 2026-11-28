"""MoE PPO kickstarted by two teachers: A10 on flat sprints, the student's own start elsewhere.

On top of :class:`.moe_std_schedule_ppo.MoeStdSchedulePPO` (route + mirror + staged std caps, every term
unchanged). The PPO actor loss gets two behaviour-cloning terms on the policy mean (DISTIL_PROGRESS.md §4):

    L = L_parent + lambda_A(k) * L_A + lambda_B(k) * L_B
    L_k = sum_i w_k,i * sum_j W_j (mu_ij - a_k,ij)^2 / max(sum_i w_k,i, 1)

* ``a_A``: the sprint teacher, a TorchScript policy (teammates' split-VPIES A10 ``model_200_jit.pt``) on the
  ``teacher_obs_group`` (the actor's 7 terms at A10's 50-frame history, noise-free), wheel dims clamped to
  +-``teacher_wheel_clip`` (8 = 40 rad/s: §3.1 reading 2).
* ``a_B``: retention, the student's own policy when this algorithm first loaded it (a frozen copy, kept in the
  checkpoint under ``kickstart_state``), so a resume keeps the same anchor (Wolczyk et al. 2024: fine-tuning
  forgets the states it stops visiting; a behaviour-cloning anchor on the old policy keeps them).
* ``w_A``: 1 on samples whose ``route_obs_group`` (:func:`...mdp.observations.distill_route`) says
  "A10's region": teacher terrain, no stack episode, payload <= ``a_max_payload_kg``, actuator lag <=
  ``a_max_lag_steps``, forward command >= ``a_min_vx`` and |vy|, |wz| <= ``a_max_vy`` / ``a_max_wz``
  (thresholds from the A10 sweep, §3.2). ``w_B = 1 - w_A``.
* ``W_j``: ``bc_action_weights`` (1 / label variance per action dim, §3.3), so ``L_A`` is the normalised MSE of
  §3.3 and its log (``distil/agree_A``) reads on the same scale (0.013 on the held-out dash with H12).
* Labels are student-driven (the student acts; the teachers label its states: DAgger, Ross et al. 2011;
  kickstarting, Schmitt et al. 2018), so the student learns to recover from its own mistakes.

Weights (``k`` = updates done by this algorithm, saved, so a resume continues the schedule):
``lambda_A`` linear ``a_coef_start`` -> ``a_coef_end`` over ``a_anneal_iters``, times a linear warm-up 0 -> 1 over
``a_warmup_iters`` (the server smoke, DISTIL_PROGRESS.md §5.3: switched on at full weight, the A10 term moved the
policy so far per update (KL 0.41-0.58 against csw_sprint's 0.014) that the adaptive LR fell to its 1e-5 floor);
``lambda_B`` holds
``b_coef_start`` for ``b_hold_iters``, then linear to ``b_coef_end`` at ``b_anneal_iters`` (a floor, not 0).

``mu`` is read BEFORE the parent's loss: the mirror loss re-runs the actor on mirrored observations, which
overwrites ``actor.output_mean`` (moe_route_ppo.py).

Options added after the P4 sweep (DISTIL_PROGRESS.md §7; every default keeps P4's behaviour):

* ``bc_reduction``: ``"active"`` (P4) divides each term by its own active-sample count, so with A10's region at
  4.8 % of the batch each A sample pulled ~10x harder on the shared weights than each retention sample;
  ``"batch"`` divides both by the batch size, so ``lambda_A / lambda_B`` is the per-sample ratio and each term's
  total pull scales with its share of the data.
* ``teacher_action_weights`` / ``retention_action_weights``: per-dimension multipliers on ``bc_action_weights``
  for one term only (e.g. leave A10's wheel speeds, and so the yaw response, to PPO; loosen the retention anchor
  on the hips so a posture reward can move them).
* ``label_bounds_obs_group``: an observation group of ``[lo..., hi...]`` raw-action bounds
  (:func:`...mdp.observations.label_torque_bounds`); both teachers' labels are clamped into it, so neither asks
  for more than the bound's torque margin.
"""

from __future__ import annotations

import copy

import torch

from .moe_std_schedule_ppo import MoeStdSchedulePPO

_STATE_KEY = "kickstart_state"
ROUTE = {"on_terrain": 0, "stack": 1, "payload_kg": 2, "lag": 3, "vx": 4, "vy": 5, "wz": 6}


def linear(k: float, start: float, end: float, k0: float, k1: float) -> float:
    """``start`` until ``k0``, linear to ``end`` at ``k1``, then ``end``."""
    if k <= k0:
        return float(start)
    if k >= k1:
        return float(end)
    return float(start + (end - start) * (k - k0) / (k1 - k0))


class KickstartPPO(MoeStdSchedulePPO):
    def __init__(
        self,
        actor,
        critic,
        storage,
        teacher_path: str | None = None,
        teacher_obs_group: str = "teacher_a10",
        teacher_wheel_clip: float | None = 8.0,
        route_obs_group: str = "distill_route",
        bc_action_weights: tuple[float, ...] = (),
        a_coef_start: float = 0.5,
        a_coef_end: float = 0.1,
        a_anneal_iters: int = 1500,
        a_warmup_iters: int = 0,
        b_coef_start: float = 1.0,
        b_coef_end: float = 0.1,
        b_hold_iters: int = 300,
        b_anneal_iters: int = 1500,
        a_min_vx: float = 4.5,
        a_max_vy: float = 0.3,
        a_max_wz: float = 0.3,
        a_max_payload_kg: float = 10.0,
        a_max_lag_steps: int = 4,
        bc_reduction: str = "active",
        teacher_action_weights: tuple[float, ...] = (),
        retention_action_weights: tuple[float, ...] = (),
        label_bounds_obs_group: str | None = None,
        restart_on_load: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(actor, critic, storage, **kwargs)
        n_act = self._raw_actor.distribution.std_param.shape[-1]
        w = torch.ones(n_act) if not bc_action_weights else torch.as_tensor(bc_action_weights, dtype=torch.float32)
        if w.shape != (n_act,) or bool((w < 0).any()):
            raise ValueError(f"bc_action_weights needs {n_act} non-negative values")
        if min(a_coef_start, a_coef_end, b_coef_start, b_coef_end) < 0:
            raise ValueError("kickstart coefficients must be >= 0")
        if a_warmup_iters < 0:
            raise ValueError("a_warmup_iters must be >= 0")
        if not 0 <= b_hold_iters <= b_anneal_iters:
            raise ValueError("need 0 <= b_hold_iters <= b_anneal_iters")
        self.bc_w = w.to(self.device)
        if bc_reduction not in ("active", "batch"):
            raise ValueError(f"bc_reduction must be 'active' or 'batch', got {bc_reduction!r}")
        self.bc_reduction = bc_reduction

        def _mult(v: tuple[float, ...], name: str) -> torch.Tensor:
            m = torch.ones(n_act) if not v else torch.as_tensor(v, dtype=torch.float32)
            if m.shape != (n_act,) or bool((m < 0).any()):
                raise ValueError(f"{name} needs {n_act} non-negative values")
            return m.to(self.device)

        self.bc_w_a = self.bc_w * _mult(teacher_action_weights, "teacher_action_weights")
        self.bc_w_b = self.bc_w * _mult(retention_action_weights, "retention_action_weights")
        self.label_bounds_obs_group = label_bounds_obs_group
        self.restart_on_load = bool(restart_on_load)
        self.teacher_obs_group, self.route_obs_group = teacher_obs_group, route_obs_group
        self.teacher_wheel_clip = None if teacher_wheel_clip is None else float(teacher_wheel_clip)
        if self.teacher_wheel_clip is not None and not self.wheel_action_ids:
            raise ValueError("teacher_wheel_clip needs wheel_action_ids")
        self.a_coef = (float(a_coef_start), float(a_coef_end), int(a_anneal_iters))
        self.a_warmup_iters = int(a_warmup_iters)
        self.b_coef = (float(b_coef_start), float(b_coef_end), int(b_hold_iters), int(b_anneal_iters))
        self.a_region = dict(min_vx=float(a_min_vx), max_vy=float(a_max_vy), max_wz=float(a_max_wz),
                             max_payload_kg=float(a_max_payload_kg), max_lag=float(a_max_lag_steps))
        self.teacher = None
        if teacher_path:
            self.teacher = torch.jit.load(teacher_path, map_location=self.device).eval()
            for p in self.teacher.parameters():
                p.requires_grad_(False)
        self.retention = None  # frozen copy of the student, made at the first load (or first update)
        self._kick_iter = 0
        self._kacc: dict[str, float] = {}

    # ------------------------------------------------------------- weights
    def coefs(self, k: int | None = None) -> tuple[float, float]:
        k = self._kick_iter if k is None else k
        a0, a1, an = self.a_coef
        b0, b1, bh, bn = self.b_coef
        warm = 1.0 if self.a_warmup_iters <= 0 else min(1.0, k / self.a_warmup_iters)
        return warm * linear(k, a0, a1, 0, an), linear(k, b0, b1, bh, bn)

    def route(self, r: torch.Tensor) -> torch.Tensor:
        """``[N]`` float: 1 where the sample is in A10's region (``r`` = ``distill_route`` rows)."""
        g = self.a_region
        ok = (
            (r[:, ROUTE["on_terrain"]] > 0.5)
            & (r[:, ROUTE["stack"]] <= 0.0)
            & (r[:, ROUTE["payload_kg"]] <= g["max_payload_kg"])
            & (r[:, ROUTE["lag"]] <= g["max_lag"])
            & (r[:, ROUTE["vx"]] >= g["min_vx"])
            & (r[:, ROUTE["vy"]].abs() <= g["max_vy"])
            & (r[:, ROUTE["wz"]].abs() <= g["max_wz"])
        )
        return ok.float()

    @torch.no_grad()
    def bound_labels(self, obs, a: torch.Tensor) -> torch.Tensor:
        """``a`` clamped into the ``label_bounds_obs_group`` interval (unchanged without one)."""
        if self.label_bounds_obs_group is None:
            return a
        b = obs[self.label_bounds_obs_group].float()
        n = a.shape[-1]
        return torch.minimum(torch.maximum(a, b[:, :n]), b[:, n: 2 * n])

    @torch.no_grad()
    def teacher_raw(self, obs) -> torch.Tensor:
        """A10's action, wheel dims clamped to ``teacher_wheel_clip``; before the torque bounds."""
        a = self.teacher(obs[self.teacher_obs_group].float())
        if self.teacher_wheel_clip is not None:
            ids = list(self.wheel_action_ids)
            a = a.clone()
            a[:, ids] = a[:, ids].clamp(-self.teacher_wheel_clip, self.teacher_wheel_clip)
        return a

    @torch.no_grad()
    def teacher_labels(self, obs) -> torch.Tensor:
        return self.bound_labels(obs, self.teacher_raw(obs))

    @torch.no_grad()
    def retention_labels(self, obs) -> torch.Tensor:
        return self.bound_labels(obs, self.retention(obs))

    def bc_loss(self, mu: torch.Tensor, label: torch.Tensor, w: torch.Tensor, dim_w: torch.Tensor | None = None) -> torch.Tensor:
        per = (torch.square(mu - label) * (self.bc_w if dim_w is None else dim_w)).sum(dim=-1)  # [N]
        denom = w.sum().clamp(min=1.0) if self.bc_reduction == "active" else float(max(w.numel(), 1))
        return (per * w).sum() / denom

    def _snapshot_retention(self) -> None:
        self.retention = copy.deepcopy(self._raw_actor).eval()
        for p in self.retention.parameters():
            p.requires_grad_(False)

    # ------------------------------------------------------------- update
    def update(self) -> dict[str, float]:
        if self.retention is None:
            self._snapshot_retention()
        self._kacc = {}
        out = super().update()
        self._kick_iter += 1
        return out

    def _kadd(self, key: str, value) -> None:
        self._kacc[key] = self._kacc.get(key, 0.0) + float(value)

    def _extra_actor_loss(self, batch) -> torch.Tensor | None:
        mu = self.actor.output_mean  # the PPO pass's mean; read before the mirror pass overwrites it
        loss = super()._extra_actor_loss(batch)
        obs = batch.observations
        lam_a, lam_b = self.coefs()
        w_a = self.route(obs[self.route_obs_group]) if self.teacher is not None else torch.zeros(mu.shape[0], device=mu.device)
        w_b = 1.0 - w_a
        self._kadd("share_A", w_a.mean())
        if self.teacher is not None:
            raw_a = self.teacher_raw(obs)
            label_a = self.bound_labels(obs, raw_a)
            la = self.bc_loss(mu, label_a, w_a, self.bc_w_a)
            self._kadd("loss_A", la.detach())
            self._diag("A", mu, label_a, raw_a, w_a)
            if lam_a > 0.0:
                loss = lam_a * la if loss is None else loss + lam_a * la
        if self.retention is not None:
            with torch.no_grad():
                raw_b = self.retention(obs)
            label_b = self.bound_labels(obs, raw_b)
            lb = self.bc_loss(mu, label_b, w_b, self.bc_w_b)
            self._kadd("loss_B", lb.detach())
            self._diag("B", mu, label_b, raw_b, w_b)
            if lam_b > 0.0:
                loss = lam_b * lb if loss is None else loss + lam_b * lb
        return loss

    @torch.no_grad()
    def _diag(self, key: str, mu: torch.Tensor, label: torch.Tensor, raw: torch.Tensor, w: torch.Tensor) -> None:
        """Logs on the scale of §3.3 whatever the reduction: ``nmse_<key>`` = per-dimension normalised MSE over the
        term's active samples (``bc_action_weights`` only); ``clip_<key>`` = share of the active label entries the
        torque bounds moved (0 without bounds)."""
        per = (torch.square(mu.detach() - label) * self.bc_w).sum(dim=-1) / float((self.bc_w > 0).sum())
        self._kadd(f"nmse_{key}", (per * w).sum() / w.sum().clamp(min=1.0))
        if self.label_bounds_obs_group is not None:
            moved = ((raw - label).abs() > 1e-6).float().mean(dim=-1)
            self._kadd(f"clip_{key}", (moved * w).sum() / w.sum().clamp(min=1.0))

    def _extra_logs(self, num_updates: int) -> dict[str, float]:
        log = super()._extra_logs(num_updates)
        n = max(num_updates, 1)
        log.update({f"distil/{k}": v / n for k, v in self._kacc.items()})
        if "nmse_A" in self._kacc:
            # per-dim normalised MSE on A10's active samples, the §3.3 scale (P4 logged it from loss_A)
            log["distil/agree_A"] = self._kacc["nmse_A"] / n
        lam_a, lam_b = self.coefs()
        log["distil/lambda_A"], log["distil/lambda_B"] = lam_a, lam_b
        return log

    # ---------------------------------------------------------- checkpoint
    def save(self) -> dict:
        saved = super().save()
        saved[_STATE_KEY] = {
            "iter": self._kick_iter,
            "retention": None if self.retention is None else self.retention.state_dict(),
        }
        return saved

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        resume = super().load(loaded_dict, load_cfg, strict)
        state = loaded_dict.get(_STATE_KEY)
        self._snapshot_retention()  # structure; the weights are the student's as just loaded
        if state is not None and not self.restart_on_load:  # restart: schedule at 0, anchor = the loaded student
            self._kick_iter = int(state.get("iter", 0))
            if state.get("retention") is not None:
                self.retention.load_state_dict(state["retention"], strict=True)
        return resume
