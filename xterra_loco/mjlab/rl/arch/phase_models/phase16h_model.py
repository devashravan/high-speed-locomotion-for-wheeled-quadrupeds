"""Phase16h model + algorithm: baseline B1 p1_2159 network trained on, with a wheel cap and a teacher anchor.

``MirrorCapEstimatorModel`` = ``EstimatorMLPModel`` (the network p1_2159 was trained with:
360 -> estimator 324 -> 3, MLP 363 -> 512 -> 256 -> 128 -> 16, no wheel feed-forward) with

* the left/right mirror average of its mean action, mu(s) = 1/2 [f(s) + M_a f(M_s s)], built from
  ``ACTOR_TERMS`` exactly as p1_2159's own export does (its exported TorchScript is reproduced to
  0.0 with the cap off), and
* Phase16b's smooth wheel cap on the four wheel actions AFTER the mirror average (39.5 rad/s =
  7.9 action units), in training and in the exported TorchScript.

``AnchorPPO`` = ``EstimatorPPO`` + a supervised pass after every PPO update that pulls the actor's
mean toward a FROZEN copy of p1_2159 (its TorchScript, the teacher) on the states the student
visits. The teacher's wheel targets are capped the same way first, and the samples where the
teacher is known to be wrong are left out: backward commands (it reverses at -0.38 m/s at -1) and
the 3.2-4.8 m/s handover band (it holds 3.5 m/s at a 4 m/s command). The anchor weight fades from
``anchor_w0`` to ``anchor_w1`` over ``anchor_fade_updates`` updates.
"""

from __future__ import annotations

import os

import torch
import torch.nn as nn

from xterra_loco.mjlab.rl.arch.phase_models.estimator import (
    ACTOR_TERMS,
    ONE_STEP_WIDTH,
    EstimatorMLPModel,
    EstimatorPPO,
    _ExportEstimatorModel,
    actor_layout,
)
from xterra_loco.mjlab.rl.arch.phase_models.phase16b_model import SOFT_BETA, _wheel_mask, soft_cap

# Left/right mirror, per term, within one frame (p1_2159's maps): legs FL<->FR, RL<->RR, hip sign flips.
_LEG_PERM = (4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11)
_LEG_SIGN = (-1.0, 1.0, 1.0, 1.0) * 4
_TERM_MIRROR = {
    "command": ((0, 1, 2), (1.0, -1.0, -1.0)),
    "base_ang_vel": ((0, 1, 2), (-1.0, 1.0, -1.0)),
    "projected_gravity": ((0, 1, 2), (1.0, -1.0, 1.0)),
    "joint_pos": (_LEG_PERM, _LEG_SIGN),
    "joint_vel": (_LEG_PERM, _LEG_SIGN),
    "actions": (_LEG_PERM, _LEG_SIGN),
    "pose_commands": ((0, 1, 2), (1.0, 1.0, -1.0)),
}
_EST_TARGET_SIGN = (1.0, -1.0, 1.0)


def mirror_maps16h(obs_dim: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(obs index, obs sign, action index, action sign) for the term-major actor vector."""
    hist = obs_dim // ONE_STEP_WIDTH
    idx: list[int] = []
    sgn: list[float] = []
    off = 0
    for name, dim in ACTOR_TERMS:
        perm, sign = _TERM_MIRROR[name]
        for f in range(hist):
            idx += [off + f * dim + p for p in perm]
            sgn += list(sign)
        off += dim * hist
    assert sorted(idx) == list(range(obs_dim))
    return (torch.tensor(idx, dtype=torch.long), torch.tensor(sgn),
            torch.tensor(_LEG_PERM, dtype=torch.long), torch.tensor(_LEG_SIGN))


class MirrorCapEstimatorModel(EstimatorMLPModel):
    def __init__(self, obs, obs_groups, obs_set, output_dim, *, mirror: bool = True, wheel_cap: float = 7.9,
                 **kwargs) -> None:
        kwargs.pop("wheel_ff", None)
        super().__init__(obs, obs_groups, obs_set, output_dim, wheel_ff=None, **kwargs)
        if self.obs_normalizer.__class__.__name__ != "Identity" and mirror:
            raise ValueError("mirror needs obs_normalization=False (the mirror point is the zero vector)")
        self.mirror = bool(mirror)
        oi, os_, ai, as_ = mirror_maps16h(int(self.obs_dim))
        self.register_buffer("mirror_obs_idx", oi, persistent=False)
        self.register_buffer("mirror_obs_sgn", os_, persistent=False)
        self.register_buffer("mirror_act_idx", ai, persistent=False)
        self.register_buffer("mirror_act_sgn", as_, persistent=False)
        self.register_buffer("wheel_mask", _wheel_mask(int(output_dim)), persistent=False)
        self.register_buffer("wheel_cap", torch.full((int(output_dim),), float(wheel_cap)), persistent=False)

    # Phase10Runner hands env-derived mirror maps to a mirror actor; ours come from ACTOR_TERMS.
    _mirror_groups: tuple[str, ...] = ()

    def set_mirror_maps(self, maps) -> None:
        pass

    def _raw_mean(self, actor_obs: torch.Tensor) -> torch.Tensor:
        v_hat = self.estimate(actor_obs).detach()
        return self.mlp(torch.cat((self.obs_normalizer(actor_obs), v_hat), dim=-1))

    def mean_from_actor_obs(self, actor_obs: torch.Tensor) -> torch.Tensor:
        if self.mirror:
            x_m = actor_obs.index_select(-1, self.mirror_obs_idx) * self.mirror_obs_sgn
            n = actor_obs.shape[0]
            both = self._raw_mean(torch.cat([actor_obs, x_m], dim=0))
            out = 0.5 * (both[:n] + both[n:].index_select(-1, self.mirror_act_idx) * self.mirror_act_sgn)
        else:
            out = self._raw_mean(actor_obs)
        return soft_cap(out, self.wheel_cap, self.wheel_mask, SOFT_BETA)

    def actor_obs(self, obs) -> torch.Tensor:
        return torch.cat([obs[g] for g in self.obs_groups], dim=-1)

    def forward(self, obs, masks=None, hidden_state=None, stochastic_output: bool = False) -> torch.Tensor:
        from rsl_rl.utils import unpad_trajectories

        obs = unpad_trajectories(obs, masks) if masks is not None and not self.is_recurrent else obs
        mean = self.mean_from_actor_obs(self.actor_obs(obs))
        if self.distribution is not None:
            if stochastic_output:
                self.distribution.update(mean)
                return self.distribution.sample()
            return self.distribution.deterministic_output(mean)
        return mean

    def estimator_loss(self, obs) -> torch.Tensor:
        actor_obs = self.actor_obs(obs)
        target = obs[self.estimator_target_group]
        loss = nn.functional.mse_loss(self.estimate(actor_obs), target)
        if self.mirror:
            x_m = actor_obs.index_select(-1, self.mirror_obs_idx) * self.mirror_obs_sgn
            t_m = target * target.new_tensor(_EST_TARGET_SIGN)
            loss = 0.5 * (loss + nn.functional.mse_loss(self.estimate(x_m), t_m))
        return loss

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        sd = {k: v for k, v in dict(state_dict).items() if k != "wheel_ff_alpha"}
        return nn.Module.load_state_dict(self, sd, strict=strict, assign=assign)

    def as_jit(self) -> nn.Module:
        return _ExportMirrorCapEstimator(self)

    def as_onnx(self, verbose: bool) -> nn.Module:
        return _ExportMirrorCapEstimator(self)


class _ExportMirrorCapEstimator(_ExportEstimatorModel):
    """p1_2159's deployable form (mirror-averaged estimator MLP) + the wheel cap on its output."""

    def __init__(self, model: MirrorCapEstimatorModel) -> None:
        super().__init__(model)
        self.has_mirror: bool = bool(model.mirror)
        oi, os_, ai, as_ = mirror_maps16h(int(model.obs_dim))
        self.register_buffer("mirror_obs_idx", oi)
        self.register_buffer("mirror_obs_sgn", os_)
        self.register_buffer("mirror_act_idx", ai)
        self.register_buffer("mirror_act_sgn", as_)
        self.register_buffer("wheel_mask", model.wheel_mask.detach().clone().cpu())
        self.register_buffer("wheel_cap", model.wheel_cap.detach().clone().cpu())
        self.beta: float = SOFT_BETA

    def _mean(self, x: torch.Tensor) -> torch.Tensor:
        parts: list[torch.Tensor] = []
        for a, b in self.slices:
            parts.append(x[..., a:b])
        v_hat = self.estimator(torch.cat(parts, dim=-1))
        return self.mlp(torch.cat((self.obs_normalizer(x), v_hat), dim=-1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.has_mirror:
            x_m = x.index_select(-1, self.mirror_obs_idx) * self.mirror_obs_sgn
            n = x.shape[0]
            both = self._mean(torch.cat([x, x_m], dim=0))
            out = 0.5 * (both[:n] + both[n:].index_select(-1, self.mirror_act_idx) * self.mirror_act_sgn)
        else:
            out = self._mean(x)
        sp = torch.nn.functional.softplus
        y = out - sp(self.beta * (out - self.wheel_cap)) / self.beta + sp(self.beta * (-self.wheel_cap - out)) / self.beta
        y = torch.maximum(torch.minimum(y, self.wheel_cap), -self.wheel_cap)
        out = self.wheel_mask * y + (1.0 - self.wheel_mask) * out
        return self.deterministic_output(out)


# ================================================================== teacher anchor
def anchor_mask16h(vx_cmd: torch.Tensor, back: float = -0.2, band: tuple[float, float] = (3.2, 4.8)) -> torch.Tensor:
    """1 where the teacher is trusted: not backward, not inside the 3.2-4.8 m/s handover band."""
    return ((vx_cmd > back) & ~((vx_cmd >= band[0]) & (vx_cmd <= band[1]))).float()


class AnchorPPO(EstimatorPPO):
    def __init__(self, actor, critic, storage, *, teacher_path: str = "", anchor_w0: float = 1.0,
                 anchor_w1: float = 0.2, anchor_fade_updates: int = 300, anchor_lr: float = 1.0e-4,
                 cat_enabled: bool = True, actor_freeze_updates: int = 50, **kwargs) -> None:
        for k in ("extrinsics_coef", "extrinsics_learning_rate", "extrinsics_epochs", "walk_ramp_updates"):
            kwargs.pop(k, None)
        super().__init__(actor, critic, storage, **kwargs)
        path = os.environ.get("XT16H_TEACHER", teacher_path)
        self.teacher = None
        if path:
            if not os.path.isfile(path):
                raise SystemExit(f"[ERROR] Phase16h teacher not found: {path}")
            self.teacher = torch.jit.load(path, map_location=self.device).eval()
            for p in self.teacher.parameters():
                p.requires_grad_(False)
            print(f"[INFO] Phase16h anchor: teacher {path}, weight {anchor_w0} -> {anchor_w1} over "
                  f"{anchor_fade_updates} updates")
        else:
            print("[INFO] Phase16h anchor: no teacher given, anchor off")
        a = self._raw_actor
        self.anchor_w0, self.anchor_w1 = float(anchor_w0), float(anchor_w1)
        self.anchor_fade = max(1, int(anchor_fade_updates))
        self.anchor_updates = 0
        self.anchor_optimizer = torch.optim.Adam(a.mlp.parameters(), lr=float(anchor_lr))
        self._vx_col = actor_layout(int(a.obs_dim))[1][0]
        self.cat_enabled = bool(cat_enabled)
        self.actor_freeze = int(os.environ.get("XT16H_FREEZE", actor_freeze_updates))
        self.cat_source = None          # set by Phase7Runner: the env's per-env CaT delta
        self._cat: torch.Tensor | None = None
        self._cat_hits = 0

    def anchor_weight(self) -> float:
        k = min(1.0, max(0, self.anchor_updates - self.actor_freeze) / self.anchor_fade)
        return self.anchor_w0 + (self.anchor_w1 - self.anchor_w0) * k

    def anchor_loss(self, actor_obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a = self._raw_actor
        with torch.no_grad():
            tgt = soft_cap(self.teacher(actor_obs), a.wheel_cap, a.wheel_mask, SOFT_BETA)
            m = anchor_mask16h(actor_obs[:, self._vx_col])
        err = (a.mean_from_actor_obs(actor_obs) - tgt).square().mean(dim=1)
        return (err * m).sum() / m.sum().clamp(min=1.0), m.mean()

    def _anchor_pass(self) -> tuple[float, float]:
        a = self._raw_actor
        w = self.anchor_weight()
        total, share, n = 0.0, 0.0, 0
        for batch in self.storage.mini_batch_generator(self.num_mini_batches, 1):
            loss, frac = self.anchor_loss(a.actor_obs(batch.observations))
            self.anchor_optimizer.zero_grad()
            (w * loss).backward()
            nn.utils.clip_grad_norm_(a.mlp.parameters(), self.max_grad_norm)
            self.anchor_optimizer.step()
            total += loss.item()
            share += float(frac)
            n += 1
        return total / max(n, 1), share / max(n, 1)

    # ---------------------------------------------- CaT soft terminations (as AdaptivePPO)
    def _cat_buffer(self) -> torch.Tensor:
        if self._cat is None:
            st = self.storage
            self._cat = torch.zeros(st.num_transitions_per_env, st.num_envs, 1, device=self.device)
        return self._cat

    def process_env_step(self, obs, rewards, dones, extras) -> None:
        if self.cat_enabled:
            buf = self._cat_buffer()
            step = int(self.storage.step)
            delta = self.cat_source() if self.cat_source is not None else None
            if delta is None:
                buf[step].zero_()
            else:
                buf[step].copy_(delta.to(self.device, torch.float32).view(-1, 1))
                self._cat_hits += 1
        super().process_env_step(obs, rewards, dones, extras)

    def compute_returns(self, obs) -> None:
        if not self.cat_enabled or self._cat is None:
            return super().compute_returns(obs)
        st = self.storage
        hidden = self.critic.get_hidden_state()
        last_values = self.critic(obs).detach()
        self.critic.reset(hidden_state=hidden)
        advantage = 0
        for step in reversed(range(st.num_transitions_per_env)):
            next_values = last_values if step == st.num_transitions_per_env - 1 else st.values[step + 1]
            keep = (1.0 - st.dones[step].float()) * (1.0 - self._cat[step])
            delta = st.rewards[step] + keep * self.gamma * next_values - st.values[step]
            advantage = delta + keep * self.gamma * self.lam * advantage
            st.returns[step] = advantage + st.values[step]
        st.advantages = st.returns - st.values
        if not self.normalize_advantage_per_mini_batch:
            st.advantages = (st.advantages - st.advantages.mean()) / (st.advantages.std() + 1e-8)

    # ------------------------------------------------------------------ update
    def update(self) -> dict[str, float]:
        """PPO first, then the estimator and anchor passes on the same rollout (AdaptivePPO's order)."""
        from rsl_rl.algorithms import PPO

        cat = self._cat if (self.cat_enabled and self._cat is not None) else None
        frozen = self.anchor_updates < self.actor_freeze
        if frozen:                                   # critic learns 16h's returns first (as p1_2159's run)
            keep = {k: v.detach().clone() for k, v in self._raw_actor.state_dict().items()}
        clear = self.storage.clear
        self.storage.clear = lambda: None
        try:
            loss_dict = PPO.update(self)
        finally:
            self.storage.clear = clear
        if frozen:
            self._raw_actor.load_state_dict(keep)
            loss_dict["actor_frozen"] = 1.0
        loss_dict["estimator"] = self._estimator_pass()
        if self.teacher is not None and self.anchor_weight() > 0.0 and not frozen:
            loss_dict["anchor"], loss_dict["anchor_share"] = self._anchor_pass()
            loss_dict["anchor_weight"] = self.anchor_weight()
        self.storage.clear()
        self._advance_ff()
        if cat is not None:
            loss_dict["cat/delta_mean"] = float(cat.mean())
            loss_dict["cat/violation_frac"] = float((cat > 0.0).float().mean())
        self._cat_hits = 0
        self.anchor_updates += 1
        return loss_dict

    def save(self) -> dict:
        saved = super().save()
        saved["anchor_updates"] = int(self.anchor_updates)
        return saved

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        resume = super().load(loaded_dict, load_cfg, strict)
        self.anchor_updates = int(loaded_dict.get("anchor_updates", 0)) if resume else 0
        return resume


__all__ = ["MirrorCapEstimatorModel", "AnchorPPO", "anchor_mask16h", "mirror_maps16h"]
