"""Clock-conditioned teacher actor for stage 5c.

The teacher reads the ``"teacher"`` observation group: the actor's seven terms
at 6 frames (identical to the 360-d actor layout, so model_9799's first-layer
weights copy column for column) followed by three privileged one-frame terms:

    [ 0:360]  actor terms x 6 frames (``estimator.ACTOR_TERMS``)
    [360:363] base_lin_vel (true body velocity, RAW: scale 1, the estimator's target)
    [363:367] foot_contact (FL, FR, RL, RR; 1 = wheel loaded)
    [367:377] gait_clock (sin/cos x 4 legs, swing duty, f/4; zeros when off)

The layout is pinned by ``TEACHER_TERMS``; ``check_teacher_layout`` makes an
env whose teacher group drifts from it a startup error, since widened 9799
weights would otherwise land on the wrong columns silently.
"""
from __future__ import annotations

import torch
from rsl_rl.models import MLPModel
from rsl_rl.modules import HiddenState
from rsl_rl.utils import unpad_trajectories
from tensordict import TensorDict

from xterra_loco.mjlab.rl.estimator import ACTOR_TERMS, ONE_STEP_WIDTH, mirror_maps

ACTOR_HISTORY = 6
TEACHER_TERMS: tuple[tuple[str, int, int], ...] = tuple(
    (name, dim, ACTOR_HISTORY) for name, dim in ACTOR_TERMS
) + (
    ("base_lin_vel", 3, 1),
    ("foot_contact", 4, 1),
    ("gait_clock", 10, 1),
)
"""(name, one-frame dim, frames) in concatenation order."""
ACTOR_OBS_DIM = ONE_STEP_WIDTH * ACTOR_HISTORY  # 360
TEACHER_OBS_DIM = sum(d * h for _, d, h in TEACHER_TERMS)  # 377

_BASE_LIN_VEL_SIGN = (1.0, -1.0, 1.0)
_CONTACT_PERM = (1, 0, 3, 2)
_CLOCK_PERM = (2, 3, 0, 1, 6, 7, 4, 5, 8, 9)  # swap the (sin, cos) pairs FL<->FR, RL<->RR


def teacher_mirror_maps() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(obs index, obs sign, action index, action sign) for the 377-d teacher obs."""
    oi, osg, ai, asg = mirror_maps(ACTOR_OBS_DIM)
    idx = oi.tolist()
    sgn = osg.tolist()
    off = ACTOR_OBS_DIM
    idx += [off + i for i in range(3)]
    sgn += list(_BASE_LIN_VEL_SIGN)
    off += 3
    idx += [off + p for p in _CONTACT_PERM]
    sgn += [1.0] * 4
    off += 4
    idx += [off + p for p in _CLOCK_PERM]
    sgn += [1.0] * 10
    assert sorted(idx) == list(range(TEACHER_OBS_DIM))
    return torch.tensor(idx, dtype=torch.long), torch.tensor(sgn), ai, asg


class TeacherMLPModel(MLPModel):
    """Plain MLP actor on the teacher group with left/right mirror averaging."""

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        hidden_dims: tuple[int, ...] | list[int] = (256, 256, 256),
        activation: str = "elu",
        obs_normalization: bool = False,
        distribution_cfg: dict | None = None,
        mirror: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(
            obs, obs_groups, obs_set, output_dim, hidden_dims, activation,
            obs_normalization, distribution_cfg,
        )
        if self.obs_dim != TEACHER_OBS_DIM:
            raise ValueError(
                f"TeacherMLPModel expects a {TEACHER_OBS_DIM}-d teacher obs "
                f"(TEACHER_TERMS), got {self.obs_dim}"
            )
        self.mirror = bool(mirror)
        if self.mirror:
            if obs_normalization:
                raise ValueError("mirror=True needs obs_normalization=False (the mirror point must be 0)")
            oi, os_, ai, as_ = teacher_mirror_maps()
            self.register_buffer("mirror_obs_idx", oi, persistent=False)
            self.register_buffer("mirror_obs_sgn", os_, persistent=False)
            self.register_buffer("mirror_act_idx", ai, persistent=False)
            self.register_buffer("mirror_act_sgn", as_, persistent=False)

    def forward(
        self,
        obs: TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state: HiddenState = None,
        stochastic_output: bool = False,
    ) -> torch.Tensor:
        obs = unpad_trajectories(obs, masks) if masks is not None and not self.is_recurrent else obs
        x = torch.cat([obs[g] for g in self.obs_groups], dim=-1)
        if self.mirror:
            x_m = x.index_select(-1, self.mirror_obs_idx) * self.mirror_obs_sgn
            both = self._mean(torch.cat([x, x_m], dim=0))
            n = x.shape[0]
            mlp_output = 0.5 * (both[:n] + both[n:].index_select(-1, self.mirror_act_idx) * self.mirror_act_sgn)
        else:
            mlp_output = self._mean(x)
        if self.distribution is not None:
            if stochastic_output:
                self.distribution.update(mlp_output)
                return self.distribution.sample()
            return self.distribution.deterministic_output(mlp_output)
        return mlp_output

    def _mean(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.obs_normalizer(x))


def check_teacher_layout(env, train_cfg: dict) -> None:
    """Raise ``RuntimeError`` if the env's ``"teacher"`` group is not ``TEACHER_TERMS``.

    Only runs when the actor cfg names a teacher model. Each term's total width
    is divided by that term's OWN ``history_length`` (0 counts as 1): the group
    sets none, so the seven actor terms carry 6 frames and the rest 1.
    """
    actor_cfg = train_cfg.get("actor") if isinstance(train_cfg, dict) else None
    if not actor_cfg or "teacher" not in str(actor_cfg.get("class_name", "")):
        return
    uenv = getattr(env, "unwrapped", env)
    om = uenv.observation_manager
    term_cfgs = uenv.cfg.observations["teacher"].terms
    got = []
    for name, dims in zip(om.active_terms["teacher"], om.group_obs_term_dim["teacher"]):
        n = 1
        for d in dims if isinstance(dims, (tuple, list)) else (dims,):
            n *= int(d)
        hist = int(getattr(term_cfgs[name], "history_length", 0) or 1)
        got.append((name, n // hist, hist))
    if tuple(got) != tuple(TEACHER_TERMS):
        raise RuntimeError(
            "teacher obs layout does not match teacher.TEACHER_TERMS:\n"
            f"  env:   {got}\n  model: {list(TEACHER_TERMS)}"
        )
