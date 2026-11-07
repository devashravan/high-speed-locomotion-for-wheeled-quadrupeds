"""TG teacher observation layout and left/right mirror maps (spec 3D).

The teacher reads the ``"teacher"`` observation group: the actor's seven terms at 6 frames
(identical to the 360-d student actor layout) followed by privileged one-frame terms:

    [  0:360] actor terms x 6 frames (``estimator.ACTOR_TERMS``)
    [360:363] base_lin_vel (true body velocity, RAW: scale 1)
    [363:367] foot_contact (FL, FR, RL, RR; 1 = wheel loaded)
    [367:377] gait_clock (sin/cos x 4 legs, swing fraction s, f/4; zeros while off)
    [377:385] tg_state (nominal wheel speed / 45 x 4, s, f/4, h_s/0.1, v_ret/3)

The critic group ``teacher_critic`` is the stage-5 critic followed by ``TEACHER_CRITIC_EXTRA``.
The policy acts on the 20-d residual of the TG decoder: dphi (4) | dp (12, leg-major x, y, z) |
dv (4). ``TeacherMLPModel`` is the PPO actor on that group (mirror-averaged with
``teacher_mirror_maps``); ``check_teacher_layout`` makes an env whose groups drift from these
tables a startup error (``rl_cfg.Dhav1wTGTeacherRunner``).
"""
from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn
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
    ("tg_state", 8, 1),
)
"""(name, one-frame dim, frames) in concatenation order."""
TEACHER_CRITIC_EXTRA: tuple[tuple[str, int], ...] = (("gait_clock", 10), ("tg_state", 8))
"""(name, dim) appended to the stage-5 critic group, one frame each."""
ACTOR_OBS_DIM = ONE_STEP_WIDTH * ACTOR_HISTORY  # 360
TEACHER_OBS_DIM = sum(d * h for _, d, h in TEACHER_TERMS)  # 385
TEACHER_ACTION_DIM = 20

_PAIR = (1, 0, 3, 2)                                 # FL<->FR, RL<->RR
_BASE_LIN_VEL_SIGN = (1.0, -1.0, 1.0)
_CLOCK_PERM = (2, 3, 0, 1, 6, 7, 4, 5, 8, 9)          # swap the (sin, cos) pairs, keep s and f/4
_TG_STATE_PERM = _PAIR + (4, 5, 6, 7)                # swap the wheel speeds, keep the scalars
# Residual: dphi (4) | dp (4 legs x (x, y, z)) | dv (4); y is negated, legs swapped.
_ACT_PERM = _PAIR + tuple(4 + 3 * p + k for p in _PAIR for k in range(3)) + tuple(16 + p for p in _PAIR)
_ACT_SIGN = (1.0,) * 4 + (1.0, -1.0, 1.0) * 4 + (1.0,) * 4


def teacher_mirror_maps() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(obs index, obs sign, action index, action sign) for the 385-d teacher obs and the 20-d
    residual: mirrored = x[..., idx] * sign. The first 360 columns use ``estimator.mirror_maps``."""
    oi, osg, _, _ = mirror_maps(ACTOR_OBS_DIM)
    idx = oi.tolist()
    sgn = osg.tolist()
    off = ACTOR_OBS_DIM
    for perm, sign in (
        ((0, 1, 2), _BASE_LIN_VEL_SIGN),
        (_PAIR, (1.0,) * 4),
        (_CLOCK_PERM, (1.0,) * 10),
        (_TG_STATE_PERM, (1.0,) * 8),
    ):
        idx += [off + p for p in perm]
        sgn += list(sign)
        off += len(perm)
    assert off == TEACHER_OBS_DIM and sorted(idx) == list(range(TEACHER_OBS_DIM))
    assert sorted(_ACT_PERM) == list(range(TEACHER_ACTION_DIM))
    return (torch.tensor(idx, dtype=torch.long), torch.tensor(sgn),
            torch.tensor(_ACT_PERM, dtype=torch.long), torch.tensor(_ACT_SIGN))


class TeacherMLPModel(MLPModel):
    """Plain MLP actor on the 385-d ``teacher`` group with left/right mirror averaging:
    mean(x) = (g(x) + M_a g(M_s x)) / 2, so the mean residual is exactly equivariant."""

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
                f"TeacherMLPModel expects a {TEACHER_OBS_DIM}-d teacher obs (TEACHER_TERMS), got {self.obs_dim}"
            )
        if output_dim != TEACHER_ACTION_DIM:
            raise ValueError(f"TeacherMLPModel outputs the {TEACHER_ACTION_DIM}-d TG residual, got {output_dim}")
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

    def as_jit(self) -> nn.Module:
        return _ExportTeacherModel(self)

    def as_onnx(self, verbose: bool) -> nn.Module:
        return _ExportTeacherModel(self)


class _ExportTeacherModel(nn.Module):
    """Deterministic, mirror-averaged teacher on the flat 385-d vector (JIT / ONNX). The stock
    rsl_rl export copies only ``mlp`` and would drop the mirror average."""

    is_recurrent: bool = False

    def __init__(self, model: TeacherMLPModel) -> None:
        super().__init__()
        self.obs_normalizer = copy.deepcopy(model.obs_normalizer)
        self.mlp = copy.deepcopy(model.mlp)
        self.input_size = int(model.obs_dim)
        self.has_mirror: bool = bool(model.mirror)
        oi, os_, ai, as_ = teacher_mirror_maps()
        self.register_buffer("mirror_obs_idx", oi)
        self.register_buffer("mirror_obs_sgn", os_)
        self.register_buffer("mirror_act_idx", ai)
        self.register_buffer("mirror_act_sgn", as_)
        if model.distribution is not None:
            self.deterministic_output = model.distribution.as_deterministic_output_module()
        else:
            self.deterministic_output = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.has_mirror:
            x_m = x.index_select(-1, self.mirror_obs_idx) * self.mirror_obs_sgn
            n = x.shape[0]
            both = self.mlp(self.obs_normalizer(torch.cat([x, x_m], dim=0)))
            out = 0.5 * (both[:n] + both[n:].index_select(-1, self.mirror_act_idx) * self.mirror_act_sgn)
        else:
            out = self.mlp(self.obs_normalizer(x))
        return self.deterministic_output(out)

    @torch.jit.export
    def reset(self) -> None:
        pass

    def get_dummy_inputs(self) -> tuple[torch.Tensor]:
        return (torch.zeros(1, self.input_size),)

    @property
    def input_names(self) -> list[str]:
        return ["obs"]

    @property
    def output_names(self) -> list[str]:
        return ["actions"]


def _group_layout(uenv, group: str) -> list[tuple[str, int, int]]:
    """[(name, one-frame dim, frames)] of a built observation group. A term's frames are the
    group's ``history_length`` if set, else the term's own (0 / None count as 1)."""
    om = uenv.observation_manager
    gcfg = uenv.cfg.observations[group]
    out = []
    for name, dims in zip(om.active_terms[group], om.group_obs_term_dim[group]):
        n = math.prod(dims if isinstance(dims, (tuple, list)) else (dims,))
        hist = int(gcfg.history_length or gcfg.terms[name].history_length or 1)
        out.append((name, n // hist, hist))
    return out


def check_teacher_layout(env, train_cfg: dict | None = None) -> None:
    """Raise ``RuntimeError`` unless the built env matches the teacher contract (spec 3D, 3E):

    - ``actor`` is ``estimator.ACTOR_TERMS`` x 6 frames (360) with the ``actions`` term 16 wide
      (the TG term's decoded action, not the 20-d residual);
    - ``teacher`` is ``TEACHER_TERMS`` (385);
    - ``teacher_critic`` is the ``critic`` layout followed by ``TEACHER_CRITIC_EXTRA`` (+18);
    - the action manager takes the 20-d residual;
    - ``train_cfg["obs_groups"]`` (if given) feeds ``teacher`` / ``teacher_critic``.
    """
    uenv = getattr(env, "unwrapped", env)
    errors = []
    for group in ("actor", "critic", "teacher", "teacher_critic"):
        if group not in uenv.cfg.observations:
            errors.append(f"observation group {group!r} missing")
    if not errors:
        actor = _group_layout(uenv, "actor")
        width = sum(d * h for _, d, h in actor)
        if ([(n, d) for n, d, _ in actor] != list(ACTOR_TERMS) or {h for *_, h in actor} != {ACTOR_HISTORY}
                or width != ACTOR_OBS_DIM):
            errors.append(
                f"actor group is {width}-d {actor}, expected estimator.ACTOR_TERMS x {ACTOR_HISTORY} = "
                f"{ACTOR_OBS_DIM} (the actions term must read the 16-d decoded action, got "
                f"{dict((n, d) for n, d, _ in actor).get('actions')})"
            )
        teacher = _group_layout(uenv, "teacher")
        if tuple(teacher) != TEACHER_TERMS:
            errors.append(f"teacher group {teacher} != teacher.TEACHER_TERMS {list(TEACHER_TERMS)}")
        want = _group_layout(uenv, "critic") + [(n, d, 1) for n, d in TEACHER_CRITIC_EXTRA]
        got = _group_layout(uenv, "teacher_critic")
        if got != want:
            errors.append(f"teacher_critic group {got} != critic + TEACHER_CRITIC_EXTRA {want}")
    total = int(uenv.action_manager.total_action_dim)
    if total != TEACHER_ACTION_DIM:
        errors.append(f"action manager takes {total}-d actions, expected the {TEACHER_ACTION_DIM}-d TG residual")
    groups = train_cfg.get("obs_groups") if isinstance(train_cfg, dict) else None
    if groups is not None:
        got_groups = {k: tuple(v) for k, v in groups.items()}
        if got_groups.get("actor") != ("teacher",) or got_groups.get("critic") != ("teacher_critic",):
            errors.append(f"runner obs_groups {got_groups} must map actor -> teacher, critic -> teacher_critic")
    if errors:
        raise RuntimeError("TG teacher layout check failed:\n  " + "\n  ".join(errors))
