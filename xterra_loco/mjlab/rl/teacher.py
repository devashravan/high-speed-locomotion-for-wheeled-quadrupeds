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
dv (4). ``TeacherMLPModel`` and ``check_teacher_layout`` join this module in Task 7.
"""
from __future__ import annotations

import torch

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
