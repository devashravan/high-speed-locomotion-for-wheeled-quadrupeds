"""dhav1w ``phase4`` env: Phase3 + a privileged group for teacher-student training.

Registered as three tasks (see ``__init__.py``) that share this env:

* ``...-Phase4-Teacher``          PPO on the privileged :class:`TeacherModel`.
* ``...-Phase4-Student``          DAgger distillation into the blind
                                  :class:`StudentModel` (``XTERRA_TEACHER``).
* ``...-Phase4-Student-Finetune`` PPO fine-tuning of the distilled student.

Rewards, terrain, curricula and domain randomization are Phase3's at
``XT_STAGE`` (default 7), unchanged, so the teacher warm-starts from a Phase3
checkpoint and is trained on exactly the task the student will face.

Added here:

1. ``privileged`` obs group (teacher-only, never deployed; 18-d)::

       payload_system        8   payload mass, system mass, COM (x, y, z), principal moments
       wheel_friction        4   sliding friction of each wheel geom (FL, FR, RL, RR)
       base_external_wrench  6   push force / yaw moment on the base, base frame

   The critic group (true velocity, height scan, wheel contacts, per-wheel
   terrain patches) is ALSO privileged input to the teacher; it is left exactly
   as Phase3 builds it so the Phase3 critic warm-starts too.

2. Student role only: the actor history grows from 6 to ``XT_STUDENT_HISTORY``
   frames (default 24). The order stays term-major, oldest first, so
   deploy.yaml describes it with the same schema; only ``history`` changes.
"""

from __future__ import annotations

import os

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import observations as xo

from .env_cfgs import LEG_ORDER
from .phase3_env_cfg import dhav1w_phase3_env_cfg

DEFAULT_STUDENT_HISTORY = 24


def student_history() -> int:
    """Student actor history (frames), from ``XT_STUDENT_HISTORY`` (default 24)."""
    return max(6, int(os.environ.get("XT_STUDENT_HISTORY", DEFAULT_STUDENT_HISTORY)))


def dhav1w_phase4_env_cfg(
    play: bool = False,
    stage: int | None = None,
    role: str = "teacher",
    history: int | None = None,
) -> ManagerBasedRlEnvCfg:
    if role not in ("teacher", "student"):
        raise ValueError(f"role must be 'teacher' or 'student', got {role!r}")
    cfg = dhav1w_phase3_env_cfg(play=play, stage=stage)

    wheel_geoms = tuple(f"{leg}_wheel_collision" for leg in LEG_ORDER)
    cfg.observations["privileged"] = ObservationGroupCfg(
        terms={
            "payload_system": ObservationTermCfg(
                func=xo.payload_system_privileged,
                params={"asset_cfg": SceneEntityCfg("robot", body_names=("base",))},
            ),
            "wheel_friction": ObservationTermCfg(
                func=xo.wheel_friction_privileged,
                params={"asset_cfg": SceneEntityCfg("robot", geom_names=wheel_geoms, preserve_order=True)},
            ),
            "base_external_wrench": ObservationTermCfg(
                func=xo.base_external_wrench_b,
                params={"asset_cfg": SceneEntityCfg("robot", body_names=("base",))},
            ),
        },
        concatenate_terms=True,
        enable_corruption=False,
    )
    for term in cfg.observations["privileged"].terms.values():
        term.clip = (-100.0, 100.0)

    if role == "student":
        cfg.observations["actor"].history_length = history or student_history()
    return cfg
