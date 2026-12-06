"""dhav1w ``phase3_turn`` env: Course + slow to turn, turns at speed, course-like side pushes.

Registered as ``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Turn``. Builds on
:func:`.phase3_course_env_cfg.dhav1w_phase3_course_env_cfg`.
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from .phase3_course_env_cfg import dhav1w_phase3_course_env_cfg

_TURN_ACCEL_BUDGET = 1.0
"""[m/s^2] Target ||v_xy|| * |wz_cmd| ceiling. The course operator holds the test speed through
a 1.4 m corridor with a 90 deg turn and caps yaw at 1 rad/s; model_14799 alone in it (no push)
finished at 1.0 and 1.2 m/s (0.34 s of wall contact at 1.2), stuck at 1.5, fell at 2.0
(analysis/run3). 1.0 leaves room for braking late. The suite's flat_turn (2.0, 0, 0.6) asks
1.2, so its target becomes 1.67 m/s; the dash (wz = 0) is never capped."""
_SPRINT_TURN_FRAC = 0.35
"""Share of sprint envs that also turn (report B2: 35 %). The rest stay straight for the dash."""
_SPRINT_TURN_WZ = (0.0, 1.0)
"""|wz| of a turning sprint env [rad/s], the operator's full range. With the 1.0 budget about
70 % of them have a target under the 3.5 m/s sprint floor: braking from 3.5-6 m/s into a turn."""
_SPRINT_YAW_STD = 0.25
"""[rad/s] Sprint pay x exp(-(wz - wz_cmd)^2 / 0.25^2) on turning commands (report B2)."""
_PUSH_LATERAL_FRAC = 0.5
_PUSH_DURATION_S = (0.1, 0.15)
"""Half the pushes straight at the robot's side, 0.10-0.15 s at the same 150-250 N: 15-37.5 N*s.
The PS push is 250 N x 0.1 s (25 N*s); the course's is 150 N x 0.2 s (30 N*s) to the side, which
at 2 m/s rolled 14799 to -43 deg and spun it at +2.5 rad/s."""


def dhav1w_phase3_turn_env_cfg(play: bool = False, stage: int | None = None) -> ManagerBasedRlEnvCfg:
    """Phase3-Course + (Run 3) a lateral-acceleration budget on the TARGET speed, turns in the
    sprint lane, yaw-respecting sprint pay, and side pushes.

    The course operator commands the test speed and up to 1 rad/s of yaw everywhere, including
    a 1.4 m corridor with a 90 deg turn. A blind policy cannot see the walls, but it can see a
    saturated yaw command: the target ``||v_xy||`` is capped at ``_TURN_ACCEL_BUDGET / |wz|``
    (the tighter of this and the terrain cap), so a 3 m/s, 1 rad/s command pays for 1 m/s. The
    same cap brings it back to the line after a push, when the operator saturates the yaw
    command again. The dash (wz = 0), every obs group and Run 2's terrain caps are unchanged.
    """
    cfg = dhav1w_phase3_course_env_cfg(play=play, stage=stage)
    tw = cfg.commands["twist"]
    tw.turn_accel_budget = _TURN_ACCEL_BUDGET
    tw.sprint_turn_frac = _SPRINT_TURN_FRAC
    tw.sprint_turn_wz = _SPRINT_TURN_WZ
    if "sprint_speed" in cfg.rewards:
        r = cfg.rewards["sprint_speed"]
        r.params = {**r.params, "yaw_std": _SPRINT_YAW_STD}
    push = cfg.events.get("push_force")
    if push is not None:
        push.params = {**push.params, "lateral_frac": _PUSH_LATERAL_FRAC,
                       "duration_s": _PUSH_DURATION_S}
    return cfg
