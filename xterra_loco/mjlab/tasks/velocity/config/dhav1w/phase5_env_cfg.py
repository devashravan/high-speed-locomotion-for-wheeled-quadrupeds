"""dhav1w ``phase5`` env: Phase4 + forward speed above the wheels' rolling limit.

The wheels stop driving at 40 rad/s x 0.086 m = 3.44 m/s (README, "Know the
robot"). Phase3/4 capped the forward command at 4.0 m/s and charged every gait
feature the legs need to push past that limit, so ``model_7299`` and the Phase4
student both top out near 3.4-3.8 m/s however hard they are commanded. Phase5
keeps the Phase4 env (same observations and privileged group, so a Phase4
teacher or student checkpoint loads unchanged) and changes only:

1. Speed curriculum ceiling 4.0 -> ``XT_X_MAX`` (default 6.0 m/s).
2. Speed exam (``mdp/phase5_curriculums.py``): above a 3.4 m/s cap only the
   RELATIVE at-cap error and the fall fraction decide (the 0.35 / 0.50 m/s
   absolute limits would block the cap while the leg-push gait is learned).
3. ``wheel_air_dwell``, ``wheel_contact_cycles`` and ``stance_symmetry`` fade
   out for forward commands 3.0 -> 3.4 m/s (fully off above 3.4), so the legs
   may lift, swing and push asymmetrically at top speed. Below 3.0 m/s they are
   exactly Phase4's.
4. New ``beyond_roll_speed`` reward (+1.0, ``mdp/phase5_rewards.py``): the share of the commanded speed
   above 3.2 m/s that the robot actually reaches.
5. ``directional_progress`` pays up to the new ceiling (was capped at 4.0 m/s).

The tracking kernels keep Phase4's std ceiling (0.4 x 4.0 = 1.6 m/s), so
tracking at every speed stays exactly as sharp as before.

Registered as ``...-Phase5-Teacher``, ``...-Phase5-Student`` and
``...-Phase5-Student-Finetune`` in ``phase5_tasks.py``; runner cfgs in
``phase5_rl_cfg.py``. No existing config, reward or curriculum file is changed.
"""

from __future__ import annotations

import os

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp import phase5_rewards as p5r
from xterra_loco.mjlab.tasks.velocity.mdp.phase5_curriculums import speed_from_tracking_rel_above

from .phase4_env_cfg import dhav1w_phase4_env_cfg

DEFAULT_X_MAX = 6.0
ROLL_LIMIT = 3.4          # m/s, cap above which the speed exam is relative-only
GATE_ON, GATE_FULL = 3.0, 3.4   # m/s forward command: gait penalties fade out here
BEYOND_ROLL_V = 3.2       # m/s, start of the beyond-rolling-limit reward
GATED_PENALTIES = ("wheel_air_dwell", "wheel_contact_cycles", "stance_symmetry")


def phase5_x_max() -> float:
    """Forward speed ceiling, from ``XT_X_MAX`` (default 6.0 m/s)."""
    return max(4.0, float(os.environ.get("XT_X_MAX", DEFAULT_X_MAX)))


def dhav1w_phase5_env_cfg(
    play: bool = False,
    stage: int | None = None,
    role: str = "teacher",
    history: int | None = None,
) -> ManagerBasedRlEnvCfg:
    x_max = phase5_x_max()
    cfg = dhav1w_phase4_env_cfg(play=play, stage=stage, role=role, history=history)
    R = cfg.rewards

    # ---- 3. gait penalties off at top speed ----
    for name in GATED_PENALTIES:
        term = R.get(name)
        if term is None:
            continue
        R[name] = RewardTermCfg(
            func=p5r.speed_gated,
            weight=term.weight,
            params={
                "inner": term.func,
                "inner_params": dict(term.params),
                "command_name": "twist",
                "v_on": GATE_ON,
                "v_full": GATE_FULL,
            },
        )

    # ---- 4. pay for speed above the rolling limit ----
    R["beyond_roll_speed"] = RewardTermCfg(
        func=p5r.beyond_roll_speed,
        weight=1.0,
        params={"command_name": "twist", "v_roll": BEYOND_ROLL_V, "ramp": 0.4},
    )

    # ---- 5. progress paid up to the new ceiling ----
    prog = R.get("directional_progress")
    if prog is not None:
        prog.params = {**prog.params, "max_progress_rate": x_max}

    if play:
        twist = cfg.commands["twist"]
        lo = twist.ranges.lin_vel_x[0]
        if twist.ranges.lin_vel_x[1] < x_max and not os.environ.get("XT_PLAY_CMD"):
            twist.ranges.lin_vel_x = (lo, x_max)
        return cfg

    # ---- 1 + 2. speed curriculum ----
    speed = cfg.curriculum["speed_levels"]
    speed.func = speed_from_tracking_rel_above
    speed.params = {
        **speed.params,
        "x_max": x_max,
        "abs_err_free_above": ROLL_LIMIT,
    }
    return cfg
