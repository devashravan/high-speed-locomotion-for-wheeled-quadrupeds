"""Opt-in "Fast" stage (``-V2-Fast`` tasks): V2-Mid2 with a speed exam the
policy can pass above 3.0 m/s.

V2-Mid2 held the cap at 3.0: its last exam had track 0.87 and |err| 0.30 m/s
(both passing) but 8.4 % falls against a 5 % bar. Those falls came from the
training conditions, not the dash itself: velocity kicks every 1-3 s and wheel
friction down to 0.04 (ice). This stage eases both toward the problem
statement and makes the cap move in finer, two-way steps. Rewards, terrain,
observations, actions and the network are unchanged, so V2-Mid2 checkpoints
RESUME here (cap, terrain levels and optimizer restored).

F1  Wheel friction 0.04-1.5 -> 0.25-1.5 (still drawn once per env at startup).
F2  Velocity-kick pushes every 1-3 s -> every 5-10 s; kick size unchanged.
F3  Cap step 0.25 -> 0.1 (3.0 -> 3.1, not 3.25).
F4  Raise needs <= 8 % exam falls (was 5 %); track >= 0.8 and |err| < 0.35
    m/s still required.
F5  Lower also when exam falls > 20 % or |err| > 0.50 m/s (was: only on
    track < 0.6), so a looser raise can be undone.
Cap starts at 3.0: a Mid2 (or Fast) checkpoint keeps its restored cap; an
older checkpoint (e.g. V2-Mid at 3.25) is set to 3.0 once by Mid2's
``cap_override``.
"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg

WHEEL_FRICTION = (0.25, 1.5)
PUSH_INTERVAL_S = (5.0, 10.0)
CAP = 3.0
SPEED_PARAMS = {
    "cap_init": CAP,
    "cap_step": 0.1,
    "max_fall_rate": 0.08,
    "max_fall_rate_down": 0.20,
    "max_abs_err_down": 0.50,
}


def apply_fast(cfg: ManagerBasedRlEnvCfg, play: bool = False) -> ManagerBasedRlEnvCfg:
    """``cfg`` must already have ``apply_mid2`` applied."""
    if play:  # play has no pushes, no friction randomisation and no curriculum
        return cfg
    friction = cfg.events["foot_friction"]
    friction.params = {**friction.params, "ranges": WHEEL_FRICTION}
    push = cfg.events["push_robot"]
    push.interval_range_s = PUSH_INTERVAL_S  # top-level field (see env_cfgs.py)

    speed = cfg.curriculum["speed_levels"]
    assert speed.params.get("cap_override") == CAP, "apply_fast goes on top of apply_mid2"
    # Mid2's one-time cap_override (3.0) stays: it fires only if the checkpoint
    # never applied it (e.g. a V2-Mid run at 3.25); a Mid2 or Fast checkpoint
    # keeps its restored cap.
    speed.params = {**speed.params, **SPEED_PARAMS}
    return cfg
