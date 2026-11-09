"""The sprint env with the sprint lane narrowed to U(3.5, 5.0) m/s.

Why: hybrid eval of the sprint run (``m3bestv2conts6_sprintxml_r2``,
model_7500, sim2sim on flat ground) found a leg-propelled gait that only
switches on for commands around 4.5-5.0 m/s:

    cmd vx    3.0   3.5   4.0   4.5   5.0   6.0
    mean vx   3.14  3.47  3.38  4.59  4.25  3.06
    leg share 0.08  0.21  0.20  0.44  0.39  0.01

Between 3.5 and ~4.2 m/s it still rolls at the wheel limit (wheel saturation
0.28-0.29), and at 6 m/s it gives up and rolls. The speed exam judges the
commands just below the cap (3.5-3.9 at cap 3.9), inside that gap, so the cap
stayed at 3.9 (at-cap |err| 0.47) although the robot can hold 4.6 m/s.

U(3.5, 5.0) puts a third of the sprint commands in the 3.5-4.0 gap (a fifth
with U(3.5, 6.0)) and stops spending them on 5-6 m/s, which the policy cannot
reach yet. Nothing else changes, so a sprint-run checkpoint resumes onto it
(the speed cap and terrain levels are restored from the checkpoint). Play mode
is the parent's (no sprint lane).
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from .sprint_env_cfg import dhav1w_sprint_env_cfg

SPRINT5_RANGE = (3.5, 5.0)


def dhav1w_sprint5_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """The sprint env with ``twist.sprint_range`` = U(3.5, 5.0) m/s."""
    cfg = dhav1w_sprint_env_cfg(play=play)
    if not play:
        cfg.commands["twist"].sprint_range = SPRINT5_RANGE
    return cfg
