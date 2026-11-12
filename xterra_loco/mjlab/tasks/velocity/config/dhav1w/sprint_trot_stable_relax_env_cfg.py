"""SprintTrotStable with the speed exam's raise bar at 10 % of the cap
instead of 8 %.

Why (SprintTrotStable run, resumed from model_21999, iterations 21999-22672):
the cap held at 4.9 through all 9 exam windows. The mean-policy at-cap error
was 0.43-0.63 m/s (mean 0.517, sd 0.063), i.e. 8.8-12.8 % of the cap, with no
trend; the raise bar ``max(0.35, 0.08 cap)`` = 0.392 m/s was never met. Every
other raise gate passed: relative error 0.096-0.139 (< 0.2), acceleration
2.31-2.81 against a reference of 2.51 (floor 1.88), and the fall fraction in
7 of 9 windows (< 0.08). At ``0.10 cap`` (0.49 m/s at 4.9) 4 of those 9
windows would have raised the cap; the lower bar stays ``max(0.5, 0.14 cap)``,
so a cap that outruns the robot still comes back down, and the fall bar
(0.08) is unchanged.

Only a curriculum parameter changes, so a SprintTrotStable checkpoint resumes
onto it (its speed-curriculum state, including the acceleration reference,
is restored).
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from .sprint_trot_stable_env_cfg import dhav1w_sprint_trot_stable_env_cfg

EXAM_ABS_ERR_UP_FRAC = 0.10  # raise bar max(0.35, 0.10 cap): 0.49 m/s at 4.9, 0.60 at 6.0


def dhav1w_sprint_trot_stable_relax_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """SprintTrotStable + speed-exam raise bar at 10 % of the cap."""
    cfg = dhav1w_sprint_trot_stable_env_cfg(play=play)
    if "speed_levels" in cfg.curriculum:  # play configs drop the curricula
        cfg.curriculum["speed_levels"].params["max_abs_err_up_frac"] = EXAM_ABS_ERR_UP_FRAC
    return cfg
