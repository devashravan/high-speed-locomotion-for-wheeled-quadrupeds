"""dhav1w ``phase3_sprint2`` env: Sprint with a hysteresis band on the speed exam.

Registered as ``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Sprint2`` (with the Sprint2 runner
cfg, ``phase3_sprint2_rl_cfg.py``). Builds on :func:`.phase3_sprint_env_cfg.dhav1w_phase3_sprint_env_cfg`.
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from .phase3_sprint_env_cfg import dhav1w_phase3_sprint_env_cfg


def dhav1w_phase3_sprint2_env_cfg(play: bool = False, stage: int | None = None) -> ManagerBasedRlEnvCfg:
    """Sprint round 2: the Sprint env with a hysteresis band on the speed exam. The Sprint run
    raised the cap at abs err < 0.50 and lowered it at > 0.50, with the measured at-cap error at
    0.38-0.58, so the cap cycled 3.2 <-> 4.0 (p3_s5f). Demote only above 0.70."""
    cfg = dhav1w_phase3_sprint_env_cfg(play=play, stage=stage)
    if "speed_levels" in cfg.curriculum:
        cfg.curriculum["speed_levels"].params = {
            **cfg.curriculum["speed_levels"].params, "max_abs_err_down": 0.70,
        }
    return cfg
