"""dhav1w ``phase3_eval_contact`` env: Phase3 on the evaluator's wheel and body contact.

Registered as ``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-EvalContact``. Builds on
:func:`.phase3_env_cfg.dhav1w_phase3_env_cfg`; only the robot's contact parameters change
(``dhav1w_constants.EVAL_COLLISION``), so a Phase3 checkpoint of the same stage resumes into it.
"""

import dataclasses

from mjlab.envs import ManagerBasedRlEnvCfg

from .phase3_env_cfg import dhav1w_phase3_env_cfg


def use_eval_contact(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
    """Swap the robot's contact parameters for the evaluator's (``EVAL_COLLISION``: condim-6
    wheels with friction 0.8 / 0.02 / 0.01 and solimp width 0.001, condim-3 body geoms,
    self-collision on). Articulation, sensors, rewards and everything else are untouched.
    A copy of the entity cfg, not an in-place edit: the entity cfg is shared across tasks."""
    from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import EVAL_COLLISION

    robot = cfg.scene.entities["robot"]
    cfg.scene.entities["robot"] = dataclasses.replace(robot, collisions=(EVAL_COLLISION,))
    return cfg


def dhav1w_phase3_eval_contact_env_cfg(play: bool = False, stage: int | None = None) -> ManagerBasedRlEnvCfg:
    """The Phase3 env (stage from ``XT_STAGE``) on the evaluator's wheel/body contact.

    Why: training used condim-3 wheels with no rolling or torsional friction, the evaluator
    condim 6 with rolling friction 0.01; model_9799 runs 5.79 m/s on the former and 4.65 m/s
    on the latter (scripts/sim_gap_sweep.py). Fine-tune with ``--resume_from`` from a
    checkpoint of the same stage (obs/action widths are identical)."""
    return use_eval_contact(dhav1w_phase3_env_cfg(play=play, stage=stage))
