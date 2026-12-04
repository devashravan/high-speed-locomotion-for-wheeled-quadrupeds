"""dhav1w ``phase3_safe`` env: Robust + self-contact as a failure, payload at the envelope's
corners and the 2 m drop.

Registered as ``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Safe``. Builds on
:func:`.phase3_robust_env_cfg.dhav1w_phase3_robust_env_cfg`.

Why: the submitted soup (13500 + 14799 + 17000) was not ranked on xTerra's scoreboard, "fell"
and "self-collided". The 54-scenario battery (``custom_eval_dhav1w.py``) found falls with 10 kg
whose COM sits at (+-7, +-7, +14) cm while the yaw command reverses at 4 m/s, and brief
self-contacts (front and rear wheels on one side, the two rear wheels, thigh against the trunk
during a 250 N push, calf against hip under payload). Every other checkpoint of the lineage shows
the same contacts. The training penalty on self-contact logged about -0.004 per episode, and the
2 m drop that xTerra's starter task trains on ("the graded article", ``phase1_env_cfg.py``) left
the terrain mix at Phase2. Obs groups, actions, the actor and the deploy contract are unchanged.
"""

import dataclasses

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import TerminationTermCfg
from mjlab.tasks.velocity import mdp as mjlab_mdp

from xterra_loco.mjlab.terrains import HfDropPlatformTerrainCfg

from .phase3_robust_env_cfg import dhav1w_phase3_robust_env_cfg

_SAFE_SELF_COLLISION_W = -10.0
"""Was -1 (``contact_count`` of the ``self_contact`` sensor, about -0.004 per episode logged).
The episode also ends on any self-contact (the ``self_collision`` termination below), which is
how the evaluator scores it."""
_SAFE_DROP = dict(proportion=0.10, drop_height=2.0, min_drop=0.2, platform_size=3.0,
                  horizontal_scale=0.2)
"""xTerra's ``drop2m`` column from the starter task (``phase1_env_cfg.py``): a 3 m pedestal whose
height ramps 0.2 -> 2.0 m with the terrain row."""
_SAFE_PROPORTIONS = {"flat": 0.25, "random_rough": 0.15, "hf_pyramid_slope": 0.025,
                     "hf_pyramid_slope_inv": 0.025, "obstacles": 0.15, "stairs": 0.20,
                     "bars": 0.10, "drop2m": 0.10}
_SAFE_DROP_CAP = (1.5, 3.0)
_SAFE_DROP_EXAM_ROW = 13
"""Row 13 of 20: a 1.43 m drop and higher."""
_SAFE_PAYLOAD_CORNER = dict(corner_frac=0.3, corner_alpha_range=(0.344, 0.455),
                            corner_txy_range=(0.035, 0.042), corner_t3_range=(0.075, 0.091))
"""A box payload of 8-12 kg mounted at (+-7, +-7, +14) cm from the trunk origin, as the problem
statement describes it, expressed as the trunk's pseudo-inertia: mass x e^(2 alpha) with
alpha = 0.5 ln((m0 + m) / m0) (m0 = 8.079 kg), COM shift t = m / (m0 + m) x (p - c0)
(c0 = (0, 0, -0.0116) m). 30 % of the payload envs, a quarter per corner."""


def dhav1w_phase3_safe_env_cfg(play: bool = False, stage: int | None = None) -> ManagerBasedRlEnvCfg:
    """Phase3-Robust + (Run 5) any self-contact ends the episode and costs 10x more, 30 % of the
    payload envs carry 8-12 kg at the corners of the +-7 / +14 cm COM envelope, and a 2 m drop
    column (xTerra's starter ``drop2m``) is back in the terrain mix."""
    cfg = dhav1w_phase3_robust_env_cfg(play=play, stage=stage)
    gen = cfg.scene.terrain.terrain_generator
    subs = dict(gen.sub_terrains)
    subs["drop2m"] = HfDropPlatformTerrainCfg(**_SAFE_DROP)
    for name, prop in _SAFE_PROPORTIONS.items():
        subs[name] = dataclasses.replace(subs[name], proportion=prop)
    gen.sub_terrains = subs
    tw = cfg.commands["twist"]
    tw.terrain_target_caps = {**tw.terrain_target_caps, "drop2m": _SAFE_DROP_CAP[0]}
    if not play:
        caps_term = cfg.curriculum["terrain_target_caps"]
        caps_term.params = {
            **caps_term.params,
            "caps": {**caps_term.params["caps"], "drop2m": _SAFE_DROP_CAP},
            "exam_min_row": {**caps_term.params["exam_min_row"], "drop2m": _SAFE_DROP_EXAM_ROW},
        }
    inertia = cfg.events.get("base_inertia")
    if inertia is not None:
        inertia.params = {**inertia.params, **_SAFE_PAYLOAD_CORNER}
    cfg.rewards["self_collision"].weight = _SAFE_SELF_COLLISION_W
    cfg.terminations["self_collision"] = TerminationTermCfg(
        func=mjlab_mdp.illegal_contact,
        params={"sensor_name": "self_contact", "force_threshold": 0.0},
    )
    return cfg
