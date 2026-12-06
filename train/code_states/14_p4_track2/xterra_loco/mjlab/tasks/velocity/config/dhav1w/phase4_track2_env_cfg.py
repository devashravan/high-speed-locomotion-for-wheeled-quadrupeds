"""dhav1w ``phase4_track2`` env: Phase4-Track with three measured faults removed.

Registered as ``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Track2``. Builds on
:func:`.phase4_track_env_cfg.dhav1w_phase4_track_env_cfg`. Obs groups, actions, actor and every
curriculum are unchanged, so a Phase4-Track checkpoint continues in it with ``--resume_from``
(optimizer, terrain levels, forward cap and the per-terrain target caps are kept).

Why (2026-11-14): Phase4-Track's run ``p4_track`` stood still from iteration 1650 to 4000 at
4.4 m/s for a 5.1-6 m/s command with 24 % of its flat episodes ending early. ``scripts/term_probe.py``
on ``model_3900`` (2048 robots x 30 s, pushes and payload on) counted 262 endings:

* 97 were robots that had left the world. The terrain is a 480 x 120 m grid with a 50 m apron and
  nothing beyond; robots spawn with a random yaw; the flat column is the outer one, 62 m from the
  edge, 13 s away at 4.9 m/s. They ended as ``fell_over`` / ``bad_root_state`` on the way down,
  which the terrain-level, target-cap and forward-cap curricula all count as a fall.
* 98 were self-contacts, 74 of them with the front and rear axle of ONE side closest (0.20-0.22 m
  apart). In the steady 4.9 m/s gait those two axles swing between 0.29 and 0.54 m every stride
  (9.7 Hz), 0.12 m of wheel-to-wheel clearance at the closest point. Track's ``wheel_clearance``
  starts at 0.26 m, below the stride's closest approach, so it only acts in the last control step.
* 54 falls and 13 trunk hits on the terrain.

The fleet's terrain level stayed near 6 of 19, where Track's obstacles are 4.5 cm high.
"""

import dataclasses

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import TerminationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity import mdp as mjlab_mdp

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .env_cfgs import AXLE_SITES
from .phase4_track_env_cfg import dhav1w_phase4_track_env_cfg

_TRACK2_EDGE_MARGIN = 2.0
"""[m] The episode ends as a timeout this far inside the apron's outer edge (0.33 s at 6 m/s)."""
_TRACK2_FORE_AFT_PAIRS = ((0, 2), (1, 3))
"""Indices into ``AXLE_SITES`` (FL, FR, RL, RR): the front and rear wheel of each side."""
_TRACK2_FORE_AFT = {"d_safe": 0.38, "d_touch": 0.18}
"""Axle distance [m] where the fore-aft penalty starts / reaches 1 per side. Standing: 0.53 m.
The 4.9 m/s gait: 0.29-0.54 m, median 0.415 m, so the term is active over about 40 % of today's
stride (0.45 at the closest point) and 0 once the stride's closest approach is 0.38 m."""
_TRACK2_FORE_AFT_W = -2.0
"""About -0.4 per second on today's gait against about 5 per second of total reward."""
_TRACK2_OBSTACLE_HEIGHT = (0.05, 0.12)
"""Row 0: 5 cm, row 6 (where the fleet is): 7.2 cm, row 13: 9.8 cm, row 19: 12 cm.
Track's (0.02, 0.10) gave 4.5 cm at row 6."""


def dhav1w_phase4_track2_env_cfg(play: bool = False, stage: int | None = None) -> ManagerBasedRlEnvCfg:
    """Phase4-Track + leaving the world is a timeout (training only), a penalty that keeps the
    front and rear wheel of one side apart, and obstacles of 5-12 cm."""
    cfg = dhav1w_phase4_track_env_cfg(play=play, stage=stage)

    gen = cfg.scene.terrain.terrain_generator
    gen.sub_terrains["obstacles"] = dataclasses.replace(
        gen.sub_terrains["obstacles"], obstacle_height_range=_TRACK2_OBSTACLE_HEIGHT)

    if not play:
        cfg.terminations["out_of_bounds"] = TerminationTermCfg(
            func=mjlab_mdp.out_of_terrain_bounds, time_out=True,
            params={"margin": _TRACK2_EDGE_MARGIN},
        )

    cfg.rewards["wheel_clearance_fore_aft"] = RewardTermCfg(
        func=xr.wheel_clearance, weight=_TRACK2_FORE_AFT_W,
        params={"site_cfg": SceneEntityCfg("robot", site_names=AXLE_SITES, preserve_order=True),
                "pairs": _TRACK2_FORE_AFT_PAIRS, **_TRACK2_FORE_AFT},
    )
    return cfg
