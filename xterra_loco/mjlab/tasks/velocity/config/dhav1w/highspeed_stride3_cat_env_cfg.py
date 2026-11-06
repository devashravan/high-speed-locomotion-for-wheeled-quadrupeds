"""dhav1w ``highspeed_stride3_cat`` env: ``highspeed_stride3_hist`` + Constraints as
Terminations (CaT).

Registered as ``xTerra-Mjlab-Velocity-HighSpeedStride3CaT-Dhav1w-Phase3``, for
``--warm_start`` from a ``highspeed_stride3_hist`` checkpoint (same actor and
critic; the extra observation group feeds neither). Builds on
:func:`.highspeed_stride3_hist_env_cfg.dhav1w_highspeed_stride3_hist_env_cfg`.

Phase C, only if A/B leave hardware-limit violations or falls the penalties
do not remove. CaT (Chane-Sane et al., 2024) turns a constraint violation into
a stochastic termination: the policy loses the value of everything after it,
which a weighted penalty that can be "paid" does not do. The ``cat``
observation group carries ``delta = 0.05 * clip(max_i c_i, 0, 1)`` per step
(``mdp.observations.cat_constraint_delta``): motor operating region (30 % of
stall torque over the edge = full), calf speed past 90 % of no-load, calf
within 2 cm-rad of its extension stop, tilt past 35 deg, hip tuck past
0.3 rad. ``rl/cat_ppo.py`` applies it. The matching penalties stay (CaT is
added on top).
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp import observations as xo

from .highspeed_stride3_hist_env_cfg import dhav1w_highspeed_stride3_hist_env_cfg

CAT_GROUP = "cat"
_P_MAX = 0.05


def dhav1w_highspeed_stride3_cat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """``highspeed_stride3_hist`` + a CaT termination-probability observation group."""
    cfg = dhav1w_highspeed_stride3_hist_env_cfg(play=play)
    cfg.observations[CAT_GROUP] = ObservationGroupCfg(
        terms={"cat_delta": ObservationTermCfg(func=xo.cat_constraint_delta, params={"p_max": _P_MAX})},
        concatenate_terms=True,
        enable_corruption=False,
    )
    return cfg
