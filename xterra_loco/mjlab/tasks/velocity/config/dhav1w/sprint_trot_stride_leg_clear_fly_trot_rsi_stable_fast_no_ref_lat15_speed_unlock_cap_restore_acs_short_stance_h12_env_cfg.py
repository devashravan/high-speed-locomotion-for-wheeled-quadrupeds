"""SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockCapRestoreAcsShortStance:
SpeedUnlockCapRestoreAcs with shorter stances paid and the robot's own legs
guarded, meant to resume model_36899 (HwSafe).

Why (2026-11-24):

* Speed. With the wheels near their top speed (36899: 97 % of 45 rad/s, rim
  ~3.7 m/s) the body speed is about ``rim + stroke / stance``. Every probed
  policy keeps a 0.26-0.28 s stride with ~0.12 s stances and 20 ms flights 1-3
  times a second (``runs/gait_to_probe_*``), i.e. ~5.2-5.5 m/s at its ~0.22 m
  stroke. The stroke cannot grow much (same-side front and rear wheels turn in
  one plane: past ~0.24 m they meet), so 6 m/s needs ~0.10 s stances: in the
  same stride that is a ~0.03-0.04 s flight per step, ~25 % airborne, not the
  trajectory optimisation's 0.115 s flights (``runs/to_measured``: the TO cannot
  reproduce the policies' own 0.12 s stances at 5 m/s, so it is not used as a
  reference). The calf is already at its 12.15 rad/s check
  (``calf_over_no_load`` -0.7 /s at a 5.5-6 m/s command,
  ``runs/reward_balance_36899_cra.txt``); the thigh ran at 0.5-0.7 of its
  speed (``runs/hwsafe_cands/hw_margin.txt``).
  Earlier gait stages paid the stride period or flight time (ToGait,
  LongFlightPitch, FlyTrot) and moved nothing; none paid the stance time.
* Stability. The judge fails any self-collision, and front-rear same-side
  wheel hits are the main sweep failure of every policy faster than 36899
  (19-30 per sweep vs 6). ``leg_pair_clearance`` sees only left-right gaps.

Changes vs SpeedUnlockCapRestoreAcs:

  ``terminations["self_collision"]``: a leg touching another leg or the trunk
  (``self_contact`` sensor, > ``SELF_CONTACT_FORCE`` N) ends the episode, and
  ``fall_penalty`` charges it (constraints as terminations; the team's
  proven fix). The -1 ``self_collision`` reward stays.
  ``leg_pair_clearance_xz`` (new): same-side axles (FL-RL, FR-RR) closer than
  ``XZ_GAP_MIN`` in the base x-z plane, ``((min - gap) / scale)^2``.
  ``stride_stroke_length``: the stroke pay is capped at ``STROKE_MAX`` instead
  of 0.35 m (the same-side geometric limit).
  ``stance_duration`` (new): at each liftoff, stances shorter than
  ``STANCE_REF`` pay, fully at ``STANCE_MIN``, only with a stroke of at least
  ``STANCE_MIN_STROKE``, gated in from a ``STANCE_V0`` to ``STANCE_V1`` command.

Actor observations, actions, network, critic and deploy contract unchanged.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import TerminationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity import mdp

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .env_cfgs import AXLE_SITES
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_cap_restore_acs_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_cap_restore_acs_h12_env_cfg,
)

SELF_CONTACT_FORCE = 1.0  # [N] any touch: the judge fails any self-collision
XZ_PAIRS = ((0, 2), (1, 3))  # AXLE_SITES order FL, FR, RL, RR: FL-RL, FR-RR
XZ_GAP_MIN = 0.19  # [m] wheel diameter 0.172 + ~2 cm
XZ_GAP_SCALE = 0.03  # [m]
XZ_GAP_WEIGHT = -2.0
STROKE_MAX = 0.24  # [m] was 0.35
STANCE_REF = 0.13  # [s] pays below this (36899: ~0.12 s median)
STANCE_MIN = 0.09  # [s] full pay
STANCE_MIN_STROKE = 0.20  # [m] the stance must also sweep
STANCE_V0, STANCE_V1 = 4.5, 5.5  # [m/s] command gate
STANCE_WEIGHT = 0.15  # per stance at full pay; ~14 liftoffs/s at speed


def dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_cap_restore_acs_short_stance_h12_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_cap_restore_acs_h12_env_cfg(
        play=play
    )
    R = cfg.rewards

    cfg.terminations["self_collision"] = TerminationTermCfg(
        func=mdp.illegal_contact,
        params={"sensor_name": "self_contact", "force_threshold": SELF_CONTACT_FORCE},
    )

    R["leg_pair_clearance_xz"] = RewardTermCfg(
        func=xr.leg_pair_clearance_xz, weight=XZ_GAP_WEIGHT,
        params={
            "site_cfg": SceneEntityCfg("robot", site_names=AXLE_SITES, preserve_order=True),
            "pairs": XZ_PAIRS, "min_gap": XZ_GAP_MIN, "scale": XZ_GAP_SCALE,
        },
    )

    stroke = R["stride_stroke_length"].params
    stroke["max_stroke"] = STROKE_MAX

    R["stance_duration"] = RewardTermCfg(
        func=xr.stance_duration, weight=STANCE_WEIGHT,
        params={
            "sensor_name": stroke["sensor_name"], "site_cfg": stroke["site_cfg"],
            "command_name": stroke["command_name"],
            "ref_stance": STANCE_REF, "min_stance": STANCE_MIN, "min_stroke": STANCE_MIN_STROKE,
            "v0": STANCE_V0, "v1": STANCE_V1,
        },
    )
    return cfg
