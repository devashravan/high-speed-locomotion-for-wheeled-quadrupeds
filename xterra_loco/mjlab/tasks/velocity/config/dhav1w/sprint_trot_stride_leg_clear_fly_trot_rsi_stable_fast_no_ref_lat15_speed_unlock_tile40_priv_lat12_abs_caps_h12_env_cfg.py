"""SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockTile40PrivLat12AbsCaps:
Tile40PrivLat1LowCaps with lateral commands up to +-1.2 m/s, a terrain-cap exam
that can still promote at low speed, a stricter speed-cap bar, and the leg
collisions and the trot paid harder.

Why (2026-11-24, run 2026-11-24_03-48-05_tile40_priv_lat1_lowcaps; sweep of
model_3200 / 6000 / 7600: 93 / 93 / 92 of 114):

* Lateral: the ceiling grew 0.5 -> 1.0 m/s with the terrain row; now 0.5 ->
  ``LATERAL_MAX`` = 1.2 m/s, linear from row 0 to the last row (row 19 of 20;
  ``XTerraVelocityCommandCfg.lateral_cap_by_row``). ``ranges.lin_vel_y`` becomes
  +-1.2, so ``deploy.yaml`` records +-1.2 m/s. Play and eval use the full +-1.2.
* Terrain caps: ``promote_err`` 0.12 on a relative error left blocks, drop and
  uneven at the 1.0 m/s floor from iteration ~2800 to the end of the run:
  their windows read ``rel_err`` 0.13-0.17 (about 0.14 m/s of tracking noise,
  which is 14 % of a 1.0 m/s command) with 2-8 % falls, between the promote
  (0.12) and demote (0.20) bars, so the cap neither rose nor fell. Those
  columns were trained at <= 1 m/s, and the three checkpoints failed 14 of 18
  terrain cases (bars, blocks, steps, mixed). ``promote_abs_err``
  ``TCAP_PROMOTE_ABS_ERR`` = 0.25 m/s lets a window with a small absolute error
  promote too; at 3 m/s a 0.25 m/s error is 8 %, so higher caps still need a
  tracked command.
* Fleet speed cap: it rose while the at-cap error was below 0.7 m/s whatever the
  cap (6.2 m/s with 0.86 m/s of error at the end of the run). Now it rises only
  below ``max(0.35, 0.10 x cap)`` m/s (``max_abs_err_up`` / ``_frac``, as in
  CapRestore): 0.47 m/s at 4.7 m/s, 0.62 at 6.2. The lowering bar and the best-cap
  drop are unchanged.
* ``sprint_pitch`` -20 -> ``SPRINT_PITCH_WEIGHT`` = -10: the pitch the sprint
  needs is paid less (the policy leans nose-down 2 -> 6 degrees on the flat dash
  as it speeds up, and the TO's sprint pitch is 2-6 degrees nose-up).
* Self-collisions: ``self_collision`` -1 -> ``SELF_COLLISION_WEIGHT`` = -20. The
  weight acts per contact step on a 0.02 s step, so a 0.13 s contact cost about
  -0.14 against ~0.08 per step of speed reward, and the judge fails any
  self-collision; at -20 the same contact costs ~-2.8, about 70 % of a fall.
  ``leg_pair_clearance_xz`` (ShortStance's term and constants: same-side axles
  closer than 0.19 m in the base x-z plane) is added for the front-rear
  same-side wheel clashes that ``leg_pair_clearance`` (left-right only) does not
  see. No termination on self-contact is added here.
* Trot: ``diagonal_swing`` 1 -> ``DIAGONAL_SWING_WEIGHT`` = 2 and
  ``non_diagonal_lift`` -1 -> ``NON_DIAGONAL_LIFT_WEIGHT`` = -2. They pay a
  diagonal pair (FL-RR or FR-RL) in the air and charge two wheels up that are not
  a diagonal pair; in the run they were +0.085 and -0.14 per second against ~4
  per second of speed pay, i.e. small. Earlier reward-only gait stages (ToGait,
  FlyTrot, LongFlight, JointRef) did not move the gait, so treat this as a
  first, cheap step.

* Standing: the sweep's standing and spinning cases drift (``stand_speed_rms``
  0.11-0.14 m/s with the 250 N push, ``stand_creep_m`` 0.19-0.60 m; spin in
  place vx 0.05-0.10 m/s). ``no_command_motion`` squares the speed (0.1 m/s
  creep -> 0.01 x -0.005) and needs every command axis at zero. New
  ``zero_command_speed`` (-2, :func:`.rewards.zero_command_speed`): ``||v_xy||``
  while the linear command is zero (so a pure spin is held in place too), plus
  half of ``|w_z|`` when the yaw command is zero too; 0.1 m/s costs -0.2 per
  second. The share of zero-command envs (15 %) is unchanged.

Rewards not listed, observations, actor, critic, the rest of the curricula and
the deploy contract are Tile40PrivLat1LowCaps's; the network is unchanged, so its
checkpoints resume.
"""

import dataclasses

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .env_cfgs import AXLE_SITES
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_cap_restore_acs_short_stance_h12_env_cfg import (
    XZ_GAP_MIN,
    XZ_GAP_SCALE,
    XZ_GAP_WEIGHT,
    XZ_PAIRS,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat1_low_caps_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat1_low_caps_h12_env_cfg,
)

LATERAL_MAX = 1.2  # [m/s] (was 1.0)
LATERAL_CAP_BY_ROW = (0.5, LATERAL_MAX)  # [m/s] on row 0, on the last row
TCAP_PROMOTE_ABS_ERR = 0.25  # [m/s]
SPEED_UP_ERR, SPEED_UP_ERR_FRAC = 0.35, 0.10  # raise the fleet cap below max(0.35, 0.10 x cap) [m/s] (was 0.7)
SPRINT_PITCH_WEIGHT = -10.0  # was -20
SELF_COLLISION_WEIGHT = -20.0  # was -1
DIAGONAL_SWING_WEIGHT = 2.0  # was 1
NON_DIAGONAL_LIFT_WEIGHT = -2.0  # was -1
ZERO_COMMAND_SPEED_WEIGHT = -2.0  # new


def dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_h12_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat1_low_caps_h12_env_cfg(play=play)
    twist = cfg.commands["twist"]
    twist.ranges = dataclasses.replace(twist.ranges, lin_vel_y=(-LATERAL_MAX, LATERAL_MAX))
    twist.lateral_cap_by_row = LATERAL_CAP_BY_ROW

    R = cfg.rewards
    R["sprint_pitch"].weight = SPRINT_PITCH_WEIGHT
    R["self_collision"].weight = SELF_COLLISION_WEIGHT
    R["diagonal_swing"].weight = DIAGONAL_SWING_WEIGHT
    R["non_diagonal_lift"].weight = NON_DIAGONAL_LIFT_WEIGHT
    assert "leg_pair_clearance_xz" not in R and "zero_command_speed" not in R
    R["zero_command_speed"] = RewardTermCfg(
        func=xr.zero_command_speed, weight=ZERO_COMMAND_SPEED_WEIGHT, params={"command_name": "twist"},
    )
    R["leg_pair_clearance_xz"] = RewardTermCfg(
        func=xr.leg_pair_clearance_xz, weight=XZ_GAP_WEIGHT,
        params={
            "site_cfg": SceneEntityCfg("robot", site_names=AXLE_SITES, preserve_order=True),
            "pairs": XZ_PAIRS, "min_gap": XZ_GAP_MIN, "scale": XZ_GAP_SCALE,
        },
    )

    if play:  # play configs drop the curricula
        return cfg
    caps = cfg.curriculum["terrain_speed_caps"]
    caps.params = {**caps.params, "promote_abs_err": TCAP_PROMOTE_ABS_ERR}
    cfg.curriculum["speed_levels"].params.update(
        max_abs_err_up=SPEED_UP_ERR, max_abs_err_up_frac=SPEED_UP_ERR_FRAC,
    )
    return cfg
