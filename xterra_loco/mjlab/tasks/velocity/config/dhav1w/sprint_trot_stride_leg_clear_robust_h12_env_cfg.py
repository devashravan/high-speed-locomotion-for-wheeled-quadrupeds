"""SprintTrotStrideLegClearRobust: LegClearFloor (cap floor = best - 0.4) with
the curriculum and randomisation changes of LegClearSpeed that helped, its
reward changes left out, and the flat-column commands lowered under payload
and on hard rows. Resumes LegClear model_35900.

Why (LegClearSpeed run 2026-11-17_00-54-22, TensorBoard, custom eval, stride
probe; compared with model_35900):

- Kept, they helped: per-terrain cap error bars 0.12 / 0.20 (rough /
  obstacles / uneven caps 5.5 -> 4.5-4.75 m/s, terrain-cap relative error
  0.14 instead of 0.15 -> 0.21; custom-eval terrain 42 -> 69 at model_37200,
  no fall), speed exam on row-0 friction and pushes (the exam error stopped
  rising with the row), payload 10-15 kg (falls 0.45 -> 0.32), and the 97 %
  torque limit on the flat sprint (cost nothing).
- Left out, they cost speed: removing ``stride_stroke_length``, the 0.28 /
  0.15 s ``stride_frequency`` band and the patch-slip gate on
  ``stance_retraction`` cut the leg-propulsion pay ~1.0 -> 0.35 /s. At a 6.5
  m/s command model_37200 strode at 0.32 s with 0.17 m strokes and calf p90
  torque 0.47 (35900: 0.28 s, 0.24 m, 1.00) and held 4.73 m/s (35900: 5.63);
  custom-eval top speed 5.53 -> 4.54 m/s. This task keeps LegClearFloor's
  stride rewards.
- New, condition headroom: on the flat column (exam, sprint and probe envs
  excepted) the forward command is held under ``cap - 0.3 x payload / 15 kg
  - 0.1 x row difficulty``. Custom eval of 35900 vs its 5.53 m/s top speed:
  15 kg payload dash 5.28 (-0.25), low-friction dash 5.45 (-0.08). Those envs
  were asked for the full cap they cannot reach and trained on the gap; now
  command, tracking rewards and the logged error (``hroom_*``) share the lower
  target, which the blind actor sees as its command.
- New: flat-column sprint envs push as row 0. Between 35900 and 36700 (no
  config change) top speed fell 5.53 -> 4.80 m/s while the flat rows rose;
  sprint-lane speed fell with the mean row in both LegClear runs. Friction is
  drawn at reset and on an interval, before or across a sprint segment, so it
  stays row-scaled.
- No speed-cap floor (was best - 0.4): the fleet cap follows the exam down
  until the robot tracks it, and rises again on the usual raise bar. The
  floor held LegClearSpeed at 5.8 m/s for 1700 iterations at a 0.9-1.1 m/s
  exam error, above the 0.81 cut bar.
- Turning at speed: model_35900 turned 0.33 rad/s on a 1.1 rad/s command at
  5.1 m/s (custom eval ``turn_at_speed``; 1.7 m/s^2 sideways, 5 deg roll).
  ``track_yaw_at_speed`` pays the turn toward ``min(|wz_cmd|, 3.0 / vx)``
  (3 m/s^2: under the ~4.3 m/s^2 static rollover bound, ~3.3 with the
  payload 14 cm up), and turning sprint envs draw |wz| from 40-100 % of the
  yaw cap instead of the uniform sample. Stopping is left as it is: the same
  eval stops from 5.5 m/s in 0.78 s / 2.2 m, 11 deg pitch; its low score is
  the 6.5 m/s segment before the stop, which no checkpoint reaches.
- Payload COM: ``whole_body_payload`` already shifts the WHOLE robot's COM
  +-7 cm x/y and 0..+14 cm z, the problem statement's numbers; unchanged.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .sprint_trot_stride_leg_clear_floor_h12_env_cfg import dhav1w_sprint_trot_stride_leg_clear_floor_h12_env_cfg

# ---- per-terrain caps (fall bars and the 95 % Wilson bounds unchanged)
TCAP_PROMOTE_ERR = 0.12  # was 0.20
TCAP_DEMOTE_ERR = 0.20  # was 0.35
# ---- events
PAYLOAD_MASS = (10.0, 15.0)  # [kg] was 10-25
SPRINT_PUSH_EXEMPT_TERRAINS = ("flat",)
# ---- condition headroom on the flat column
HEADROOM_PAYLOAD_MPS = 0.3  # [m/s] at 15 kg (35900 custom eval: -0.25 at 15 kg)
HEADROOM_ROW_MPS = 0.1  # [m/s] on the last row (35900 custom eval: -0.08 at low friction)
HEADROOM_TERRAINS = ("flat",)
# ---- motor headroom on the flat sprint
TORQUE_RELAX_LIMIT = 0.97
TORQUE_RELAX_V = (5.0, 5.5)  # [m/s] commanded vx
TORQUE_RELAX_TERRAINS = ("flat",)
# ---- speed cap
MAX_DROP_BELOW_BEST = None  # was 0.4: no floor
# ---- turning at speed
YAW_AT_SPEED_WEIGHT = 1.0
YAW_AT_SPEED_LAT_ACC = 3.0  # [m/s^2] safe sideways acceleration
YAW_AT_SPEED_STD = 0.3  # [rad/s]
YAW_AT_SPEED_V = (3.0, 4.0)  # [m/s] commanded vx gate
SPRINT_TURN_MIN_FRAC = 0.4  # turning sprints: |wz| on [0.4, 1] x the yaw cap


def dhav1w_sprint_trot_stride_leg_clear_robust_h12_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """LegClearFloor + tracking-led terrain caps, nominal exam, 15 kg payload,
    flat-sprint torque relax, condition headroom, row-0 pushes for flat
    sprints, no speed-cap floor and safe turning at speed."""
    cfg = dhav1w_sprint_trot_stride_leg_clear_floor_h12_env_cfg(play=play)

    torque = cfg.rewards["leg_torque_soft_limit"]
    torque.params = {
        **torque.params, "command_name": "twist", "relax_soft_limit": TORQUE_RELAX_LIMIT,
        "relax_v0": TORQUE_RELAX_V[0], "relax_v1": TORQUE_RELAX_V[1], "relax_terrains": TORQUE_RELAX_TERRAINS,
    }
    cfg.rewards["track_yaw_at_speed"] = RewardTermCfg(
        func=xr.track_yaw_at_speed, weight=YAW_AT_SPEED_WEIGHT,
        params={"command_name": "twist", "max_lat_acc": YAW_AT_SPEED_LAT_ACC, "std": YAW_AT_SPEED_STD,
                "v0": YAW_AT_SPEED_V[0], "v1": YAW_AT_SPEED_V[1]},
    )

    if play:  # play configs drop the curricula and the training events
        return cfg
    twist = cfg.commands["twist"]
    twist.headroom_payload_mps = HEADROOM_PAYLOAD_MPS
    twist.headroom_row_mps = HEADROOM_ROW_MPS
    twist.headroom_terrains = HEADROOM_TERRAINS
    twist.sprint_turn_min_frac = SPRINT_TURN_MIN_FRAC

    sl = cfg.curriculum["speed_levels"]
    sl.params = {**sl.params, "max_drop_below_best": MAX_DROP_BELOW_BEST}
    caps = cfg.curriculum["terrain_speed_caps"]
    caps.params = {**caps.params, "promote_err": TCAP_PROMOTE_ERR, "demote_err": TCAP_DEMOTE_ERR}
    E = cfg.events
    E["payload"].params = {**E["payload"].params, "mass_range": PAYLOAD_MASS}
    E["push_force"].params = {**E["push_force"].params, "exempt_speed_exam": True,
                              "exempt_sprint_terrains": SPRINT_PUSH_EXEMPT_TERRAINS}
    for name in ("foot_friction", "friction_change"):
        E[name].params = {**E[name].params, "exempt_speed_exam": True}
    return cfg
