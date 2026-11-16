"""SprintTrotStrideLegClearSpeed: LegClearFloor (cap floor = best - 0.4) aimed
at 6-6.5 m/s, with a speed exam that scores nominal conditions and per-terrain
caps that follow tracking. Resumes LegClear model_35900.

Why (LegClear runs 2026-11-16_13-42-28 / 18-54-10, TensorBoard and custom evals):

- The fleet speed exam runs on the flat column, and its envs still get the
  row-scaled wheel friction (0.6-1.0 on row 0 -> 0.25-1.5 with 25 % split
  wheels on the last) and pushes (200 N / 0.1 s -> 300 N / 0.2 s). Flat envs
  climb rows, so the exam got harder at a fixed cap: mean row 1.8 -> 9.5 while
  ``atcap_abs_err`` went 0.41 -> 1.07 m/s and the cap sat on its 6.0 floor.
  In the custom eval 35900 was the fastest checkpoint (speed ladder 5.54 m/s)
  although its training error was already 0.77. Exam envs now draw row-0
  friction and pushes, as they already carry no payload; every other env
  keeps the hard rows.
- Per-terrain caps never cut on tracking: rough / uneven / obstacles held
  their 5.5 m/s ceiling at a relative error of 0.20 -> 0.30 (cut bar 0.35)
  while their fall rates fell. Bars 0.2 / 0.35 -> 0.12 / 0.20: a column that
  cannot track its cap loses 0.25 m/s per window and climbs back once it
  tracks within 12 % with a low fall bound. Fall rules are unchanged.
- Leg sweep limit (2-link leg on the DcMotor curves, thigh 40 N m / 19 rad/s,
  calf 80 N m / 9.5 rad/s, 1.5 x the 2-leg weight share): the body runs at
  ~ wheel rolling speed (<= 3.44 m/s) + the stance sweep speed, and the calf
  bounds the sweep at the stroke ends: 3.3 / 2.55 / 1.9 m/s for a 0.20 /
  0.25 / 0.30 m stroke. 6.5 m/s needs a >= 3.06 m/s sweep, i.e. short strokes
  at a high stride rate. ``stride_stroke_length`` paid LONGER strokes: at 5.5
  m/s model_34800 lengthened its median stroke 0.225 -> 0.248 m vs 33196 and
  at a 6.5 m/s command reached 5.48 m/s (33196: 5.63), shortening it to
  0.214 m anyway. Removed.
- ``stride_frequency`` stopped paying at a 0.21 s period; a 6.5 m/s stride
  with short strokes needs ~0.13-0.16 s. Full pay at 0.15 s, reference 0.28 s
  (34800 at 5.5-6.5 m/s), and strides from 0.15 m strokes count.
- ``stance_retraction`` capped at 3.0 m/s of sweep (6.5 m/s needs 3.06): cap
  3.5, and a wheel pays only while its contact patch rolls (``slip_scale``),
  not when dragged.
- ``leg_torque_soft_limit`` (90 % of the motor curve) charges the gait 6+ m/s
  needs (thigh and calf p90 1.00 at 5.5 m/s). On the flat column only, the
  limit moves to 97 % as the command goes 5.0 -> 5.5 m/s; terrain columns and
  lower speeds keep the 10 % headroom.
- Payload 10-25 -> 10-15 kg (25 % of envs still carry none).
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from .env_cfgs import LEG_ORDER
from .sprint_trot_stride_leg_clear_floor_h12_env_cfg import dhav1w_sprint_trot_stride_leg_clear_floor_h12_env_cfg

# ---- events
PAYLOAD_MASS = (10.0, 15.0)  # [kg] was 10-25
# ---- per-terrain caps (fall bars and the 95 % Wilson bounds unchanged)
TCAP_PROMOTE_ERR = 0.12  # was 0.20
TCAP_DEMOTE_ERR = 0.20  # was 0.35
# ---- stride rate
STRIDE_REF_PERIOD = 0.28  # [s] was 0.32
STRIDE_MIN_PERIOD = 0.15  # [s] full pay, was 0.21
STRIDE_MIN_STROKE = 0.15  # [m] was 0.20
# ---- stance sweep
RETRACT_MAX_RATE = 3.5  # [m/s] was 3.0
RETRACT_SLIP_SCALE = 1.0  # [m/s] patch slip: exp(-(0.5 / 1.0)^2) = 0.78 of the pay
# ---- motor headroom on the flat sprint
TORQUE_RELAX_LIMIT = 0.97
TORQUE_RELAX_V = (5.0, 5.5)  # [m/s] commanded vx
TORQUE_RELAX_TERRAINS = ("flat",)


def dhav1w_sprint_trot_stride_leg_clear_speed_h12_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """LegClearFloor + nominal speed exam, tracking-led terrain caps and 6.5 m/s stride terms."""
    cfg = dhav1w_sprint_trot_stride_leg_clear_floor_h12_env_cfg(play=play)

    R = cfg.rewards
    R.pop("stride_stroke_length")
    freq = R["stride_frequency"]
    freq.params = {**freq.params, "ref_period": STRIDE_REF_PERIOD, "min_period": STRIDE_MIN_PERIOD,
                   "min_stroke": STRIDE_MIN_STROKE}
    ret = R["stance_retraction"]
    ret.params = {
        **ret.params, "max_rate": RETRACT_MAX_RATE, "slip_scale": RETRACT_SLIP_SCALE,
        "body_cfg": SceneEntityCfg("robot", body_names=tuple(f"{leg}_wheel" for leg in LEG_ORDER),
                                   preserve_order=True),
    }
    torque = R["leg_torque_soft_limit"]
    torque.params = {
        **torque.params, "command_name": "twist", "relax_soft_limit": TORQUE_RELAX_LIMIT,
        "relax_v0": TORQUE_RELAX_V[0], "relax_v1": TORQUE_RELAX_V[1], "relax_terrains": TORQUE_RELAX_TERRAINS,
    }

    if play:  # play configs drop the curricula and the training events
        return cfg
    caps = cfg.curriculum["terrain_speed_caps"]
    caps.params = {**caps.params, "promote_err": TCAP_PROMOTE_ERR, "demote_err": TCAP_DEMOTE_ERR}
    E = cfg.events
    E["payload"].params = {**E["payload"].params, "mass_range": PAYLOAD_MASS}
    E["push_force"].params = {**E["push_force"].params, "exempt_speed_exam": True}
    for name in ("foot_friction", "friction_change"):
        E[name].params = {**E[name].params, "exempt_speed_exam": True}
    return cfg
