"""dhav1w team 4389 ladder, Phase 2: Phase 1 plus domain randomisation and pushes.

Builds on :func:`.phase1_env_cfg_4389.dhav1w_phase1_4389_env_cfg` and adds
training events, one reward and a looser fall gate. The network contract
(actor, critic, label groups) is Phase 1's, so this phase warm-starts from a
Phase 1 checkpoint.

Rewards: Phase 1's plus ``energy_eff`` (+0.5), the bounded tracking-gated
CoT bonus ``K_track * exp(-CoT / 0.4)`` (CoT is scored, README section 7).
Going slower lowers ``K_track`` and the whole bonus, so unlike a linear
energy penalty it does not trade speed for energy (soumil: 3.55 -> 3.08 m/s
with the penalty; model_7299 kept 3.77 m/s with this bonus).

Curriculum: the speed gate's fall bars go 0.03 / 0.10 -> 0.06 / 0.15 (raise
below, lower above). Under pushes and payload, at-cap falls in a stochastic
rollout run above 3 % even when the deterministic policy holds (soumil Stage
2: 11-14 % at a cap the mean policy drove without falling), so Phase 1's bar
would stop the cap well short.

Side motion: ``off_direction`` -0.5 -> -1.0, lateral_scale 0.5 -> 1.0, dead
zone 0.1 -> 0.05 m/s. Under DR (yaw moment, COM shift in y, pushes) the
Phase 2 run weaved left-right on uneven ground: ``off_direction`` went
-0.02 -> -0.12/s while the lateral kernel fell 0.73 -> 0.65. Phase 1's
setting charged a 0.3 m/s weave only 0.05/s against ~1.2/s of progress.

Events. Ranges follow the problem statement (xTerra PDF):

  - Wheel friction 0.25-1.5, one draw per episode ("friction cannot be
    assumed").
  - Payload on the trunk, one draw per episode: -1.1 to +11.05 kg (PDF: at
    least 10 kg), 20 % of envs unloaded. COM shift on the trunk +-7 cm x/y,
    -3..+14 cm z (soumil's), about half the PDF's whole-robot envelope
    (+-7 / +14 cm); the full envelope made the policy brace, see below.
  - Pushes: 150-250 N in a random horizontal direction for 0.1 s on the base,
    every 5-10 s (PDF: lateral push of 250 N for 0.1 s).
  - Encoder bias +-0.015 rad per joint, one draw per episode.
  - Constant yaw moment +-1.5 N m per episode, 0 in 30 % of envs (unmodelled
    asymmetry the policy must steer against).

Every band applies in full from step 0 (no event ramp). Play keeps Phase 1's
nominal robot.

The warm start does not carry the curriculum over: the column speed caps
restart at 0.5 m/s and every env at row 0, then climb back under DR.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as xdr
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .env_cfgs import LEG_ORDER, PAYLOAD_ALPHA_RANGE, PAYLOAD_ZERO_FRAC
from .phase1_env_cfg_4389 import dhav1w_phase1_4389_env_cfg

_WHEEL_GEOMS = tuple(f"{leg}_wheel_collision" for leg in LEG_ORDER)
_FRICTION = (0.25, 1.5)

# Payload. alpha is log-scale: trunk mass x e^{2 alpha} against the 8.079 kg
# trunk, i.e. -1.1 to +11.05 kg (robot 22.91 kg nominal).
# The pseudo-inertia t shift moves the TRUNK COM by t metres; the whole robot
# moves by t x m_trunk / m_robot, which is 0.35 unloaded and 0.56 at +11 kg.
# soumil's trunk shifts (+-7 cm x/y, -3..+14 cm z on the TRUNK), i.e. about
# half the PDF envelope for the whole robot:
#   x/y  0.07 m  ->  +-3.9 cm loaded, +-2.5 cm unloaded
#   z    0.14 m  ->  +7.9 cm loaded,  +4.9 cm unloaded
# The full envelope (0.124 / 0.249 m on the trunk) taught a braced stance at
# speed: front legs reaching forward to their limits on every episode,
# joint_pos_limits -0.005 (Phase 1) -> -0.16..-0.18 (runs 05-00-24, 15-01-04,
# 16-38-01), unchanged by front_leg_pose. The blind policy cannot tell a high,
# forward COM from the nominal one, so it braced for the worst case
# everywhere. Widen toward the PDF in a later phase once the stance holds.
_PAYLOAD_T_XY = (-0.07, 0.07)
_PAYLOAD_T_Z = (-0.03, 0.14)

_PUSH_FORCE_N = (150.0, 250.0)
_PUSH_DURATION_S = (0.1, 0.1)
_PUSH_COOLDOWN_S = (5.0, 10.0)
_ENCODER_BIAS = (-0.015, 0.015)
_YAW_MOMENT_NM = (-1.5, 1.5)
_YAW_MOMENT_ZERO_FRAC = 0.3

_ENERGY_WEIGHT = 0.5  # soumil Stage 2; the polish phase raises it to 0.75
_ROBOT_MASS_KG = 22.9  # nominal, as in the PS's CoT
_MAX_FALL_FRAC_UP = 0.06  # Phase 1: 0.03
_MIN_FALL_FRAC_DOWN = 0.15  # Phase 1: 0.10
_OFF_DIRECTION_WEIGHT = -1.0  # Phase 1: -0.5
_OFF_DIRECTION_LATERAL_SCALE = 1.0  # Phase 1: 0.5
_OFF_DIRECTION_DEAD_ZONE = 0.05  # m/s; Phase 1: 0.1


def _phase2_4389_events() -> dict[str, EventTermCfg]:
    """Phase 2 DR and pushes; the base removed every non-reset event."""
    base = SceneEntityCfg("robot", body_names=("base",))
    return {
        "foot_friction": EventTermCfg(
            func=dr.geom_friction,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", geom_names=_WHEEL_GEOMS),
                "operation": "abs",
                "ranges": _FRICTION,
                "shared_random": True,  # one surface: all four wheels alike
            },
        ),
        "encoder_bias": EventTermCfg(
            func=dr.encoder_bias,
            mode="reset",
            params={"asset_cfg": SceneEntityCfg("robot"), "bias_range": _ENCODER_BIAS},
        ),
        "base_inertia": EventTermCfg(
            func=xdr.pseudo_inertia_with_zero_frac,
            mode="reset",
            params={
                "asset_cfg": base,
                "alpha_range": PAYLOAD_ALPHA_RANGE,
                "t1_range": _PAYLOAD_T_XY,
                "t2_range": _PAYLOAD_T_XY,
                "t3_range": _PAYLOAD_T_Z,
                "zero_frac": PAYLOAD_ZERO_FRAC,
                # Reset mode: a fresh unloaded set each draw, so no env is
                # pinned to the nominal robot for the whole run.
                "fixed_zero": False,
            },
        ),
        # The PS push as a force, so payload changes its effect.
        "push_force": EventTermCfg(
            func=xdr.horizontal_push_impulse,
            mode="step",
            params={
                "asset_cfg": base,
                "force_magnitude": _PUSH_FORCE_N,
                "duration_s": _PUSH_DURATION_S,
                "cooldown_s": _PUSH_COOLDOWN_S,
            },
        ),
        # After push_force in the dict, so it runs after it each step: the push
        # zeroes the whole base wrench when it expires, this rewrites the torque.
        "yaw_moment": EventTermCfg(
            func=xdr.constant_yaw_moment,
            mode="step",
            params={
                "asset_cfg": base,
                "torque_range": _YAW_MOMENT_NM,
                "zero_frac": _YAW_MOMENT_ZERO_FRAC,
            },
        ),
    }


def dhav1w_phase2_4389_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase1_4389_env_cfg(play=play)
    if play:
        return cfg

    # ================= events: DR and pushes =================
    cfg.events.update(_phase2_4389_events())

    # ================= rewards: energy =================
    # The tracking gate's std follows the forward kernel's (k * target), so
    # it stays tied to Phase 1's speed target.
    std_max = cfg.rewards["track_lin_vel_x"].params["std_max"]
    cfg.rewards["energy_eff"] = RewardTermCfg(
        func=xr.cot_efficiency,
        weight=_ENERGY_WEIGHT,
        params={
            "command_name": "twist",
            "mass_kg": _ROBOT_MASS_KG,
            "min_speed": 0.5,
            "cot_scale": 0.4,
            "std_max": std_max,
        },
    )

    # ================= rewards: side motion =================
    off = cfg.rewards["off_direction"]
    off.weight = _OFF_DIRECTION_WEIGHT
    off.params = {
        **off.params,
        "lateral_scale": _OFF_DIRECTION_LATERAL_SCALE,
        "dead_zone": _OFF_DIRECTION_DEAD_ZONE,
    }

    # ================= curriculum: fall gate under DR =================
    params = cfg.curriculum["speed_terrain_levels"].params
    params["max_fall_frac_up"] = _MAX_FALL_FRAC_UP
    params["min_fall_frac_down"] = _MIN_FALL_FRAC_DOWN

    return cfg
