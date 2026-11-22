"""dhav1w split-head VPIES ladder, stage 2 / Phase 2 "stroke 2": the stroke
stage with its two exploits closed and the legs' stroke paid directly.

Builds on :func:`.phase2_env_cfg_split_vpies_stroke.dhav1w_phase2_split_vpies_stroke_env_cfg`
(everything as the stroke stage unless listed). Train with
:func:`.split_vpies_stroke2_rl_cfg.dhav1w_split_vpies_stroke2_ppo_runner_cfg`,
warm-started from the stroke run's ``model_2400.pt``. Rewards change; the
actor, critic, actions, actuators, robot model and deploy contract do not, so
the strict warm start loads.

What the stroke run showed (run 2026-11-21_13-51-47_stroke + resume
2026-11-22_13-27-24_stroke_resume; stride_diag of model_2100, MuJoCo with
the evaluator's wheel contact, dashes at 4.0 / 4.7 / 5.5 m/s):
  - flat speed cap stuck at 4.7 m/s for 1000 iterations, tracking error
    12-15 % (the cap rises below 10 %); the robot holds 3.9-4.2 m/s whatever
    the command, 100 m in 25-27 s (Phase 2 model_1500: 4.96 m/s at 5);
  - kept: wheel motor share 2.57 -> 2.84 m/s, slip +0.29 (braking) ->
    -0.13 m/s (thrust), cadence ~5 -> ~3 strides/s, no calf past its stop;
  - lost: the legs' stroke, 2.09 -> 1.32 m/s. The thigh sweeps back
    (+2.40 m/s) while the knee folds against it (-0.88 m/s), so the axle
    moves only 2.4 cm in a stance;
  - exploit: the duty floor counted any 20 ms policy step with one substep
    above 10 N as stance; the wheels chattered (11 ms contacts, 6-9 ms hops,
    bounce share 0.39-0.41) and flight stayed ~40 %;
  - noise: wheel and hip stds at the 0.5 cap (RL config).

Changes against the stroke stage
  1. ``stance_duty_floor``: a wheel counts as grounded only after 30 ms of
     contact (``min_contact_s``); ``floor_max`` 0.40 -> 0.30. At 0.40 the
     floor held up to 4.63 m/s, where it needs a stroke x cadence near the
     leg's limit; 0.30 holds to 5.25 m/s and falls to 0.20 by 6.5 m/s.
  2. ``stance_stroke`` (+1.0, new; branch rith-run's term): pays the hub
     swept back under the trunk on grounded wheels (30 ms contact rule),
     signed, so a knee that folds against the thigh earns nothing.
     ``stance_thigh_power`` (gated and faded to ~+0.0006, inert) removed.
  3. ``wheel_bounce`` (-5 per bounce, new): a landing after < 40 ms of air,
     the chatter route, priced directly (~-0.5/s at the stroke run's rate).
Kept: rim match, braking slip, calf / wheel-gap CaT, swing caps, leg
negative power, termination -500, ``self_collision`` as a curriculum fall.

Watch: flat cap past 4.7 m/s and tracking error under 10 %; stride_diag:
stroke > 1.8 m/s, knee term >= 0, bounce share < 0.15, flight < 0.3;
``Episode_Reward/stance_stroke`` rising, ``wheel_bounce`` falling;
``Policy/std/*`` under the 0.35 cap; falls and self-contact ~1 %.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.assets.dhav1w import DHAV1W_WHEEL_RADIUS
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .env_cfgs import AXLE_SITES
from .phase2_env_cfg_split_vpies_stroke import dhav1w_phase2_split_vpies_stroke_env_cfg
from .split_vpies_stroke2_rl_cfg import dhav1w_split_vpies_stroke2_ppo_runner_cfg

_SPLIT_SPEED = dhav1w_split_vpies_stroke2_ppo_runner_cfg().actor.split_cap * DHAV1W_WHEEL_RADIUS
_GATE_LEGS = {"v0": 0.1, "v1": 0.3, "gate_on": "legs", "split_speed": _SPLIT_SPEED}
_MIN_CONTACT_S = 0.03  # s of contact before a wheel counts as grounded

# ---- 1. duty floor ----
_DUTY_FLOOR_MAX = 0.30  # stroke stage: 0.40

# ---- 2. stroke ----
_STROKE_WEIGHT = 1.0
_STROKE_MAX = 2.5  # m/s per wheel

# ---- 3. bounce ----
_BOUNCE_WEIGHT = -5.0  # per bounce (x dt)
_BOUNCE_MAX_AIR = 0.04  # s


def dhav1w_phase2_split_vpies_stroke2_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase2_split_vpies_stroke_env_cfg(play=play)

    # ================= 1. duty floor: sustained contact only =================
    duty = cfg.rewards["stance_duty_floor"]
    duty.params = {**duty.params, "floor_max": _DUTY_FLOOR_MAX, "min_contact_s": _MIN_CONTACT_S}

    # ================= 2. pay the stroke, drop the inert thigh-power term =================
    cfg.rewards.pop("stance_thigh_power")
    cfg.rewards["stance_stroke"] = RewardTermCfg(
        func=xr.stance_stroke,
        weight=_STROKE_WEIGHT,
        params={
            "sensor_name": "wheels_ground_contact",
            "command_name": "twist",
            "site_cfg": SceneEntityCfg("robot", site_names=AXLE_SITES, preserve_order=True),
            "s_max": _STROKE_MAX,
            "min_contact_s": _MIN_CONTACT_S,
            **_GATE_LEGS,
        },
    )

    # ================= 3. price bounces =================
    cfg.rewards["wheel_bounce"] = RewardTermCfg(
        func=xr.wheel_bounce,
        weight=_BOUNCE_WEIGHT,
        params={
            "sensor_name": "wheels_ground_contact",
            "command_name": "twist",
            "max_air": _BOUNCE_MAX_AIR,
            **_GATE_LEGS,
        },
    )

    return cfg
