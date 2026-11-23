"""dhav1w split-head VPIES ladder, stage 2 / Phase 2 "launch" (Exp A4): Phase 2
with its speed kept, the legs' stroke paid per stance, a lower flat swing,
and a faster pickup after a speed-up command.

Builds on :func:`.phase2_env_cfg_split_vpies.dhav1w_phase2_split_vpies_env_cfg`
(Phase 2's rewards, events and curriculum unless listed). Train with
:func:`.split_vpies_launch_rl_cfg.dhav1w_split_vpies_launch_ppo_runner_cfg`
(Phase 2's network and PPO), warm-started from Phase 2 run
2026-11-18_13-34-29 ``model_1500.pt``. Rewards and the curriculum's
starting point change; the actor, critic, actions, actuators, robot model and
deploy contract do not, so the strict warm start loads.

Why (all at a 4.5 m/s dash command, MuJoCo via stride_diag / motor_usage and
the env on CPU, measured 2026-11-23):
  - Phase 2 model_1500 is the fastest checkpoint: steady 4.60 m/s (4.73 at a
    5.5 command, 100 m in 22.1 s), legs' stroke 1.91 m/s, 3.84 strides/s.
    The three warm starts from it all ended slower: stroke stage (Exp A)
    4.16, stroke 2 (A2) cap 3.7, sweep (A3, model_800) 4.06 m/s with stroke
    1.27, 3.25 strides/s. Each restarted every speed cap at 0.5 m/s and
    spent hundreds of iterations below ~3.5 m/s, where the wheels carry the
    robot; Exp A and A3 also added wheel-side terms (rim match, braking slip,
    leg negative power, termination -500) and moved speed from the legs to
    the wheels (wheel share 2.49 -> 2.78 m/s) with no slip gain (Phase 2's
    stance slip is already -0.13 m/s, as A3's).
  - ``stance_sweep``'s braking check counted rolling friction (0.01 m on the
    wheel geoms, up to 0.116 x load): 32-58 % of stances rejected, 0-3 %
    with the correction; paid stroke 0.129 -> 0.251 m/s per wheel on
    model_1500. In this env at a 4.5 m/s command model_1500 earns, per
    second: forward tracking 2.90 (exp 1.98 + linear 0.93), wheel_air_time
    0.59, swing_clearance 0.33, stance_sweep 0.28 at weight 1 (~10 % of
    tracking, less than either lift term).
  - The knee is at its torque-speed limit for 29-31 % of the swing on
    model_1500, and A3's swing lift drifted to 10-11 cm (model_1500: 5-8 cm)
    under the same 8 cm clearance pay.
  - Launch: A3 model_800 from standing reached 2.73 m/s at 1 s with 1.3-1.7
    wheels down and 2.9-3.5 N m of wheel torque against a 4.7-11.5 N m motor
    limit; the exp tracking kernel is flat at launch errors.

Changes against Phase 2
  1. Curriculum starting point: speed caps start at flat 4.5, uneven 3.9,
     blocks 2.0, hurdles 2.5 m/s (``start_cap_by_column``), and the payload
     envelope and push force start at full range (the donor trained with
     both). Terrain rows still start at 0. Settle stays 1 s, so launches
     keep counting toward the cap.
  2. ``stance_sweep`` (+2.0): stroke length per stance in a +-8 cm window,
     substep contact, no pay on net braking net of rolling friction. Weight 2
     puts the donor's stroke at ~0.56/s, ~19 % of forward tracking and on a
     par with the air-time pay; A3 at weight 1 (and a braking check that
     rejected most stances) never moved the gait.
  3. ``swing_clearance``: 5 cm cap on flat (uneven, blocks, hurdles keep 8 cm).
  4. ``launch_speed_deficit`` (-0.5): forward speed short of the command in
     the first 2 s after a command at least 1 m/s above the speed. From
     standing at 4.5 m/s it charges model_1500 0.89/s and A3 model_800
     1.02/s over the 2 s (about 1.8 and 2.0 per launch), ~0 once steady; a
     fall costs 4 (termination -200 x dt).
Episode length stays 8 s: every episode starts from standing, and with a
4-5 s resample each holds two segments; longer episodes would cut standing
starts and slow the curriculum (one cap change per episode at most).

Watch: flat cap past 4.6 m/s with error under 10 %; stride_diag: stroke
> 1.91 m/s, strides/s > 3.84, swing lift ~5 cm on flat, launch to 90 % of
cruise faster than 1.8 s at 4.5 m/s; falls and self-contact ~1 %.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.assets.dhav1w import DHAV1W_WHEEL_RADIUS
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .env_cfgs import AXLE_SITES, LEG_ORDER
from .phase2_env_cfg_split_vpies import dhav1w_phase2_split_vpies_env_cfg
from .split_vpies_launch_rl_cfg import dhav1w_split_vpies_launch_ppo_runner_cfg

_SPLIT_SPEED = dhav1w_split_vpies_launch_ppo_runner_cfg().actor.split_cap * DHAV1W_WHEEL_RADIUS

# ---- 1. curriculum starting point ----
_START_CAPS = {"flat": 4.5, "uneven": 3.9, "blocks": 2.0, "hurdles": 2.5}  # m/s

# ---- 2. stroke ----
_SWEEP_WEIGHT = 2.0
# Axle x ahead of the thigh-link origin standing at the default pose (m,
# FL FR RL RR), as phase2_env_cfg_split_vpies_sweep.py.
_SWEEP_CENTER = (0.04, 0.04, -0.06, -0.06)
_SWEEP = {"window_half": 0.08, "min_stroke": 0.03, "contact_force": 10.0, "max_slip": None}
_ROLLING_RESISTANCE = 0.01  # m, the wheel geoms' rolling friction (dhav1w.xml)

# ---- 3. swing ----
_CLEARANCE_BY_COLUMN = {"flat": 0.05, "uneven": 0.08}  # m; blocks / hurdles keep max_height

# ---- 4. launch ----
_LAUNCH_WEIGHT = -0.5  # per m/s of deficit (x dt)
_LAUNCH = {"window_s": 2.0, "min_jump": 1.0}

_GATE_FWD = {"v0": _SPLIT_SPEED + 0.1, "v1": _SPLIT_SPEED + 0.3, "gate_on": "vx"}


def dhav1w_phase2_split_vpies_launch_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase2_split_vpies_env_cfg(play=play)

    # ================= 1. start where the donor is =================
    if not play:
        speed = cfg.curriculum["speed_terrain_levels"].params
        speed["start_cap_by_column"] = dict(_START_CAPS)
        payload = cfg.curriculum["payload"].params
        payload.update({"start": 1.0, "hold_steps": 0})
        push = cfg.curriculum["push_ramp"].params
        push.update({"start_step": 0, "end_step": 1})

    # ================= 2. pay the stroke per stance =================
    cfg.rewards["stance_sweep"] = RewardTermCfg(
        func=xr.stance_sweep,
        weight=_SWEEP_WEIGHT,
        params={
            "sensor_name": "wheels_ground_contact",
            "command_name": "twist",
            "site_cfg": SceneEntityCfg("robot", site_names=AXLE_SITES, preserve_order=True),
            "hip_cfg": SceneEntityCfg(
                "robot", body_names=tuple(f"{leg}_thigh_link" for leg in LEG_ORDER), preserve_order=True
            ),
            "wheel_body_cfg": SceneEntityCfg(
                "robot", body_names=tuple(f"{leg}_wheel" for leg in LEG_ORDER), preserve_order=True
            ),
            "window_center": _SWEEP_CENTER,
            "wheel_radius": DHAV1W_WHEEL_RADIUS,
            "rolling_resistance": _ROLLING_RESISTANCE,
            **_SWEEP,
            **_GATE_FWD,
        },
    )

    # ================= 3. lower swing on flat =================
    clr = cfg.rewards["swing_clearance"]
    clr.params = {**clr.params, "max_height_by_column": dict(_CLEARANCE_BY_COLUMN)}

    # ================= 4. faster pickup =================
    cfg.rewards["launch_speed_deficit"] = RewardTermCfg(
        func=xr.launch_speed_deficit,
        weight=_LAUNCH_WEIGHT,
        params={"command_name": "twist", **_LAUNCH},
    )

    return cfg
