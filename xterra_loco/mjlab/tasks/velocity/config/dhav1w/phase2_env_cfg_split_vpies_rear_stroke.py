"""dhav1w split-head VPIES ladder, stage 2 / Phase 2 "rear stroke" (Exp A11):
A10 (sprint) with the rear legs' stroke extended backward, one touch per
wheel per stride, diagonal ground times matched, the front stroke held where
A8b had it and landings priced in full again. Train with
:func:`.split_vpies_rear_stroke_rl_cfg.dhav1w_split_vpies_rear_stroke_ppo_runner_cfg`
(A7 actor), warm-started from A10 run 2026-11-26_10-58-24_a10_sprint
``model_200.pt``.

Builds on :func:`.phase2_env_cfg_split_vpies_sprint.dhav1w_phase2_split_vpies_sprint_env_cfg`.

Why (MuJoCo, 6.0 m/s command, steady window; FK of the logged joints)
  - Rear does less than the front in every model: thigh swing rear/front
    0.69 (A7 200), 0.75 (A8b 500), 0.70 (A10 200); rear push per contact
    ~3-9 cm vs ~15 cm front. The rear thigh peaks at 7.4 of its 19 rad/s.
  - Rear wheels touch down twice per stride (A10 200: 68 rear vs 34 front
    stances; s77: 28 / 28) and stay down 1.14x as long as the fronts
    (44 vs 39 ms per stride; s77 40 vs 39).
  - A10 pushed the front further back than A8b: front thigh peak 60.9 deg vs
    57.5 (stop at 62.2), front axle back to -14.0 vs -12.1 cm. That closed
    the same-side wheel gap 11.8 -> 10.6 cm (rim to rim, at the instant the
    front is fully back and the rear fully forward).
  - A10 is less steady than A8b: trunk pitch sd 0.64 vs 0.28 deg, roll sd
    1.06 vs 0.69 deg, peak wheel force 608 vs 562 N, after soft_landing and
    ground_reaction_force_moving were halved on sprint commands.

Changes against A10
  1. ``stance_sweep`` rear window extended 3 cm backward: centre -6 -> -7.5
     cm, half 8 -> 9.5 cm (rear pays from +2 to -17 cm behind the hip; front
     unchanged, -4..+12). The forward edge stays at +2 cm, so the rear is
     not paid to reach further forward, which would close the wheel gap 1:1.
  2. ``wheel_retouch`` (new): each landing after < 40 ms in the air (a
     bounce, not a swing) costs, on forward commands >= 3-4 m/s.
  3. ``diagonal_stance_match`` (new): at each rear lift-off, its ground time
     against its diagonal front's beyond 5 ms costs (capped 50 ms). The
     longer rear stroke must come from a faster rear sweep, not a longer
     stance; a matched diagonal pair also lifts the trunk evenly.
  4. ``front_thigh_back_stop`` ``upper`` 0.436 -> 0.35 rad (front thigh
     peak 62.2 -> 57.3 deg, A8b 500's 57.5): front stroke back to A8b's,
     wheel gap and knee-trunk clearance with it.
  5. ``soft_landing`` and ``ground_reaction_force_moving`` back to full
     strength on sprint commands (A10 halved them). The four effort terms
     (swing_negative_work, joint_torque_rate, joint_torques,
     joint_velocity_reserve) stay halved.

Kept: A10's sprint pay, cap curriculum (flat 5.8 start, 7.0 ceiling, floor
5.5), every guard, the deploy contract.

Stop rule (MuJoCo, 6.0 m/s, every 100 iterations), on top of A10's: same-side
wheel gap >= 10 cm; rear axle back-most no more than 3 cm past A10's
(-20.2 -> >= -23.2 cm); trunk pitch sd <= 0.45 deg and roll sd <= 0.9 deg;
peak wheel force <= 3x body weight. Targets: rear/front ground time 0.95-1.05,
one touch per wheel per stride, rear/front thigh swing >= 0.75, held speed at
6.0 above A10 200's 6.14.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .phase2_env_cfg_split_vpies_sprint import dhav1w_phase2_split_vpies_sprint_env_cfg

# ---- 1. rear stroke window ----
_SWEEP_CENTER = (0.04, 0.04, -0.075, -0.075)  # m, FL FR RL RR (A10: rear -0.06)
_SWEEP_HALF = (0.08, 0.08, 0.095, 0.095)  # m (A10: 0.08 all)

# ---- 2. / 3. one touch, matched diagonal ground time ----
_RETOUCH_WEIGHT = -1.0  # A10 200 in the training env at 6 m/s: 14.5 bounces/s -> -0.29/s
_RETOUCH_MAX_AIR = 0.04  # s
_MATCH_WEIGHT = -20.0  # A10 200: -0.025/s (a guard: main stances already ~equal, 31 vs 29 ms)
_GAIT_GATE = {"v0": 3.0, "v1": 4.0}  # m/s forward command, as the A8 landing terms

# ---- 4. front thigh back stop ----
_FRONT_THIGH_UPPER = 0.35  # rad above default 0.65 (A8: 0.4363)

# ---- 5. landings priced in full ----
_UNRELAXED = ("soft_landing", "ground_reaction_force_moving")


def dhav1w_phase2_split_vpies_rear_stroke_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase2_split_vpies_sprint_env_cfg(play=play)

    # ================= 1. rear stroke paid 3 cm further back =================
    sweep = cfg.rewards["stance_sweep"]
    sweep.params = {**sweep.params, "window_center": _SWEEP_CENTER, "window_half": _SWEEP_HALF}

    # ================= 2. one touch per wheel per stride =================
    sensor = cfg.rewards["stance_sweep"].params["sensor_name"]
    cfg.rewards["wheel_retouch"] = RewardTermCfg(
        func=xr.wheel_retouch,
        weight=_RETOUCH_WEIGHT,
        params={"sensor_name": sensor, "command_name": "twist", "max_air": _RETOUCH_MAX_AIR, **_GAIT_GATE},
    )

    # ================= 3. diagonal ground times matched =================
    cfg.rewards["diagonal_stance_match"] = RewardTermCfg(
        func=xr.diagonal_stance_match,
        weight=_MATCH_WEIGHT,
        params={"sensor_name": sensor, "command_name": "twist", **_GAIT_GATE},
    )

    # ================= 4. front thigh back to A8b's range =================
    stop = cfg.rewards["front_thigh_back_stop"]
    stop.params = {**stop.params, "upper": _FRONT_THIGH_UPPER}

    # ================= 5. landings in full =================
    for name in _UNRELAXED:
        term = cfg.rewards[name]
        params = {k: v for k, v in term.params.items() if not k.startswith("relax_")}
        term.func = term.params["relax_func"]
        term.params = params

    return cfg
