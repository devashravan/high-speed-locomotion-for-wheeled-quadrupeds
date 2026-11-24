"""dhav1w split-head VPIES ladder, stage 2 / Phase 2 "cadence" (Exp A5): A4 with
a lighter swing near top speed, the stroke window placed where the legs
actually stroke, the rear knees kept off their extension stop and a
same-side wheel-gap guard.

Builds on :func:`.phase2_env_cfg_split_vpies_launch.dhav1w_phase2_split_vpies_launch_env_cfg`
(A4: Phase 2 + stroke pay, 5 cm flat swing, launch term). Train with
:func:`.split_vpies_cadence_rl_cfg.dhav1w_split_vpies_cadence_ppo_runner_cfg`
(A4's network and PPO + CaT), warm-started from A4 run
2026-11-23_13-09-55_a4_launch ``model_300.pt``. Rewards, the curriculum's
starting point and a CaT group change; the actor, critic, actions, actuators,
robot model and deploy contract do not, so the strict warm start loads.

What model_300 does (MuJoCo, measured 2026-11-23): 5.36 m/s steady at a
5.7 m/s command, 100 m in 19.68 s (leaderboard quick: 5.43 m/s, 19.7 s,
stability 26/26 at vmax 5.7), ~4.1 strides/s, no wheel down 53 % of the time.
  - Knee on its torque-speed curve 35 % of the swing, 4 % of the stance
    (stance torque mean 34 % of stall); thigh never on its curve, 17-24 %
    of its speed. The swing is the bottleneck, not the stance.
  - Rear calf past its extension stop 34 % of a 5.5 m/s dash, up to
    0.077 rad deep (the gait gate allows 0).
  - Raw stroke per stance (16 envs, 5 s at 5.7 m/s): front axle from
    +5.1 cm ahead of its hip at touchdown to -11.7 cm at lift-off (median;
    p5 lift-off -14.9), stroke 17.0 cm; rear +0.7 -> -18.9 cm (p95 touchdown
    +4.3, p5 lift-off -21.7), stroke 19.6 cm. A4's window (front -4..+12,
    rear -14..+2 cm) paid ~9 of the front's 17 cm and ~15 of the rear's 20.
  - Same-side rim gap along the run (axle centres - 2R, horizontal, a
    lower bound on the 3-D gap): min 2.3 cm, p1 7.2, p5 9.4, median 36.9.
    self_clearance (3-D geom distance, 4.5-6.5 m/s, +-10 kg): wheel-wheel
    p1 13.2-17.7 cm, front calf / thigh to rear wheel >= 17.6 cm.

Changes against A4
  1. Curriculum starts at model_300's level: flat 5.7, uneven 5.0, blocks
     2.0, hurdles 2.5 m/s.
  2. Lighter swing near top speed only (``fast_speeds`` 4.5 -> 5.5 m/s on
     the forward command; below 4.5 m/s exactly A4):
     ``swing_clearance`` flat cap 5 -> 4 cm (knee travel ~0.40 -> ~0.28 rad
     for a 6 -> 4 cm lift); ``wheel_air_time`` cap 0.25 -> 0.16 s, so the air
     pay grows with stride rate instead of shrinking (strides/s x min(air -
     0.08, cap - 0.08)), and air beyond 0.16 s pays nothing.
  3. ``stance_sweep`` window: front -12..+12 cm, rear -22..+2 cm around each
     hip (centres 0.00 / -0.10, half 0.12). The front's back end follows its
     lift-off (-11.7 median); the rear's back end, away from the front wheel,
     covers its lift-off (-21.7 p5); the rear's front end stays at +2 cm, so
     reaching the rear wheel toward the front one earns nothing. With both
     wheels at their window ends the same-side rim gap is hip spacing
     0.447 - 0.12 - 0.02 - 2 x 0.086 = 0.135 m (hip spacing measured in this
     env, front - rear thigh link along the heading). Paid stroke per stance
     capped at 21 cm. Weight 2 -> 1.5: model_300 in this env earns 0.745/s
     at a 5.7 m/s command at weight 2 (31 % of forward tracking, 1.77 +
     0.61/s; A4's window paid 0.544/s), 0.66/s at 4.5 and 0.35/s at 3.5; at
     1.5 the top-speed pay is A4's (~0.56/s, ~23 %).
  4. ``rear_knee_stop`` (-2.0, :func:`joint_upper_stop` on the rear calves,
     margin 0.03 rad): 0 until 0.03 rad short of the stop, 1 at it, 4 at
     0.03 past. model_300 in this env, per second at weight -0.5: -0.097 at
     5.7 m/s, -0.002 at 4.5, 0 at 3.5; at -2.0 about -0.39/s at top speed,
     on a par with the stroke pay, and nothing below 4.5 m/s.
  5. CaT, same-side wheel gap only (rims predicted 30 ms ahead within 3 cm,
     p_max 0.05, ramped over 300 iterations), as the stroke stage without
     its calf-speed part: the guard for the wider window (measured min gap
     2.3 cm today; model_300's CaT delta mean in this env 1e-4 at 5.7 m/s,
     0 at 3.5 and 4.5).
Kept from A4: launch term, Phase 2's rewards,
termination -200, settle 1 s, 8 s episodes.

Watch: flat cap past 5.9; stride_diag at 5.7: strides/s > 4.1, swing knee
on its curve < 25 %, rear calf past stop < 5 %, stroke >= model_300's,
diagonal correlation > 0.5, no-wheel-down share <= 53 %; self_clearance
wheel-wheel p1 >= 7 cm; motor_usage CoT at 3.5 / 4.5 m/s within 5 % of
model_300's.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.assets.dhav1w import DHAV1W_WHEEL_RADIUS
from xterra_loco.mjlab.tasks.velocity.mdp import observations as xo
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .phase2_env_cfg_split_vpies_launch import dhav1w_phase2_split_vpies_launch_env_cfg
from .split_vpies_cadence_rl_cfg import dhav1w_split_vpies_cadence_ppo_runner_cfg

_SPLIT_SPEED = dhav1w_split_vpies_cadence_ppo_runner_cfg().actor.split_cap * DHAV1W_WHEEL_RADIUS

# ---- 1. curriculum starting point ----
_START_CAPS = {"flat": 5.7, "uneven": 5.0, "blocks": 2.0, "hurdles": 2.5}  # m/s

# ---- 2. lighter swing near top speed ----
_FAST_SPEEDS = (4.5, 5.5)  # m/s forward command: A4 below, fast caps above
_FAST_MAX_AIR = 0.16  # s; A4: 0.25
_FAST_CLEARANCE = {"flat": 0.04}  # m; A4: 0.05 on flat

# ---- 3. stroke window (FL FR RL RR) ----
_SWEEP_CENTER = (0.0, 0.0, -0.10, -0.10)  # m ahead of the hip
_SWEEP_HALF = 0.12  # m
_SWEEP_WEIGHT = 1.5  # A4: 2.0

# ---- 4. rear knee off its extension stop ----
_KNEE_STOP_WEIGHT = -2.0
_KNEE_STOP_MARGIN = 0.03  # rad
_REAR_CALVES = ("RL_calf_joint", "RR_calf_joint")

# ---- 5. CaT: same-side wheel gap ----
_CAT = {
    "p_max": 0.05,
    "ramp_steps": 300 * 24,  # 300 iterations x 24 steps per env
    "use_calf_speed": False,
    "wheel_gap_margin": 0.03,
    "wheel_gap_lookahead": 0.03,
}


def dhav1w_phase2_split_vpies_cadence_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase2_split_vpies_launch_env_cfg(play=play)

    # ================= 1. start where model_300 is =================
    if not play:
        speed = cfg.curriculum["speed_terrain_levels"].params
        speed["start_cap_by_column"] = dict(_START_CAPS)

    # ================= 2. lighter swing near top speed =================
    air = cfg.rewards["wheel_air_time"]
    air.params = {**air.params, "fast_speeds": _FAST_SPEEDS, "fast_max_air": _FAST_MAX_AIR}
    clr = cfg.rewards["swing_clearance"]
    clr.params = {**clr.params, "fast_speeds": _FAST_SPEEDS, "fast_max_height_by_column": dict(_FAST_CLEARANCE)}

    # ================= 3. stroke window where the legs stroke =================
    sweep = cfg.rewards["stance_sweep"]
    sweep.params = {**sweep.params, "window_center": _SWEEP_CENTER, "window_half": _SWEEP_HALF}
    sweep.weight = _SWEEP_WEIGHT

    # ================= 4. rear knees off the extension stop =================
    cfg.rewards["rear_knee_stop"] = RewardTermCfg(
        func=xr.joint_upper_stop,
        weight=_KNEE_STOP_WEIGHT,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=_REAR_CALVES, preserve_order=True),
            "margin": _KNEE_STOP_MARGIN,
        },
    )

    # ================= 5. CaT: its own observation group =================
    # Read by rl/split_vpies_cat_ppo.py only: not the actor, not the critic,
    # not deploy.yaml (which describes the actor group alone).
    cfg.observations["cat"] = ObservationGroupCfg(
        terms={
            "cat_delta": ObservationTermCfg(
                func=xo.cat_constraint_delta,
                params={
                    "command_name": "twist",
                    "split_speed": _SPLIT_SPEED,
                    "wheel_radius": DHAV1W_WHEEL_RADIUS,
                    **_CAT,
                },
            )
        },
        concatenate_terms=True,
        enable_corruption=False,
    )

    return cfg
