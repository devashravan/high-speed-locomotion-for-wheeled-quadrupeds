"""SprintTrotStrideLegClearGait: LegClearRobust without the two changes that
cost (flat-sprint push exemption, condition headroom), the yaw limits made to
agree, and a sprint gait on flat ground: flight allowed, a straighter stance
knee, a shallower swing fold and a shorter stride. Resumes Robust model_36500.

Why (Robust run 2026-11-17_23-39-29, custom eval at --vmax 6.5, posture probe;
compared with model_35900):

- Removed, it cost: row-0 pushes for flat sprints. ``push_top_speed`` went 96
  -> 94 -> 50 (no recovery) over 36300 / 36500 / 36899, ``push_payload_speed``
  96 -> 50; sprint speed still slid with the mean row (3.93 -> 3.80 m/s), so it
  did not buy speed either. Flat sprints are pushed with the row again.
- Removed, no gain: condition headroom. Payload 46-49 vs 50 at 35900; in
  training the loaded flat envs still fell 1.0-1.4 m/s short of the lowered
  ceiling, and the shortfall grew with the row.
- Kept, they helped or cost nothing: LegClearFloor's stride rewards (top speed
  5.27 vs 4.80 / 4.54 without them), the terrain-cap bars, row-0 exam, 10-15 kg
  payload, the 97 % flat-sprint torque limit, no speed-cap floor (cap held at
  6.1 m/s), ``track_yaw_at_speed``.
- Yaw limits made to agree: the command's sideways-acceleration limit was
  4.95 m/s^2 (0.83 rad/s at 6 m/s) while ``track_yaw_at_speed`` paid toward
  3.0 m/s^2 (0.5 rad/s): turning the safe rate fell behind the anchor of
  ``off_direction`` / ``directional_progress`` and was charged for it. The
  turn error at speed did not move (eval 0.46-0.54 rad/s vs 0.53). Both are
  3.0 m/s^2 now, under the ~3.3 m/s^2 rollover bound with the payload up.

The sprint gait (flat column, commanded vx 4.5 -> 5.5 m/s and up; the
research: Hound 6.5 m/s and Spot 5.2 m/s run flying trots at ~4 Hz; the
calf is our binding motor, torque p90 1.00 and speed p90 0.87-0.93 at
35900):

Posture probe on model_36500 (flat, 6.5 m/s command, contact = wheel force
> 10 N): 3 wheels up 38 % and all 4 up 31 % of the time, stance share per leg
0.24-0.27; stance calf p50 front -1.56 / rear -1.17 rad; swing calf p10
front -1.68 / rear -1.38; base 0.465 m above the terrain.

1. Flight allowed: ``flight_penalty`` (3-4 wheels up) is off for flat
   sprints. The policy already flies (above) and paid ~1 /s for it; a flight
   phase lengthens the swing for the same stance, which halves the
   swing-return speed the joints need at 7 m/s (~11.8 -> ~5.4 rad/s thigh
   peak). ``non_diagonal_lift`` stays, so the way into flight is a trot, not
   a bound.
2. Straighter stance knee: ``sprint_stance_knee`` pays a stance calf near
   ``KNEE_TARGET`` -1.2 rad (std 0.25, wide because the front knees start
   0.36 rad bent past it; the rear ones are there already). Less knee lever
   on the ground force (~20 % less calf torque) and a longer hip-to-axle
   (+13 % axle speed per rad/s of thigh). ``base_height_moving``'s 0.48 m
   target matches a -1.1 rad calf, so it agrees.
3. Shallower swing: ``sprint_swing_fold`` charges a calf folded past
   ``SWING_MIN_CALF`` -1.6 rad in swing, so the front knees cannot buy the
   straighter stance back with a deeper fold (35900: calf travel 0.72 rad
   per swing at up to 8.4 rad/s); flat ground needs only floor clearance.
5. Shorter stride: ``stride_frequency_sprint`` pays periods from 0.28 s
   toward 0.22 s on flat sprints (Hound: 0.25 s at 6.5 m/s), on top of the
   base term's 0.32 -> 0.21 s. ``diagonal_swing`` keeps the diagonal pairs.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .sprint_trot_stride_leg_clear_robust_h12_env_cfg import dhav1w_sprint_trot_stride_leg_clear_robust_h12_env_cfg

# ---- sprint gait (flat column only)
SPRINT_TERRAINS = ("flat",)
SPRINT_V = (4.5, 5.5)  # [m/s] commanded vx gate
KNEE_WEIGHT = 1.0
KNEE_TARGET = -1.2  # [rad] calf, stance (36500 at 6.5 m/s: front -1.56, rear -1.17)
KNEE_STD = 0.25  # [rad] wide: the front knees start 0.36 rad away
FOLD_WEIGHT = -1.0
SWING_MIN_CALF = -1.6  # [rad] calf, swing (36500: front swing p10 -1.68, rear -1.38)
FOLD_SCALE = 0.2  # [rad]
STRIDE_SPRINT_WEIGHT = 0.25
STRIDE_SPRINT_PERIOD = (0.28, 0.22)  # [s] (ref, min)
STRIDE_SPRINT_V = (5.0, 5.5)  # [m/s]
# ---- yaw at speed
MAX_LAT_ACC = 3.0  # [m/s^2] command limit, = track_yaw_at_speed's

_CALF = SceneEntityCfg("robot", joint_names=(".*_calf_joint",))


def dhav1w_sprint_trot_stride_leg_clear_gait_h12_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """LegClearRobust - push exemption - headroom, yaw limits agreed, and the
    flat sprint gait: flight, straight stance knee, shallow swing, short stride."""
    cfg = dhav1w_sprint_trot_stride_leg_clear_robust_h12_env_cfg(play=play)
    R = cfg.rewards

    # 1. flight allowed on flat sprints
    fp = R["flight_penalty"]
    fp.params = {"_inner": f"{fp.func.__module__}.{fp.func.__name__}", "_cmd": "twist",
                 "_v0": SPRINT_V[0], "_v1": SPRINT_V[1], "_relax": 1.0, "_terrains": SPRINT_TERRAINS, **fp.params}
    fp.func = xr.speed_terrain_relaxed
    # 2. straighter stance knee
    R["sprint_stance_knee"] = RewardTermCfg(
        func=xr.sprint_stance_knee, weight=KNEE_WEIGHT,
        params={"sensor_name": "wheels_ground_contact", "command_name": "twist", "target": KNEE_TARGET,
                "std": KNEE_STD, "v0": SPRINT_V[0], "v1": SPRINT_V[1], "terrains": SPRINT_TERRAINS,
                "asset_cfg": _CALF},
    )
    # 3. shallower swing fold
    R["sprint_swing_fold"] = RewardTermCfg(
        func=xr.sprint_swing_fold, weight=FOLD_WEIGHT,
        params={"sensor_name": "wheels_ground_contact", "command_name": "twist", "min_calf": SWING_MIN_CALF,
                "scale": FOLD_SCALE, "v0": SPRINT_V[0], "v1": SPRINT_V[1], "terrains": SPRINT_TERRAINS,
                "asset_cfg": _CALF},
    )
    # 5. shorter stride on flat sprints
    sf = R["stride_frequency"]
    gen = cfg.scene.terrain.terrain_generator
    others = {n: 0.0 for n in (gen.sub_terrains if gen is not None else ()) if n not in SPRINT_TERRAINS}
    R["stride_frequency_sprint"] = RewardTermCfg(
        func=xr.terrain_scaled, weight=STRIDE_SPRINT_WEIGHT,
        params={**sf.params, "_inner": f"{sf.func.__module__}.{sf.func.__name__}", "_gains": others,
                "ref_period": STRIDE_SPRINT_PERIOD[0], "min_period": STRIDE_SPRINT_PERIOD[1],
                "v0": STRIDE_SPRINT_V[0], "v1": STRIDE_SPRINT_V[1]},
    )

    if play:
        return cfg
    twist = cfg.commands["twist"]
    twist.headroom_payload_mps = 0.0  # headroom off
    twist.headroom_row_mps = 0.0
    twist.max_lat_acc = MAX_LAT_ACC
    E = cfg.events
    E["push_force"].params = {**E["push_force"].params, "exempt_sprint_terrains": ()}
    return cfg
