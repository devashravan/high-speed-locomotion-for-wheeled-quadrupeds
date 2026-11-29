"""dhav1w split-head ladder, stage 1 / Phase 2: wheels still soft-locked,
warm-started from Phase 1 to fix posture, heading and touchdown braking.

Builds on :func:`.phase1_env_cfg_split_head.dhav1w_phase1_split_head_env_cfg`
(terrain, commands, events and rewards as Phase 1 unless listed). Train with
:func:`.split_head_rl_cfg.dhav1w_split_head_softlock_warm_ppo_runner_cfg`,
warm-started from the split-head Phase 1 run 2026-11-29_03-38-33,
``model_2800.pt`` (its wheel lock 1.05-2.55 N m, about this phase's fixed
1.0-2.5; later checkpoints froze on launches, below).
The rewards below were tuned on the 50-frame Phase 1 run 2026-11-23_22-34-19,
``model_3000.pt``, which the numbers quote.

The warm start resets the step counter, so Phase 1's schedules would run
again from their start values. Here:
Wheels
  - Soft lock fixed at Phase 1's end range, 1.0-2.5 N m per env (play
    1.75), ``wheel_lock_ramp`` removed; the wheel motor stays off (Phase 1's
    ``wheel_motor_off``).
Rewards
  - Phase 1's weight ramps removed, weights fixed at their end values:
    ``wheel_contact_slip`` -2, ``action_rate`` -0.04,
    ``wheel_landing_approach_slip`` -3, ``wheel_landing_impulse`` -0.02
    (``heading_hold`` and ``wheel_landing_impulse``'s braking-only
    option: below).
Events
  - Payload and pushes at full strength from iteration 0: the donor trained
    at full (Phase 1's payload envelope and push scale reach 1.0 by
    iteration 2000). Phase 1 holds both off until 1200 while its trot forms.
Rewards added
  - ``hip_abduction_splay`` -10 per rad: per pair (front, rear) the in/out
    part of the two hips, ``(q_L - q_R) / 2`` (all hip axes +x, so < 0 is
    both wheels in), on a 0.4 s average, charged past 2 deg. The lean part
    ``(q_L + q_R) / 2`` (payload COM, turns) is free, and steps average out.
    model_3000 held the rear hips 9-10 deg in at 3-3.5 m/s (peaks 15 deg) and
    the front 3-4 deg out at 1-2 m/s, with and without sensor noise; at the
    3 m/s posture this is ~-1.2/s against ~5-6/s of tracking.
    ``axle_track_width`` (-5, the same narrowing through the axle positions,
    ~-0.5/s there) stays as Phase 1's.
Rewards changed
  - ``heading_hold`` -4 (Phase 1 ends at -2) with ``keep_ref_on_resample``:
    a resample keeps the heading reference when the old and new yaw
    commands are both within 0.35 rad/s, so slow drift builds up over the
    episode (it reset every 4-5 s, capping the error near 3 deg, ~-0.07/s).
    model_3000 drifted 6-9 deg per 10 s at 1-3 m/s with encoder bias and
    observation noise (0.4-1.4 without): ~-0.3/s now. The 1 s actor history
    sees a drift this size in the gyro. Error clip 0.5 -> 1.0 rad: with the
    reference kept, run 2026-11-24_16-42-07 drifted ~50 deg per 10 s on
    +-1 m/s lateral commands, past the 0.5 rad (28.6 deg) clip where the
    penalty stops growing and nothing pulls the heading back.
  - ``wheel_landing_impulse`` at Phase 1's end weight and window (-0.02,
    40 ms) with ``braking_only``: only the force opposing the trunk's
    horizontal motion. Phase 1's any-direction version also charged the
    push-off, which starts ~15 ms into the ~70 ms stance; braking only it
    is ~-0.2/s on model_3000's gait at 3 m/s against Phase 1's ~-0.55/s.
    Run 2026-11-24_16-42-07 had -0.1, braking only, 20 ms (~-0.55/s): the
    policy halved its touchdown braking with short, quick steps (260-300
    touchdowns per 10 s against ~165) and lost 0.5-1.2 m/s at 3-3.5 m/s.
    ``wheel_landing_approach_slip`` (-3) charges the cause, the foot's
    speed over the ground at touchdown.
Launches from rest (Phase 1 run 2026-11-29_03-38-33: from model_2900 on,
a step to 2.5-3 m/s from a settled stance stalled or froze, while ramped
commands still reached 2.7-2.95 m/s; model_2800, the last clean launcher,
is the donor)
  - Launch lane (``rel_launch_envs`` 0.12 per resample): a 2-4 s rest, then
    a straight step to 80-100 % of the column's cap for a normal segment.
    The uniform draw rarely gives a step near the cap from a settled
    stance. Logged as ``Metrics/twist/launch_*``: launch_frac_sum /
    launch_n is the mean v_x / cmd_x 3 s into a step, launch_stall /
    launch_n the share below 30 %.
  - Speed caps scored after a settle that grows with the speed step:
    0.5 s + |cmd_xy - v_xy| / 1.4 m/s^2, at most 3 s (Phase 1: a fixed
    1.0 s; Phase 3's values). A 3 m/s launch is scored from 2.6 s.
  - ``command_stall`` -2 per m/s: the shortfall below half a moving
    command (> 0.5 m/s) once that settle has passed. Frozen under a 3 m/s
    step it costs 3/s on top of the ~1.4/s of tracking forgone; a fall
    costs 4 once plus the rest of the 25 s episode, so freezing was the
    safe answer.
Curriculum
  - Speed caps start at model_2800's (training, iterations 2740-2800, the
    lowest in that window): flat 3.4, uneven 3.1, blocks 1.8 m/s. From 0.5 m/s
    the cap took ~800 iterations to climb back (the 50-frame Phase 2), and
    meanwhile trained only low speeds; forward commands are drawn uniformly
    on [-min(1, cap), cap] per column, so a high start cap still samples low
    speeds. Terrain rows restart from row 0 (curriculum state is not in
    checkpoints).
  - The 50-frame Phase 2b (leaky heading reference, start caps, full payload
    and pushes) is merged here without the leak: the critic now observes the
    heading error, and the 20-frame donor already holds lateral heading.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.tasks.velocity.mdp.commands import XTerraVelocityCommandCfg

from .env_cfgs import LEG_ORDER
from .phase1_env_cfg_split_head import (
    _ACTION_RATE_WEIGHT,
    _CONTACT_SLIP_WEIGHT,
    _LANDING_APPROACH_WEIGHT,
    _LANDING_IMPULSE_WEIGHT,
    _WHEEL_LOCK_END,
    _WHEEL_LOCK_PLAY,
    _wheel_lock_event,
    dhav1w_phase1_split_head_env_cfg,
)

# ---- wheels ----
_WHEEL_LOCK = _WHEEL_LOCK_END  # N m per env, Phase 1's end range

# ---- curriculum ----
_START_CAPS = {"flat": 3.4, "uneven": 3.1, "blocks": 1.8}  # m/s, model_2800's

# ---- rewards: Phase 1's ramp end values, fixed ----
_FIXED_WEIGHTS = {
    "wheel_contact_slip": _CONTACT_SLIP_WEIGHT[1],
    "action_rate": _ACTION_RATE_WEIGHT[1],
    "wheel_landing_approach_slip": _LANDING_APPROACH_WEIGHT[1],
    "wheel_landing_impulse": _LANDING_IMPULSE_WEIGHT[1],
}
_HIP_SPLAY_WEIGHT = -10.0  # per rad past the band, summed over the two pairs
_HIP_SPLAY_BAND = 0.035  # rad (2 deg), on the averaged in/out part
_HIP_SPLAY_TAU = 0.4  # s
_HEADING_HOLD_WEIGHT = -4.0  # Phase 1 ends at -2
_HEADING_MAX_ERR = 1.0  # rad (Phase 1: 0.5)
_STALL_WEIGHT = -2.0  # per m/s of shortfall below _STALL_MIN_RATIO x command
_STALL_MIN_CMD = 0.5  # m/s
_STALL_MIN_RATIO = 0.5

# ---- commands: launches from rest ----
_LAUNCH_ENVS = 0.12  # chance per resample of a rest + step
_LAUNCH_REST_S = (2.0, 4.0)
_LAUNCH_BAND_FRAC = 0.2  # step on [0.8, 1.0] x cap
_BAND_SETTLE_S = 0.5  # s, fixed part of the speed judge's settle (Phase 1: 1.0)
_BAND_SETTLE_ACCEL = 1.4  # m/s^2, the settle grows by speed step / this
_BAND_SETTLE_MAX_S = 3.0  # s


def dhav1w_phase2_split_head_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase1_split_head_env_cfg(play=play)

    # ================= wheels: soft lock at its end range =================
    cfg.events["wheel_lock"] = _wheel_lock_event(_WHEEL_LOCK_PLAY if play else _WHEEL_LOCK)
    cfg.curriculum.pop("wheel_lock_ramp", None)  # play builds have no curricula

    # ================= rewards: ramps removed, end weights =================
    for name, weight in _FIXED_WEIGHTS.items():
        cfg.curriculum.pop(f"{name}_ramp", None)
        cfg.rewards[name].weight = weight

    # ================= rewards: heading held across slow resamples =================
    cfg.curriculum.pop("heading_hold_ramp", None)
    heading = cfg.rewards["heading_hold"]
    heading.weight = _HEADING_HOLD_WEIGHT
    heading.params = {**heading.params, "keep_ref_on_resample": True, "max_err": _HEADING_MAX_ERR}

    # ================= rewards: braking at touchdown only =================
    landing = cfg.rewards["wheel_landing_impulse"]
    landing.params = {**landing.params, "braking_only": True}

    # ================= rewards: posture =================
    cfg.rewards["hip_abduction_splay"] = RewardTermCfg(
        func=xr.hip_abduction_splay,
        weight=_HIP_SPLAY_WEIGHT,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=tuple(f"{leg}_hip_joint" for leg in LEG_ORDER), preserve_order=True
            ),
            "band": _HIP_SPLAY_BAND,
            "tau": _HIP_SPLAY_TAU,
        },
    )

    # ================= rewards: no standing still under a moving command =================
    cfg.rewards["command_stall"] = RewardTermCfg(
        func=xr.command_stall,
        weight=_STALL_WEIGHT,
        params={"command_name": "twist", "min_cmd": _STALL_MIN_CMD, "min_ratio": _STALL_MIN_RATIO},
    )

    if play:
        return cfg

    # ================= commands: launches from rest, scored =================
    twist = cfg.commands["twist"]
    assert isinstance(twist, XTerraVelocityCommandCfg)
    twist.rel_launch_envs = _LAUNCH_ENVS
    twist.launch_rest_s = _LAUNCH_REST_S
    twist.launch_band_frac = _LAUNCH_BAND_FRAC
    twist.band_settle_s = _BAND_SETTLE_S
    twist.band_settle_accel = _BAND_SETTLE_ACCEL
    twist.band_settle_max_s = _BAND_SETTLE_MAX_S

    # ================= curriculum: speed caps from the donor =================
    speed = cfg.curriculum["speed_terrain_levels"]
    speed.params = {**speed.params, "start_cap_by_column": dict(_START_CAPS)}

    # ================= events: payload and pushes at full from iteration 0 =================
    payload = cfg.curriculum["payload"].params
    payload["hold_steps"] = 0
    payload["start"] = 1.0
    push = cfg.curriculum["push_ramp"].params
    push["start_step"] = 0
    push["end_step"] = 0

    return cfg
