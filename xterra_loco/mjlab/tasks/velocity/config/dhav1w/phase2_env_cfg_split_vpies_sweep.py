"""dhav1w split-head VPIES ladder, stage 2 / Phase 2 "sweep" (Exp A3): Phase 2's
fast trot kept, the wheel-side fixes of the stroke stage added, and the legs'
stroke paid per stance.

Builds on :func:`.phase2_env_cfg_split_vpies_stroke.dhav1w_phase2_split_vpies_stroke_env_cfg`
and takes back the stroke stage's leg-side changes. Train with
:func:`.split_vpies_sweep_rl_cfg.dhav1w_split_vpies_sweep_ppo_runner_cfg`,
warm-started from Phase 2 run 2026-11-18_13-34-29 ``model_1500.pt`` (the
stroke stage warm-started from it too). Rewards and the CaT constraints
change; the actor, critic, actions, actuators, robot model and deploy
contract do not, so the strict warm start loads.

Why (runs 2026-11-21_13-51-47_stroke + resume, 2026-11-22_17-09-08_stroke2):
Phase 2's fast trot (model_1500, 5 m/s command, 4.96 m/s: ~5 strides/s, duty
~0.2, rear calves at 9.1-9.9 rad/s against a 9.52 no-load) became a 3
strides/s gait with the knee folding in stance (stroke stage, 4.16 m/s) and
then slid to a 3.7 m/s flat cap (stroke 2). The stroke stage's leg-side
changes worked against that trot: the CaT calf-speed limit (from 0.9 x
no-load) took the knee speed the cadence came from, the duty floor asked for
ground time a duty-0.2 trot does not have (met by chatter, then priced), and
the flight pay cap (0.10 s, 4 cm) paid less than a 5 Hz swing (~0.16 s).
Its wheel-side changes worked: slip +0.29 (braking) -> -0.13 m/s (thrust),
wheel share 2.57 -> 2.84 m/s.

Changes against the stroke stage
  1. CaT: calf-speed constraint off; the same-side wheel-gap constraint stays.
     The knee keeps Phase 2's soft limit, ``joint_velocity_reserve`` (-0.5,
     from 0.85 x no-load).
  2. ``stance_duty_floor`` and ``stance_thigh_power`` removed.
  3. Flight pay back to Phase 2's: ``wheel_air_time`` and ``swing_clearance``
     params copied from the Phase 2 config (0.25 s, 8 cm).
  4. ``stance_sweep`` (+1.0, new): stroke length per stance, paid at
     lift-off, inside a +-8 cm window around each axle's default-pose
     position under its hip, substep contact fraction, and no pay for a
     stance with net braking impulse (no slip gate: see the term).
     Exp A's model_2100 at 4.5 m/s: 8.6 cm per stance, rear stances braking
     on net 60 % of the time (front 10-17 %), 0.11 paid m/s per wheel. Normalised to paid metres per
     second per wheel, so a Phase 2 stride (~9 cm at ~5 Hz) pays ~0.3/s
     against ~1.4/s of forward tracking.
Kept from the stroke stage: ``touchdown_rim_match``, ``wheel_braking_slip``,
``wheel_contact_slip`` -0.5, ``leg_negative_power``, termination -500,
``self_collision`` as a curriculum fall.

Watch: flat cap past Phase 2's, ``Episode_Reward/stance_sweep`` rising,
falls and self-contact ~1 %; stride_diag: cadence ~5 strides/s kept, stroke
up, slip <= 0.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.assets.dhav1w import DHAV1W_WHEEL_RADIUS
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .env_cfgs import AXLE_SITES, LEG_ORDER
from .phase2_env_cfg_split_vpies import dhav1w_phase2_split_vpies_env_cfg
from .phase2_env_cfg_split_vpies_stroke import dhav1w_phase2_split_vpies_stroke_env_cfg
from .split_vpies_sweep_rl_cfg import dhav1w_split_vpies_sweep_ppo_runner_cfg

_SPLIT_SPEED = dhav1w_split_vpies_sweep_ppo_runner_cfg().actor.split_cap * DHAV1W_WHEEL_RADIUS

# ---- 4. sweep ----
_SWEEP_WEIGHT = 1.0
# Axle x ahead of the thigh-link origin, standing on flat ground at the
# default pose after 1.2 s of zero actions (m, LEG_ORDER FL FR RL RR; this
# env on CPU, 4 envs: +0.039 +0.039 -0.061 -0.058; at spawn +0.008 / -0.082).
_SWEEP_CENTER = (0.04, 0.04, -0.06, -0.06)
_SWEEP = {"window_half": 0.08, "min_stroke": 0.03, "contact_force": 10.0, "max_slip": None}
_GATE_FWD = {"v0": _SPLIT_SPEED + 0.1, "v1": _SPLIT_SPEED + 0.3, "gate_on": "vx"}


def dhav1w_phase2_split_vpies_sweep_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase2_split_vpies_stroke_env_cfg(play=play)
    phase2 = dhav1w_phase2_split_vpies_env_cfg(play=play)

    # ================= 1. CaT: wheel gap only =================
    cat = cfg.observations["cat"].terms["cat_delta"]
    cat.params = {**cat.params, "use_calf_speed": False}

    # ================= 2. no duty floor, no thigh power =================
    cfg.rewards.pop("stance_duty_floor")
    cfg.rewards.pop("stance_thigh_power")

    # ================= 3. Phase 2 flight pay =================
    for name in ("wheel_air_time", "swing_clearance"):
        cfg.rewards[name].params = dict(phase2.rewards[name].params)

    # ================= 4. pay the stroke per stance =================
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
            **_SWEEP,
            **_GATE_FWD,
        },
    )

    return cfg
