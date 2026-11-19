"""SprintTrotStrideLegClearFlyTrotLongFlightPitchHwSafe: LongFlight with the
trunk pitch held near the optimised gait's at speed, and HwSafe's hardware
terms.

1. Pitch. The sprint lean has grown stage by stage. Median nose-down pitch at
   cruise in the scenario sweep (dash flat / uneven 4 cm / step 10 cm): 35900
   +6.5 / +6.7 / +8.7 deg, 36899 +10.0 / +10.7 / +15.5, FlyTrot 36400
   +9.3 / +9.3 / +10.5, 37000 +12.2 (uneven) / +13.7 (step); p95 on the step
   17-21 deg. The trajectory optimisation's gait
   (``analysis/feasibility/trot_v<v>_p<kg>_t1.json``) leans the other way:
   2-6 deg nose UP unloaded, ~1-3 deg with 15 kg. The only attitude term,
   ``flat_orientation`` (-2.5 x sin^2), charges ~0.08 /s at 10 deg against
   ~8 /s of speed pay, so leaning costs almost nothing.

   New ``sprint_pitch``: ``relu(|pitch - P*| - PITCH_BAND)^2`` [rad^2] x
   ``PITCH_WEIGHT``, ``P*`` the TO's mean pitch for the commanded speed and
   payload (clamped to the 5.0 m/s value below it), gated in from 3.2 to
   4.2 m/s on every terrain column. 36899's +10 deg at 5.5 m/s (P* -4 deg)
   costs ~0.7 /s; inside the band it costs nothing. ``flat_orientation`` is
   unchanged.

2. HwSafe terms (``sprint_trot_stride_leg_clear_hw_safe_h12_env_cfg.py``):
   calf end stop -10 -> -80, calf and wheel speed past no-load -15 each. The
   FlyTrot line dropped them, and its sweeps fail on self-collision again
   (36400: 19, 36500: 14 of 114 runs, vs 2 for HwSafe 36899).

Everything else is LongFlight (flight pay for flights over 30 ms only), with
FlyTrot's exploration RL cfg. Same network, so any MoE H12 checkpoint resumes.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .sprint_trot_stride_leg_clear_fly_trot_long_flight_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_long_flight_h12_env_cfg,
)
from .sprint_trot_stride_leg_clear_hw_safe_h12_env_cfg import (
    CALF_NO_LOAD_WEIGHT,
    CALF_STOP_WEIGHT,
    NO_LOAD_SCALE,
    WHEEL_NO_LOAD_WEIGHT,
)
from .sprint_trot_stride_leg_clear_to_gait_h12_env_cfg import KG_GRID, V_GRID

# TO mean pitch over a stride [deg, + nose down], (min + max) / 2 of pitch_deg in
# trot_v<v>_p<kg>_t1.json; rows KG_GRID (0, 15 kg), columns V_GRID (5.0 ... 7.0 m/s)
PITCH_GRID_DEG = ((-2.35, -4.05, -5.60, -5.30, -6.05), (-0.80, -2.10, -2.90, -2.00, -0.55))
PITCH_GRID = tuple(tuple(round(d * 3.141592653589793 / 180.0, 5) for d in row) for row in PITCH_GRID_DEG)
PITCH_BAND = 0.0524  # [rad] 3 deg free either side of the TO pitch
PITCH_WEIGHT = -20.0
PITCH_V = (3.2, 4.2)  # gate on the commanded vx [m/s]


def dhav1w_sprint_trot_stride_leg_clear_fly_trot_long_flight_pitch_hw_safe_h12_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_sprint_trot_stride_leg_clear_fly_trot_long_flight_h12_env_cfg(play=play)
    R = cfg.rewards
    R["sprint_pitch"] = RewardTermCfg(
        func=xr.sprint_pitch_to, weight=PITCH_WEIGHT,
        params={"command_name": "twist", "v_grid": V_GRID, "kg_grid": KG_GRID, "pitch_grid": PITCH_GRID,
                "band": PITCH_BAND, "v0": PITCH_V[0], "v1": PITCH_V[1],
                "terrains": tuple(cfg.scene.terrain.terrain_generator.sub_terrains), "payload_event": "payload"},
    )
    # HwSafe's hardware terms, as in dhav1w_sprint_trot_stride_leg_clear_hw_safe_h12_env_cfg
    R["calf_limit_overrun"].weight = CALF_STOP_WEIGHT
    R["calf_over_no_load"] = RewardTermCfg(
        func=xr.joint_speed_over_no_load, weight=CALF_NO_LOAD_WEIGHT,
        params={"scale": NO_LOAD_SCALE, "asset_cfg": SceneEntityCfg("robot", joint_names=(".*_calf_joint",))},
    )
    R["wheel_over_no_load"] = RewardTermCfg(
        func=xr.joint_speed_over_no_load, weight=WHEEL_NO_LOAD_WEIGHT,
        params={"scale": NO_LOAD_SCALE, "asset_cfg": SceneEntityCfg("robot", joint_names=(".*_wheel_joint",))},
    )
    return cfg
