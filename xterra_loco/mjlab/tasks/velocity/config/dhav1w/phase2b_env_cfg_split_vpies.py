"""dhav1w split-head VPIES ladder, stage 1 / Phase 2b: wheels still soft-locked,
a short fine-tune of Phase 2 for heading drift on lateral commands.

Builds on :func:`.phase2_env_cfg_split_vpies.dhav1w_phase2_split_vpies_env_cfg`
(everything as Phase 2 unless listed). Train with
:func:`.split_vpies_rl_cfg.dhav1w_split_vpies_softlock_warm_ppo_runner_cfg`,
warm-started from Phase 2 run 2026-11-24_23-40-10, ``model_1600.pt``
(flat 2.00 / 2.46 / 2.86 m/s at 2.0 / 2.5 / 3.0 commands, rear hips +-2.4 deg
at 3 m/s, forward yaw drift +0.6 deg per 10 s; pure lateral +-1 m/s drifted
+21 / -16 deg per 10 s, model_3000 +1.9 / +2.8). About 500-1000 iterations.

Rewards changed
  - ``heading_hold``: leaky reference (``ref_tau`` 1 s), weight -4, 1 rad
    clip and ``keep_ref_on_resample`` as Phase 2. Neither the actor nor the
    critic observes the heading reference; Phase 2's kept reference charged
    drift built up over many seconds, past the actor's 1 s history, so the
    sign of the error was unobservable. Lateral commands (~5 % of the fleet,
    pure) got worse while forward ones improved. With the leak a steady
    drift r settles at an error of ~r x 1 s, the drift the actor can see:
    ~-0.07/s per deg/s of drift at -4, about Phase 1's strength (reset every
    ~4.5 s at -2: ~-0.08/s per deg/s).
Curriculum
  - Speed caps start at model_1600's (training, iterations 1500-1650): flat
    3.2, uneven 2.9, hurdles 1.4, blocks 1.2 m/s. Phase 2 climbed from
    0.5 m/s, ~800 iterations to reach 2.8 on flat, most of a short
    fine-tune. Terrain rows still restart from row 0.
Events
  - Payload and pushes at full strength from iteration 0 (Phase 2 ramps
    them over 500 iterations; the donor trained at full).
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from .phase2_env_cfg_split_vpies import dhav1w_phase2_split_vpies_env_cfg

# ---- rewards ----
_HEADING_REF_TAU = 1.0  # s, the actor's history length (50 frames at 50 Hz)

# ---- curriculum ----
_START_CAPS = {"flat": 3.2, "uneven": 2.9, "hurdles": 1.4, "blocks": 1.2}  # m/s, model_1600's


def dhav1w_phase2b_split_vpies_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase2_split_vpies_env_cfg(play=play)

    # ================= rewards: heading drift the actor can see =================
    heading = cfg.rewards["heading_hold"]
    heading.params = {**heading.params, "ref_tau": _HEADING_REF_TAU}

    if play:
        return cfg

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
