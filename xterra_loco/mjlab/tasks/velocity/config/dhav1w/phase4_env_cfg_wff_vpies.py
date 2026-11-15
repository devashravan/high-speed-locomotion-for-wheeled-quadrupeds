"""dhav1w wheel feed-forward VPIES ladder, Phase 4: hold Phase 3's speed
under the problem statement's payload, COM shift and pushes.

Builds on :func:`.phase3_env_cfg_wff_vpies.dhav1w_phase3_wff_vpies_env_cfg`
(commands, rewards, terrain and the other randomisation stay). Actor, critic
and label groups are untouched, so this phase warm-starts from a Phase 3
checkpoint (run 7's model_600). Standalone: nothing is imported from the
4389 ladder.

Why. The speed attempts on top of Phase 3 (a 6 m/s ceiling with stronger
stroke terms, then a front-thigh power reward) did not beat model_600's
~4.9 m/s, so this phase keeps its speed and makes it robust instead. The PDF
asks for >= 10 kg on top with the robot's COM moved >= +-7 cm in x / y and
+14 cm in z, and survives a 250 N lateral push for 0.1 s. Phase 1's payload
event scaled the trunk's mass (-1.1..+11 kg, kept at the trunk's own centre)
and moved the trunk's COM by +-7 / -3..+14 cm; the trunk is a third of the
robot, so the robot's COM moved only +-2.5..3.9 cm in x / y and up to
+4.9..7.5 cm in z. model_600 in plain MuJoCo (eval_scenario_dhav1w.py, 5.5 m/s
command, 100 m dash, line hold; the eval places a 10 kg box where it moves the
whole robot's COM by the given shift):

    nominal                                       4.86 m/s
    10 kg centred / COM +7 cm x / -7 x / +14 z    4.70 / 4.25 / 4.57 / 4.64
    10 kg, COM +3 / +5 / +7 cm y                  4.5 / 4.1 / 3.7, rolls 2-5 deg
    10 kg, COM +7 x +7 y +14 z                    falls (roll) at 13.5 m
    10 kg, COM +7 y +14 z, 4 x 250 N pushes       falls (roll) at 68 m
    same payload, 8 cm uneven ground, 4 m/s        falls (roll) at 23 m
    4 x 250 N pushes, no payload                  ok (0.7 s recovery standing)
    15 / 20 / 25 kg centred                       4.64 / 4.57 / 4.28, knee <= 66 N m
    friction 0.3; 5-20 ms latency + kp x0.85 +
      torque x0.9 + obs noise + encoder bias      4.50; 4.77

Every fall was a roll with the COM to one side.

Events
  - ``payload`` replaces ``base_inertia``: a 0-25 kg box (half-size 10 x 8 x
    5 cm, the eval's) bolted to the trunk, 20 % of envs unloaded, placed to
    shift the whole robot's COM by U(+-8 cm) x / y and U(0, +16 cm) z (the
    PDF's +-7 / +14 with a margin), clamped to x +-30 cm, y +-25 cm and
    11-40 cm above the base origin (on top of the trunk, whose top is at
    +5.7 cm). Heavy payloads get the full shift; light ones hit the clamp.
    Mass, COM and inertia of trunk + box are exact.
  - ``payload_envelope`` curriculum: the upper mass bound and every shift
    range start at half (12.5 kg, +-4 cm / +8 cm) and reach full over 800
    iterations. Phase 1's notes: 4389's Phase 2, given the full Phase-1-era
    envelope from step 0, learnt a braced stance everywhere.
  - ``push_force`` 150-300 N (Phase 3: 150-250) every 3-6 s (5-10): 20 %
    over the PDF's 250 N, 2-3 pushes per 10 s episode instead of 1-2.
  - Unchanged: friction 0.25-1.5, encoder bias, yaw moment, actuator delay,
    observation noise. model_600 already handles them.
Commands and curriculum
  - Phase 3's: target 5.5 m/s, uneven 4.4, blocks 2.0, sprint lane 3.5-5.5.
  - Caps start at 4.4 / 4.2 / 1.2 m/s (flat / uneven / blocks), where run 7
    was at iteration 600, instead of Phase 2's ceilings.
Rewards
  - Phase 3's, unchanged.

Judge a run with the robustness battery (eval_scenario_dhav1w.py: 10 kg at
+-7 / +14 cm, 25 kg centred, 250 N pushes with and without payload, 8 cm
uneven ground with payload): the three falls above should survive, with the
nominal dash held near 4.8 m/s. Watch ``Curriculum/payload/envelope``, the
fall terminations and the flat cap: the fall gate (raise <= 6 %) holds the
caps back if the heavier randomisation makes falls more common.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as xdr
from xterra_loco.mjlab.tasks.velocity.mdp.curriculums import payload_envelope

from .phase3_env_cfg_wff_vpies import dhav1w_phase3_wff_vpies_env_cfg

# ---- speed: where run 7 was at iteration 600 (model_600, the donor) ----
_START_CAPS = {"flat": 4.4, "uneven": 4.2, "blocks": 1.2}  # m/s

# ---- payload: a box on top of the trunk ----
_PAYLOAD_MASS = (0.0, 25.0)  # kg
_PAYLOAD_ZERO_FRAC = 0.2
# Shift of the WHOLE robot's COM the payload is placed to produce [m]
# (PDF: >= +-7 cm x / y, +14 cm z).
_PAYLOAD_COM_SHIFT_XY = (-0.08, 0.08)
_PAYLOAD_COM_SHIFT_Z = (0.0, 0.16)
# Where the box may sit, base frame [m]: on top of the trunk (top at +0.057,
# box half-height 0.05), within reach of its mounts.
_PAYLOAD_POS_MIN = (-0.30, -0.25, 0.11)
_PAYLOAD_POS_MAX = (0.30, 0.25, 0.40)
_PAYLOAD_HALF_SIZE = (0.10, 0.08, 0.05)  # m, eval_scenario_dhav1w.py's box
# The nominal robot at its default stance, base frame (eval_scenario_dhav1w.py's
# robot_com_in_base): the reference the shift is measured from.
_ROBOT_MASS = 22.914  # kg
_ROBOT_COM = (-0.031, 0.0, -0.086)  # m
# Envelope ramp: half -> full over 800 iterations of 24 steps.
_PAYLOAD_ENVELOPE_START = 0.5
_PAYLOAD_RAMP_STEPS = 800 * 24

# ---- pushes ----
_PUSH_FORCE_N = (150.0, 300.0)  # Phase 3: (150, 250); PDF: 250 N for 0.1 s
_PUSH_COOLDOWN_S = (3.0, 6.0)  # Phase 3: (5, 10)


def dhav1w_phase4_wff_vpies_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase3_wff_vpies_env_cfg(play=play)
    if play:
        # The nominal robot, as every phase plays it.
        return cfg

    # ================= events =================
    del cfg.events["base_inertia"]
    cfg.events["payload"] = EventTermCfg(
        func=xdr.payload_on_top,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=("base",)),
            "mass_range": _PAYLOAD_MASS,
            "com_shift_x": _PAYLOAD_COM_SHIFT_XY,
            "com_shift_y": _PAYLOAD_COM_SHIFT_XY,
            "com_shift_z": _PAYLOAD_COM_SHIFT_Z,
            "pos_min": _PAYLOAD_POS_MIN,
            "pos_max": _PAYLOAD_POS_MAX,
            "robot_mass": _ROBOT_MASS,
            "robot_com": _ROBOT_COM,
            "half_size": _PAYLOAD_HALF_SIZE,
            "zero_frac": _PAYLOAD_ZERO_FRAC,
            "envelope": _PAYLOAD_ENVELOPE_START,
        },
    )
    push = cfg.events["push_force"]
    push.params = {**push.params, "force_magnitude": _PUSH_FORCE_N, "cooldown_s": _PUSH_COOLDOWN_S}

    # ================= curriculum =================
    cfg.curriculum["payload"] = CurriculumTermCfg(
        func=payload_envelope,
        params={
            "event_name": "payload",
            "start": _PAYLOAD_ENVELOPE_START,
            "ramp_steps": _PAYLOAD_RAMP_STEPS,
        },
    )
    cfg.curriculum["speed_terrain_levels"].params["start_cap_by_column"] = dict(_START_CAPS)

    return cfg
