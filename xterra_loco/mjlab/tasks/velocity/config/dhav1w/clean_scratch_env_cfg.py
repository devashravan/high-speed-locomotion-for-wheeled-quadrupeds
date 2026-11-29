"""CleanScratch-1 (25 Nov, the team lead + ChatGPT rounds 35-47): a fresh policy trained on today's PS task from random weights.

The contract is ``plans/CLEAN_SCRATCH_PLAN_FINAL.md`` (two independent plans, reconciled). In short:

* Why: 20d @370 carries ~24k updates of shifting objectives; its 12 deg launch dip and narrow flying trot are inherited
  and penalties, launch imitation, soups and a spacing-only arm all failed to change them without costing obstacle
  wheel spacing. The team lead: from scratch; tracking first (low speed, yaw, turning at speed, no overshoot); a 9 m/s
  ceiling; wheels never closer than @370; robot-robot contact ends the episode; the terrain level rises WITH the speed
  caps to the top row; train on the shapes the judge uses.
* Base: ``_meas_env_cfg(False, "stab2")`` (measured leg law in every env, 50 Hz, delayed actuators, deploy gains and
  action scales). Actor history 12 frames.
* Ground: three CLASSES carry the speed caps (flat, rough, obstacles); six tile kinds inside them (TILES): flat,
  random noise, bumps and potholes, random blocks and pits, bars, steps. 20 rows, heights 2 -> 10 cm, start on row 0.
* Commands (``ScratchCommand``): what the actor observes IS what the rewards score. The emitted command is the sampled
  request with ||xy|| clipped to the earned cap of the class under the robot (0.3 s hysteresis) and to the payload cap
  when loaded, and its yaw clipped to min(yaw cap, a_lat / |vx|). FREE episodes ignore the hazard and payload caps,
  EXTREME ones also the yaw limit, STACKED ones are FREE with an exact 10 kg corner load; none of these is examined.
* Exams (two passing windows promote, two failing demote, 480 actions between changes): four speed caps to 9 m/s, yaw
  cap 1 -> 2 rad/s, lateral acceleration 2 -> 4 m/s^2, terrain rows 0 -> 19, payload tier 1 -> 3. A speed sample
  counts in the top 10 % of its cap, settled, and (rough / obstacles) on a row at least ``row_req(cap) - 2``; an
  attempt starts at the first near-cap step, so a fall before settling still counts. A hazard cap is promoted only if
  its class's mean row and 75 % coverage have reached the next speed's row, every tile kind gave >= 20 % of the
  samples, and above 6 m/s half of them are from row 19. The flat cap is held while a hazard cap is more than 1.5 m/s
  behind or a low-speed / lateral / yaw / standing competency has regressed.
* Rows: a hazard robot's slow dash (1-2.5 m/s) is examined from 2 m after its spawn point to the forward edge of its
  tile; flat robots copy the row of a random hazard robot.
* Rewards: tracking kernels 1.5 (sigma_x = clip(0.12 |c|, 0.15, 1), sigma_y 0.18, sigma_yaw = clip(0.25 |c|, 0.15,
  0.35)), x linear 1.5 on max(|c|, 2), progress 0.25 capped at the command; speed relaxations on
  min(|command|, achieved speed + 0.5); standing, launch-dip and wheel-spacing terms from update 0; no stance
  retraction, no air-dwell terms, no imitation of an old policy.
* Terminations: trunk-ground contact, tilt >= 70 deg, bad root state and - from update 0 - any robot-robot contact.
  A leg link on the ground is a -4 penalty and blocks promotions.

Not in this file yet (plan section 14, each needs a runtime validation first): friction redrawn per reset, friction
patches and split friction, Kp / Kd / torque scaling.
"""
import dataclasses
import importlib
import math
import os
from dataclasses import dataclass

import torch
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from mjlab.envs.mdp.events import reset_root_state_uniform
from mjlab.managers import CurriculumTermCfg, TerminationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as base_rewards
from xterra_loco.mjlab.tasks.velocity.mdp.commands import XTerraVelocityCommand, XTerraVelocityCommandCfg
from xterra_loco.mjlab.tasks.velocity.mdp.domain_randomization import horizontal_push_impulse
from xterra_loco.mjlab.terrains.bars import BoxBarsTerrainCfg
from xterra_loco.mjlab.terrains.potholes import HfBumpsPotholesTerrainCfg

from .phase4_arm16b_env_cfg import _a16b_wheel_margin
from .phase4_arm20a_env_cfg import _leg_ids, _wheel_ids, stand_height_cost, stand_pose_cost
from .phase4_arm20e_env_cfg import dip_cost
from .phase4_arm20g_env_cfg import RunningMean, fa_cost, min_cost, spacing_b, track_cost
from .phase4_gait_env_cfg import _meas_env_cfg
from .phase4_motor_env_cfg import PEN_GROUPS, _runner

# ------------------------------------------------------------------ constants (the recipe)
HISTORY = 12
X_MIN, X_MAX, X_REVERSE = 1.0, 9.0, 1.0
CLASSES = ("flat", "random_rough", "obstacles", "payload")
FLAT, ROUGH, OBSTACLES, PAYLOAD = 0, 1, 2, 3
# Six tile kinds (columns, in this order; share of the robots) inside the three ground classes. The flat column sits
# between the judge's bumps-and-potholes pattern and the full-width steps, so an aimed crossing enters one of them.
TILES = {"obstacles": 0.15, "bars": 0.12, "bumps_potholes": 0.13, "flat": 0.35, "steps": 0.13, "random_rough": 0.12}
TILE_CLASS = {"flat": FLAT, "random_rough": ROUGH, "bumps_potholes": ROUGH, "obstacles": OBSTACLES, "bars": OBSTACLES,
              "steps": OBSTACLES}
HAZARD_TILES = tuple(k for k in TILES if k != "flat")
OBSTACLE_HEIGHT = (0.02, 0.10)                 # blocks, bars, steps, bumps and potholes: row 0 -> row 19
BAR_DEPTH, BAR_GAP = (0.05, 0.10), (1.5, 2.5)  # thin bars across the path (box faces: a real kerb)
STEP_DEPTH, STEP_GAP = (1.0, 2.5), (1.0, 2.5)  # platforms: a kerb up, then a kerb down
# ---- speed exams
EXAM_BAND, EXAM_MEAN, EXAM_HI, EXAM_HI_SHARE = 0.90, 0.94, 0.97, 0.20
EXAM_SETTLE_S, EXAM_CHANGE_S, TILE_HYST_S = 3.0, 1.5, 0.3
MIN_KIND_SHARE, ROW19_SHARE, ROW19_FROM = 0.20, 0.50, 6.0
EXACT_SHARE = 0.20                             # payload tier 3: of the speed samples from exact 10 kg corner loads
FLAT_GATE = {"p_err": 0.10, "p_fall": 0.05, "p_con": 0.05, "d_err": 0.25, "d_fall": 0.15, "d_con": 0.20, "cnt": 50000.0,
             "eps": 200.0}
HAZ_GATE = {"p_err": 0.25, "p_fall": 0.10, "p_con": 0.05, "d_err": 0.40, "d_fall": 0.25, "d_con": 0.20, "cnt": 20000.0,
            "eps": 100.0}
EXAM_WINDOWS, COOLDOWN_STEPS = 2, 480
# ---- terrain keeps pace with speed (the team lead 25 Nov)
ROW_FULL_CAP, ROW_SLACK, FLAT_LEAD = 6.0, 1, 1.5
ROW_COVER_BACK, ROW_COVER_MIN = 2, 0.75
ROW_EXAM_SHARE, LONG_DASH_SHARE = 0.40, 0.15              # of a hazard robot's episodes
ROW_EXAM_V, ROW_START_M, EXIT_RESET_S = (1.0, 2.5), 2.0, 2.0
ROW_MIN_RUN_M, ROW_MAX_CROSS_M = 6.0, 2.0                 # a valid row exam: measured run, sideways error at the exit
# Top-row hazard dashes that start one row back. A dash from the centre of a top-row tile settles only after it has
# left the tile, so its samples are row-18 samples; a run-up's samples are row-19 samples. The row-19 share of the
# samples is therefore about this fraction, and the exam asks for ROW19_SHARE = 0.5 of them: 0.75 leaves a margin.
RUNUP_FRAC = 0.75
RUNUP_EXIT_S = 0.5                                        # a run-up dash is ended this long after it left the grid
# ---- yaw, turning, monitors
YAW_MIN, YAW_MAX, YAW_STEP = 1.0, 2.0, 0.25
ALAT_MIN, ALAT_MAX, ALAT_STEP = 2.0, 4.0, 0.5
TURN_VX, TURN_BAND, TURN_HI_FRAC, TURN_HI_SHARE = 3.0, 0.75, 0.75, 0.30
TURN_GATE = {"cnt": 20000.0, "eps": 100.0, "yaw_abs": 0.10, "yaw_rel": 0.25, "x_rel": 0.15, "fall": 0.05, "side": 0.25,
             "d_fall": 0.15}
YAW_GATE = {"cnt": 20000.0, "eps": 100.0, "mae": 0.15, "fall": 0.05, "side": 0.25, "d_mae": 0.30, "d_fall": 0.15}
MONITORS = {"low_x": 0.10, "lat": 0.12, "yaw": 0.15, "stand": 0.05}   # training thresholds; final targets are stricter
MON_CNT, REGRESS = 20000.0, 1.2
# ---- command generator
STAND_FRAC, STAND_LO, STAND_HI, JITTER_S = 0.5, 0.5, 3.0, 0.2
DASH_BAND, MASTERED_FRAC, CHALLENGE_FRAC, CHALLENGE_FROM, CHALLENGE_ADD = 0.10, 0.30, 0.10, 3.0, 0.5
DASH_HAZARD_FRAC, DASH_YAW_JITTER = ROW_EXAM_SHARE + LONG_DASH_SHARE, 0.05
STEP_DASH_FRAC, STEP_PROBS = 0.25, (0.15, 0.25, 0.30, 0.30)          # stop / 0.1-1 m/s / middle / top
LOWSPEED_FRAC, LOWSPEED_RANGE, LOW_BINS = 0.20, (0.1, 1.0), ((0.30, 0.1, 0.3), (0.35, 0.3, 0.6), (0.35, 0.6, 1.0))
EXTREME_PROB = 0.5                                                   # of an extreme episode's segments
STACKED_OF_EXACT = 0.67                                              # 5 % of episodes at a 7.5 % exact-corner share
AIMED_FREE = 0.5                                                     # aimed crossings that keep their command on entry
# ---- events
PUSH_N, PUSH_S, PUSH_COOLDOWN = 250.0, (0.1, 0.1), (5.0, 10.0)
PUSH_DIRS = (0.40, 0.40, 0.05, 0.05)                                 # left, right, forward, backward; rest: any
STAND_PUSH_FROM, TIMED_PUSH_PROB, BRAKE_STEP, BRAKE_PUSH_DELAY, BC_AFTER_PUSH_S = 5.25, 0.3, 1.0, 0.3, 2.0
INERTIA_FULL = {"alpha": 0.05, "txy": 0.01, "tz": 0.01, "zero_frac": 0.2}   # generic variation; payload is separate
MOTOR_FULL = {"offset_nm": 3.0, "brake_lo": 0.7, "exact_frac": 0.25, "derate_frac": 0.25, "derate_kp": 0.3,
              "derate_margin": 0.05}
AIM_RUNS_M = (15.0, 25.0, 40.0)
PTIER_GATE = {"eps": 100.0, "survive": 0.90, "err": 0.25, "up_share": 0.50}
TIER_UP = {1: 0.40, 2: 0.60, 3: 0.75}             # severity from which a load is "near the top" of its tier (4 / 6 / 7.5 kg)
TURN_FAIL_S = 3.0                                 # a failure this soon after a turn / yaw command is that exam's failure
BRAKE_FREE = 0.5                                  # m/s above the command from which braking slip is not penalised
NO_CMD_WHEEL_MAX = 5.0                            # rad/s: the zero-command wheel-speed penalty saturates here
ROBOT_GROUPS = tuple(g for g in PEN_GROUPS if g != "leg_terrain_contact")       # robot-robot: ends the episode
GROUND_GROUP = "leg_terrain_contact"                                            # a leg link on the ground: penalty
# ---- rewards
STAND_H, DIP_WINDOW_S, DIP_MIN_CMD, BC_MAX_V, BC_MAX_W = 0.41, 3.0, 0.5, 0.15, 0.15
# Joint offsets from the default pose that the ZERO action holds while standing unloaded on flat ground with the deploy
# gains (measured, tools/cs_pose_check.py: trunk 0.409 m). Order: hip, thigh, calf for FL, FR, RL, RR.
STAND_SAG = (0.02, -0.04, -0.186, -0.02, -0.04, -0.186, 0.01, 0.007, -0.182, -0.01, 0.007, -0.182)
W_STAND_H, W_STAND_POSE, W_DIP, W_FORE_AFT, W_MIN_GAP, W_TRACK, W_MARGIN, W_JOINT_POS = 1.0, 0.5, 0.5, 0.5, 1.0, 0.15, 0.5, 0.5
JOINT_POS_RELAX = 0.8
SAFE_FLAT, SAFE_ROUGH, FA_WINDOW_S = 0.28, 0.20, 0.3
GATE_V0, GATE_V1, GATE_ALLOW = 3.0, 3.5, 0.5
ENERGY_MIN_CMD = 0.5
X_LIN_MIN_SCALE = 2.0
KERNELS = {"track_lin_vel_x": {"k": 0.12, "std_min": 0.15, "std_max": 1.0},
           "track_lin_vel_y": {"k": 0.4, "std_min": 0.18, "std_max": 0.18},
           "track_ang_vel_z": {"k": 0.25, "std_min": 0.15, "std_max": 0.35},
           "track_lin_vel_y_lin": {"scale": 0.75}, "track_ang_vel_z_lin": {"scale": 1.0}}
REMOVED = ("stance_retraction", "wheel_air_dwell", "wheel_contact_cycles", "wheel_clearance", "wheel_clearance_fore_aft",
           "stand_still", "joint_pos_penalty")
REWEIGHT = {"touchdown_rim_match": -0.25, "joint_deviation_hip": -0.05, "directional_progress": 0.25,
            "soft_landing": -0.0005, "track_lin_vel_x": 1.5, "track_lin_vel_x_lin": 1.5, "track_lin_vel_y": 1.5,
            "track_ang_vel_z": 1.5}
UNRELAXED = ("soft_landing",)
NEW_REWARDS = {"a16b_wheel_margin": -W_MARGIN, "cs_stand_height": -W_STAND_H, "cs_stand_pose": -W_STAND_POSE,
               "cs_dip": -W_DIP, "cs_fore_aft": -W_FORE_AFT, "cs_min_gap": -W_MIN_GAP, "cs_track": -W_TRACK,
               "cs_joint_pos": -W_JOINT_POS}
EVENT_ORDER = ("reset_base", "reset_robot_joints", "foot_friction", "encoder_bias", "base_inertia", "push_force",
               "yaw_moment", "leg_motor_law", "payload_full_cases", "payload_ps_uniform")
MAX_ITERATIONS = 1500
# Round 51: rewards that would block the first metres of driving are eased at low caps and restored with speed
RAMPED = ("cs_fore_aft", "cs_track", "cs_joint_pos")       # x spacing_mult(cap)
RAMP_CAPS, RAMP_FLOOR = (1.0, 3.0), 0.2
RELIEF_CAPS, SIGMA_MIN_RELIEF, PROGRESS_RELIEF = (2.0, 4.5), (0.40, 0.15), (0.75, 0.25)
# Round 56 experiment (ChatGPT): the yaw LINEAR tracking term x YAW_BOOST while |wz command| >= YAW_BOOST_FROM. Set by
# the environment variable XT_CS_YAW_BOOST when the config is built (default 1.0 = the unchanged lineage).
YAW_BOOST, YAW_BOOST_FROM = float(os.environ.get("XT_CS_YAW_BOOST", "1.0")), 0.1
# Round 58 experiment (ChatGPT): leg-assisted turning aid. Two diagonals alternate every AID_HALF_S: one supports and
# slides its wheels sideways against the rotation-induced lateral velocity (dy/dt = -w x_i, at most AID_DY), the other
# lifts its wheels (h sin^2) and returns them sideways. Joint offsets = J^-1 (0, dy, dz) with J at the default stand,
# first-order filtered (40 ms). Only on aid episodes (a share of flat, unloaded, non-dash, non-extreme spawns), only
# while the command is a pure yaw command; alpha follows the update schedule. Off unless XT_CS_AID=1.
AID_ON = os.environ.get("XT_CS_AID", "0") == "1"
AID_LIFT = float(os.environ.get("XT_CS_AID_LIFT", "0.025"))
AID_LATERAL = os.environ.get("XT_CS_AID_LAT", "1") == "1"
AID_FIXED_ALPHA = os.environ.get("XT_CS_AID_FIXED")         # a number: alpha held there (probes); else the schedule
AID_SHARE = float(os.environ.get("XT_CS_AID_SHARE", "0.5"))
AID_HALF_S, AID_DY, AID_FILTER_K = 0.25, 0.035, 0.39347     # k = 1 - exp(-0.02 / 0.04)
AID_MIN_W, AID_MAX_X, AID_MAX_Y = 0.3, 0.15, 0.10
AID_SCHEDULE_UPDATES, AID_STEPS_PER_UPDATE = (30, 80), 48
AID_LEGS = ("FL", "FR", "RL", "RR")                         # order of the leg position action terms
AID_DIAG = ((0, 3), (1, 2))                                 # diagonals A = (FL, RR), B = (FR, RL)
STEP_SLOT_S, STEP_ORDER = 0.4, (0, 3, 1, 2)                 # single-wheel stepping: FL, RR, FR, RL (aid leg indices)
STEP_SHIFT_S, STEP_SWING = 0.1, (0.1, 0.3)


# ------------------------------------------------------------------ pure schedule functions
def speed_step(cap: float) -> float:
    return 0.25 if cap < 4.5 - 1e-6 else 0.20 if cap < 6.0 - 1e-6 else 0.10


def next_cap(cap: float) -> float:
    """One promotion up the ladder; a step never jumps over a stage boundary where the step size changes (5.9 -> 6.0)."""
    nxt = cap + speed_step(cap)
    for b in (4.5, 6.0):
        if cap < b - 1e-6 and nxt > b + 1e-6:
            nxt = b
    return min(nxt, X_MAX)


def _ladder() -> tuple:
    caps = [X_MIN]
    while caps[-1] < X_MAX - 1e-6:
        caps.append(round(next_cap(caps[-1]), 6))
    return tuple(caps)


LADDER = _ladder()
"""Every speed cap, in order: promotions and demotions move one entry (6.0 goes back to 5.9, not 5.8)."""


def prev_cap(cap: float) -> float:
    below = [c for c in LADDER if c < cap - 1e-6]
    return below[-1] if below else X_MIN


def spacing_mult(cap: float) -> float:
    """Weight multiplier of the spacing and posture terms: 0.2 at 1 m/s rising linearly to 1.0 at 3 m/s."""
    lo, hi = RAMP_CAPS
    return RAMP_FLOOR + (1.0 - RAMP_FLOOR) * min(max((cap - lo) / (hi - lo), 0.0), 1.0)


def tracking_relief(cap: float) -> tuple:
    """(sigma_min of the forward kernel, directional_progress weight): (0.40, 0.75) up to 2 m/s, linearly back to
    (0.15, 0.25) at 4.5 m/s."""
    lo, hi = RELIEF_CAPS
    b = min(max((cap - lo) / (hi - lo), 0.0), 1.0)
    return (SIGMA_MIN_RELIEF[0] + (SIGMA_MIN_RELIEF[1] - SIGMA_MIN_RELIEF[0]) * b,
            PROGRESS_RELIEF[0] + (PROGRESS_RELIEF[1] - PROGRESS_RELIEF[0]) * b)


def apply_reward_schedule(terms, cap: float) -> None:
    """Write the cap-dependent weights / kernel width into reward term configs (``terms``: name -> RewardTermCfg)."""
    m = spacing_mult(cap)
    for name in RAMPED:
        terms[name].weight = NEW_REWARDS[name] * m
    sigma, prog = tracking_relief(cap)
    terms["track_lin_vel_x"].params["std_min"] = sigma
    terms["directional_progress"].weight = prog


def stage_of(cap: float) -> int:
    return 1 if cap < 2.0 - 1e-6 else 2 if cap < 4.5 - 1e-6 else 3 if cap < 6.0 - 1e-6 else 4 if cap < 7.5 - 1e-6 else 5


def _lerp(cap, c0, c1, y0, y1):
    return y0 + (y1 - y0) * min(max((cap - c0) / (c1 - c0), 0.0), 1.0)


def push_scale(cap: float) -> float:
    s = stage_of(cap)
    return 0.0 if s == 1 else 0.25 if s == 2 else _lerp(cap, 4.5, 6.0, 0.25, 0.75) if s == 3 else 1.0


def dr_scale(cap: float) -> float:
    s = stage_of(cap)
    return 0.25 if s == 1 else _lerp(cap, 2.0, 4.5, 0.25, 0.5) if s == 2 else _lerp(cap, 4.5, 6.0, 0.5, 1.0) if s == 3 else 1.0


def dash_frac_flat(cap: float) -> float:
    return 0.50 if cap < 3.0 - 1e-6 else 0.65 if cap < 4.5 - 1e-6 else 0.75


def aim_frac(cap: float) -> float:
    return 0.0 if cap < 4.5 - 1e-6 else 0.10 if cap < 5.25 - 1e-6 else 0.25


def free_frac(cap: float) -> float:
    return 0.0 if cap < 3.0 - 1e-6 else 0.05 if cap < 4.5 - 1e-6 else 0.10 if cap < 6.0 - 1e-6 else 0.15


def extreme_frac(cap: float) -> float:
    """Share of all episodes that also ignore the yaw limit (top speed with top yaw rate, as the judge commands)."""
    return 0.0 if cap < 3.0 - 1e-6 else 0.02 if cap < 6.0 - 1e-6 else 0.05


def row_req(cap: float, num_rows: int = 20) -> int:
    """Terrain row a hazard class must have reached for speed ``cap``: 0 at 1 m/s, the top row from 6 m/s."""
    return round((num_rows - 1) * min(max((cap - X_MIN) / (ROW_FULL_CAP - X_MIN), 0.0), 1.0))


def sample_row(cap: float, num_rows: int = 20) -> int:
    """Lowest row whose speed samples count for a hazard class at ``cap``."""
    return num_rows - 2 if cap >= ROW19_FROM - 1e-6 else max(0, row_req(cap, num_rows) - ROW_COVER_BACK)


def tier_allowed(cap: float) -> int:
    """Highest payload tier the stage allows: 0 none, 1 = 5 kg, 2 = 7.5 kg, 3 = the full 10 kg envelope."""
    return 0 if cap < 4.5 - 1e-6 else 1 if cap < 5.25 - 1e-6 else 2 if cap < 6.0 - 1e-6 else 3


def tier_severity(lo: float, hi: float, u: float) -> float:
    """Severity of a batch of envelope loads: skewed to the top of the tier (hi - (hi - lo) u^2), so more than half of
    the loaded robots carry a load near the tier's maximum, which is where the tier exam needs its evidence."""
    return hi - (hi - lo) * u * u


def payload_plan(cap: float, tier: int) -> dict:
    """Shares of the resets and severity (1 = 10 kg at the PS COM shift; mass and shift scale with it). ``exact``: the
    nine whole-robot COM corner cases at 10 kg. ``uniform``: anywhere in the PS envelope at ``tier_severity(*sev)``."""
    tier = min(int(tier), tier_allowed(cap))
    share = 0.0 if tier == 0 else 0.10 if stage_of(cap) == 3 else 0.15
    if tier <= 0:
        return {"exact": 0.0, "uniform": 0.0, "sev": (0.0, 0.0)}
    if tier == 1:
        return {"exact": 0.0, "uniform": share, "sev": (0.25, 0.50)}
    if tier == 2:
        return {"exact": 0.1 * share, "uniform": 0.9 * share, "sev": (0.25, 0.75)}
    return {"exact": 0.5 * share, "uniform": 0.5 * share, "sev": (0.50, 1.00)}


def dash_speed(cap, u, v, flat):
    """Dash speed [N] for class caps ``cap``, uniform draws ``u`` (which kind) and ``v`` (where in its band), and
    ``flat`` (unloaded flat spawn: may be a challenge, never once the cap is at the ceiling)."""
    speed = cap * (1.0 - DASH_BAND * v)
    speed = torch.where(u < MASTERED_FRAC, cap * (0.5 + (0.5 - DASH_BAND) * v), speed)
    chal = flat & (u > 1.0 - CHALLENGE_FRAC) & (cap >= CHALLENGE_FROM - 1e-6) & (cap < X_MAX - 1e-6)
    return torch.where(chal, (cap + CHALLENGE_ADD).clamp(max=X_MAX), speed), chal


def step_dash_speed(cap, u, v):
    """Speed of one segment of a step dash: stop / 0.1-1 m/s / middle (1 to 0.6 cap) / top (0.6 cap to cap) with
    STEP_PROBS; a category that does not exist yet (cap <= 1.67: no middle) goes to the top one."""
    p0, p1, p2 = STEP_PROBS[0], STEP_PROBS[0] + STEP_PROBS[1], STEP_PROBS[0] + STEP_PROBS[1] + STEP_PROBS[2]
    lo_hi = torch.clamp(cap, max=1.0)
    low = 0.1 + (lo_hi - 0.1) * v
    mid = lo_hi + (0.6 * cap - lo_hi) * v
    top = cap * (0.6 + 0.4 * v)
    has_mid = 0.6 * cap > lo_hi + 1e-6
    return torch.where(u < p0, torch.zeros_like(cap), torch.where(u < p1, low, torch.where((u < p2) & has_mid, mid, top)))


def low_speed(u, v):
    """Low-speed rehearsal magnitude: 0.1-0.3 m/s (30 %), 0.3-0.6 (35 %), 0.6-1.0 (35 %)."""
    out = torch.zeros_like(u)
    edge = 0.0
    for share, lo, hi in LOW_BINS:
        out = torch.where((u >= edge) & (u < edge + share + 1e-6), lo + (hi - lo) * v, out)
        edge += share
    return out


def onset_update(since, zero_time, moving, dt):
    """Onset clock. ``since`` >= 0: seconds the command has been non-zero since the last deliberate stop; -1 while
    standing. A zero command shorter than JITTER_S does not reset it."""
    zero_time = torch.where(moving, torch.zeros_like(zero_time), zero_time + dt)
    standing = ~moving & (zero_time >= JITTER_S - 1e-6)
    since = torch.where(moving, torch.where(since < 0, torch.zeros_like(since), since + dt),
                        torch.where(standing | (since < 0), -torch.ones_like(since), since + dt))
    return since, zero_time


def clip_xy(cmd, cap):
    """``cmd`` [N, 3] with ||xy|| scaled down to ``cap`` [N]; yaw untouched."""
    mag = torch.linalg.norm(cmd[:, :2], dim=1)
    scale = torch.where(mag > cap, cap / mag.clamp_min(1e-6), torch.ones_like(mag))
    out = cmd.clone()
    out[:, :2] = cmd[:, :2] * scale.unsqueeze(1)
    return out


def emitted_cap(caps, tile_cls, is_loaded, free, challenge):
    """[N] cap on the emitted ||xy||: the tile's class cap, the payload cap on top for loaded robots; free episodes
    get the flat cap everywhere; a challenge dash gets min(flat cap + 0.5, 9) while on flat ground."""
    cap = torch.where(is_loaded, torch.minimum(caps[tile_cls], caps[PAYLOAD]), caps[tile_cls])
    cap = torch.where(free, caps[FLAT].expand_as(cap), cap)
    chal = (caps[FLAT] + CHALLENGE_ADD).clamp(max=X_MAX).expand_as(cap)
    return torch.where(challenge & (tile_cls == FLAT), chal, cap)


def yaw_limit(yaw_cap: float, a_lat: float, vx):
    """[N] limit on |yaw rate|: the yaw cap, and the lateral acceleration budget |vx| |wz| <= a_lat."""
    return torch.clamp(a_lat / vx.abs().clamp_min(0.1), max=yaw_cap)


def hysteresis(current, cand, raw, timer, dt, hold: float = TILE_HYST_S):
    """A label that follows ``raw`` only after ``raw`` has been the SAME new value for ``hold`` seconds without a
    break. ``cand``: the new value being timed. Returns (label, candidate, timer)."""
    same = raw == current
    timer = torch.where(same, torch.zeros_like(timer),
                        torch.where(raw == cand, timer + dt, torch.full_like(timer, dt)))   # a new candidate starts over
    cand = torch.where(same, current, raw)
    switch = ~same & (timer >= hold - 1e-6)
    return torch.where(switch, raw, current), cand, torch.where(switch, torch.zeros_like(timer), timer)


def push_heading(yaw, u, v):
    """World heading of a push force for robot heading ``yaw``: from the left, right, behind, front (PUSH_DIRS), else any."""
    p = torch.tensor(PUSH_DIRS, device=u.device).cumsum(0)
    off = torch.where(u < p[0], torch.full_like(u, -0.5 * math.pi),          # pushed from the left: force to the right
                      torch.where(u < p[1], torch.full_like(u, 0.5 * math.pi),
                                  torch.where(u < p[2], torch.zeros_like(u),
                                              torch.where(u < p[3], torch.full_like(u, math.pi), 2.0 * math.pi * v))))
    return yaw + off


# ---- windows
EX_KEYS = ("err", "mag", "cnt", "hi", "r19", "x10", "eps", "falls", "con", "rc", "xfail", "xcharge", "hq", "hf")
"""err, mag, cnt: settled samples. hi: samples at >= 0.97 cap. r19: samples on the top row. x10: samples of exact 10 kg
loads. eps: attempts. falls: attempts ended by a failure. con: attempts with leg-ground contact. rc: attempts ended
by ROBOT-ROBOT contact (any one blocks a promotion). xfail: attempts whose episode failed on another ground class;
of those, xcharge were charged to this class as failed attempts (the failure had no attempt of its own), the rest
were dropped. hq, hf: attempts made on a row hard enough for the cap, and the failures among them (logged)."""


def new_exam(cap: float = X_MIN, n_kinds: int = len(TILES)) -> dict:
    ex = {"cap": float(cap), "good": 0, "bad": 0, "last": -10 ** 9, "closed": 0, "kind": [0.0] * n_kinds, "m": {}}
    ex.update({k: 0.0 for k in EX_KEYS})
    return ex


def _move(w: dict, key: str, step: int, ok: bool, bad: bool, up: float, down: float, lo: float, hi: float,
          hold: bool = False) -> int:
    """Two-window rule on ``w[key]``: +1 / -1 when it moved, else 0. ``hold`` blocks a promotion, never a demotion."""
    w["good"] = w["good"] + 1 if ok else 0
    w["bad"] = w["bad"] + 1 if bad else 0
    if step - w["last"] < COOLDOWN_STEPS:
        return 0
    if w["good"] >= EXAM_WINDOWS and w[key] < hi - 1e-6 and not hold:
        w.update({key: min(up, hi), "good": 0, "bad": 0, "last": step})
        return 1
    if w["bad"] >= EXAM_WINDOWS and w[key] > lo + 1e-6:
        w.update({key: max(down, lo), "good": 0, "bad": 0, "last": step})
        return -1
    return 0


def reset_exam(ex: dict, step: int | None = None) -> None:
    """Forget a speed exam's open window and its streaks (its cap was changed from outside the two-window rule)."""
    ex.update({k: 0.0 for k in EX_KEYS})
    ex.update(kind=[0.0] * len(ex["kind"]), good=0, bad=0)
    if step is not None:
        ex["last"] = step


def exam_judge(ex: dict, gate: dict, step: int, ceiling: float, hold: bool = False, kinds=(), need_r19: bool = False,
               need_exact: bool = False) -> int:
    """Speed exam: close the window if it is full; +1 / -1 when the cap moved, else 0. ``kinds``: indices into
    ``ex['kind']`` of the class's tile kinds (each must give MIN_KIND_SHARE of the samples). ``need_r19``: half of
    the samples must come from the top row. ``need_exact``: EXACT_SHARE of them from exact 10 kg loads. One attempt
    ended by robot-robot contact blocks the promotion, whatever the fall fraction."""
    if ex["cnt"] < gate["cnt"] or ex["eps"] < gate["eps"]:
        return 0
    cnt = ex["cnt"]
    m = {"rel": ex["err"] / max(ex["mag"], 1e-6), "fall": ex["falls"] / ex["eps"], "contact": ex["con"] / ex["eps"],
         "cmd_ratio": ex["mag"] / cnt / ex["cap"], "hi_share": ex["hi"] / cnt, "row19_share": ex["r19"] / cnt,
         "exact_share": ex["x10"] / cnt, "robot_contact": ex["rc"], "transition_fail": ex["xfail"],
         "transition_charged": ex["xcharge"], "hard_row_attempts": ex["hq"],
         "fall_hard_rows": ex["hf"] / ex["hq"] if ex["hq"] > 0 else float("nan"),
         "kind_min": min((ex["kind"][k] / cnt for k in kinds), default=1.0)}
    evidence = (m["cmd_ratio"] >= EXAM_MEAN and m["hi_share"] >= EXAM_HI_SHARE and m["kind_min"] >= MIN_KIND_SHARE
                and (not need_r19 or m["row19_share"] >= ROW19_SHARE)
                and (not need_exact or m["exact_share"] >= EXACT_SHARE))
    m["evidence"] = float(evidence)
    ex.update({k: 0.0 for k in EX_KEYS})
    ex.update(m=m, kind=[0.0] * len(ex["kind"]), closed=ex["closed"] + 1)
    ok = (evidence and m["rel"] < gate["p_err"] and m["fall"] < gate["p_fall"] and m["contact"] <= gate["p_con"]
          and m["robot_contact"] == 0)
    bad = m["rel"] > gate["d_err"] or m["fall"] > gate["d_fall"] or m["contact"] > gate["d_con"]
    return _move(ex, "cap", step, ok, bad, next_cap(ex["cap"]), prev_cap(ex["cap"]), X_MIN, ceiling, hold)


TURN_KEYS = ("werr", "wmag", "xerr", "xmag", "cnt", "pos", "hi", "roll", "eps", "falls", "rc")
YAW_KEYS = ("err", "cnt", "pos", "eps", "falls", "rc")
PTIER_KEYS = ("err", "mag", "eps", "falls", "rc", "up")


def new_window(key: str, value: float, keys) -> dict:
    return {key: float(value), "sum": {k: 0.0 for k in keys}, "good": 0, "bad": 0, "last": -10 ** 9, "closed": 0, "m": {}}


def reset_window(w: dict) -> None:
    """Forget a window's open sums and streaks (what it examines has changed)."""
    w["sum"] = {k: 0.0 for k in w["sum"]}
    w["good"] = w["bad"] = 0


def turn_judge(w: dict, step: int) -> int:
    """Turning at speed, on ``w['a_lat']``: yaw-rate error, forward error (no passing by slowing down), falls, both
    directions, and TURN_HI_SHARE of the samples at |vx| >= max(3, 0.75 flat cap)."""
    s, g = w["sum"], TURN_GATE
    if s["cnt"] < g["cnt"] or s["eps"] < g["eps"]:
        return 0
    m = {"yaw_mae": s["werr"] / s["cnt"], "yaw_cmd": s["wmag"] / s["cnt"], "x_rel": s["xerr"] / max(s["xmag"], 1e-6),
         "fall": s["falls"] / s["eps"], "left": s["pos"] / s["cnt"], "hi_share": s["hi"] / s["cnt"],
         "roll_deg": s["roll"] / s["cnt"], "robot_contact": s["rc"]}
    w["m"], w["sum"], w["closed"] = m, {k: 0.0 for k in TURN_KEYS}, w["closed"] + 1
    bar = max(g["yaw_abs"], g["yaw_rel"] * m["yaw_cmd"])
    ok = (m["yaw_mae"] <= bar and m["x_rel"] <= g["x_rel"] and m["fall"] <= g["fall"] and m["robot_contact"] == 0
          and g["side"] <= m["left"] <= 1.0 - g["side"] and m["hi_share"] >= TURN_HI_SHARE)
    bad = m["yaw_mae"] > 2.0 * bar or m["fall"] > g["d_fall"]
    return _move(w, "a_lat", step, ok, bad, w["a_lat"] + ALAT_STEP, w["a_lat"] - ALAT_STEP, ALAT_MIN, ALAT_MAX)


def yaw_judge(w: dict, step: int) -> int:
    """Low-speed yaw exam on ``w['cap']`` (rad/s), both directions."""
    s, g = w["sum"], YAW_GATE
    if s["cnt"] < g["cnt"] or s["eps"] < g["eps"]:
        return 0
    m = {"mae": s["err"] / s["cnt"], "fall": s["falls"] / s["eps"], "left": s["pos"] / s["cnt"], "robot_contact": s["rc"]}
    w["m"], w["sum"], w["closed"] = m, {k: 0.0 for k in YAW_KEYS}, w["closed"] + 1
    ok = (m["mae"] <= g["mae"] and m["fall"] <= g["fall"] and g["side"] <= m["left"] <= 1.0 - g["side"]
          and m["robot_contact"] == 0)
    bad = m["mae"] > g["d_mae"] or m["fall"] > g["d_fall"]
    return _move(w, "cap", step, ok, bad, w["cap"] + YAW_STEP, w["cap"] - YAW_STEP, YAW_MIN, YAW_MAX)


def tier_judge(w: dict, step: int, allowed: int) -> int:
    """Payload tier: survival and tracking of the loaded robots at the current tier, at least half of them carrying
    a load near the tier's maximum, none ended by robot-robot contact; never demoted."""
    s, g = w["sum"], PTIER_GATE
    if s["eps"] < g["eps"]:
        return 0
    m = {"survive": 1.0 - s["falls"] / s["eps"], "rel": s["err"] / max(s["mag"], 1e-6), "up_share": s["up"] / s["eps"],
         "robot_contact": s["rc"]}
    has_error = s["mag"] > 0
    w["m"], w["sum"], w["closed"] = m, {k: 0.0 for k in PTIER_KEYS}, w["closed"] + 1
    ok = (m["survive"] >= g["survive"] and m["rel"] <= g["err"] and has_error and m["up_share"] >= g["up_share"]
          and m["robot_contact"] == 0)
    return _move(w, "tier", step, ok, False, w["tier"] + 1, w["tier"], 1.0, float(max(allowed, 1)))


def side_exam_counts(att, fell, rc, ago, window: float = TURN_FAIL_S):
    """(attempts, failures, robot-robot contacts) of a turn or yaw exam among the episodes ending now. ``att``: the
    episode had the exam's command at some step, settled or not. ``ago``: seconds since it last had it. A failure
    within ``window`` of the command is the exam's failure (a turn done badly, the command resampled, then the fall);
    a later one is not (the turn was over), and the attempt stays a completed one."""
    recent = att & (ago <= window + 1e-6)
    return float(att.sum()), float((recent & fell).sum()), float((recent & rc).sum())


def brake_free(cmd_x, vx, margin: float = BRAKE_FREE):
    """[N] 1 where the robot is not being slowed down by its command (forward speed <= command + margin), else 0."""
    return (vx <= cmd_x + margin).float()


def new_monitor() -> dict:
    return {"err": 0.0, "cnt": 0.0, "mae": float("nan"), "ref": float("nan"), "worse": 0, "closed": 0}


def monitor_judge(m: dict, threshold: float) -> bool:
    """Competency monitor (no cap). Closes a window of MON_CNT samples. The reference is the last window that met the
    threshold; ``worse`` counts consecutive windows above both the threshold and REGRESS x that reference.
    True = regressed (hold the flat cap). A competency that was never met cannot regress."""
    if m["cnt"] >= MON_CNT:
        mae = m["err"] / m["cnt"]
        passing = mae <= threshold
        regress = (not passing) and (not math.isnan(m["ref"])) and mae > REGRESS * m["ref"]
        m.update(mae=mae, err=0.0, cnt=0.0, closed=m["closed"] + 1, worse=m["worse"] + 1 if regress else 0)
        if passing:
            m["ref"] = mae
    return m["worse"] >= EXAM_WINDOWS


def episode_sums(err, mag, cnt, hi, r19, x10, con, att, fell, rc, end_cls, hard=None):
    """Per-class sums [4, 14] in EX_KEYS order of the episodes ending now, and the [N, 4] mask of the attempts whose
    SAMPLES count. An episode is one ATTEMPT for a class from its first near-cap step there (``att``), settled or not
    (``hard``: made on a row hard enough for the cap). If it ends in a failure (``fell``; ``rc``: by robot-robot
    contact):
    * the attempt of the class it ended on is a failed attempt;
    * its attempts on OTHER classes give no samples (a robot that tracked well on flat, crossed onto obstacles and
      fell there is not evidence of flat competence), and
    * if the class it ended on has no attempt of its own, the failure is charged to every class the episode did
      attempt, as a failed attempt: a failure never leaves all the exam denominators (ChatGPT, Round 49)."""
    end = torch.nn.functional.one_hot(end_cls, len(CLASSES)).bool()
    use = att & (~fell[:, None] | end)
    home = (att & end).any(dim=1)
    charged = (fell & ~home)[:, None] & att
    counted = use | charged
    falls = (fell[:, None] & att & end) | charged
    hard = att if hard is None else hard & att
    f = use.float()
    cols = [(x * f).sum(0) for x in (err, mag, cnt, hi, r19, x10)]
    cols += [counted.float().sum(0), falls.float().sum(0), ((con > 0) & use).float().sum(0),
             (rc[:, None] & falls).float().sum(0), (fell[:, None] & att & ~end).float().sum(0),
             charged.float().sum(0), (hard & counted).float().sum(0), (hard & falls).float().sum(0)]
    return torch.stack(cols, dim=1), use


def row_verdict(exam, done, valid, ratio, clean, fell, oob, lacking, level, top: int, promote: float = 0.9,
                demote: float = 0.4):
    """(move_up, move_down) of the terrain row from the local-row exam. ``done``: the robot left its spawn tile;
    ``valid``: through the forward edge into the next row, on line, after a long enough measured run; ``ratio``:
    commanded distance covered between the 2 m mark and the exit; ``clean``: no leg-ground contact in the whole
    episode; ``fell``: any failure termination and ``oob``: it left the world (both also after the exit: either
    vetoes a promotion); ``lacking``: ended inside the tile with >= 4 m of commanded distance not covered."""
    up = exam & done & valid & (ratio >= promote) & clean & ~fell & ~oob & (level < top)
    down = exam & ((done & valid & (ratio < demote)) | (~done & (fell | lacking)))
    return up, down & ~up


def cs_state(env) -> dict:
    """Curriculum state. Lives in ``env._xt_speed_cs`` so the runner checkpoints it (prefix ``_xt_speed``)."""
    st = getattr(env, "_xt_speed_cs", None)
    if st is None:
        st = env._xt_speed_cs = {"exams": {k: new_exam() for k in CLASSES}, "peak": X_MIN,
                                 "turn": new_window("a_lat", ALAT_MIN, TURN_KEYS),
                                 "yaw": new_window("cap", YAW_MIN, YAW_KEYS),
                                 "ptier": new_window("tier", 1.0, PTIER_KEYS),
                                 "mon": {k: new_monitor() for k in MONITORS}, "rows": {}, "cover": {}, "hold": {},
                                 "dist": {"push": 0.0, "dr": 0.25}}
    return st


def stage_cap(env) -> float:
    """Flat cap with hysteresis: a dip of up to 0.5 m/s below the peak does not withdraw a stage's difficulty."""
    st = cs_state(env)
    return max(st["exams"]["flat"]["cap"], st["peak"] - 0.5)


def payload_tier(env) -> int:
    return min(int(cs_state(env)["ptier"]["tier"]), tier_allowed(stage_cap(env)))


def loaded(env):
    m = getattr(env, "_xt_loaded", None)
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device) if m is None else m


# ------------------------------------------------------------------ step-dash transition tracker
TR_KEYS = ("n_up", "over_up", "n_down", "under_down", "n_settled", "settle_t", "n_unsettled", "ss_n", "ss_signed",
           "ss_abs", "ss_sq", "ssf_sq")
SETTLE_HOLD_S, SS_AFTER_S, FILTER_ALPHA = 0.3, 1.5, 0.2


class Transitions:
    """Forward-command steps of the step dashes: how far the speed goes BEYOND the new target in the direction of the
    step, the time to enter and stay SETTLE_HOLD_S inside max(0.05, 5 %) of it, and the steady error from SS_AFTER_S on
    (raw and 100 ms low-passed). A step that is replaced before it settled counts as unsettled."""

    def __init__(self, n: int, device) -> None:
        z = lambda: torch.zeros(n, device=device)                              # noqa: E731
        self.cmd, self.prev, self.t, self.peak, self.inband, self.vf = z(), z(), z(), z(), z(), z()
        self.settle = torch.full((n,), -1.0, device=device)
        self.active = torch.zeros(n, dtype=torch.bool, device=device)
        self.acc = {k: torch.zeros((), device=device) for k in TR_KEYS}

    def _flush(self, m) -> None:
        if not bool(m.any()):
            return
        up = m & (self.cmd > self.prev)
        down = m & (self.cmd < self.prev)
        done = m & (self.settle >= 0)
        a = self.acc
        a["n_up"] += up.sum()
        a["over_up"] += self.peak[up].clamp_min(0.0).sum()
        a["n_down"] += down.sum()
        a["under_down"] += self.peak[down].clamp_min(0.0).sum()
        a["n_settled"] += done.sum()
        a["settle_t"] += self.settle[done].sum()
        a["n_unsettled"] += (m & (self.settle < 0)).sum()

    def update(self, on, cmd, v, dt: float):
        """Returns [N] bool: a step DOWN of at least BRAKE_STEP started in this call (a braking event)."""
        changed = on & (((cmd - self.cmd).abs() > 0.05) | ~self.active)
        brake = changed & self.active & (self.cmd - cmd >= BRAKE_STEP)
        self._flush(self.active & (changed | ~on))
        self.prev = torch.where(changed, self.cmd, self.prev)
        self.cmd = torch.where(on, cmd, torch.zeros_like(cmd))                 # off: the next step starts from rest
        zero = torch.zeros_like(self.t)
        self.t = torch.where(changed | ~on, zero, self.t + dt)
        self.peak = torch.where(changed | ~on, zero, self.peak)
        self.inband = torch.where(changed | ~on, zero, self.inband)
        self.settle = torch.where(changed | ~on, -torch.ones_like(self.settle), self.settle)
        self.vf = torch.where((changed & ~self.active) | ~on, v, self.vf + FILTER_ALPHA * (v - self.vf))
        self.active = on.clone()
        run = on & ~changed
        err = v - self.cmd
        self.peak = torch.where(run, torch.maximum(self.peak, err * torch.sign(self.cmd - self.prev)), self.peak)
        inb = run & (err.abs() <= torch.clamp(0.05 * self.cmd.abs(), min=0.05))
        self.inband = torch.where(inb, self.inband + dt, zero)
        new = run & (self.settle < 0) & (self.inband >= SETTLE_HOLD_S - 1e-6)
        self.settle = torch.where(new, self.t - SETTLE_HOLD_S, self.settle)
        ss = run & (self.t >= SS_AFTER_S)
        a = self.acc
        a["ss_n"] += ss.sum()
        a["ss_signed"] += err[ss].sum()
        a["ss_abs"] += err[ss].abs().sum()
        a["ss_sq"] += err[ss].square().sum()
        a["ssf_sq"] += (self.vf - self.cmd)[ss].square().sum()
        return brake

    def stats(self) -> dict:
        a = {k: float(v) for k, v in self.acc.items()}
        for v in self.acc.values():
            v.zero_()
        out = {}
        if a["n_up"] > 0:
            out["step_up_overshoot"] = a["over_up"] / a["n_up"]
        if a["n_down"] > 0:
            out["step_down_undershoot"] = a["under_down"] / a["n_down"]
        if a["n_settled"] > 0:
            out["settle_time_s"] = a["settle_t"] / a["n_settled"]
        if a["n_settled"] + a["n_unsettled"] > 0:
            out["unsettled_frac"] = a["n_unsettled"] / (a["n_settled"] + a["n_unsettled"])
        if a["ss_n"] > 0:
            out.update(steady_signed_err=a["ss_signed"] / a["ss_n"], steady_mae=a["ss_abs"] / a["ss_n"],
                       steady_rms_raw=math.sqrt(a["ss_sq"] / a["ss_n"]), steady_rms_100ms=math.sqrt(a["ssf_sq"] / a["ss_n"]))
        return out


class AidedJointPositionAction(JointPositionAction):
    """Leg position action + the turning aid's joint offsets (``env._cs_aid_dq`` [N, 12]), added to the processed
    targets. The raw action, which PPO stores and the actor observes, is the policy's own."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._leg = AID_LEGS.index(cfg.aid_leg)

    def process_actions(self, actions):
        super().process_actions(actions)
        dq = getattr(self._env, "_cs_aid_dq", None)
        if dq is not None:
            self._processed_actions = self._processed_actions + dq[:, 3 * self._leg:3 * self._leg + 3]
            if self.cfg.clip is not None:                   # the usual limits, after the aid
                self._processed_actions = torch.clamp(self._processed_actions, min=self._clip[:, :, 0],
                                                      max=self._clip[:, :, 1])


@dataclass(kw_only=True)
class AidedJointPositionActionCfg(JointPositionActionCfg):
    aid_leg: str = "FL"

    def build(self, env):
        return AidedJointPositionAction(self, env)


# ------------------------------------------------------------------ command term
AX = ("turn_werr", "turn_wmag", "turn_xerr", "turn_xmag", "turn_cnt", "turn_pos", "turn_hi", "turn_roll", "turn_att",
      "yaw_err", "yaw_cnt", "yaw_pos", "yaw_att", "lowx_err", "lowx_cnt", "lat_err", "lat_cnt", "stand_v", "stand_cnt",
      "pay_err", "pay_mag", "pay_att", "pay_up")


class ScratchCommand(XTerraVelocityCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        n, dev = self.num_envs, self.device
        zb = lambda *s: torch.zeros(n, *s, dtype=torch.bool, device=dev)       # noqa: E731
        zf = lambda *s: torch.zeros(n, *s, device=dev)                         # noqa: E731
        zl = lambda: torch.zeros(n, dtype=torch.long, device=dev)              # noqa: E731
        names = list(env.cfg.scene.terrain.terrain_generator.sub_terrains.keys())
        self._col_class = torch.tensor([TILE_CLASS[nm] for nm in names], device=dev)
        self.flat_col, self.n_cols = names.index("flat"), len(names)
        k = len(CLASSES)
        self.request = zf(3)                                # the sampled command, before the caps and the stand
        self.since_onset = torch.full((n,), -1.0, device=dev)
        self.zero_time = torch.full((n,), 10.0, device=dev)
        self.stand_until, self.class_time, self.since_change, self.tile_timer = zf(), zf(), zf(), zf()
        self.hold, self.is_challenge, self.is_free, self.is_step = zb(), zb(), zb(), zb()
        self.is_extreme, self.is_stacked, self.is_aimed, self.no_exam = zb(), zb(), zb(), zb()
        self.spawn_class, self.cls_now, self.tile_now, self.col_now = zl(), zl(), zl(), zl()
        self.tile_cand, self.phys_now, self.phys_time = zl(), zl(), zf()   # candidate command class; physical class
        self.row_now = torch.full((n,), -1, dtype=torch.long, device=dev)
        self.spawn_xy, self.spawn_dir, self.last_cmd = zf(2), zf(2), zf(3)
        self.ex_err, self.ex_mag, self.ex_cnt, self.ex_hi, self.ex_r19, self.ex_con = (zf(k) for _ in range(6))
        self.ex_x10 = zf(k)
        self.att, self.att_hard = zb(k), zb(k)
        self.ex_kind = zf(self.n_cols)
        self.ax = zf(len(AX))                               # per-episode sums of the other exams and the monitors
        self.turn_now, self.yaw_now = zb(), zb()
        self.turn_ago, self.yaw_ago = torch.full((n,), 100.0, device=dev), torch.full((n,), 100.0, device=dev)
        # turning aid (Round 58); inert unless AID_ON
        self.is_aid_ep, self.aid_exposed, self.aid_unload = zb(), zb(), zb(4)
        self.aid_diag0, self.aid_t = zl(), zf()
        self.aid_dq = zf(12)
        env._cs_aid_cfg = {"on": AID_ON, "lift": AID_LIFT, "lateral": AID_LATERAL,
                           "fixed": None if AID_FIXED_ALPHA is None else float(AID_FIXED_ALPHA), "share": AID_SHARE,
                           "mode": os.environ.get("XT_CS_AID_MODE", "diag"), "shift": 0.02, "max_x": AID_MAX_X}
        env._cs_aid_steps = 0
        env._cs_aid_alpha = (float(AID_FIXED_ALPHA) if AID_FIXED_ALPHA is not None else 1.0) if AID_ON else 0.0
        if AID_ON:
            env._cs_aid_dq = self.aid_dq
        self.contact_steps = zf()                           # leg-ground contact steps of this episode
        self.robot_contact = zb()                           # robot-robot contact in this step (ends the episode)
        self.row_exam, self.row_start, self.row_done, self.row_valid, self.row_clean = zb(), zb(), zb(), zb(), zb()
        self.row_ratio, self.row_d0, self.row_e0, self.row_exp, self.exit_t = zf(), zf(), zf(), zf(), zf()
        self._pre_ok, self._pre_draw = zb(), zb()
        self.push_timer = torch.full((n,), -1.0, device=dev)
        self.push_kind = zl()
        self.transitions = Transitions(n, dev)
        env._cs_no_push = zb()                              # no pushes in the deliberate stand before late S3
        env._cs_push_req = zl()                             # timed pushes: 1 from the front, 2 by the usual direction mix
        env._cs_push_clock = torch.full((n,), 100.0, device=dev)   # s since the last push on this robot

    def add(self, name: str, value) -> None:
        self.ax[:, AX.index(name)] += value

    def clear_class(self, k: int) -> None:
        """Throw away the half-collected exam sums of class ``k`` (its cap just moved)."""
        for buf in (self.ex_err, self.ex_mag, self.ex_cnt, self.ex_hi, self.ex_r19, self.ex_con, self.ex_x10):
            buf[:, k] = 0.0
        self.att[:, k] = False
        self.att_hard[:, k] = False
        self.ex_kind[:, self._col_class == k] = 0.0

    def clear_ax(self, prefix: str) -> None:
        """Throw away the half-collected sums of one exam (``turn_``, ``yaw_`` or ``pay_``): what it examines changed."""
        cols = [i for i, name in enumerate(AX) if name.startswith(prefix)]
        self.ax[:, cols] = 0.0

    # ---- caps on the EMITTED command
    def _terrain_cap_table(self):
        return None                                         # the lineage's static per-column tables are not used

    def _apply_terrain_speed_caps(self, env_ids: torch.Tensor) -> None:
        return None                                         # the cap follows the tile under the robot, every step

    def caps(self) -> torch.Tensor:
        ex = cs_state(self._env)["exams"]
        return torch.tensor([ex[k]["cap"] for k in CLASSES], device=self.device)

    def tiles_now(self):
        """(row, column) of the tile under each base, -1 off the grid; spawn tile outside curriculum mode."""
        tiles = self.current_tiles()
        terrain = self._env.scene.terrain
        if tiles is None:
            return terrain.terrain_levels.long(), terrain.terrain_types.long()
        return tiles

    def raw_tile_class(self) -> torch.Tensor:
        """[N] class of the tile under each base right now (off the grid = the flat border)."""
        col = self.tiles_now()[1]
        return torch.where(col >= 0, self._col_class[col.clamp_min(0)], torch.zeros_like(col))

    def tile_class(self) -> torch.Tensor:
        """[N] ground class used for the command cap, with TILE_HYST_S hysteresis."""
        return self.tile_now

    def in_spawn_tile(self) -> torch.Tensor:
        row, col = self.tiles_now()
        terrain = self._env.scene.terrain
        return (row == terrain.terrain_levels.long()) & (col == terrain.terrain_types.long())

    # ---- sampling
    def predraw_dash(self, env_ids: torch.Tensor, force: torch.Tensor) -> torch.Tensor:
        """The dash draw of resetting ``env_ids``, made by the reset event (it sets the heading of a dash)."""
        draw = XTerraVelocityCommand._draw_dash(self, env_ids) | force
        self._pre_draw[env_ids] = draw
        self._pre_ok[env_ids] = True
        return draw

    def _draw_dash(self, env_ids: torch.Tensor) -> torch.Tensor:
        draw = super()._draw_dash(env_ids)
        draw = torch.where(self._pre_ok[env_ids], self._pre_draw[env_ids], draw)
        self._pre_ok[env_ids[self._resetting[env_ids]]] = False          # a draw is used once
        return draw

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        if env_ids.numel() == 0:
            return
        dev = self.device
        rs = env_ids[self._resetting[env_ids]]
        if rs.numel():
            cls = self._col_class[self._env.scene.terrain.terrain_types[rs].long()]
            self.spawn_class[rs] = torch.where(loaded(self._env)[rs], torch.full_like(cls, PAYLOAD), cls)
        held = env_ids[self.is_dash_env[env_ids] & ~self._resetting[env_ids]]
        clock = self.time_since_resample[held].clone()
        self._resample_lanes(env_ids)
        self.time_since_resample[held] = clock              # a held dash keeps its heading reference (round 41)
        low = env_ids[self.is_lowspeed_env[env_ids]]
        if low.numel():                                     # stratified low-speed rehearsal, direction kept
            xy = self.vel_command_b[low, :2]
            mag = low_speed(torch.rand(low.numel(), device=dev), torch.rand(low.numel(), device=dev))
            self.vel_command_b[low, :2] = xy / xy.norm(dim=1, keepdim=True).clamp_min(1e-3) * mag.unsqueeze(1)
        ext = env_ids[self.is_extreme[env_ids] & ~self.is_dash_env[env_ids]]
        if ext.numel():                                     # top speed with top yaw rate, either way
            st = cs_state(self._env)
            hit = torch.rand(ext.numel(), device=dev) < EXTREME_PROB
            sign = torch.where(torch.rand(ext.numel(), device=dev) < 0.5, -1.0, 1.0)
            top = torch.stack((torch.full_like(sign, st["exams"]["flat"]["cap"]), torch.zeros_like(sign),
                               sign * st["yaw"]["cap"]), dim=1)
            self.vel_command_b[ext] = torch.where(hit.unsqueeze(1), top, self.vel_command_b[ext])
            self.is_heading_env[ext[hit]] = False
            self.is_standing_env[ext[hit]] = False
        self._straighten_fast(env_ids)
        z = env_ids[self.is_standing_env[env_ids]]
        self.vel_command_b[z] = 0.0
        self.vel_command_w[env_ids] = self.vel_command_b[env_ids]
        self.request[env_ids] = self.vel_command_b[env_ids]

    def _dash_lane(self, env_ids: torch.Tensor) -> None:
        super()._dash_lane(env_ids)
        if env_ids.numel() == 0:
            return
        dev = self.device
        r = lambda m: torch.rand(m, device=dev)             # noqa: E731
        resetting = self._resetting[env_ids]
        rs = env_ids[resetting]
        self.is_challenge[rs] = False
        self.is_step[rs] = False
        self.row_exam[rs] = False
        caps = self.caps()
        new = env_ids[resetting & self.is_dash_env[env_ids]]
        if new.numel():
            m = new.numel()
            cls = self.spawn_class[new]
            cap = caps[cls]
            plain = (cls == FLAT) & ~self.is_aimed[new]     # an aimed crossing is neither a challenge nor a step dash
            speed, chal = dash_speed(cap, r(m), r(m), plain)
            step = plain & ~chal & (r(m) < STEP_DASH_FRAC)
            speed = torch.where(step, step_dash_speed(cap, r(m), r(m)), speed)
            exam = (((cls == ROUGH) | (cls == OBSTACLES)) & ~self.no_exam[new]
                    & (r(m) < ROW_EXAM_SHARE / DASH_HAZARD_FRAC))
            lo, hi = ROW_EXAM_V
            speed = torch.where(exam, lo + (torch.clamp(cap, max=hi) - lo).clamp_min(0.0) * r(m), speed)
            self._dash_cmd[new, 0] = speed
            self.is_challenge[new] = chal
            self.is_step[new] = step
            self.row_exam[new] = exam
            self.vel_command_b[new] = self._dash_cmd[new]
            self.vel_command_w[new] = self._dash_cmd[new]
        again = env_ids[~resetting & self.is_dash_env[env_ids] & self.is_step[env_ids]]
        if again.numel():                                   # a step dash: a new speed at every periodic resample
            m = again.numel()
            self._dash_cmd[again, 0] = step_dash_speed(caps[self.spawn_class[again]], r(m), r(m))
            self.vel_command_b[again] = self._dash_cmd[again]
            self.vel_command_w[again] = self._dash_cmd[again]

    def reset(self, env_ids):
        env = self._env
        tensor = isinstance(env_ids, torch.Tensor) and env_ids.numel() > 0
        if tensor:                                          # drawn BEFORE the resample: the request depends on it
            cap = cs_state(env)["exams"]["flat"]["cap"]
            self.is_extreme[env_ids] = torch.rand(env_ids.numel(), device=self.device) < extreme_frac(cap)
        out = super().reset(env_ids)
        if tensor:
            n, dev = env_ids.numel(), self.device
            st = cs_state(env)
            cap = st["exams"]["flat"]["cap"]
            is_loaded = loaded(env)[env_ids]
            self.is_extreme[env_ids] &= ~self.is_dash_env[env_ids] & ~is_loaded
            case = getattr(env, "_xt_full_case", None)
            exact = is_loaded & (case[env_ids] >= 0) if case is not None else torch.zeros_like(is_loaded)
            self.is_stacked[env_ids] = (exact & (payload_tier(env) >= 3) & ~self.row_exam[env_ids]
                                        & (torch.rand(n, device=dev) < STACKED_OF_EXACT))
            free = (torch.rand(n, device=dev) < free_frac(cap)) & ~self.is_challenge[env_ids] & ~self.is_step[env_ids]
            if free_frac(cap) > 0.0:                        # half of the aimed crossings keep their command on entry
                free |= self.is_aimed[env_ids] & (torch.rand(n, device=dev) < AIMED_FREE)
            self.is_free[env_ids] = (free & ~self.row_exam[env_ids]) | self.is_extreme[env_ids] | self.is_stacked[env_ids]
            self.row_exam[env_ids] &= ~is_loaded
            # a FREE dash is there to meet the flat cap on its own ground: it was drawn from its class cap, redraw it
            fd = env_ids[self.is_free[env_ids] & self.is_dash_env[env_ids] & ~self.is_step[env_ids]]
            if fd.numel():
                self._dash_cmd[fd, 0] = cap * (1.0 - DASH_BAND * torch.rand(fd.numel(), device=dev))
                self.vel_command_b[fd] = self._dash_cmd[fd]
                self.vel_command_w[fd] = self._dash_cmd[fd]
                self.request[fd] = self._dash_cmd[fd]
            moving = self.request[env_ids].abs().sum(dim=1) > 0.1
            dur = STAND_LO + (STAND_HI - STAND_LO) * torch.rand(n, device=dev)
            stand = torch.where(moving & (torch.rand(n, device=dev) < STAND_FRAC), dur, torch.zeros_like(dur))
            self.stand_until[env_ids] = stand
            self.hold[env_ids] = stand > 0
            go = moving & (stand <= 0)
            self.since_onset[env_ids] = torch.where(go, 0.0, -1.0)
            self.zero_time[env_ids] = torch.where(go, 0.0, 10.0)
            self.cls_now[env_ids] = self.spawn_class[env_ids]
            self.tile_now[env_ids] = self._col_class[env.scene.terrain.terrain_types[env_ids].long()]
            self.tile_cand[env_ids] = self.tile_now[env_ids]
            self.phys_now[env_ids] = self.tile_now[env_ids]
            for buf in (self.class_time, self.phys_time, self.since_change, self.tile_timer, self.contact_steps,
                        self.row_ratio, self.row_d0, self.row_e0, self.row_exp, self.exit_t, self.ex_err, self.ex_mag,
                        self.ex_cnt, self.ex_hi, self.ex_r19, self.ex_con, self.ex_x10, self.ex_kind, self.ax,
                        self.last_cmd):
                buf[env_ids] = 0.0
            env._cs_push_req[env_ids] = 0                   # a push queued in the last episode does not carry over
            self.turn_ago[env_ids] = 100.0
            self.yaw_ago[env_ids] = 100.0
            ac = env._cs_aid_cfg
            if ac["on"]:                                    # aid episodes: flat, unloaded, not dash / extreme
                flat_spawn = self._col_class[env.scene.terrain.terrain_types[env_ids].long()] == FLAT
                self.is_aid_ep[env_ids] = (flat_spawn & ~is_loaded & ~self.is_dash_env[env_ids] & ~self.is_extreme[env_ids]
                                           & (torch.rand(n, device=dev) < ac["share"]) & (env._cs_aid_alpha > 0.0))
            else:
                self.is_aid_ep[env_ids] = False
            self.aid_exposed[env_ids] = False
            self.aid_unload[env_ids] = False
            self.aid_dq[env_ids] = 0.0                      # filter state cleared on reset
            self.aid_t[env_ids] = 0.0
            self.aid_diag0[env_ids] = torch.randint(0, 2, (n,), device=dev)
            for buf in (self.att, self.att_hard, self.row_start, self.row_done, self.row_valid, self.row_clean,
                        self.turn_now, self.yaw_now):
                buf[env_ids] = False
            # a timed push in the deliberate stand (from late S3; the judge has two standing-push cases)
            timed = (stand > 0.8) & (stage_cap(env) >= STAND_PUSH_FROM - 1e-6) & (torch.rand(n, device=dev) < TIMED_PUSH_PROB)
            self.push_timer[env_ids] = torch.where(timed, 0.3 + (stand - 0.6).clamp_min(0.0) * torch.rand(n, device=dev),
                                                   torch.full_like(stand, -1.0))
            self.push_kind[env_ids] = 2
            env._cs_push_clock[env_ids] = 100.0
        return out

    def _update_command(self) -> None:
        super()._update_command()                           # heading envs: yaw from the heading controller
        env = self._env
        dt = env.step_dt
        st = cs_state(env)
        t = env.episode_length_buf.float() * dt
        hold = t < self.stand_until
        released = (self.hold & ~hold).nonzero(as_tuple=False).flatten()
        if released.numel():
            self.time_since_resample[released] = 0.0        # the launch starts a segment: heading reference, full time
            self.time_left[released] = float(self.cfg.resampling_time_range[1])
        self.hold.copy_(hold)
        if stage_cap(env) >= STAND_PUSH_FROM - 1e-6:
            env._cs_no_push.zero_()
        else:
            env._cs_no_push.copy_(hold)
        row, col = self.tiles_now()
        self.row_now, self.col_now = row, col
        raw = torch.where(col >= 0, self._col_class[col.clamp_min(0)], torch.zeros_like(col))
        self.phys_time = torch.where(raw == self.phys_now, self.phys_time + dt, torch.zeros_like(self.phys_time))
        self.phys_now = raw
        self.tile_now, self.tile_cand, self.tile_timer = hysteresis(self.tile_now, self.tile_cand, raw,
                                                                    self.tile_timer, dt)
        tile = self.tile_now
        is_loaded = loaded(env)
        cls = torch.where(is_loaded, torch.full_like(tile, PAYLOAD), tile)
        self.class_time = torch.where(cls == self.cls_now, self.class_time + dt, torch.zeros_like(self.class_time))
        self.cls_now = cls
        cmd = self.request.clone()
        h = self.is_heading_env
        cmd[h, 2] = self.vel_command_b[h, 2]
        cmd = clip_xy(cmd, emitted_cap(self.caps(), tile, is_loaded, self.is_free, self.is_challenge))
        lim = yaw_limit(st["yaw"]["cap"], st["turn"]["a_lat"], cmd[:, 0])
        lim = torch.where(self.is_extreme, torch.full_like(lim, st["yaw"]["cap"]), lim)
        cmd[:, 2] = torch.maximum(torch.minimum(cmd[:, 2], lim), -lim)
        cmd[hold | self.is_standing_env] = 0.0
        self.vel_command_b[:] = cmd
        self.vel_command_w[:] = cmd
        changed = (cmd - self.last_cmd).abs().amax(dim=1) > 0.05
        self.since_change = torch.where(changed, torch.zeros_like(self.since_change), self.since_change + dt)
        self.last_cmd = torch.where(changed.unsqueeze(1), cmd, self.last_cmd)
        moving = cmd.abs().sum(dim=1) > 0.1
        self.since_onset, self.zero_time = onset_update(self.since_onset, self.zero_time, moving, dt)
        # timed pushes
        env._cs_push_clock += dt
        active = self.push_timer >= 0
        self.push_timer = torch.where(active, self.push_timer - dt, self.push_timer)
        fire = active & (self.push_timer < 0)
        env._cs_push_req = torch.where(fire, self.push_kind, env._cs_push_req)
        self.push_timer = torch.where(fire, torch.full_like(self.push_timer, -1.0), self.push_timer)
        self._update_aid(cmd, hold)
        # An exam attempt starts with the command that asks for it (not one step later, when the metrics run: a
        # robot that changes class and fails in the next step would be charged to no class at all).
        idx = self.cls_now.unsqueeze(1)
        now = self.attempt()
        self.att.scatter_(1, idx, self.att.gather(1, idx) | now.unsqueeze(1))
        hard = now & (self.row_now >= self.need_rows()[self.cls_now])
        self.att_hard.scatter_(1, idx, self.att_hard.gather(1, idx) | hard.unsqueeze(1))
        # Standing imitation mask, taken AFTER the command update: it describes the state and the command the actor is
        # about to observe (taken before it, the step in which a stand is released paired a zero-action target with a
        # non-zero command). Unloaded, deliberately standing, nearly still, not just pushed.
        data = self.robot.data
        env.extras["stand_mask"] = ((~moving) & (self.zero_time >= JITTER_S - 1e-6) & ~is_loaded & ~self.aid_exposed
                                    & (data.root_link_lin_vel_b[:, :2].norm(dim=1) < BC_MAX_V)
                                    & (data.root_link_ang_vel_b[:, 2].abs() < BC_MAX_W)
                                    & (env._cs_push_clock >= BC_AFTER_PUSH_S))

    def _update_aid(self, cmd, hold) -> None:
        """Turning aid targets for this step (applied by the leg actions in the next step)."""
        env = self._env
        ac = env._cs_aid_cfg
        if not ac["on"]:
            return
        env._cs_aid_steps += 1
        alpha = ac["fixed"] if ac["fixed"] is not None else aid_alpha(env._cs_aid_steps / AID_STEPS_PER_UPDATE)
        env._cs_aid_alpha = alpha
        if alpha <= 0.0:
            self.aid_dq.zero_()                             # schedule over: exactly zero
            self.aid_unload.zero_()
            return
        x, inv = leg_geometry()
        elig = (self.is_aid_ep & (self.phys_now == FLAT) & ~hold & (cmd[:, 2].abs() >= AID_MIN_W)
                & (cmd[:, 0].abs() <= ac["max_x"]) & (cmd[:, 1].abs() <= AID_MAX_Y))
        dt = env.step_dt
        self.aid_t = torch.where(elig, self.aid_t + dt, torch.zeros_like(self.aid_t))
        if ac["mode"] == "step":
            data = self.robot.data
            com_w = data.data.subtree_com[:, data.indexing.root_body_id]
            rel = com_w - data.root_link_pos_w
            from mjlab.utils.lab_api.math import quat_apply_inverse
            com_b = quat_apply_inverse(data.root_link_quat_w, rel)
            y = _AID_GEOM["y"]
            dx, dy, dz, unload = step_offsets(self.aid_t + 0.8 * self.aid_diag0.float(), cmd[:, 2], x, y,
                                              com_b[:, :2], ac["lift"], ac["shift"])
            target = alpha * aid_joint_offsets(dy, dz, inv, dx) * elig[:, None].float()
        else:
            dy, dz, unload = aid_offsets(self.aid_t, self.aid_diag0, cmd[:, 2], x, ac["lift"], ac["lateral"])
            target = alpha * aid_joint_offsets(dy, dz, inv) * elig[:, None].float()
        self.aid_dq += AID_FILTER_K * (target - self.aid_dq)
        stop = (cmd.abs().sum(dim=1) <= 0.1) | hold         # zero command / standing hold: cleared at once
        self.aid_dq[stop] = 0.0
        self.aid_unload = unload & elig[:, None]
        self.aid_exposed |= self.aid_dq.abs().amax(dim=1) > 1e-6

    def attempt(self):
        """[N] bool: a near-cap command of an ordinary episode on its ground (the ground really under the robot is the
        class its command is capped by). Such a step makes the episode an ATTEMPT of that class's speed exam, on
        whatever tile row it is and however soon it fails."""
        env = self._env
        cls = self.cls_now
        ok = (self.vel_command_b[:, 0] >= EXAM_BAND * self.caps()[cls] - 1e-6) & (self.phys_now == self.tile_now)
        ok &= self.col_now >= 0                             # off the grid is no terrain exam
        ok &= ~self.is_challenge & ~self.is_step & ~self.row_exam & ~self.is_free   # (free covers extreme and stacked)
        ok &= ~(self.is_aimed & (cls == FLAT))              # the flat part of an aimed crossing is not a sprint exam
        ok &= ~self.aid_exposed                             # an episode that had the turning aid is no evidence
        if payload_tier(env) >= 3:                          # the full-envelope tier counts loads of 7.5 kg or more
            sev = getattr(env, "_xt_sev_at_reset", None)
            if sev is not None:
                ok &= (cls != PAYLOAD) | (sev >= 0.75 - 1e-6)
        return ok

    def need_rows(self) -> torch.Tensor:
        """[4] lowest row whose speed samples count, per class (-1: no row requirement)."""
        ex = cs_state(self._env)["exams"]
        num_rows = int(self._env.scene.terrain.max_terrain_level)
        return torch.tensor([-1, sample_row(ex["random_rough"]["cap"], num_rows),
                             sample_row(ex["obstacles"]["cap"], num_rows), -1], device=self.device)

    def band(self):
        """(attempt, sample) [N] bool for the speed exam of each env's current class. ``sample``: an attempt step that
        is also settled and on a row hard enough for the cap."""
        cls = self.cls_now
        need = self.need_rows()
        ok = self.attempt()
        settled = (ok & (self.row_now >= need[cls]) & (self.since_onset >= EXAM_SETTLE_S)
                   & (self.class_time >= EXAM_CHANGE_S) & (self.phys_time >= EXAM_CHANGE_S))
        return ok, settled & (self.since_change >= EXAM_CHANGE_S)

    def _update_metrics(self) -> None:
        super()._update_metrics()
        env = self._env
        st = cs_state(env)
        cmd = self.vel_command_b
        data = self.robot.data
        v, wz = data.root_link_lin_vel_b, data.root_link_ang_vel_b[:, 2]
        caps = self.caps()
        cls = self.cls_now
        idx = cls.unsqueeze(1)
        settled = self.band()[1]
        w = settled.float().unsqueeze(1)
        xerr = (cmd[:, 0] - v[:, 0]).abs()
        top_row = int(env.scene.terrain.max_terrain_level) - 1
        self.ex_err.scatter_add_(1, idx, xerr.unsqueeze(1) * w)
        self.ex_mag.scatter_add_(1, idx, cmd[:, 0].abs().unsqueeze(1) * w)
        self.ex_cnt.scatter_add_(1, idx, w)
        self.ex_hi.scatter_add_(1, idx, (cmd[:, 0] >= EXAM_HI * caps[cls]).float().unsqueeze(1) * w)
        self.ex_r19.scatter_add_(1, idx, (self.row_now >= top_row).float().unsqueeze(1) * w)
        case = getattr(env, "_xt_full_case", None)
        if case is not None:
            self.ex_x10.scatter_add_(1, idx, (case >= 0).float().unsqueeze(1) * w)
        hazard = settled & ((cls == ROUGH) | (cls == OBSTACLES)) & (self.col_now >= 0)
        self.ex_kind.scatter_add_(1, self.col_now.clamp_min(0).unsqueeze(1), hazard.float().unsqueeze(1))
        # turn / yaw exams and the competency monitors: unloaded robots on flat ground, settled commands
        unl = ~loaded(env)
        on_flat = ((self.tile_now == FLAT) & (self.phys_now == FLAT) & unl & ~self.is_challenge & ~self.is_extreme
                   & ~self.aid_exposed)
        calm = (self.since_change >= EXAM_CHANGE_S) & (self.class_time >= EXAM_CHANGE_S) & (self.phys_time >= EXAM_CHANGE_S)
        base = on_flat & calm
        werr = (cmd[:, 2] - wz).abs()
        direct = base & ~self.is_heading_env & (self.since_onset >= EXAM_CHANGE_S)
        lim = yaw_limit(st["yaw"]["cap"], st["turn"]["a_lat"], cmd[:, 0])
        turn_cmd = (cmd[:, 0].abs() >= TURN_VX) & (cmd[:, 2].abs() >= TURN_BAND * lim)
        yaw_cmd = (cmd[:, 0].abs() < 1.0) & (cmd[:, 2].abs() >= TURN_BAND * st["yaw"]["cap"])
        entry = on_flat & ~self.is_heading_env              # the command is there, settled or not: an attempt
        self.add("turn_att", (entry & turn_cmd).float())
        self.add("yaw_att", (entry & yaw_cmd).float())
        dt = env.step_dt
        self.turn_ago = torch.where(entry & turn_cmd, torch.zeros_like(self.turn_ago), self.turn_ago + dt)
        self.yaw_ago = torch.where(entry & yaw_cmd, torch.zeros_like(self.yaw_ago), self.yaw_ago + dt)
        self.turn_now = direct & turn_cmd
        f = self.turn_now.float()
        roll = torch.rad2deg(torch.asin(data.projected_gravity_b[:, 1].clamp(-1.0, 1.0))).abs()
        hi = (cmd[:, 0].abs() >= max(TURN_VX, TURN_HI_FRAC * st["exams"]["flat"]["cap"])).float()
        for name, val in (("turn_werr", werr), ("turn_wmag", cmd[:, 2].abs()), ("turn_xerr", xerr),
                          ("turn_xmag", cmd[:, 0].abs()), ("turn_cnt", 1.0), ("turn_pos", (cmd[:, 2] > 0).float()),
                          ("turn_hi", hi), ("turn_roll", roll)):
            self.add(name, val * f)
        self.yaw_now = direct & yaw_cmd
        f = self.yaw_now.float()
        self.add("yaw_err", werr * f)
        self.add("yaw_cnt", f)
        self.add("yaw_pos", (cmd[:, 2] > 0).float() * f)
        lowx = (base & (self.since_onset >= EXAM_CHANGE_S) & (cmd[:, 0].abs() >= 0.1) & (cmd[:, 0].abs() < 1.0)
                & (cmd[:, 1].abs() < 0.05) & (cmd[:, 2].abs() < 0.2)).float()
        self.add("lowx_err", xerr * lowx)
        self.add("lowx_cnt", lowx)
        lat = (base & (self.since_onset >= EXAM_CHANGE_S) & (cmd[:, 1].abs() >= 0.2)).float()
        self.add("lat_err", (cmd[:, 1] - v[:, 1]).abs() * lat)
        self.add("lat_cnt", lat)
        still = ((self.tile_now == FLAT) & unl & (cmd.abs().sum(dim=1) <= 0.1) & (self.zero_time >= EXAM_CHANGE_S)
                 & ~self.aid_exposed).float()
        self.add("stand_v", v[:, :2].norm(dim=1) * still)
        self.add("stand_cnt", still)
        # payload tier: every loaded robot with a forward command (not FREE), settled samples for the error
        pay = ~unl & ~self.is_free & (cmd[:, 0] > 0.5)
        ps = (pay & (self.since_onset >= EXAM_SETTLE_S) & (self.since_change >= EXAM_CHANGE_S)).float()
        self.add("pay_err", xerr * ps)
        self.add("pay_mag", cmd[:, 0].abs() * ps)
        self.add("pay_att", pay.float())
        sev = getattr(env, "_xt_sev_at_reset", None)
        if sev is not None:                                 # loads near the top of the current tier
            self.add("pay_up", (pay & (sev >= TIER_UP[max(payload_tier(env), 1)] - 1e-6)).float())


@dataclass(kw_only=True)
class ScratchCommandCfg(XTerraVelocityCommandCfg):
    def build(self, env):
        return ScratchCommand(self, env)


def _tw(env) -> ScratchCommand:
    return env.command_manager.get_term("twist")


# ------------------------------------------------------------------ masks
def standing(env):
    """Deliberate standing: the emitted command has been zero for JITTER_S or more (at once at an episode start)."""
    tw = _tw(env)
    return (tw.command.abs().sum(dim=1) <= 0.1) & (tw.zero_time >= JITTER_S - 1e-6)


def locomoting(env):
    return (_tw(env).since_onset >= 0.0) & (env.episode_length_buf > 1)


def on_flat_tile(env):
    """The ground really under the robot is flat (no hysteresis: geometry terms must not lag)."""
    return _tw(env).raw_tile_class() == FLAT


# ------------------------------------------------------------------ rewards (the reward manager multiplies by dt once)
def gate_value(cmd_x, vx, v0: float = GATE_V0, v1: float = GATE_V1):
    v_eff = torch.minimum(cmd_x.abs(), (vx * torch.sign(cmd_x)).clamp_min(0.0) + GATE_ALLOW)
    return ((v_eff - v0) / max(v1 - v0, 1e-6)).clamp(0.0, 1.0)


def cs_speed_gate(env, v0: float = GATE_V0, v1: float = GATE_V1):
    """[N] in [0, 1]: 0 up to ``v0``, 1 from ``v1``, of min(|commanded vx|, achieved speed along the command + 0.5).
    The lineage keyed this on the command alone: a robot commanded 8 m/s and barely moving had 90 % of its stability
    penalties removed (ChatGPT round 41)."""
    return gate_value(_tw(env).command[:, 0], env.scene["robot"].data.root_link_lin_vel_b[:, 0], v0, v1)


_INNER: dict[str, object] = {}


def _inner_fn(path: str):
    fn = _INNER.get(path)
    if fn is None:
        mod, name = path.rsplit(".", 1)
        fn = _INNER[path] = getattr(importlib.import_module(mod), name)
    return fn


def cs_speed_relaxed(env, _inner: str, _cmd: str = "twist", _v0: float = GATE_V0, _v1: float = GATE_V1,
                     _relax: float = 0.5, **inner_params):
    """``inner * (1 - _relax * cs_speed_gate)``: the lineage's ``speed_relaxed`` on the achieved-speed gate."""
    return _inner_fn(_inner)(env, **inner_params) * (1.0 - _relax * cs_speed_gate(env, _v0, _v1))


def cs_unless_braking(env, _outer: str, **params):
    """``_outer`` (a reward, by dotted path) x ``brake_free``: zero while the command is slowing the robot down. The
    braking-slip penalty is for wheels dragging at cruise; charged during a commanded slow-down it pays the robot to
    brake late, which is overshoot (ChatGPT's review, C7)."""
    return _inner_fn(_outer)(env, **params) * brake_free(_tw(env).command[:, 0],
                                                         env.scene["robot"].data.root_link_lin_vel_b[:, 0])


def yaw_boost_factor(wz_cmd, boost: float, from_rate: float = YAW_BOOST_FROM):
    """[N] 1 for a near-zero yaw command, ``boost`` from ``from_rate``: a stronger slope toward a commanded turn
    without touching the reward for holding a heading."""
    return torch.where(wz_cmd.abs() >= from_rate, torch.full_like(wz_cmd, boost), torch.ones_like(wz_cmd))


def cs_yaw_boosted(env, _inner: str, _boost: float, **params):
    """``_inner`` (the yaw linear tracking term) x ``yaw_boost_factor`` of the observed yaw command."""
    return _inner_fn(_inner)(env, **params) * yaw_boost_factor(_tw(env).command[:, 2], _boost)


_AID_GEOM: dict = {}


def leg_geometry():
    """(x of each wheel centre [4], inverse Jacobians [4, 3, 3]) at the default stand, leg order FL, FR, RL, RR,
    from the plain MuJoCo model by finite differences (base frame; columns hip, thigh, calf)."""
    if not _AID_GEOM:
        import mujoco
        import numpy as np
        from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as const
        m = mujoco.MjModel.from_xml_path(str(const.DHAV1W_XML))
        d = mujoco.MjData(m)
        default = const.INIT_STATE.joint_pos
        base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        base = base if base >= 0 else 1                     # the root body (the trunk) of the plain model

        def pos(off):
            d.qpos[:] = m.qpos0
            for j in range(m.njnt):
                nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
                if nm in default:
                    d.qpos[m.jnt_qposadr[j]] = default[nm] + off.get(nm, 0.0)
            mujoco.mj_kinematics(m, d)
            R = d.xmat[base].reshape(3, 3)
            return {leg: R.T @ (d.geom_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{leg}_wheel_collision")]
                                - d.xpos[base]) for leg in AID_LEGS}

        p0 = pos({})
        xs, inv, ys = [], [], []
        for leg in AID_LEGS:
            J = np.zeros((3, 3))
            for c, part in enumerate(("hip", "thigh", "calf")):
                J[:, c] = (pos({f"{leg}_{part}_joint": 1e-4})[leg] - p0[leg]) / 1e-4
            xs.append(float(p0[leg][0]))
            ys.append(float(p0[leg][1]))
            inv.append(np.linalg.inv(J))
        _AID_GEOM["y"] = torch.tensor(ys, dtype=torch.float32)
        _AID_GEOM["x"] = torch.tensor(xs, dtype=torch.float32)
        _AID_GEOM["inv"] = torch.tensor(np.stack(inv), dtype=torch.float32)
    return _AID_GEOM["x"], _AID_GEOM["inv"]


def aid_alpha(updates: float) -> float:
    """1.0 for the first 30 updates of the branch, linear to 0 at update 80, then 0."""
    a, b = AID_SCHEDULE_UPDATES
    return 1.0 if updates <= a else max(0.0, 1.0 - (updates - a) / (b - a))


def aid_offsets(t, diag0, w, x, lift: float, lateral: bool):
    """Wheel-centre offsets (dy, dz) [N, 4] of the turning aid. ``t`` [N] s since the aid's clock started, ``diag0``
    [N] 0 / 1: the diagonal that supports first, ``w`` [N] yaw command, ``x`` [4] wheel x in the base frame."""
    half = AID_HALF_S
    tau = torch.remainder(t, 2 * half)
    second = tau >= half
    ts = torch.where(second, tau - half, tau)
    sup_diag = torch.where(second, 1 - diag0, diag0)        # [N] which diagonal supports now
    leg_diag = torch.tensor([0, 1, 1, 0], device=t.device)  # FL, FR, RL, RR -> diagonal A (0) or B (1)
    supporting = leg_diag[None, :] == sup_diag[:, None]     # [N, 4]
    wx = w[:, None] * x[None, :].to(t.device)
    if lateral:
        dy_sup = (-wx * (ts[:, None] - half / 2)).clamp(-AID_DY, AID_DY)
        end = (-wx * (half / 2)).clamp(-AID_DY, AID_DY)       # value at the end of a support phase
        start = (wx * (half / 2)).clamp(-AID_DY, AID_DY)      # value at the start of a support phase
        u = (ts / half)[:, None]
        smooth = u * u * (3.0 - 2.0 * u)
        dy_swing = end + (start - end) * smooth
        dy = torch.where(supporting, dy_sup, dy_swing)
    else:
        dy = torch.zeros_like(wx)
    lift_now = lift * torch.sin(math.pi * ts / half) ** 2
    dz = torch.where(supporting, torch.zeros_like(wx), lift_now[:, None].expand_as(wx))
    return dy, dz, ~supporting


def step_offsets(t, w, x, y, com_xy, lift: float, shift: float):
    """Single-wheel stepping aid: (dx, dy, dz, lifted) [N, 4] (legs FL, FR, RL, RR). ``t`` [N] s on the aid clock,
    ``w`` [N] yaw command, ``x`` / ``y`` [4] nominal wheel centres (base frame), ``com_xy`` [N, 2] whole-body COM
    in the base frame."""
    dev = t.device
    x, y = x.to(dev), y.to(dev)
    cycle = STEP_SLOT_S * 4
    slot = torch.tensor([STEP_ORDER.index(i) for i in range(4)], device=dev)       # FL 0, FR 2, RL 3, RR 1
    phase = torch.remainder(t[:, None] - slot[None, :] * STEP_SLOT_S, cycle)       # [N, 4] each wheel's own clock
    a, b = STEP_SWING
    swing = (phase >= a) & (phase < b)
    # lift of the swinging wheel
    dz = torch.where(swing, lift * torch.sin(math.pi * (phase - a) / (b - a)) ** 2, torch.zeros_like(phase))
    # sideways: slide at -w x while supporting, starting from Y0 = +-AID_DY on the side the slide starts from
    wx = w[:, None] * x[None, :]
    y0 = AID_DY * torch.sign(wx)
    tau = torch.remainder(phase - b, cycle)                                         # time since its touchdown
    sup_dy = (y0 - wx * tau).clamp(-AID_DY, AID_DY)
    end = (y0 - wx * (cycle - (b - a))).clamp(-AID_DY, AID_DY)
    u = ((phase - a) / (b - a)).clamp(0.0, 1.0)
    dy = torch.where(swing, end + (y0 - end) * u * u * (3.0 - 2.0 * u), sup_dy)
    # body shift toward the support triangle of the three other wheels (all wheels move by -shift x d x ramp)
    tslot = torch.remainder(t, STEP_SLOT_S)
    lifted = torch.tensor(STEP_ORDER, device=dev)[(torch.remainder(t, cycle) // STEP_SLOT_S).long().clamp(0, 3)]
    sup_mask = torch.ones(t.shape[0], 4, dtype=torch.bool, device=dev)
    sup_mask[torch.arange(t.shape[0], device=dev), lifted] = False
    cx = (x[None, :] * sup_mask).sum(dim=1) / 3.0
    cy = (y[None, :] * sup_mask).sum(dim=1) / 3.0
    d = torch.stack((cx, cy), dim=1) - com_xy
    d = d / d.norm(dim=1, keepdim=True).clamp_min(1e-6)
    ramp = torch.where(tslot < STEP_SHIFT_S, tslot / STEP_SHIFT_S,
                       torch.where(tslot < b, torch.ones_like(tslot), (STEP_SLOT_S - tslot) / (STEP_SLOT_S - b)))
    ramp = ramp * ramp * (3.0 - 2.0 * ramp)
    dx = (-shift * ramp * d[:, 0])[:, None].expand(-1, 4)
    dy = dy - (shift * ramp * d[:, 1])[:, None]
    return dx, dy, dz, swing


def aid_joint_offsets(dy, dz, inv, dx=None):
    """[N, 12] joint offsets (hip, thigh, calf per leg, legs FL, FR, RL, RR) for wheel offsets (dx, dy, dz)."""
    dp = torch.stack((torch.zeros_like(dy) if dx is None else dx, dy, dz), dim=-1)  # [N, 4, 3]
    dq = torch.einsum("lij,nlj->nli", inv.to(dy.device), dp)                       # [N, 4, 3]
    return dq.reshape(dy.shape[0], 12)


def cs_energy(env, **params):
    """The efficiency bonus for locomotion only: zero for a translational command below ENERGY_MIN_CMD (the base term
    paid +0.5 for standing still at zero command)."""
    moving = torch.linalg.norm(_tw(env).command[:, :2], dim=1) >= ENERGY_MIN_CMD
    return cs_speed_relaxed(env, **params) * moving.float()


def x_lin_value(cmd_x, vx, min_scale: float = X_LIN_MIN_SCALE):
    return (1.0 - (cmd_x - vx).abs() / cmd_x.abs().clamp_min(min_scale)).clamp(0.0, 1.0)


def cs_track_x_lin(env):
    """clip(1 - |cmd_x - v_x| / max(|cmd_x|, 2), 0, 1): the broad forward-tracking term on a command-sized scale
    (slope 0.5 per m/s up to a 2 m/s command, 1 / |cmd| above), so slow commands keep a learning signal the tight
    kernel does not give far from the target (ChatGPT round 42)."""
    return x_lin_value(_tw(env).command[:, 0], env.scene["robot"].data.root_link_lin_vel_b[:, 0])


def cs_joint_pos(env):
    """||q - q_default|| over the 12 leg joints while locomoting (standing has its own terms), upright-scaled as the
    base term, relaxed by JOINT_POS_RELAX at speed (a stride is the point of running)."""
    data = env.scene["robot"].data
    ids = _leg_ids(env)
    dev = torch.linalg.norm(data.joint_pos[:, ids] - data.default_joint_pos[:, ids], dim=1)
    dev = dev * torch.clamp(-data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7
    return torch.where(locomoting(env), dev * (1.0 - JOINT_POS_RELAX * cs_speed_gate(env)), torch.zeros_like(dev))


def cs_stand_height(env):
    h = env.scene["robot"].data.root_link_pos_w[:, 2]
    return torch.where(standing(env) & on_flat_tile(env), stand_height_cost(h, STAND_H), torch.zeros_like(h))


def cs_stand_pose(env):
    """Toward the pose the zero action holds, for UNLOADED robots: under a 10 kg corner load that pose tips over
    (measured: 46 of 73 fell), so a loaded robot is held up by the height and orientation terms instead."""
    data = env.scene["robot"].data
    ids = _leg_ids(env)
    dq = data.joint_pos[:, ids] - data.default_joint_pos[:, ids] - torch.tensor(STAND_SAG, device=env.device)
    return torch.where(standing(env) & ~loaded(env), stand_pose_cost(dq), torch.zeros(env.num_envs, device=env.device))


def cs_dip(env):
    tw = _tw(env)
    p = torch.asin(env.scene["robot"].data.projected_gravity_b[:, 0].clamp(-1.0, 1.0))      # + = nose down
    m = (tw.since_onset >= 0.0) & (tw.since_onset < DIP_WINDOW_S) & (tw.command[:, 0] > DIP_MIN_CMD)
    return torch.where(m, dip_cost(p), torch.zeros_like(p))


def _spacing(env):
    robot = env.scene["robot"]
    pos = robot.data.geom_pos_w[:, _wheel_ids(env)]
    return pos, spacing_b(pos, robot.data.root_link_pos_w, robot.data.root_link_quat_w)


def cs_fore_aft(env):
    loco = locomoting(env)
    _, (fa, _) = _spacing(env)
    rm = getattr(env, "_cs_rm", None)
    if rm is None:
        rm = env._cs_rm = RunningMean(env.num_envs, 2, round(FA_WINDOW_S / env.step_dt), env.device)
    mean, ready = rm.update(fa, loco)
    return torch.where(loco & ready, fa_cost(mean), torch.zeros(env.num_envs, device=env.device))


def cs_min_gap(env):
    pos, _ = _spacing(env)
    d = torch.stack(((pos[:, 0] - pos[:, 1]).norm(dim=1), (pos[:, 2] - pos[:, 3]).norm(dim=1)), dim=1)
    safe = torch.where(on_flat_tile(env), torch.full_like(d[:, 0], SAFE_FLAT), torch.full_like(d[:, 0], SAFE_ROUGH))
    return torch.where(locomoting(env), min_cost(d, safe), torch.zeros(env.num_envs, device=env.device))


def cs_track(env):
    _, (_, tr) = _spacing(env)
    return torch.where(locomoting(env), track_cost(tr), torch.zeros(env.num_envs, device=env.device))


# ------------------------------------------------------------------ termination-phase terms
STAT_KEYS = ("dash_n", "dash_vx", "dash_cmd", "fly", "stand_n", "standf_n", "stand_h", "stand_v", "loco_n", "track_f",
             "track_r", "fa", "gap", "con", "steps", "launch_n", "dip", "land_n", "land_f", "fast_n", "gate", "free_n",
             "hold_n", "fwd_n", "over", "wh_n", "wh_cmd", "wh_vel", "wh_tau", "wh_sat", "robot_con", "flat_n", "turn_n",
             "extreme_n", "stacked_n", "exam_n", "bc_n", "loaded_n")
FLIGHT_BIN_S, FLIGHT_BINS = 0.02, 21
WHEEL_COLS, WHEEL_SCALE, WHEEL_CLIP = (3, 7, 11, 15), 5.0, 45.0
WHEEL_JOINTS = ("FL_wheel_joint", "FR_wheel_joint", "RL_wheel_joint", "RR_wheel_joint")


def cs_probe(env):
    """Per-step bookkeeping (terminates nothing): the contact flags read BEFORE the limb_contact reward clears the
    latches, the spawn point and direction, the local-row exam, the standing BC mask and the training statistics."""
    tw = _tw(env)
    dev = env.device
    n = env.num_envs
    dt = env.step_dt
    robot = env.scene["robot"]
    rr = torch.zeros(n, dtype=torch.bool, device=dev)
    for name in ROBOT_GROUPS:
        rr |= env.scene[name].touched.bool().view(n, -1).any(dim=1)
    ground = env.scene[GROUND_GROUP].touched.bool().view(n, -1).any(dim=1)
    tw.robot_contact = rr
    tw.contact_steps += ground.float()
    tw.ex_con.scatter_add_(1, tw.cls_now.unsqueeze(1), ground.float().unsqueeze(1))
    pos_xy = robot.data.root_link_pos_w[:, :2]
    yaw = robot.data.heading_w
    first = (env.episode_length_buf <= 1).unsqueeze(1)
    tw.spawn_xy = torch.where(first, pos_xy, tw.spawn_xy)
    tw.spawn_dir = torch.where(first, torch.stack((yaw.cos(), yaw.sin()), dim=1), tw.spawn_dir)
    cmd = tw.command
    # local-row exam: flying start 2 m along the commanded line, verdict inputs latched at the tile exit
    live = tw.row_exam & ~tw.row_done & (env.episode_length_buf > 1)
    along = ((pos_xy - tw.spawn_xy) * tw.spawn_dir).sum(dim=1)
    tw.row_exp = torch.where(live, tw.row_exp + cmd[:, 0] * dt, tw.row_exp)
    start = live & ~tw.row_start & (along >= ROW_START_M)
    tw.row_d0 = torch.where(start, along, tw.row_d0)
    tw.row_e0 = torch.where(start, tw.row_exp, tw.row_e0)
    tw.row_start = tw.row_start | start
    leaving = live & ~tw.in_spawn_tile()
    if bool(leaving.any()):
        row, col = tw.tiles_now()
        terrain = env.scene.terrain
        d = pos_xy - tw.spawn_xy
        cross = (d[:, 0] * tw.spawn_dir[:, 1] - d[:, 1] * tw.spawn_dir[:, 0]).abs()
        ahead = terrain.terrain_levels.long() + torch.where(tw.spawn_dir[:, 0] >= 0, 1, -1)   # rows run along +x
        valid = ((col == terrain.terrain_types.long()) & (row == ahead) & tw.row_start
                 & (along - tw.row_d0 >= ROW_MIN_RUN_M) & (cross <= ROW_MAX_CROSS_M))
        ratio = (along - tw.row_d0) / (tw.row_exp - tw.row_e0).clamp_min(1e-3)
        tw.row_ratio = torch.where(leaving, torch.where(tw.row_start, ratio, torch.zeros_like(ratio)), tw.row_ratio)
        tw.row_valid = torch.where(leaving, valid, tw.row_valid)
        tw.row_clean = torch.where(leaving, tw.contact_steps == 0, tw.row_clean)
        tw.exit_t = torch.where(leaving, env.episode_length_buf.float() * dt, tw.exit_t)
        tw.row_done = tw.row_done | leaving
    v = robot.data.root_link_lin_vel_b
    z = robot.data.root_link_pos_w[:, 2]
    st = standing(env)
    unl = ~loaded(env)
    bc = env.extras.get("stand_mask", torch.zeros(n, dtype=torch.bool, device=dev))   # set by the command term
    acc = getattr(env, "_cs_acc", None)
    if acc is None:
        acc = env._cs_acc = {k: torch.zeros((), device=dev) for k in STAT_KEYS}
        env._cs_gap_min = torch.full((), 9.0, device=dev)
        env._cs_air = torch.zeros(n, device=dev)
        env._cs_fly_hist = torch.zeros(FLIGHT_BINS, device=dev)
        env._cs_dip_max = torch.full((n,), -90.0, device=dev)
        env._cs_wheel_ids = robot.find_joints(list(WHEEL_JOINTS), preserve_order=True)[0]
    flat = tw.raw_tile_class() == FLAT
    dash_flat = tw.is_dash_env & flat & unl & ~tw.is_challenge & ~tw.is_step
    fast = dash_flat & (tw.since_onset >= EXAM_SETTLE_S)
    acc["dash_n"] += fast.sum()
    acc["dash_vx"] += v[fast, 0].sum()
    acc["dash_cmd"] += cmd[fast, 0].sum()
    wheels = env.scene["wheels_ground_contact"].data
    airborne = ~(wheels.found.view(n, -1) > 0).any(dim=1)
    acc["fly"] += (fast & airborne).sum()
    landed = fast & ~airborne & (env._cs_air > 0)
    if landed.any():
        b = (env._cs_air[landed] / FLIGHT_BIN_S).long().clamp(max=FLIGHT_BINS - 1)
        env._cs_fly_hist.index_add_(0, b, torch.ones_like(b, dtype=env._cs_fly_hist.dtype))
        acc["land_n"] += landed.sum()
        acc["land_f"] += wheels.force.view(n, -1, 3)[landed].norm(dim=-1).sum()
    env._cs_air = torch.where(fast & airborne, env._cs_air + dt, torch.zeros_like(env._cs_air))
    # wheel loop on the same samples: commanded and achieved wheel speed, torque, share of saturated commands
    target = (env.action_manager.action[:, WHEEL_COLS] * WHEEL_SCALE).clamp(-WHEEL_CLIP, WHEEL_CLIP)
    acc["wh_n"] += 4 * fast.sum()
    acc["wh_cmd"] += target[fast].sum()
    acc["wh_vel"] += robot.data.joint_vel[:, env._cs_wheel_ids][fast].sum()
    acc["wh_tau"] += robot.data.qfrc_actuator[:, env._cs_wheel_ids][fast].abs().sum()
    acc["wh_sat"] += (target[fast].abs() >= WHEEL_CLIP - 0.5).sum()
    sf = st & flat & unl
    acc["stand_n"] += st.sum()
    acc["standf_n"] += sf.sum()
    acc["stand_h"] += z[sf].sum()
    acc["stand_v"] += v[st, 0].abs().sum()
    acc["bc_n"] += bc.sum()
    loco = locomoting(env) & flat & (cmd[:, 0] > 1.0)
    pos, (fa, tr) = _spacing(env)
    d3 = torch.minimum((pos[:, 0] - pos[:, 1]).norm(dim=1), (pos[:, 2] - pos[:, 3]).norm(dim=1))
    acc["loco_n"] += loco.sum()
    acc["track_f"] += tr[loco, 0].sum()
    acc["track_r"] += tr[loco, 1].sum()
    acc["fa"] += fa[loco].mean(dim=1).sum()
    acc["gap"] += d3[loco].sum()
    moving = locomoting(env)
    if moving.any():
        env._cs_gap_min = torch.minimum(env._cs_gap_min, d3[moving].min())      # every tile kind
    fwd = flat & unl & (cmd[:, 0] > 0.1) & (tw.since_change >= EXAM_CHANGE_S)
    acc["fwd_n"] += fwd.sum()
    acc["over"] += (v[fwd, 0] - cmd[fwd, 0]).clamp_min(0.0).sum()              # overspeed above the command
    cst = cs_state(env)
    lim = yaw_limit(cst["yaw"]["cap"], cst["turn"]["a_lat"], cmd[:, 0])
    fl = flat & unl & ~tw.hold
    acc["flat_n"] += fl.sum()
    acc["turn_n"] += (fl & (cmd[:, 0].abs() >= TURN_VX) & (cmd[:, 2].abs() >= TURN_BAND * lim)).sum()
    acc["con"] += ground.sum()
    acc["robot_con"] += rr.sum()
    acc["steps"] += float(n)
    acc["free_n"] += tw.is_free.sum()
    acc["extreme_n"] += tw.is_extreme.sum()
    acc["stacked_n"] += tw.is_stacked.sum()
    acc["exam_n"] += tw.row_exam.sum()
    acc["loaded_n"] += (~unl).sum()
    acc["hold_n"] += tw.hold.sum()
    hi = cmd[:, 0] > GATE_V1
    acc["fast_n"] += hi.sum()
    acc["gate"] += cs_speed_gate(env)[hi].sum()
    pitch = torch.rad2deg(torch.asin(robot.data.projected_gravity_b[:, 0].clamp(-1.0, 1.0)))
    launch = dash_flat & (tw.since_onset >= 0.0) & (tw.since_onset < DIP_WINDOW_S)
    env._cs_dip_max = torch.where(launch, torch.maximum(env._cs_dip_max, pitch), env._cs_dip_max)
    done = dash_flat & (tw.since_onset >= DIP_WINDOW_S) & (env._cs_dip_max > -45.0)
    acc["launch_n"] += done.sum()
    acc["dip"] += env._cs_dip_max[done].sum()
    env._cs_dip_max = torch.where(done | ~launch, torch.full_like(env._cs_dip_max, -90.0), env._cs_dip_max)
    brake = tw.transitions.update(tw.is_dash_env & tw.is_step & flat & unl & (env.episode_length_buf > 1), cmd[:, 0],
                                  v[:, 0], dt)
    # a push from the front shortly after a hard braking step (the judge's "brake with a front push")
    arm = brake & (torch.rand(n, device=dev) < TIMED_PUSH_PROB) & (tw.push_timer < 0)
    tw.push_timer = torch.where(arm, torch.full_like(tw.push_timer, BRAKE_PUSH_DELAY), tw.push_timer)
    tw.push_kind = torch.where(arm, torch.ones_like(tw.push_kind), tw.push_kind)
    return torch.zeros(n, dtype=torch.bool, device=dev)


def cs_self_contact(env):
    """Any robot-robot contact (wheel-wheel, leg-leg, leg-trunk) ends the episode, from the first update."""
    return _tw(env).robot_contact


def cs_exam_exit(env):
    """Time-out: a terrain-row exam dash is reset EXIT_RESET_S after it left its spawn tile (its verdict is latched), so
    a hazard robot takes an exam every few seconds instead of every 30 s."""
    tw = _tw(env)
    t = env.episode_length_buf.float() * env.step_dt
    left_grid = tw.no_exam & (tw.col_now < 0) & (tw.phys_time >= RUNUP_EXIT_S)   # a run-up that has crossed the top row
    return (tw.row_exam & tw.row_done & (t - tw.exit_t >= EXIT_RESET_S)) | left_grid


# ------------------------------------------------------------------ push event
class StagedPush(horizontal_push_impulse):
    """The PS push (force for ``duration_s`` on the base, every ``cooldown_s``) with: the direction mix PUSH_DIRS
    relative to the robot's heading; timed pushes requested in ``env._cs_push_req`` (1 = from the front, 2 = by the
    mix), which ignore the cooldown; ``env._cs_push_clock`` reset to 0 on every push (the standing imitation waits
    BC_AFTER_PUSH_S after one). The curriculum writes the force into ``force_magnitude``."""

    def __call__(self, env, env_ids, force_magnitude, duration_s, cooldown_s, asset_cfg, lateral_frac=0.0,
                 exclude_attr=None):
        excl = getattr(env, exclude_attr, None) if exclude_attr else None
        req = env._cs_push_req
        dt = self._step_dt
        self._time_remaining[self._active] -= dt
        expired = self._active & (self._time_remaining <= 0)
        if expired.any():
            ids = expired.nonzero(as_tuple=False).squeeze(-1)
            zeros = torch.zeros((len(ids), self._num_bodies, 3), device=self._device)
            self._asset.write_external_wrench_to_sim(zeros, zeros, env_ids=ids, body_ids=self._body_ids)
            self._active[ids] = False
            self._time_remaining[ids] = 0.0
            self._interval_time_left[ids] = self._sample_cooldown(len(ids))
        self._interval_time_left -= dt
        eligible = (~self._active) & (self._interval_time_left <= 0)
        if excl is not None:
            eligible = eligible & ~excl.to(eligible.device)
        forced = (req > 0) & ~self._active
        lo, hi = force_magnitude
        fire = eligible | forced
        if hi <= 0.0 or not fire.any():
            req[forced] = 0
            return
        ids = fire.nonzero(as_tuple=False).squeeze(-1)
        n = len(ids)
        mag = lo + torch.rand(n, device=self._device) * (hi - lo)
        yaw = self._asset.data.heading_w[ids]
        heading = push_heading(yaw, torch.rand(n, device=self._device), torch.rand(n, device=self._device))
        heading = torch.where(req[ids] == 1, yaw + math.pi, heading)            # from the front
        forces = torch.zeros((n, self._num_bodies, 3), device=self._device)
        forces[:, :, 0] = (mag * torch.cos(heading)).unsqueeze(1)
        forces[:, :, 1] = (mag * torch.sin(heading)).unsqueeze(1)
        self._asset.write_external_wrench_to_sim(forces, torch.zeros_like(forces), env_ids=ids, body_ids=self._body_ids)
        d_lo, d_hi = duration_s
        self._time_remaining[ids] = d_lo + torch.rand(n, device=self._device) * (d_hi - d_lo)
        self._active[ids] = True
        self._interval_time_left[ids] = self._sample_cooldown(n)
        env._cs_push_clock[ids] = 0.0
        req[forced] = 0


# ------------------------------------------------------------------ curricula
def _set_stage(env, sc: float, hold_scales: bool) -> None:
    """Write the stage's settings into the event terms (they read their params on every call). ``hold_scales``: the
    flat exam's last window failed, so the push and randomisation scales are not raised (they never go down)."""
    st = cs_state(env)
    em = env.event_manager
    dist = st["dist"]
    if not hold_scales:
        dist["push"], dist["dr"] = max(dist["push"], push_scale(sc)), max(dist["dr"], dr_scale(sc))
    dr, ps = dist["dr"], dist["push"]
    f = INERTIA_FULL
    em.get_term_cfg("base_inertia").params.update(
        alpha_range=(-f["alpha"] * dr, f["alpha"] * dr), t1_range=(-f["txy"] * dr, f["txy"] * dr),
        t2_range=(-f["txy"] * dr, f["txy"] * dr), t3_range=(-f["tz"] * dr, f["tz"] * dr))
    m = MOTOR_FULL
    em.get_term_cfg("leg_motor_law").params.update(offset_nm=m["offset_nm"] * dr,
                                                   brake_range=(1.0 - (1.0 - m["brake_lo"]) * dr, 1.0))
    em.get_term_cfg("push_force").params["force_magnitude"] = (PUSH_N * ps, PUSH_N * ps)
    plan = payload_plan(sc, payload_tier(env))
    em.get_term_cfg("payload_full_cases").params["frac"] = plan["exact"]
    em.get_term_cfg("payload_ps_uniform").params["frac"] = plan["uniform"] / max(1.0 - plan["exact"], 1e-6)
    lo, hi = plan["sev"]
    env._cs_sev_exact = 1.0
    env._cs_sev_uniform = tier_severity(lo, hi, float(torch.rand(())))
    no_yaw = getattr(env, "_cs_no_yaw", None)
    if no_yaw is None:
        no_yaw = env._cs_no_yaw = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    no_yaw.fill_(stage_of(sc) < 3)
    env._cs_push_scale, env._cs_dr = ps, dr
    rm = env.reward_manager
    apply_reward_schedule({n: rm.get_term_cfg(n) for n in (*RAMPED, "track_lin_vel_x", "directional_progress")}, sc)


def speed_holds(st: dict, num_rows: int) -> dict:
    """Which speed-cap promotions are blocked right now, and why (a demotion is never blocked)."""
    ex, rows, cover = st["exams"], st.get("rows", {}), st.get("cover", {})
    hold = {}
    for name in ("random_rough", "obstacles"):
        need = row_req(next_cap(ex[name]["cap"]), num_rows) - ROW_SLACK
        hold[name] = ("terrain_row" if rows.get(name, 0.0) < need
                      else "row_coverage" if cover.get(name, 1.0) < ROW_COVER_MIN else "")
    hold["payload"] = ""
    nxt = next_cap(ex["flat"]["cap"])
    lag = nxt > min(ex["random_rough"]["cap"], ex["obstacles"]["cap"]) + FLAT_LEAD + 1e-6
    regress = [k for k in MONITORS if st["mon"][k]["worse"] >= EXAM_WINDOWS]
    hold["flat"] = "hazard_lag" if lag else ("regress_" + regress[0]) if regress else ""
    return hold


HOLD_CODES = {"": 0, "terrain_row": 1, "row_coverage": 2, "hazard_lag": 3}


def cs_speed(env, env_ids):
    """Every exam except the terrain rows: the four speed caps, turning, yaw, the payload tier, the competency
    monitors, the promotion holds, and the stage settings derived from the flat cap."""
    tw = _tw(env)
    st = cs_state(env)
    ex = st["exams"]
    step = int(env.common_step_counter)
    if step > 0 and env_ids.numel() > 0:
        fell = env.termination_manager.terminated[env_ids]
        rc = env.termination_manager.get_term("cs_self_contact")[env_ids]
        sums, use = episode_sums(tw.ex_err[env_ids], tw.ex_mag[env_ids], tw.ex_cnt[env_ids], tw.ex_hi[env_ids],
                                 tw.ex_r19[env_ids], tw.ex_x10[env_ids], tw.ex_con[env_ids], tw.att[env_ids], fell, rc,
                                 tw.cls_now[env_ids], tw.att_hard[env_ids])
        sums = sums.tolist()
        kinds = (tw.ex_kind[env_ids] * use[:, tw._col_class].float()).sum(dim=0).tolist()
        col_class = tw._col_class.tolist()
        for k, name in enumerate(CLASSES):
            for j, key in enumerate(EX_KEYS):
                ex[name][key] += sums[k][j]
            for c, v in enumerate(kinds):
                if col_class[c] == k:
                    ex[name]["kind"][c] += v
        ax = tw.ax[env_ids]
        tot = dict(zip(AX, ax.sum(dim=0).tolist()))
        for key in ("werr", "wmag", "xerr", "xmag", "cnt", "pos", "hi", "roll"):
            st["turn"]["sum"][key] += tot["turn_" + key]
        for key in ("err", "cnt", "pos"):
            st["yaw"]["sum"][key] += tot["yaw_" + key]
        for win, col, ago in ((st["turn"], "turn_att", tw.turn_ago), (st["yaw"], "yaw_att", tw.yaw_ago)):
            eps, falls, rcs = side_exam_counts(ax[:, AX.index(col)] > 0, fell, rc, ago[env_ids])
            win["sum"]["eps"] += eps                         # an attempt from its first command step
            win["sum"]["falls"] += falls
            win["sum"]["rc"] += rcs
        pay = ax[:, AX.index("pay_att")] > 0
        ps = st["ptier"]["sum"]
        ps["err"] += tot["pay_err"]
        ps["mag"] += tot["pay_mag"]
        ps["eps"] += float(pay.sum())
        ps["falls"] += float((pay & fell).sum())
        ps["rc"] += float((pay & rc).sum())
        ps["up"] += float((ax[:, AX.index("pay_up")] > 0).sum())
        for name, (e, c) in (("low_x", ("lowx_err", "lowx_cnt")), ("lat", ("lat_err", "lat_cnt")),
                             ("yaw", ("yaw_err", "yaw_cnt")), ("stand", ("stand_v", "stand_cnt"))):
            st["mon"][name]["err"] += tot[e]
            st["mon"][name]["cnt"] += tot[c]
    for name, thr in MONITORS.items():
        monitor_judge(st["mon"][name], thr)
    # when an exam moves its quantity, the evidence still being collected under the old value is thrown away
    if turn_judge(st["turn"], step):
        tw.clear_ax("turn_")
    if yaw_judge(st["yaw"], step):                          # the yaw cap also bounds the turn exam's yaw limit
        tw.clear_ax("yaw_")
        tw.clear_ax("turn_")
        reset_window(st["turn"])
        st["mon"]["yaw"].update(err=0.0, cnt=0.0)
    if tier_judge(st["ptier"], step, tier_allowed(stage_cap(env))):
        tw.clear_ax("pay_")
        reset_exam(st["exams"]["payload"])                  # the payload speed exam now examines other loads
        tw.clear_class(PAYLOAD)
    num_rows = int(env.scene.terrain.max_terrain_level)
    hold = st["hold"] = speed_holds(st, num_rows)
    col_class = tw._col_class.tolist()
    for k, name in enumerate(CLASSES):
        ceiling = X_MAX if name == "flat" else min(ex["flat"]["cap"], X_MAX)
        hazard = name in ("random_rough", "obstacles")
        kinds = tuple(c for c, cl in enumerate(col_class) if cl == k) if hazard else ()
        moved = exam_judge(ex[name], FLAT_GATE if name == "flat" else HAZ_GATE, step, ceiling, bool(hold[name]),
                           kinds, hazard and ex[name]["cap"] >= ROW19_FROM - 1e-6,
                           name == "payload" and payload_tier(env) >= 3)
        if name != "flat" and ex[name]["cap"] > ex["flat"]["cap"]:            # the flat cap came down below it
            ex[name]["cap"], moved = ex["flat"]["cap"], -1
            reset_exam(ex[name], step)
        if moved:
            tw.clear_class(k)
            if name == "flat":                              # the turn exam's high-speed share is defined by the flat cap
                reset_window(st["turn"])
                tw.clear_ax("turn_")
    cap = ex["flat"]["cap"]
    st["peak"] = max(st["peak"], cap)
    yaw_cap = st["yaw"]["cap"]
    tw.cfg.ranges.lin_vel_x = (-min(X_REVERSE, cap), cap)
    tw.cfg.ranges.ang_vel_z = (-yaw_cap, yaw_cap)
    tw.cfg.dash_frac_by_terrain = {**{k: DASH_HAZARD_FRAC for k in HAZARD_TILES}, "flat": dash_frac_flat(cap)}
    sc = stage_cap(env)
    flat_m = ex["flat"]["m"]
    failing = bool(flat_m) and (flat_m["rel"] > FLAT_GATE["d_err"] or flat_m["fall"] > FLAT_GATE["d_fall"])
    _set_stage(env, sc, failing)
    plan = payload_plan(sc, payload_tier(env))
    out = {"stage": stage_of(sc), "push_scale": env._cs_push_scale, "dr_scale": env._cs_dr,
           "spacing_mult": spacing_mult(sc), "x_sigma_min": tracking_relief(sc)[0],
           "progress_weight": tracking_relief(sc)[1],
           "payload_frac": plan["exact"] + plan["uniform"], "payload_tier": payload_tier(env),
           "free_frac": free_frac(cap), "yaw_cap": yaw_cap, "a_lat": st["turn"]["a_lat"],
           "yaw_exam/windows": st["yaw"]["closed"], "turn_exam/windows": st["turn"]["closed"],
           "payload_tier_exam/windows": st["ptier"]["closed"]}
    out.update({f"yaw_exam/{k}": v for k, v in st["yaw"]["m"].items()})
    out.update({f"turn_exam/{k}": v for k, v in st["turn"]["m"].items()})
    out.update({f"payload_tier_exam/{k}": v for k, v in st["ptier"]["m"].items()})
    for name in MONITORS:
        out[f"monitor_mae/{name}"] = st["mon"][name]["mae"]
        out[f"monitor_regressed/{name}"] = float(st["mon"][name]["worse"] >= EXAM_WINDOWS)
    for name in CLASSES:
        e = ex[name]
        out.update({f"cap/{name}": e["cap"], f"window_steps/{name}": e["cnt"], f"window_attempts/{name}": e["eps"],
                    f"windows/{name}": e["closed"],
                    f"hold/{name}": HOLD_CODES.get(hold[name], 4)})        # 4 = a regressed competency
        out.update({f"exam_{k}/{name}": v for k, v in e["m"].items()})
    return {k: torch.tensor(float(v)) for k, v in out.items() if not math.isnan(float(v))}   # a NaN poisons the log mean


def cs_terrain_levels(env, env_ids, promote_ratio: float = 0.9, demote_ratio: float = 0.4, min_lacking_m: float = 4.0):
    """Rows by the local-row exam; flat robots copy the row of a random hazard robot. The mean row and the coverage
    of each hazard class are kept in the curriculum state: the speed exams read them."""
    terrain = env.scene.terrain
    tw = _tw(env)
    types = terrain.terrain_types
    hazard = types[env_ids] != tw.flat_col
    pos = env.scene["robot"].data.root_link_pos_w[env_ids, :2]
    along = ((pos - tw.spawn_xy[env_ids]) * tw.spawn_dir[env_ids]).sum(dim=1)
    fell = env.termination_manager.terminated[env_ids]
    exam = tw.row_exam[env_ids] & hazard
    top = int(terrain.max_terrain_level) - 1
    move_up, move_down = row_verdict(exam, tw.row_done[env_ids], tw.row_valid[env_ids], tw.row_ratio[env_ids],
                                     tw.row_clean[env_ids] & (tw.contact_steps[env_ids] == 0), fell,
                                     env.termination_manager.get_term("out_of_bounds")[env_ids],
                                     tw.row_exp[env_ids] - along >= min_lacking_m, terrain.terrain_levels[env_ids], top,
                                     promote_ratio, demote_ratio)
    if env.common_step_counter == 0:
        move_up = torch.zeros_like(move_up)
        move_down = torch.zeros_like(move_down)
    terrain.update_env_origins(env_ids, move_up, move_down)
    flat_ids = env_ids[~hazard]
    donors = (types != tw.flat_col).nonzero(as_tuple=False).flatten()
    if flat_ids.numel() and donors.numel():
        src = donors[torch.randint(donors.numel(), (flat_ids.numel(),), device=donors.device)]
        terrain.terrain_levels[flat_ids] = terrain.terrain_levels[src]
        terrain.env_origins[flat_ids] = terrain.terrain_origins[terrain.terrain_levels[flat_ids], types[flat_ids]]
    levels = terrain.terrain_levels.float()
    n_exam = max(int(exam.sum()), 1)
    done = tw.row_done[env_ids] & exam
    out = {"mean": levels.mean(), "max": levels.max(), "promoted_frac": move_up.float().sum() / n_exam,
           "demoted_frac": move_down.float().sum() / n_exam,
           "exam_frac": exam.float().mean() if env_ids.numel() else torch.tensor(0.0)}
    if bool(done.any()):
        out["exam_ratio"] = tw.row_ratio[env_ids][done].mean()
        out["exam_valid_exit"] = tw.row_valid[env_ids][done].float().mean()
        out["exam_exit_s"] = tw.exit_t[env_ids][done].mean()
    st = cs_state(env)
    rows, cover = st["rows"], st["cover"]
    num_rows = int(terrain.max_terrain_level)
    env_cls = tw._col_class[types.long()]
    for k, name in ((ROUGH, "random_rough"), (OBSTACLES, "obstacles")):
        mc = env_cls == k
        if not bool(mc.any()):
            continue
        need = row_req(next_cap(st["exams"][name]["cap"]), num_rows)
        rows[name] = float(levels[mc].mean())
        cover[name] = float((levels[mc] >= need - ROW_COVER_BACK).float().mean())
        out[f"class_row_mean/{name}"] = torch.tensor(rows[name])
        out[f"class_row_required/{name}"] = torch.tensor(float(need - ROW_SLACK))
        out[f"class_row_cover/{name}"] = torch.tensor(cover[name])
    for i, name in enumerate(terrain.cfg.terrain_generator.sub_terrains.keys()):
        m = types[env_ids] == i
        if bool(m.any()):
            out[f"fall_frac/{name}"] = fell[m].float().mean()
        mc = types == i
        if bool(mc.any()) and name != "flat":
            lv = levels[mc]
            out[f"row_mean/{name}"] = lv.mean()
            out[f"row_p10/{name}"] = torch.quantile(lv, 0.10)
            out[f"row_median/{name}"] = torch.quantile(lv, 0.50)
            out[f"row_p90/{name}"] = torch.quantile(lv, 0.90)
            out[f"row19_share/{name}"] = (lv >= num_rows - 1).float().mean()
    return out


def cs_stats(env, env_ids):
    """Training-side gait statistics since the last call (means over the steps the probe counted)."""
    acc = getattr(env, "_cs_acc", None)
    if acc is None:
        return {}
    a = {k: float(v) for k, v in acc.items()}
    for v in acc.values():
        v.zero_()

    def mean(key, n):
        return a[key] / a[n] if a[n] > 0 else float("nan")

    out = {"dash_vx": mean("dash_vx", "dash_n"), "dash_cmd": mean("dash_cmd", "dash_n"),
           "flight_frac": mean("fly", "dash_n"), "stand_height": mean("stand_h", "standf_n"),
           "stand_abs_vx": mean("stand_v", "stand_n"), "track_front_mm": 1000 * mean("track_f", "loco_n"),
           "track_rear_mm": 1000 * mean("track_r", "loco_n"), "fore_aft_mm": 1000 * mean("fa", "loco_n"),
           "gap_mean_mm": 1000 * mean("gap", "loco_n"), "ground_contact_step_frac": mean("con", "steps"),
           "robot_contact_step_frac": mean("robot_con", "steps"),
           "launch_dip_deg": mean("dip", "launch_n"), "landing_force_n": mean("land_f", "land_n"),
           "relax_gate_fast_cmd": mean("gate", "fast_n"), "free_frac": mean("free_n", "steps"),
           "extreme_frac": mean("extreme_n", "steps"), "stacked_frac": mean("stacked_n", "steps"),
           "row_exam_frac": mean("exam_n", "steps"), "loaded_frac": mean("loaded_n", "steps"),
           "hold_frac": mean("hold_n", "steps"), "stand_frac": mean("stand_n", "steps"),
           "stand_bc_frac": mean("bc_n", "steps"), "turn_occupancy": mean("turn_n", "flat_n"),
           "overspeed": mean("over", "fwd_n"), "wheel_cmd_rad_s": mean("wh_cmd", "wh_n"),
           "wheel_vel_rad_s": mean("wh_vel", "wh_n"), "wheel_torque_nm": mean("wh_tau", "wh_n"),
           "wheel_saturated_frac": mean("wh_sat", "wh_n")}
    out["gap_min_mm"] = 1000 * float(env._cs_gap_min) if float(env._cs_gap_min) < 5 else float("nan")
    env._cs_gap_min.fill_(9.0)
    hist = env._cs_fly_hist
    tot = float(hist.sum())
    if tot > 0:
        cdf = torch.cumsum(hist, 0) / tot
        for name, q in (("flight_ms_p50", 0.5), ("flight_ms_p95", 0.95)):
            out[name] = 1000 * FLIGHT_BIN_S * (float((cdf < q).sum()) + 0.5)
        out["flight_ms_max"] = 1000 * FLIGHT_BIN_S * (float(hist.nonzero().max()) + 1.0)
    hist.zero_()
    out.update(_tw(env).transitions.stats())
    tw_ = _tw(env)
    if env._cs_aid_cfg["on"]:
        out["aid_alpha"] = float(env._cs_aid_alpha)
        out["aid_active_frac"] = float((tw_.aid_dq.abs().amax(dim=1) > 1e-6).float().mean())
        out["aid_episode_frac"] = float(tw_.is_aid_ep.float().mean())
    sev, ld = getattr(env, "_xt_sev_at_reset", None), loaded(env)
    if sev is not None and bool(ld.any()):                  # what the loaded robots carry right now (1 = 10 kg)
        out["payload_severity_mean"] = float(sev[ld].mean())
        out["payload_severity_top_frac"] = float((sev[ld] >= TIER_UP[max(payload_tier(env), 1)] - 1e-6).float().mean())
    return {k: torch.tensor(v) for k, v in out.items() if not math.isnan(v)}


# ------------------------------------------------------------------ reset event
def cs_reset(env, env_ids, pose_range, velocity_range):
    """Uniform reset, except: a dash starts heading along its own column (+x from the -x half of the grid, else -x), so
    a straight run stays on the terrain it is examined on; from S3 a share of the flat spawns is a dash from the centre
    line aimed to enter one of the two neighbour columns (bumps and potholes, steps) after one of AIM_RUNS_M."""
    terrain = env.scene.terrain
    gen = env.cfg.scene.terrain.terrain_generator
    tw = _tw(env)
    dev = env.device
    flat = terrain.terrain_types[env_ids] == tw.flat_col
    aimed = flat & (torch.rand(env_ids.shape, device=dev) < aim_frac(stage_cap(env)))
    tw.is_aimed[env_ids] = aimed
    dash = tw.predraw_dash(env_ids, aimed)
    # Row-19 speed evidence: a robot spawned at the centre of a top-row tile is off it again after 12 m, before a fast
    # dash has settled. RUNUP_FRAC of the top-row hazard dashes therefore start one row back, heading into the top
    # row, and cross all 24 m of it at speed (they are not row exams; the robot's row itself is unchanged). Beyond
    # the top row is the flat border: the episode ends there as a time-out, and off-grid steps are no exam evidence.
    top = int(terrain.max_terrain_level) - 1
    runup = (dash & ~flat & (terrain.terrain_levels[env_ids] == top) & (top >= 1)
             & (torch.rand(env_ids.shape, device=dev) < RUNUP_FRAC))
    tw.no_exam[env_ids] = runup
    back = env_ids[runup]
    if back.numel():
        terrain.env_origins[back] = terrain.terrain_origins[top - 1, terrain.terrain_types[back]]
    east = (env.scene.env_origins[env_ids, 0] < 0) | runup
    rest = env_ids[~dash]
    if rest.numel():
        reset_root_state_uniform(env, rest, pose_range, velocity_range)
    j = DASH_YAW_JITTER
    for mask, yaw in ((dash & ~aimed & east, 0.0), (dash & ~aimed & ~east, math.pi)):
        ids = env_ids[mask]
        if ids.numel():
            reset_root_state_uniform(env, ids, dict(pose_range, yaw=(yaw - j, yaw + j)), velocity_range)
    if not aimed.any():
        return
    half_w = 0.5 * float(gen.size[1])
    run = torch.randint(len(AIM_RUNS_M), env_ids.shape, device=dev)
    plus = torch.rand(env_ids.shape, device=dev) < 0.5                    # toward the +y neighbour column, else -y
    for k, run_m in enumerate(AIM_RUNS_M):
        y0 = math.asin(min(half_w / run_m, 1.0))
        for mask, yaw in ((east & plus, y0), (east & ~plus, -y0), (~east & plus, math.pi - y0),
                          (~east & ~plus, math.pi + y0)):
            ids = env_ids[aimed & (run == k) & mask]
            if ids.numel():
                reset_root_state_uniform(env, ids, dict(pose_range, y=(0.0, 0.0), yaw=(yaw, yaw)), velocity_range)


# ------------------------------------------------------------------ config
def expected_rewards(base_weights: dict) -> dict:
    w = {k: v for k, v in base_weights.items() if k not in REMOVED}
    w.update(REWEIGHT)
    w.update(NEW_REWARDS)
    return w


def clean_scratch_env_cfg(play: bool = False):
    cfg = _meas_env_cfg(play, "stab2")
    cfg.observations["actor"].history_length = HISTORY
    gen = cfg.scene.terrain.terrain_generator
    base = gen.sub_terrains
    made = {"flat": base["flat"],
            "random_rough": dataclasses.replace(base["random_rough"], scale_with_difficulty=True),
            "bumps_potholes": HfBumpsPotholesTerrainCfg(height_range=OBSTACLE_HEIGHT),
            "obstacles": dataclasses.replace(base["obstacles"], obstacle_height_range=OBSTACLE_HEIGHT),
            "bars": BoxBarsTerrainCfg(bar_height_range=OBSTACLE_HEIGHT, bar_depth_range=BAR_DEPTH, spacing_range=BAR_GAP),
            "steps": BoxBarsTerrainCfg(bar_height_range=OBSTACLE_HEIGHT, bar_depth_range=STEP_DEPTH,
                                       spacing_range=STEP_GAP)}
    gen.sub_terrains = {n: dataclasses.replace(made[n], proportion=p) for n, p in TILES.items()}
    gen.num_cols = len(TILES)
    if play:
        return cfg
    cfg.scene.terrain.max_init_terrain_level = 0

    tw = cfg.commands["twist"]
    tw = cfg.commands["twist"] = ScratchCommandCfg(**{f.name: getattr(tw, f.name) for f in dataclasses.fields(tw)})
    tw.ranges.lin_vel_x = (-X_REVERSE, X_MIN)
    tw.ranges.lin_vel_y = (-0.5, 0.5)
    tw.ranges.ang_vel_z = (-YAW_MIN, YAW_MIN)
    tw.rel_standing_envs, tw.rel_heading_envs, tw.rel_forward_envs, tw.rel_world_envs = 0.10, 0.30, 0.20, 0.0
    tw.rel_atcap_envs, tw.atcap_band_frac, tw.rel_axis_only_envs = 0.25, 1.0 - EXAM_BAND, 0.15
    tw.rel_lowspeed_envs, tw.lowspeed_range = LOWSPEED_FRAC, LOWSPEED_RANGE
    tw.rel_probe_envs = tw.rel_sprint_envs = 0.0
    tw.sprint_turn_frac, tw.init_velocity_prob = 0.0, 0.0
    tw.rel_dash_envs, tw.dash_cap_band = 0.5, DASH_BAND
    tw.dash_terrains = tuple(TILES)
    tw.dash_frac_by_terrain = {**{k: DASH_HAZARD_FRAC for k in HAZARD_TILES}, "flat": dash_frac_flat(X_MIN)}
    tw.dash_full_target, tw.dash_cruise_frac, tw.dash_profile_probs = False, 0.0, ()
    tw.terrain_target_caps, tw.terrain_speed_caps, tw.terrain_yaw_caps = {}, {}, {}
    tw.turn_accel_budget, tw.straight_above_vx, tw.band_settle_s = 0.0, 3.0, 0.0
    tw.resampling_time_range = (4.5, 4.5)

    cfg.curriculum = {"cs_speed": CurriculumTermCfg(func=cs_speed),
                      "cs_terrain_levels": CurriculumTermCfg(func=cs_terrain_levels),
                      "cs_stats": CurriculumTermCfg(func=cs_stats)}

    ev = cfg.events
    assert set(ev) == set(EVENT_ORDER), sorted(ev)
    ev["reset_base"].func = cs_reset
    ev["reset_base"].params = {k: ev["reset_base"].params[k] for k in ("pose_range", "velocity_range")}
    f = INERTIA_FULL
    ev["base_inertia"].params = {"asset_cfg": ev["base_inertia"].params["asset_cfg"], "zero_frac": f["zero_frac"],
                                 "alpha_range": (0.0, 0.0), "t1_range": (0.0, 0.0), "t2_range": (0.0, 0.0),
                                 "t3_range": (0.0, 0.0), "corner_frac": 0.0}
    m = MOTOR_FULL
    ev["leg_motor_law"].params = {"measured_frac": 1.0, "exact_frac": m["exact_frac"], "offset_nm": 0.0,
                                  "brake_range": (1.0, 1.0), "derate_frac": m["derate_frac"],
                                  "derate_kp": m["derate_kp"], "derate_margin": m["derate_margin"]}
    trunk = ev["payload_full_cases"].params["asset_cfg"]
    ev["payload_full_cases"].params = {"frac": 0.0, "mass_kg": 10.0, "asset_cfg": trunk,
                                       "severity_attr": "_cs_sev_exact"}
    ev["payload_ps_uniform"].params = {"frac": 0.0, "mass_range": (10.0, 10.0), "asset_cfg": trunk,
                                       "severity_attr": "_cs_sev_uniform"}
    push = ev["push_force"]
    assert push.func is horizontal_push_impulse, push.func
    push.func = StagedPush
    push.params = {"asset_cfg": push.params["asset_cfg"], "force_magnitude": (0.0, 0.0), "duration_s": PUSH_S,
                   "cooldown_s": PUSH_COOLDOWN, "exclude_attr": "_cs_no_push"}
    ev["yaw_moment"].params = {**ev["yaw_moment"].params, "exclude_attr": "_cs_no_yaw"}
    cfg.events = {k: ev[k] for k in EVENT_ORDER}

    cfg.terminations["cs_probe"] = TerminationTermCfg(func=cs_probe)
    cfg.terminations["cs_self_contact"] = TerminationTermCfg(func=cs_self_contact)
    cfg.terminations["cs_exam_exit"] = TerminationTermCfg(func=cs_exam_exit, time_out=True)

    R = cfg.rewards
    for name in REMOVED:
        R.pop(name)
    for name, w in REWEIGHT.items():
        R[name].weight = w
    for name, term in R.items():
        if "loaded_vx_slack" in term.params:
            term.params = {**term.params, "loaded_vx_slack": 0.0}
        # every reward reads the command the actor observes ("twist"), not the lineage's target term
        term.params = {k: ("twist" if k in ("command_name", "_cmd") and v == "twist_target" else v)
                       for k, v in term.params.items()}
        if term.func is base_rewards.speed_relaxed:
            if name in UNRELAXED:
                p = dict(term.params)
                term.func = _inner_fn(p.pop("_inner"))
                term.params = {k: v for k, v in p.items() if not k.startswith("_")}
            else:
                term.func = cs_energy if name == "energy_eff" else cs_speed_relaxed
    for name, params in KERNELS.items():
        R[name].params = {**R[name].params, **params}
    R["track_lin_vel_x_lin"].func = cs_track_x_lin
    R["track_lin_vel_x_lin"].params = {}
    # Zero-command motion: the lineage adds the squared wheel speeds without a bound, which is -40 per second with the
    # wheels at 45 rad/s just after a stop command from speed (the whole tracking reward is about +6). Bounded at
    # NO_CMD_WHEEL_MAX it still pins a creeping wheel to zero (the job it has) and costs at most 0.5 per second while
    # the robot brakes; stopping the body is the business of the base-motion part and the tracking terms (review C8).
    R["no_command_motion"].params = {**R["no_command_motion"].params, "max_wheel_vel": NO_CMD_WHEEL_MAX}
    if AID_ON:                                              # Round 58 experiment, off unless XT_CS_AID=1
        for leg in AID_LEGS:
            a = cfg.actions[f"Pos_{leg}"]
            cfg.actions[f"Pos_{leg}"] = AidedJointPositionActionCfg(
                **{f.name: getattr(a, f.name) for f in dataclasses.fields(a)}, aid_leg=leg)
    if YAW_BOOST != 1.0:                                    # Round 56 experiment, off unless XT_CS_YAW_BOOST is set
        yl = R["track_ang_vel_z_lin"]
        yl.params = {**yl.params, "_inner": f"{yl.func.__module__}.{yl.func.__qualname__}", "_boost": YAW_BOOST}
        yl.func = cs_yaw_boosted
    wb = R["wheel_brake"]                                   # braking slip: not during a commanded slow-down
    wb.params = {**wb.params, "_outer": f"{wb.func.__module__}.{wb.func.__qualname__}"}
    wb.func = cs_unless_braking
    R["directional_progress"].params = {**R["directional_progress"].params, "max_progress_rate": X_MAX,
                                        "cmd_cap_factor": 1.0}
    R["a16b_wheel_margin"] = RewardTermCfg(func=_a16b_wheel_margin, weight=-W_MARGIN)
    R["cs_stand_height"] = RewardTermCfg(func=cs_stand_height, weight=-W_STAND_H)
    R["cs_stand_pose"] = RewardTermCfg(func=cs_stand_pose, weight=-W_STAND_POSE)
    R["cs_dip"] = RewardTermCfg(func=cs_dip, weight=-W_DIP)
    R["cs_fore_aft"] = RewardTermCfg(func=cs_fore_aft, weight=-W_FORE_AFT)
    R["cs_min_gap"] = RewardTermCfg(func=cs_min_gap, weight=-W_MIN_GAP)
    R["cs_track"] = RewardTermCfg(func=cs_track, weight=-W_TRACK)
    R["cs_joint_pos"] = RewardTermCfg(func=cs_joint_pos, weight=-W_JOINT_POS)
    apply_reward_schedule(R, X_MIN)                         # the stage-1 values from the first step
    return cfg


def clean_scratch_runner_cfg():
    cfg = _runner("cleanscratch1")
    cfg.max_iterations, cfg.save_interval, cfg.num_steps_per_env, cfg.seed = MAX_ITERATIONS, 50, 48, 42
    cfg.actor.distribution_cfg = {**cfg.actor.distribution_cfg, "init_std": 1.0, "std_range": (0.05, 1.0)}
    a = cfg.algorithm
    a.learning_rate, a.schedule, a.desired_kl, a.max_learning_rate = 1e-3, "adaptive", 0.01, None
    a.entropy_coef, a.clip_param, a.gamma, a.lam = 0.005, 0.2, 0.99, 0.95
    a.num_learning_epochs, a.num_mini_batches, a.max_grad_norm = 5, 8, 1.0
    a.estimator_learning_rate, a.estimator_before_ppo = 1e-3, False
    a.actor_freeze_updates, a.live_learning_epochs = 0, None
    a.anchor_lambda, a.anchor_lambda_end, a.anchor_mask_key, a.anchor_action_weights = 0.0, 0.0, None, None
    a.anchor2_mask_key, a.anchor2_cat_key, a.anchor_ref_path, a.risk_mask_key = None, None, None, None
    a.launch_bc_weight_key, a.launch_bc_teacher = None, None
    a.stand_bc_mask_key, a.stand_bc_learning_rate, a.stand_bc_lambda = "stand_mask", 1e-4, 1.0
    a.stand_bc_min_samples, a.stand_bc_epochs = 64, 1
    # Round 53: wheel feed-forward from the first update (Yang et al., arXiv 2601.10723, Eq. 3): the wheel outputs are
    # residuals on the skid-steer speed of the command. Two pilots learned to stand: the first metres of driving are
    # too small a reward change for PPO to find when the network has to discover the wheels from nothing.
    cfg.actor.wheel_ff = {"half_track": 0.1976, "radius": 0.086, "scale": 5.0, "ramp_updates": 1}
    return cfg
