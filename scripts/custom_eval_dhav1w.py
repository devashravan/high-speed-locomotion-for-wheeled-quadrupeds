#!/usr/bin/env python3
"""Spec-driven evaluation battery for a DHAV-1W policy (our stand-in for the hidden sim eval).

The organisers' sim evaluation is hidden. This script grades a checkpoint on
every criterion the problem statement names, in plain MuJoCo with the same
deploy.yaml contract as ``sim2sim_mujoco_dhav1w.py`` / ``eval_policy_dhav1w.py``
(it reuses their policy loader, observation builder and actuator model):

  * speed       100 m dash from a standing start (step and ramped stick), a
                forward-speed ladder up to the trained ceiling
  * efficiency  cost of transport, both statement formulas:
                CoT_E = E / (m g d) over the run, CoT_P = P / (m g v) steady
  * tracking    lateral, yaw, slow forward/backward, combined commands, stance
  * control     yaw and lateral commands AT high forward speed, slalom, hard stop
  * push        250 N for 0.1 s, body-lateral, standing / cruising / top speed /
                turning, both sides
  * payload     10 kg with the COM shifted +-7 cm in x/y and +14 cm in z, plus a
                15 kg stress case
  * terrain     blind runs over 6 / 10 cm bumps, 5-10 cm steps and bricks, at
                cruise and top speed, with and without payload
  * sim2real    wheel friction 0.4 / 1.2, observation noise (deploy.yaml's own
                noise model), 20-40 ms action latency, 85 % motor strength
  * safety      70 deg roll/pitch at ANY physics step ends the run (hardware
                rule); trunk-ground contact and self-collision are tracked in
                every scenario

Every scenario is scored 0..1, categories are averaged and weighted into a
0..100 total, and a pre-deployment "safety gate" passes only if no gate
scenario falls. The weights are OUR reading of the statement's priorities,
not the organisers' formula -- use the score to compare checkpoints, not to
predict the leaderboard.

    python scripts/custom_eval_dhav1w.py -p runs/p2_run5/model_3500.pt
    python scripts/custom_eval_dhav1w.py -p ... --suite quick --jobs 4
    python scripts/custom_eval_dhav1w.py -p ... --only dash_100m_step push_cruise_left
    python scripts/custom_eval_dhav1w.py -p ... --only turn_at_speed --viewer
    python scripts/custom_eval_dhav1w.py --list

Output (``analysis/custom_eval/<run>_<ckpt>/`` or ``--out``): ``report.html``
(score card, safety gate, per-scenario table, plots), ``report.md``,
``results.json``, ``scenarios.csv`` and ``traces/<scenario>.npz``.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import csv
import html
import io
import json
import math
import os
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

# --------------------------------------------------------------------------- #
# Problem-statement constants.
# --------------------------------------------------------------------------- #
FALL_DEG = 70.0          # hardware safety trips at 70 deg roll or pitch
PUSH_FORCE_N = 250.0     # lateral push magnitude
PUSH_DUR_S = 0.1         # ... and duration
PAYLOAD_KG = 10.0        # minimum payload to carry
COM_XY = 0.07            # payload COM band, +-7 cm in x and y
COM_Z = 0.14             # ... and +14 cm in z
WB_PAYLOAD_KG = 15.0     # whole-robot COM-shift scenarios: middle of the 10-20 kg band
DASH_M = 100.0           # the hardware run
G = 9.81

# Category weights (sum 100). Speed leads because the statement calls forward
# speed "the main criteria"; the rest follow its list of expectations.
CATEGORY_WEIGHTS = {
    "speed": 25.0,
    "stability": 12.0,       # survival over every scored scenario
    "control": 10.0,
    "terrain": 10.0,
    "efficiency": 11.0,
    "tracking": 8.0,
    "payload": 8.0,
    "push": 7.0,
    "sim2real": 5.0,
    "self_collision": 4.0,
}
CATEGORY_LABELS = {
    "speed": "Forward speed",
    "stability": "Stability (no falls)",
    "control": "Controllability at speed",
    "terrain": "Uneven terrain / obstacles",
    "efficiency": "Cost of transport",
    "tracking": "Low-speed tracking",
    "payload": "Payload + COM shift",
    "push": "Push recovery (250 N, 0.1 s)",
    "sim2real": "Sim-to-real robustness",
    "self_collision": "No self-collision",
}

# CoT score: 1 at or below COT_GOOD, 0 at or above COT_BAD (mechanical CoT).
COT_GOOD, COT_BAD = 0.10, 0.50

# Terrain courses: a strip in +x starting at COURSE_X0, COURSE_W wide.
COURSE_X0 = 3.0
COURSE_W = 6.0
# Share of the course traversal that must stay inside the strip for full marks.
COURSE_STAY = 0.9

# Heading hold for the dash: wz = -HOLD_K * yaw error, clipped to +-HOLD_MAX.
HOLD_K = 1.5
HOLD_MAX = 0.5


# --------------------------------------------------------------------------- #
# Scenario definition.
# --------------------------------------------------------------------------- #
@dataclass
class Scenario:
    name: str
    category: str
    desc: str
    scene: str = "flat"
    duration: float = 10.0
    # Piecewise-constant command: (t_start, vx, vy, wz), body frame.
    segments: list = field(default_factory=lambda: [(0.0, 0.0, 0.0, 0.0)])
    ramp_s: float = 0.0              # linear ramp into every segment (stick travel)
    payload: tuple | None = None     # (kg, com_x, com_y, com_z), base frame
    # (kg, dx, dy, dz): payload placed so the WHOLE robot's COM moves by
    # (dx, dy, dz) [m, base frame] from its default-pose position; overrides
    # ``payload`` (see whole_body_payload)
    payload_shift: tuple | None = None
    friction: float | None = None    # wheel sliding friction (MJCF: 0.8)
    # (t_start, force_N, (dir_x, dir_y) in the heading frame, duration_s)
    pushes: list = field(default_factory=list)
    obs_noise: bool = False
    latency_ticks: int = 0           # policy ticks between inference and actuation
    motor_scale: float = 1.0         # applied-torque multiplier (motor strength)
    stop_distance: float | None = None
    # Add a yaw correction toward the spawn heading (+x), the way the RC driver
    # keeps the robot in its lane on the hardware dash.
    heading_hold: bool = False
    grade: str = "tracking"          # how the scenario is scored, see _grade
    gate: bool = False               # part of the pre-deployment safety gate
    scored: bool = True              # False = exploratory, reported only
    seed: int = 0


def cmd_at(sc: Scenario, t: float) -> np.ndarray:
    """Command at time ``t``: the active segment, ramped from the previous one."""
    segs = sc.segments
    i = 0
    for k, s in enumerate(segs):
        if t >= s[0]:
            i = k
        else:
            break
    cur = np.asarray(segs[i][1:], dtype=np.float32)
    if sc.ramp_s <= 0.0:
        return cur
    prev = (np.asarray(segs[i - 1][1:], dtype=np.float32) if i > 0
            else np.zeros(3, dtype=np.float32))
    a = float(np.clip((t - segs[i][0]) / sc.ramp_s, 0.0, 1.0))
    return prev + a * (cur - prev)


def build_scenarios(vmax: float, vymax: float, wzmax: float) -> list[Scenario]:
    """The full battery, sized to the policy's trained command ceiling."""
    v_cruise = round(0.6 * vmax, 2)
    v_fast = round(0.8 * vmax, 2)
    dash_t = max(20.0, DASH_M / max(vmax, 0.5) * 1.8 + 8.0)
    payload_c = (PAYLOAD_KG, 0.0, 0.0, COM_Z)
    side = lambda s: (0.0, 1.0) if s > 0 else (0.0, -1.0)  # noqa: E731

    S: list[Scenario] = []

    # ---- speed -------------------------------------------------------------
    S.append(Scenario("dash_100m_step", "speed",
                      f"100 m dash, full stick ({vmax:g} m/s) from standing at t=0",
                      duration=dash_t, segments=[(0.0, vmax, 0.0, 0.0)],
                      stop_distance=DASH_M, heading_hold=True, grade="dash", gate=True))
    S.append(Scenario("dash_100m_ramp", "speed",
                      f"100 m dash, stick ramped to {vmax:g} m/s over 2 s",
                      duration=dash_t, segments=[(0.0, vmax, 0.0, 0.0)], ramp_s=2.0,
                      stop_distance=DASH_M, heading_hold=True, grade="dash", gate=True))
    ladder = sorted({float(v) for v in np.arange(1.0, vmax + 1e-6, 1.0)} | {vmax})
    S.append(Scenario("speed_ladder", "speed",
                      "forward command stepped " + ", ".join(f"{v:g}" for v in ladder)
                      + " m/s, 6 s each",
                      duration=6.0 * len(ladder),
                      segments=[(6.0 * k, v, 0.0, 0.0) for k, v in enumerate(ladder)],
                      grade="ladder", gate=True))

    # ---- efficiency --------------------------------------------------------
    S.append(Scenario("cruise_1p5", "efficiency", "steady 1.5 m/s on flat, CoT",
                      duration=15.0, segments=[(0.0, 1.5, 0.0, 0.0)], grade="cot",
                      gate=True))
    S.append(Scenario("cruise_fast", "efficiency", f"steady {v_fast:g} m/s on flat, CoT",
                      duration=15.0, segments=[(0.0, v_fast, 0.0, 0.0)], grade="cot",
                      gate=True))

    # ---- low-speed tracking ------------------------------------------------
    S.append(Scenario("lateral", "tracking", f"vy = +{vymax:g}, -{vymax:g}, 0 (5 s each)",
                      duration=15.0,
                      segments=[(0.0, 0.0, vymax, 0.0), (5.0, 0.0, -vymax, 0.0),
                                (10.0, 0.0, 0.0, 0.0)], gate=True))
    S.append(Scenario("yaw_in_place", "tracking", f"wz = +{wzmax:g}, -{wzmax:g}, 0 (5 s each)",
                      duration=15.0,
                      segments=[(0.0, 0.0, 0.0, wzmax), (5.0, 0.0, 0.0, -wzmax),
                                (10.0, 0.0, 0.0, 0.0)], gate=True))
    S.append(Scenario("slow_fwd_back", "tracking", "vx = 0.5, 1.0, -0.5, 0 (5 s each)",
                      duration=20.0,
                      segments=[(0.0, 0.5, 0.0, 0.0), (5.0, 1.0, 0.0, 0.0),
                                (10.0, -0.5, 0.0, 0.0), (15.0, 0.0, 0.0, 0.0)], gate=True))
    S.append(Scenario("combined", "tracking",
                      f"vx 1.0 + vy {0.6 * vymax:.2f} + wz {0.5 * wzmax:.2f}, then mirrored",
                      duration=12.0,
                      segments=[(0.0, 1.0, 0.6 * vymax, 0.5 * wzmax),
                                (6.0, 1.0, -0.6 * vymax, -0.5 * wzmax)], gate=True))
    S.append(Scenario("stand_still", "tracking", "zero command for 10 s: drift and stance",
                      duration=10.0, grade="stand", gate=True))

    # ---- controllability at speed -----------------------------------------
    S.append(Scenario("turn_at_speed", "control",
                      f"{vmax:g} m/s, then wz +{wzmax:g} (4 s), -{wzmax:g} (4 s), 0",
                      duration=18.0, ramp_s=0.5,
                      segments=[(0.0, vmax, 0.0, 0.0), (6.0, vmax, 0.0, wzmax),
                                (10.0, vmax, 0.0, -wzmax), (14.0, vmax, 0.0, 0.0)],
                      gate=True))
    S.append(Scenario("slalom_fast", "control",
                      f"{v_fast:g} m/s with wz alternating +-{wzmax:g} every 2 s",
                      duration=18.0, ramp_s=0.3,
                      segments=[(0.0, v_fast, 0.0, 0.0)]
                      + [(4.0 + 2.0 * k, v_fast, 0.0, wzmax * (1 if k % 2 == 0 else -1))
                         for k in range(7)],
                      gate=True))
    S.append(Scenario("lateral_at_speed", "control",
                      f"{v_fast:g} m/s with vy +-{vymax:g}",
                      duration=16.0, ramp_s=0.3,
                      segments=[(0.0, v_fast, 0.0, 0.0), (5.0, v_fast, vymax, 0.0),
                                (9.0, v_fast, -vymax, 0.0), (13.0, v_fast, 0.0, 0.0)],
                      gate=True))
    S.append(Scenario("hard_stop", "control", f"{vmax:g} m/s for 8 s, then stick to zero",
                      duration=14.0, segments=[(0.0, vmax, 0.0, 0.0), (8.0, 0.0, 0.0, 0.0)],
                      grade="stop", gate=True))

    # ---- push recovery (250 N, 0.1 s, body-lateral) -------------------------
    for sgn, tag in ((1, "left"), (-1, "right")):
        S.append(Scenario(f"push_standing_{tag}", "push", f"standing, 250 N push to the {tag}",
                          duration=8.0, pushes=[(3.0, PUSH_FORCE_N, side(sgn), PUSH_DUR_S)],
                          grade="push", gate=True))
        S.append(Scenario(f"push_cruise_{tag}", "push", f"2.0 m/s, 250 N push to the {tag}",
                          duration=12.0, segments=[(0.0, min(2.0, vmax), 0.0, 0.0)],
                          pushes=[(6.0, PUSH_FORCE_N, side(sgn), PUSH_DUR_S)],
                          grade="push", gate=True))
    S.append(Scenario("push_top_speed", "push", f"{vmax:g} m/s, 250 N left then right",
                      duration=14.0, segments=[(0.0, vmax, 0.0, 0.0)],
                      pushes=[(7.0, PUSH_FORCE_N, side(1), PUSH_DUR_S),
                              (10.5, PUSH_FORCE_N, side(-1), PUSH_DUR_S)],
                      grade="push", gate=True))
    S.append(Scenario("push_turning", "push", f"{v_cruise:g} m/s turning at {0.5 * wzmax:g}, push outward",
                      duration=12.0, segments=[(0.0, v_cruise, 0.0, 0.5 * wzmax)],
                      pushes=[(6.0, PUSH_FORCE_N, side(-1), PUSH_DUR_S)],
                      grade="push", gate=True))
    S.append(Scenario("push_payload_speed", "push", f"10 kg payload, {v_fast:g} m/s, 250 N push",
                      duration=12.0, segments=[(0.0, v_fast, 0.0, 0.0)], payload=payload_c,
                      pushes=[(6.0, PUSH_FORCE_N, side(1), PUSH_DUR_S)],
                      grade="push", gate=True))

    # ---- payload + COM shift -----------------------------------------------
    S.append(Scenario("payload_dash", "payload", "10 kg (COM +14 cm z) 100 m dash",
                      duration=dash_t, segments=[(0.0, vmax, 0.0, 0.0)], payload=payload_c,
                      stop_distance=DASH_M, heading_hold=True, grade="dash", gate=True))
    for cx, cy in ((COM_XY, COM_XY), (COM_XY, -COM_XY), (-COM_XY, COM_XY), (-COM_XY, -COM_XY)):
        tag = f"{'f' if cx > 0 else 'r'}{'l' if cy > 0 else 'r'}"
        S.append(Scenario(f"payload_com_{tag}", "payload",
                          f"10 kg, COM ({cx * 100:+.0f}, {cy * 100:+.0f}, +{COM_Z * 100:.0f}) cm, "
                          f"{v_fast:g} m/s with turns",
                          duration=14.0, ramp_s=0.5, payload=(PAYLOAD_KG, cx, cy, COM_Z),
                          segments=[(0.0, v_fast, 0.0, 0.0), (5.0, v_fast, 0.0, wzmax),
                                    (8.0, v_fast, 0.0, -wzmax), (11.0, v_fast, 0.0, 0.0)],
                          gate=True))
    S.append(Scenario("payload_lateral_yaw", "payload", "10 kg, lateral and yaw in place",
                      duration=12.0, payload=payload_c,
                      segments=[(0.0, 0.0, vymax, 0.0), (4.0, 0.0, -vymax, 0.0),
                                (8.0, 0.0, 0.0, wzmax)], gate=True))
    S.append(Scenario("payload_15kg", "payload", f"15 kg stress case, {v_fast:g} m/s",
                      duration=14.0, payload=(15.0, 0.0, 0.0, COM_Z),
                      segments=[(0.0, v_fast, 0.0, 0.0), (8.0, v_fast, 0.0, 0.5 * wzmax)]))
    # The same band applied to the WHOLE robot's COM (the PS reading of the COM
    # shift): 10 kg at (+7, +7, +14) cm of the base moves the 22.9 kg robot's
    # COM by (3.1, 2.1, 6.9) cm; here the payload sits where the robot's COM
    # moves the full 7 / 7 / 14 cm.
    S.append(Scenario("payload_wb_dash", "payload",
                      f"{WB_PAYLOAD_KG:g} kg, robot COM +{COM_Z * 100:.0f} cm z, 100 m dash",
                      duration=dash_t, segments=[(0.0, vmax, 0.0, 0.0)],
                      payload_shift=(WB_PAYLOAD_KG, 0.0, 0.0, COM_Z),
                      stop_distance=DASH_M, heading_hold=True, grade="dash"))
    for cx, cy in ((COM_XY, COM_XY), (COM_XY, -COM_XY), (-COM_XY, COM_XY), (-COM_XY, -COM_XY)):
        tag = f"{'f' if cx > 0 else 'r'}{'l' if cy > 0 else 'r'}"
        S.append(Scenario(f"payload_wb_com_{tag}", "payload",
                          f"{WB_PAYLOAD_KG:g} kg, robot COM ({cx * 100:+.0f}, {cy * 100:+.0f}, "
                          f"+{COM_Z * 100:.0f}) cm, {v_fast:g} m/s with turns",
                          duration=14.0, ramp_s=0.5, payload_shift=(WB_PAYLOAD_KG, cx, cy, COM_Z),
                          segments=[(0.0, v_fast, 0.0, 0.0), (5.0, v_fast, 0.0, wzmax),
                                    (8.0, v_fast, 0.0, -wzmax), (11.0, v_fast, 0.0, 0.0)]))
    S.append(Scenario("payload_wb_20kg", "payload",
                      f"20 kg, robot COM ({COM_XY * 100:+.0f}, {-COM_XY * 100:+.0f}, +{COM_Z * 100:.0f}) cm, "
                      f"{v_fast:g} m/s",
                      duration=14.0, payload_shift=(20.0, COM_XY, -COM_XY, COM_Z),
                      segments=[(0.0, v_fast, 0.0, 0.0), (8.0, v_fast, 0.0, 0.5 * wzmax)]))

    # ---- terrain (blind) ----------------------------------------------------
    S.append(Scenario("rough6_cruise", "terrain", f"6 cm bumps at {v_cruise:g} m/s", scene="rough6",
                      duration=16.0, segments=[(0.0, v_cruise, 0.0, 0.0)], grade="terrain", gate=True))
    S.append(Scenario("rough10_cruise", "terrain", f"10 cm bumps at {v_cruise:g} m/s", scene="rough10",
                      duration=16.0, segments=[(0.0, v_cruise, 0.0, 0.0)], grade="terrain", gate=True))
    S.append(Scenario("rough10_fast", "terrain", f"10 cm bumps at {vmax:g} m/s", scene="rough10",
                      duration=14.0, segments=[(0.0, vmax, 0.0, 0.0)], grade="terrain"))
    S.append(Scenario("steps_cruise", "terrain", f"5-10 cm steps + bricks at {v_cruise:g} m/s",
                      scene="steps", duration=16.0, segments=[(0.0, v_cruise, 0.0, 0.0)],
                      grade="terrain", gate=True))
    S.append(Scenario("steps_fast", "terrain", f"5-10 cm steps + bricks at {vmax:g} m/s",
                      scene="steps", duration=14.0, segments=[(0.0, vmax, 0.0, 0.0)],
                      grade="terrain"))
    S.append(Scenario("mixed_payload", "terrain", f"bumps + steps, 10 kg payload, {v_cruise:g} m/s",
                      scene="mixed", duration=16.0, segments=[(0.0, v_cruise, 0.0, 0.0)],
                      payload=payload_c, grade="terrain"))
    S.append(Scenario("rough_turning", "terrain", f"8 cm bump field, {v_cruise:g} m/s slalom",
                      scene="rough_field", duration=14.0, ramp_s=0.3,
                      segments=[(0.0, v_cruise, 0.0, 0.0), (3.0, v_cruise, 0.0, wzmax),
                                (6.0, v_cruise, 0.0, -wzmax), (9.0, v_cruise, 0.0, wzmax),
                                (12.0, v_cruise, 0.0, 0.0)]))

    # ---- sim-to-real robustness ---------------------------------------------
    S.append(Scenario("friction_low_dash", "sim2real", "wheel friction 0.4, 100 m dash",
                      duration=dash_t, segments=[(0.0, vmax, 0.0, 0.0)], friction=0.4,
                      stop_distance=DASH_M, heading_hold=True, grade="dash"))
    S.append(Scenario("friction_low_turn", "sim2real", f"wheel friction 0.4, {v_fast:g} m/s turns",
                      duration=14.0, ramp_s=0.5, friction=0.4,
                      segments=[(0.0, v_fast, 0.0, 0.0), (5.0, v_fast, 0.0, wzmax),
                                (9.0, v_fast, 0.0, -wzmax)]))
    S.append(Scenario("friction_high_dash", "sim2real", "wheel friction 1.2, 100 m dash",
                      duration=dash_t, segments=[(0.0, vmax, 0.0, 0.0)], friction=1.2,
                      stop_distance=DASH_M, heading_hold=True, grade="dash"))
    S.append(Scenario("obs_noise", "sim2real", f"deploy.yaml obs noise, {v_fast:g} m/s with turns",
                      duration=14.0, obs_noise=True, ramp_s=0.5, seed=1,
                      segments=[(0.0, v_fast, 0.0, 0.0), (6.0, v_fast, 0.0, wzmax),
                                (10.0, v_fast, 0.0, 0.0)]))
    S.append(Scenario("latency_20ms", "sim2real", f"1-tick (20 ms) action delay, {v_fast:g} m/s turns",
                      duration=14.0, latency_ticks=1, ramp_s=0.5,
                      segments=[(0.0, v_fast, 0.0, 0.0), (6.0, v_fast, 0.0, wzmax),
                                (10.0, v_fast, 0.0, 0.0)]))
    S.append(Scenario("latency_40ms", "sim2real", "2-tick (40 ms) action delay, 2.0 m/s + push",
                      duration=12.0, latency_ticks=2, segments=[(0.0, min(2.0, vmax), 0.0, 0.0)],
                      pushes=[(6.0, PUSH_FORCE_N, side(1), PUSH_DUR_S)]))
    S.append(Scenario("weak_motors", "sim2real", "85 % motor strength, 100 m dash",
                      duration=dash_t, segments=[(0.0, vmax, 0.0, 0.0)], motor_scale=0.85,
                      stop_distance=DASH_M, heading_hold=True, grade="dash"))
    S.append(Scenario("combined_stress", "sim2real",
                      "noise + 20 ms delay + 10 kg + friction 0.6 on 6 cm bumps",
                      scene="rough6", duration=16.0, obs_noise=True, latency_ticks=1,
                      friction=0.6, payload=(PAYLOAD_KG, COM_XY, 0.0, COM_Z), seed=2,
                      segments=[(0.0, v_cruise, 0.0, 0.0)], grade="terrain"))

    # ---- self-collision stress + exploratory -----------------------------------
    rng = np.random.default_rng(7)
    segs = [(0.0, 0.0, 0.0, 0.0)]
    for k in range(1, 20):
        segs.append((k * 1.0, float(rng.uniform(-1.0, vmax)), float(rng.uniform(-vymax, vymax)),
                     float(rng.uniform(-wzmax, wzmax))))
    S.append(Scenario("random_commands", "control",
                      "random full-range command every 1 s (self-collision / stability stress)",
                      duration=20.0, segments=segs, grade="survive", gate=True))
    S.append(Scenario("lateral_beyond", "tracking", "vy 1.0 then -1.0 (beyond trained range)",
                      duration=10.0, segments=[(0.0, 0.0, 1.0, 0.0), (5.0, 0.0, -1.0, 0.0)],
                      scored=False))
    S.append(Scenario("yaw_beyond", "tracking", "wz 2.0 then -2.0 (beyond trained range)",
                      duration=10.0, segments=[(0.0, 0.0, 0.0, 2.0), (5.0, 0.0, 0.0, -2.0)],
                      scored=False))
    return S


QUICK = ["dash_100m_step", "speed_ladder", "cruise_1p5", "lateral", "yaw_in_place",
         "turn_at_speed", "hard_stop", "push_cruise_left", "push_top_speed", "payload_dash",
         "payload_com_fl", "rough10_cruise", "steps_cruise", "friction_low_turn",
         "latency_20ms", "random_commands"]


# --------------------------------------------------------------------------- #
# Scenes.
# --------------------------------------------------------------------------- #
def _bump_geoms(x0, x1, y0, y1, height, seed, prefix, spacing=0.55, radius=0.28,
                clear_r=1.0) -> list[str]:
    """Half-buried spheres (the repo's 'uneven' terrain), on a jittered grid."""
    rng = np.random.default_rng(seed)
    out = []
    nx = int((x1 - x0) / spacing) + 1
    ny = int((y1 - y0) / spacing) + 1
    for i in range(nx):
        for j in range(ny):
            x = x0 + i * spacing + float(rng.uniform(-0.35, 0.35)) * spacing
            y = y0 + j * spacing + float(rng.uniform(-0.35, 0.35)) * spacing
            if x * x + y * y < clear_r * clear_r:
                continue
            h = float(rng.uniform(0.35, 1.0)) * height
            r = radius * float(rng.uniform(0.8, 1.4))
            out.append(f'    <geom name="{prefix}_{len(out)}" type="sphere" size="{r:.3f}"'
                       f' pos="{x:.3f} {y:.3f} {h - r:.4f}" material="stair"'
                       ' contype="1" conaffinity="1"/>')
    return out


def _step_geoms(x0, x1, width, seed) -> list[str]:
    """Full-width steps (up then down) of 5-10 cm, plus scattered bricks."""
    rng = np.random.default_rng(seed)
    heights = (0.05, 0.10, 0.08, 0.10)
    out = []
    x, k = x0 + 2.0, 0
    while x < x1:
        h = heights[k % len(heights)]
        depth = float(rng.uniform(1.0, 2.0))
        out.append(f'    <geom name="step_{k}" type="box" material="stair" contype="1"'
                   f' conaffinity="1" size="{depth / 2:.3f} {width / 2:.3f} {h / 2:.4f}"'
                   f' pos="{x + depth / 2:.3f} 0 {h / 2:.4f}"/>')
        x += depth + float(rng.uniform(3.0, 6.0))
        k += 1
    n_bricks = int((x1 - x0) * width / 10.0)
    for b in range(n_bricks):
        bx = float(rng.uniform(x0 + 1.0, x1))
        by = float(rng.uniform(-width / 2, width / 2))
        h = float(rng.uniform(0.04, 0.10))
        sx, sy = float(rng.uniform(0.10, 0.20)), float(rng.uniform(0.10, 0.20))
        yaw = float(rng.uniform(0, 180))
        out.append(f'    <geom name="brick_{b}" type="box" material="stair" contype="1"'
                   f' conaffinity="1" size="{sx:.3f} {sy:.3f} {h / 2:.4f}"'
                   f' pos="{bx:.3f} {by:.3f} {h / 2:.4f}" euler="0 0 {yaw:.1f}"/>')
    return out


def scene_xml(key: str, course_len: float) -> str:
    import _scene_builder as sb
    x0, x1 = COURSE_X0, COURSE_X0 + course_len
    hw = COURSE_W / 2.0
    if key == "flat":
        geoms = []
    elif key == "rough6":
        geoms = _bump_geoms(x0, x1, -hw, hw, 0.06, 11, "bump")
    elif key == "rough10":
        geoms = _bump_geoms(x0, x1, -hw, hw, 0.10, 12, "bump")
    elif key == "steps":
        geoms = _step_geoms(x0, x1, COURSE_W, 13)
    elif key == "mixed":
        geoms = (_bump_geoms(x0, x1, -hw, hw, 0.06, 14, "bump")
                 + _step_geoms(x0, x1, COURSE_W, 15))
    elif key == "rough_field":
        geoms = _bump_geoms(-4.0, 26.0, -15.0, 15.0, 0.08, 16, "bump", clear_r=1.2)
    else:
        raise ValueError(f"unknown scene {key!r}")
    return (sb._scene_header(f"dhav1w_ceval_{key}")
            + "  <worldbody>\n" + sb._SCENE_LIGHT + sb._FLOOR_GEOM
            + ("\n".join(geoms) + "\n" if geoms else "")
            + "  </worldbody>\n</mujoco>\n")


def course_bounds(key: str, course_len: float):
    """(x0, x1, y0, y1) of a scene's feature area, None for flat."""
    if key == "flat":
        return None
    if key == "rough_field":
        return (-4.0, 26.0, -15.0, 15.0)
    return (COURSE_X0, COURSE_X0 + course_len, -COURSE_W / 2, COURSE_W / 2)


# --------------------------------------------------------------------------- #
# deploy.yaml (resolved here too so the parent needs no MuJoCo to plan a run).
# --------------------------------------------------------------------------- #
def resolve_deploy(policy: Path, override: str | None) -> Path:
    if override:
        p = Path(override)
        if not p.exists():
            raise SystemExit(f"--deploy-cfg {p} does not exist")
        return p.resolve()
    for p in (policy.parent / "deploy.yaml", policy.parent / "params" / "deploy.yaml",
              policy.parent.parent / "params" / "deploy.yaml"):
        if p.exists():
            return p.resolve()
    raise SystemExit(
        f"no deploy.yaml next to {policy} (looked in ./, params/, ../params/). Without it "
        "the policy input layout silently falls back to a legacy order -- pass --deploy-cfg.")


def stage_policy(policy: Path, deploy: Path) -> Path:
    """Return a checkpoint path whose run dir has params/agent.yaml.

    The policy loader reads the actor activation from ``params/agent.yaml``
    next to (or one level above) the checkpoint and silently assumes elu when
    it is missing. A submission folder keeps agent.yaml beside the .pt, so
    copy it into a temporary run layout the loader understands.
    """
    if any((d / "params" / "agent.yaml").exists() for d in (policy.parent, policy.parent.parent)):
        return policy
    agent = policy.parent / "agent.yaml"
    if not agent.exists():
        print(f"[WARN] no agent.yaml for {policy}: the actor activation will be assumed elu.")
        return policy
    run = Path(tempfile.mkdtemp(prefix="ceval_stage_")) / policy.parent.name
    (run / "params").mkdir(parents=True)
    shutil.copy2(agent, run / "params" / "agent.yaml")
    shutil.copy2(deploy, run / "params" / "deploy.yaml")
    staged = run / policy.name
    shutil.copy2(policy, staged)
    print(f"[eval] staged {policy.name} with its agent.yaml under {run}")
    return staged


def load_yaml(path: Path) -> dict:
    import yaml
    with open(path, encoding="utf-8") as f:
        return yaml.unsafe_load(f) or {}


# --------------------------------------------------------------------------- #
# Worker: one policy runtime per process.
# --------------------------------------------------------------------------- #
_W: dict = {}


def _worker_init(policy: str, deploy: str, quiet: bool) -> None:
    import torch
    torch.set_num_threads(1)
    import eval_policy_dhav1w as ev
    sink = io.StringIO() if quiet else None
    with (contextlib.redirect_stdout(sink) if quiet else contextlib.nullcontext()):
        rt = ev.build_runtime("eval", policy, deploy, legacy=False, cmd_pose=None,
                              height_min=None,
                              actuator_args=SimpleNamespace(actuator_model="auto"))
    _W.update(rt=rt, deploy_cfg=load_yaml(Path(deploy)))


def _noise_model(deploy_cfg: dict) -> dict:
    """{term: (lo, hi, biased)} from deploy.yaml's per-term UniformNoiseCfg."""
    out = {}
    for t in deploy_cfg.get("observations") or []:
        n = t.get("noise") or {}
        if "n_min" in n and "n_max" in n:
            out[t["name"]] = (float(n["n_min"]), float(n["n_max"]),
                              bool((t.get("params") or {}).get("biased", False)))
    return out


def _run_job(job: dict, viewer: bool = False) -> dict:
    t0 = time.perf_counter()
    opened = []

    def open_viewer(model, data):
        import mujoco
        import mujoco.viewer
        import eval_policy_dhav1w as ev
        v = mujoco.viewer.launch_passive(model, data)
        # Follow the base, or a 100 m dash leaves the camera behind.
        ev._setup_viewer_cam(v, model, mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base"))
        opened.append(v)
        return v

    try:
        res = simulate(job["scenario"], job["scene_path"], _W["rt"], _W["deploy_cfg"],
                       job["sim_timestep"], job["course"],
                       viewer_factory=open_viewer if viewer else None)
        res["error"] = None
    except Exception as exc:  # report the failure instead of killing the batch
        import traceback
        res = {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
    finally:
        for v in opened:
            v.close()
    res["name"] = job["scenario"].name
    res["wall_s"] = time.perf_counter() - t0
    return res


def whole_body_payload(scene_path: str, default_joint_pos, kg: float,
                       dx: float, dy: float, dz: float) -> tuple[float, float, float, float]:
    """``(kg, x, y, z)`` payload (base frame) that moves the WHOLE robot's COM by
    ``(dx, dy, dz)`` from where it sits at the default pose:
    ``p = c0 + d (M0 + kg) / kg``, with ``c0`` / ``M0`` the robot's COM (base
    frame) and mass in this scene. Same placement as training's
    ``domain_randomization.whole_body_payload``."""
    import mujoco
    import eval_policy_dhav1w as ev
    from _scene_load import load_model

    model = load_model(scene_path)
    data = mujoco.MjData(model)
    idx = ev.index_model(model)
    mujoco.mj_resetData(model, data)
    qa = idx.floating_base_qadr
    data.qpos[qa:qa + 3] = 0.0
    data.qpos[qa + 3:qa + 7] = (1.0, 0.0, 0.0, 0.0)
    data.qpos[np.asarray(idx.qpos_idx, dtype=int)] = default_joint_pos
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    b = idx.base_id
    c0 = data.xmat[b].reshape(3, 3).T @ (data.subtree_com[b] - data.xpos[b])
    m0 = float(model.body_subtreemass[b])
    p = c0 + np.array([dx, dy, dz], dtype=np.float64) * (m0 + kg) / kg
    return float(kg), float(p[0]), float(p[1]), float(p[2])


def simulate(sc: Scenario, scene_path: str, rt, deploy_cfg: dict,
             sim_timestep: float | None, course, viewer_factory=None) -> dict:
    """Roll one scenario out. Mirrors eval_policy_dhav1w.rollout's policy I/O
    (same obs terms, clips, scales, history layout, action map, PD law and DC
    motor clip) and adds pushes, noise, latency, friction, payload COM, the
    70 deg safety trip and contact bookkeeping."""
    import mujoco
    import torch
    import eval_policy_dhav1w as ev
    import sim2sim_mujoco_dhav1w as drv
    from _contacts import SelfContactProbe
    from _scene_load import load_model

    pk = sc.payload or (0.0, 0.0, 0.0, 0.0)
    if sc.payload_shift is not None:
        pk = whole_body_payload(scene_path, rt.default_joint_pos, *sc.payload_shift)
    model = load_model(scene_path, payload_kg=pk[0], payload_com_z=pk[3],
                       payload_com_x=pk[1], payload_com_y=pk[2])
    if sim_timestep:
        model.opt.timestep = float(sim_timestep)
    wheel_gids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n)
                  for n in drv.FOOT_GEOM_NAMES]
    if sc.friction is not None:
        for g in wheel_gids:          # wheel geoms carry priority=1, so theirs wins
            model.geom_friction[g, 0] = float(sc.friction)
    data = mujoco.MjData(model)
    idx = ev.index_model(model)
    mass = idx.mass

    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(model.ngeom)]
    body_of = np.asarray(model.geom_bodyid)
    is_world = body_of == 0
    is_wheel = np.zeros(model.ngeom, dtype=bool)
    is_wheel[wheel_gids] = True
    is_trunk = np.array([n.startswith("trunk") for n in names])
    self_probe = SelfContactProbe(model)

    sim_dt = float(model.opt.timestep)
    decimation = max(1, int(round(rt.policy_dt / sim_dt)))
    # Contacts are still checked every physics step; the ~230-pair clearance
    # query only needs gait-timescale sampling (every 2 policy ticks).
    self_probe._clear_every = 2 * decimation
    tick_dt = decimation * sim_dt
    max_steps = int(sc.duration / sim_dt)
    pos_mask = np.array([k == "position" for k in rt.per_joint_kind], dtype=bool)
    qpos_idx = np.asarray(idx.qpos_idx, dtype=int)
    dof_idx = np.asarray(idx.dof_idx, dtype=int)
    act_idx = np.asarray(idx.act_idx, dtype=int)
    wheel_cols = drv.WHEEL_COLUMN_IDX
    leg_cols = [i for i in range(drv.NUM_JOINTS) if i not in wheel_cols]
    leg_jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, drv.POLICY_JOINT_NAMES[i])
                for i in leg_cols]
    leg_range = np.array([model.jnt_range[j] for j in leg_jids])
    leg_limited = np.array([bool(model.jnt_limited[j]) for j in leg_jids])
    pose_cmd = rt.cmd_pose

    rng = np.random.default_rng(sc.seed)
    noise = _noise_model(deploy_cfg) if sc.obs_noise else {}
    bias = {k: rng.uniform(lo, hi) for k, (lo, hi, b) in noise.items() if b}

    # ---- spawn: standing, default joints, facing +x ------------------------
    mujoco.mj_resetData(model, data)
    qa = idx.floating_base_qadr
    data.qpos[qa + 2] = rt.spawn_z
    data.qpos[qa + 3:qa + 7] = (1.0, 0.0, 0.0, 0.0)
    data.qpos[qpos_idx] = rt.default_joint_pos
    mujoco.mj_forward(model, data)
    start_xy = data.xpos[idx.base_id][:2].copy()
    viewer = viewer_factory(model, data) if viewer_factory is not None else None

    n_hist = rt.num_obs_history // rt.num_one_step_obs
    obs_history = np.zeros(rt.num_obs_history, dtype=np.float32)
    primed = False
    last_action = np.zeros(drv.NUM_JOINTS, dtype=np.float32)
    targets = rt.default_joint_pos.astype(np.float64).copy()
    targets[[i for i, k in enumerate(rt.per_joint_kind) if k == "velocity"]] = 0.0
    pending: list[np.ndarray] = []          # latency queue of target vectors
    ctrl_targets = targets.copy()

    log = {k: [] for k in ("t", "cmd_vx", "cmd_vy", "cmd_wz", "vx", "vy", "wz", "px", "py",
                           "pz", "yaw", "roll", "pitch", "speed", "power", "wheel_speed",
                           "act_rate", "leg_margin", "sat")}
    acc = dict(e_abs=0.0, e_pos=0.0, max_roll=0.0, max_pitch=0.0, fell=False, fell_at=None,
               trunk_contact_at=None, leg_ground_steps=0, self_steps=0, self_fmax=0.0,
               sat_steps=0, steps=0, stopped_at=None, dist=0.0)
    tick_energy = 0.0
    tick_sat = 0
    fall_rad = math.radians(FALL_DEG)
    wall0, sim0 = time.perf_counter(), data.time

    step = 0
    while step < max_steps:
        t = data.time
        if step % decimation == 0:
            q = data.xquat[idx.base_id]
            yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
            cmd = cmd_at(sc, t)
            if sc.heading_hold:
                cmd = cmd.copy()
                cmd[2] += float(np.clip(-HOLD_K * yaw, -HOLD_MAX, HOLD_MAX))
            jpos = data.qpos[qpos_idx].astype(np.float32)
            jvel = data.qvel[dof_idx].astype(np.float32)
            rot = drv._rot_from_quat(data.xquat[idx.base_id])
            proj_grav = (rot.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)
            ang_vel = (rot.T @ data.cvel[idx.base_id][:3]).astype(np.float32)
            lin_vel = drv.root_link_lin_vel_b(data, idx.base_id, rot)
            joint_pos_rel = jpos - rt.default_joint_pos
            joint_pos_rel[wheel_cols] = 0.0
            jvel_obs = jvel[rt.legacy_jvel_perm] if rt.legacy_jvel_perm is not None else jvel

            def term(name, raw, scale=1.0):
                # training obs manager order: func -> noise -> clip -> scale
                raw = np.asarray(raw, dtype=np.float64)
                if name in noise:
                    lo, hi, _ = noise[name]
                    raw = raw + rng.uniform(lo, hi, size=raw.shape) + bias.get(name, 0.0)
                clip = rt.term_clips.get(name)
                if clip is not None:
                    raw = np.clip(raw, clip[0], clip[1])
                return raw * scale

            parts = [term("velocity_commands", cmd),
                     term("base_ang_vel", ang_vel, rt.ang_vel_scale),
                     term("projected_gravity", proj_grav),
                     term("joint_pos_rel", joint_pos_rel),
                     term("joint_vel_rel", jvel_obs, rt.joint_vel_scale),
                     term("last_action", last_action)]
            if rt.has_pose_cmd:
                parts.append(term("pose_commands", pose_cmd))
            cur = np.concatenate(parts).astype(np.float32)
            if not primed and rt.backfill_history:
                obs_history = np.tile(cur, n_hist)
            else:
                obs_history = np.concatenate([cur, obs_history[:rt.num_obs_history - rt.num_one_step_obs]])
            primed = True
            if not rt.is_v2:
                obs_history = np.clip(obs_history, -100.0, 100.0)
            net_in = drv._policy_input(obs_history.astype(np.float32), rt.history_layout,
                                       rt.num_one_step_obs, rt.has_pose_cmd)
            with torch.no_grad():
                x = torch.from_numpy(net_in).unsqueeze(0)
                a = rt.policy.act_inference(x) if rt.kind == "mlp" else rt.policy(x)
                actions = a.squeeze(0).cpu().numpy().astype(np.float32)
            if not np.all(np.isfinite(actions)):
                raise FloatingPointError("policy produced a non-finite action")
            if rt.raw_action_clip is not None:
                actions = np.clip(actions, -rt.raw_action_clip, rt.raw_action_clip)
            act_rate = float(np.mean(np.abs(actions - last_action)))
            last_action = actions.copy()

            new_t = targets.copy()
            for ai in range(drv.NUM_JOINTS):
                j = int(rt.action_to_joint[ai])
                raw_t = (float(rt.default_joint_pos[j]) if rt.per_joint_kind[j] == "position" else 0.0) \
                    + float(actions[ai]) * float(rt.per_joint_scale[j])
                new_t[j] = float(np.clip(raw_t, rt.target_lo[j], rt.target_hi[j]))
            targets = new_t
            pending.append(new_t)
            if len(pending) > sc.latency_ticks:
                ctrl_targets = pending.pop(0)

            # ---- tick log --------------------------------------------------
            xm = data.xmat[idx.base_id]
            if leg_limited.any():
                lp = jpos[leg_cols]
                margin = float(np.min(np.where(leg_limited, np.minimum(lp - leg_range[:, 0],
                                                                        leg_range[:, 1] - lp), np.inf)))
            else:
                margin = float("nan")
            log["t"].append(t)
            log["cmd_vx"].append(float(cmd[0])); log["cmd_vy"].append(float(cmd[1]))
            log["cmd_wz"].append(float(cmd[2]))
            log["vx"].append(float(lin_vel[0])); log["vy"].append(float(lin_vel[1]))
            log["wz"].append(float(ang_vel[2]))
            p = data.xpos[idx.base_id]
            log["px"].append(float(p[0])); log["py"].append(float(p[1])); log["pz"].append(float(p[2]))
            log["yaw"].append(yaw)
            log["roll"].append(math.atan2(xm[7], xm[8]))
            log["pitch"].append(math.asin(max(-1.0, min(1.0, -xm[6]))))
            log["speed"].append(float(math.hypot(lin_vel[0], lin_vel[1])))
            log["power"].append(tick_energy / tick_dt if step else 0.0)
            log["wheel_speed"].append(float(np.mean(np.abs(jvel[wheel_cols]))))
            log["act_rate"].append(act_rate)
            log["leg_margin"].append(margin)
            log["sat"].append(tick_sat / decimation if step else 0.0)
            tick_energy, tick_sat = 0.0, 0

        # ---- physics-rate control ------------------------------------------
        q_s = data.qpos[qpos_idx]
        dq_s = data.qvel[dof_idx]
        tau_des = np.where(pos_mask, rt.kp * (ctrl_targets - q_s) + rt.kd * (-dq_s),
                           rt.kd * (ctrl_targets - dq_s))
        tau, lo, hi = rt.actuator.clip(tau_des, dq_s)
        if np.any((tau_des > hi + 1e-9) | (tau_des < lo - 1e-9)):
            acc["sat_steps"] += 1
            tick_sat += 1
        tau = tau * sc.motor_scale
        data.ctrl[act_idx] = tau

        # ---- pushes (horizontal, in the heading frame) ----------------------
        f = np.zeros(3)
        for (tp, fn, (dx, dy), dur) in sc.pushes:
            if tp <= t < tp + dur:
                q = data.xquat[idx.base_id]
                pyaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
                c, s = math.cos(pyaw), math.sin(pyaw)
                f[0] += fn * (c * dx - s * dy)
                f[1] += fn * (s * dx + c * dy)
        data.xfrc_applied[idx.base_id, :3] = f

        mujoco.mj_step(model, data)
        step += 1
        acc["steps"] += 1

        # ---- energy (mechanical, all 16 joints) -----------------------------
        pw = tau * data.qvel[dof_idx]
        e = float(np.sum(np.abs(pw))) * sim_dt
        acc["e_abs"] += e
        acc["e_pos"] += float(np.sum(np.clip(pw, 0.0, None))) * sim_dt
        tick_energy += e

        # ---- 70 deg hardware safety trip -------------------------------------
        xm = data.xmat[idx.base_id]
        roll = abs(math.atan2(xm[7], xm[8]))
        pitch = abs(math.asin(max(-1.0, min(1.0, -xm[6]))))
        acc["max_roll"] = max(acc["max_roll"], roll)
        acc["max_pitch"] = max(acc["max_pitch"], pitch)
        if roll >= fall_rad or pitch >= fall_rad:
            acc["fell"], acc["fell_at"] = True, float(data.time)
            break

        # ---- contacts: trunk/legs on the ground, self-collision ---------------
        leg_ground = False
        for ci in range(data.ncon):
            con = data.contact[ci]
            g1, g2 = con.geom1, con.geom2
            if is_world[g1] == is_world[g2]:
                continue
            rg = g2 if is_world[g1] else g1
            if is_trunk[rg]:
                if acc["trunk_contact_at"] is None:
                    acc["trunk_contact_at"] = float(data.time)
            elif not is_wheel[rg]:
                leg_ground = True
        acc["leg_ground_steps"] += int(leg_ground)
        n_self, fmax, _ = self_probe.read(model, data)
        if n_self:
            acc["self_steps"] += 1
            acc["self_fmax"] = max(acc["self_fmax"], fmax)

        if sc.stop_distance is not None:
            # Progress down the lane (spawn faces +x), not radial distance: a
            # robot turned sideways must not finish by running along y.
            d = float(data.xpos[idx.base_id][0] - start_xy[0])
            if d >= sc.stop_distance:
                acc["stopped_at"] = float(data.time)
                break

        if viewer is not None and step % decimation == 0:
            if not viewer.is_running():
                break
            viewer.sync()
            lag = wall0 + (data.time - sim0) - time.perf_counter()
            if lag > 0:
                time.sleep(lag)

    acc["dist"] = float(np.linalg.norm(data.xpos[idx.base_id][:2] - start_xy))
    acc["self_min_clearance"] = (None if not math.isfinite(self_probe.min_clearance)
                                 else float(self_probe.min_clearance))
    acc["self_pairs"] = dict(sorted(self_probe.pair_counts.items(), key=lambda kv: -kv[1])[:5])
    arrays = {k: np.asarray(v, dtype=np.float64) for k, v in log.items()}
    metrics = compute_metrics(sc, arrays, acc, mass, tick_dt, course)
    return {"metrics": metrics, "log": arrays, "mass_kg": mass, "sim_dt": sim_dt,
            "decimation": decimation}


# --------------------------------------------------------------------------- #
# Metrics (pure numpy: testable without MuJoCo).
# --------------------------------------------------------------------------- #
def _movavg(x, n):
    if len(x) < n or n <= 1:
        return np.asarray(x, dtype=float)
    return np.convolve(x, np.ones(n) / n, mode="valid")


def segment_windows(sc: Scenario, t_end: float) -> list[tuple[float, float, np.ndarray]]:
    """Steady-state windows: each command segment minus an acceleration allowance."""
    out = []
    segs = sc.segments
    for k, s in enumerate(segs):
        a = s[0]
        b = segs[k + 1][0] if k + 1 < len(segs) else sc.duration
        b = min(b, t_end)
        prev = np.asarray(segs[k - 1][1:]) if k else np.zeros(3)
        cur = np.asarray(s[1:], dtype=float)
        d = np.abs(cur - prev)
        settle = min(5.0, max(1.0, 0.5 + 0.6 * d[0] + 0.5 * d[1] + 0.4 * d[2])) + sc.ramp_s
        # Never let the settle eat more than half a segment, so short turn
        # segments (slalom, 3 s payload turns) are still graded.
        settle = min(settle, 0.5 * (b - a))
        if b - (a + settle) >= 0.8:
            out.append((a + settle, b, cur))
    return out


def _active(cmd) -> bool:
    return math.hypot(cmd[0], cmd[1]) > 0.05 or abs(cmd[2]) > 0.05


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def compute_metrics(sc: Scenario, log: dict, acc: dict, mass: float, tick_dt: float,
                    course) -> dict:
    t = log["t"]
    t_end = float(t[-1]) if len(t) else 0.0
    m = {
        "fell": bool(acc["fell"]),
        "fell_at_s": acc["fell_at"],
        "trunk_contact_at_s": acc["trunk_contact_at"],
        "failed": bool(acc["fell"] or acc["trunk_contact_at"] is not None),
        "max_roll_deg": math.degrees(acc["max_roll"]),
        "max_pitch_deg": math.degrees(acc["max_pitch"]),
        "distance_m": acc["dist"],
        "sim_time_s": t_end,
        "mass_kg": mass,
        "self_collision_frac": acc["self_steps"] / max(1, acc["steps"]),
        "self_collision_fmax_n": acc["self_fmax"],
        "self_min_clearance_m": acc.get("self_min_clearance"),
        "self_pairs": acc.get("self_pairs", {}),
        "leg_ground_frac": acc["leg_ground_steps"] / max(1, acc["steps"]),
        "torque_sat_frac": acc["sat_steps"] / max(1, acc["steps"]),
        "energy_j": acc["e_abs"],
        "energy_pos_j": acc["e_pos"],
        "cot_e": (acc["e_abs"] / (mass * G * acc["dist"])) if acc["dist"] > 1.0 else None,
        "act_rate_mean": float(np.mean(log["act_rate"])) if len(t) else None,
        "min_leg_margin_rad": float(np.nanmin(log["leg_margin"])) if len(t) else None,
    }
    if len(t) < 10:
        m["windows"] = []
        return m

    n1s = max(1, int(round(1.0 / tick_dt)))
    sp = _movavg(log["speed"], n1s)
    vxm = _movavg(log["vx"], n1s)
    m["top_speed_mps"] = float(np.max(sp))
    m["top_vx_mps"] = float(np.max(vxm))

    # Per-window steady-state tracking and CoT_P.
    wins = []
    for a, b, cmd in segment_windows(sc, t_end):
        sel = (t >= a) & (t < b)
        if sel.sum() < 5:
            continue
        ex = log["vx"][sel] - cmd[0]
        ey = log["vy"][sel] - cmd[1]
        ew = log["wz"][sel] - cmd[2]
        v = float(np.mean(log["speed"][sel]))
        p = float(np.mean(log["power"][sel]))
        w = {"t0": a, "t1": b, "cmd": [float(c) for c in cmd],
             "vx": float(np.mean(log["vx"][sel])), "vy": float(np.mean(log["vy"][sel])),
             "wz": float(np.mean(log["wz"][sel])),
             "rms_lin": float(np.sqrt(np.mean(ex ** 2 + ey ** 2))),
             "rms_vx": float(np.sqrt(np.mean(ex ** 2))), "rms_vy": float(np.sqrt(np.mean(ey ** 2))),
             "rms_wz": float(np.sqrt(np.mean(ew ** 2))),
             "speed": v, "power_w": p,
             "cot_p": (p / (mass * G * v)) if v > 0.3 else None}
        wins.append(w)
    m["windows"] = wins
    # Grade the windows that command motion; zero-command windows only count
    # when there is nothing else, so standing still cannot earn tracking credit.
    graded = [w for w in wins if _active(w["cmd"])] or wins
    m["track_score"] = float(np.mean([_window_score(w) for w in graded])) if graded else None
    m["rms_lin"] = float(np.mean([w["rms_lin"] for w in wins])) if wins else None
    m["rms_wz"] = float(np.mean([w["rms_wz"] for w in wins])) if wins else None
    cots = [w["cot_p"] for w in wins if w["cot_p"] is not None]
    m["cot_p"] = float(cots[-1]) if cots else None   # last (highest-speed) steady window

    # Time to 90 % of the first segment's forward command.
    c0 = sc.segments[0][1]
    if c0 > 0.3:
        hit = np.flatnonzero(vxm >= 0.9 * c0)
        # vxm[k] averages t[k : k + n1s], so it is known at the window's end.
        m["t_to_90pct_s"] = (float(t[min(len(t) - 1, hit[0] + n1s - 1)])
                             if hit.size else None)

    if sc.stop_distance is not None:
        m["dash_time_s"] = acc["stopped_at"]
        m["dash_avg_speed_mps"] = (sc.stop_distance / acc["stopped_at"]) if acc["stopped_at"] else None
        k = max(1, int(round(3.0 / tick_dt)))
        m["dash_end_speed_mps"] = float(np.mean(log["speed"][-k:]))
        m["lateral_drift_m"] = float(abs(log["py"][-1] - log["py"][0]))
        m["heading_drift_deg"] = float(abs(math.degrees(_wrap(log["yaw"][-1] - log["yaw"][0]))))

    if sc.grade == "ladder":
        # A fall ends the run, so every window here was completed upright.
        m["max_stable_cmd_mps"] = max(
            [w["cmd"][0] for w in wins if w["cmd"][0] > 0 and w["vx"] >= 0.9 * w["cmd"][0]],
            default=0.0)
        m["ladder"] = [(w["cmd"][0], w["vx"]) for w in wins]

    if sc.grade == "stand":
        m["stand_drift_m"] = float(math.hypot(log["px"][-1] - log["px"][0], log["py"][-1] - log["py"][0]))
        m["stand_yaw_drift_deg"] = float(abs(math.degrees(_wrap(log["yaw"][-1] - log["yaw"][0]))))

    if sc.grade == "stop":
        tc = sc.segments[-1][0]
        after = t >= tc
        if after.any():
            px, py = log["px"][after], log["py"][after]
            m["stop_distance_m"] = float(math.hypot(px[-1] - px[0], py[-1] - py[0]))
            still = np.flatnonzero(log["speed"][after] < 0.1)
            m["stop_time_s"] = float(t[after][still[0]] - tc) if still.size else None
            m["residual_speed_mps"] = float(np.mean(log["speed"][after][-n1s:]))

    if sc.pushes:
        rec, peaks, devs = [], [], []
        starts = sorted(p[0] for p in sc.pushes)
        for (tp, _, _, dur) in sc.pushes:
            te = tp + dur
            if te > t_end:
                continue
            # Recovery must happen within 3 s and before the next push lands,
            # or it is credited to the wrong push.
            nxt = min([s for s in starts if s > tp], default=math.inf)
            t_lim = min(te + 3.0, nxt)
            j0 = int(np.searchsorted(t, tp))
            yaw0 = log["yaw"][j0]
            x0, y0 = log["px"][j0], log["py"][j0]
            post = (t >= te) & (t < te + 3.0)
            ok = ((np.abs(log["vy"] - log["cmd_vy"]) < 0.25)
                  & (np.abs(log["wz"] - log["cmd_wz"]) < 0.35)
                  & (np.abs(log["roll"]) < math.radians(10)))
            win = max(1, int(round(0.5 / tick_dt)))
            run = np.convolve(ok.astype(float), np.ones(win), "valid")
            idx = np.flatnonzero((run >= win) & (t[:len(run)] >= te) & (t[:len(run)] < t_lim))
            rec.append(float(t[idx[0]] - te) if idx.size else None)
            peaks.append(float(np.max(np.abs(log["vy"][post]))) if post.any() else None)
            if post.any() and abs(sc.segments[-1][3]) < 1e-6 and abs(sc.segments[-1][2]) < 1e-6:
                dx, dy = log["px"][post] - x0, log["py"][post] - y0
                devs.append(float(np.max(np.abs(-dx * math.sin(yaw0) + dy * math.cos(yaw0)))))
        m["push_recover_s"] = rec
        m["push_peak_vy_mps"] = peaks
        m["push_lateral_dev_m"] = devs

    if course is not None:
        x0, x1, y0, y1 = course
        on = ((log["px"] >= x0) & (log["px"] <= x1) & (log["py"] >= y0) & (log["py"] <= y1))
        m["on_course_frac"] = float(on.mean())
        steady = t >= (2.0 + sc.ramp_s)
        sel = on & steady
        m["course_speed_mps"] = float(np.mean(log["vx"][sel])) if sel.sum() > 5 else None
        m["course_progress_m"] = float(np.clip(log["px"].max(), x0, x1) - x0)
        # Of the ticks after the robot first reached the course, the share
        # spent inside the strip (or already past its far end). Leaving the
        # strip sideways to drive on the flat floor beside it counts against.
        entered = np.flatnonzero(log["px"] >= x0)
        if entered.size:
            after = slice(int(entered[0]), None)
            m["course_stay_frac"] = float(np.mean(on[after] | (log["px"][after] > x1)))
        else:
            m["course_stay_frac"] = 0.0
    return m


def _window_score(w: dict) -> float:
    """1 = perfect steady tracking, 0 = error as large as the tolerance.

    The commanded axis carries 80 % of the weight when only one of linear /
    yaw is commanded, so a robot that ignores the command and holds still
    scores 0.2, not 0.5.
    """
    v = math.hypot(w["cmd"][0], w["cmd"][1])
    wz = abs(w["cmd"][2])
    tol_lin = 0.3 + 0.1 * v
    tol_yaw = 0.3 + 0.2 * wz
    s_lin = max(0.0, 1.0 - w["rms_lin"] / tol_lin)
    s_yaw = max(0.0, 1.0 - w["rms_wz"] / tol_yaw)
    if v > 0.05 and wz <= 0.05:
        return 0.8 * s_lin + 0.2 * s_yaw
    if wz > 0.05 and v <= 0.05:
        return 0.2 * s_lin + 0.8 * s_yaw
    return 0.5 * (s_lin + s_yaw)


# --------------------------------------------------------------------------- #
# Grading.
# --------------------------------------------------------------------------- #
def _clamp01(x):
    return float(min(1.0, max(0.0, x)))


def grade(sc: Scenario, m: dict, ref_speed: float) -> tuple[float, str]:
    """(score 0..1, one-line note)."""
    if m.get("error"):
        return 0.0, "error"
    if m["failed"]:
        why = (f"fell at {m['fell_at_s']:.1f} s" if m["fell"]
               else f"trunk hit ground at {m['trunk_contact_at_s']:.1f} s")
        return 0.0, why
    ts = m.get("track_score")
    if sc.grade == "dash":
        if not m.get("dash_time_s"):
            return 0.25 * _clamp01(m.get("top_speed_mps", 0) / ref_speed), \
                f"did not finish {sc.stop_distance:g} m ({m['distance_m']:.0f} m)"
        s = _clamp01(m["top_speed_mps"] / ref_speed)
        return s, f"{sc.stop_distance:g} m in {m['dash_time_s']:.1f} s, top {m['top_speed_mps']:.2f} m/s"
    if sc.grade == "ladder":
        s = _clamp01(m.get("max_stable_cmd_mps", 0) / ref_speed)
        return s, f"tracks to {m.get('max_stable_cmd_mps', 0):g} m/s"
    if sc.grade == "cot":
        cot = m.get("cot_p")
        if cot is None:
            return 0.0, "no steady motion"
        s = _clamp01((COT_BAD - cot) / (COT_BAD - COT_GOOD))
        return s, f"CoT_P {cot:.3f}"
    if sc.grade == "stand":
        s = (_clamp01(1 - m.get("stand_drift_m", 1) / 0.5)
             * _clamp01(1 - m.get("stand_yaw_drift_deg", 90) / 30))
        return s, f"drift {m.get('stand_drift_m', 0):.2f} m, yaw {m.get('stand_yaw_drift_deg', 0):.0f} deg"
    if sc.grade == "stop":
        r = m.get("residual_speed_mps")
        s = _clamp01(1 - (r if r is not None else 1) / 0.3) * (ts if ts is not None else 1)
        return s, f"stops in {m.get('stop_distance_m', float('nan')):.1f} m"
    if sc.grade == "push":
        rec = [r for r in m.get("push_recover_s", [])]
        if not rec:
            return 0.5, "push window not reached"
        rs = [0.0 if r is None else _clamp01(1 - r / 3.0) for r in rec]
        s = 0.5 + 0.5 * float(np.mean(rs))
        txt = ", ".join("no recovery" if r is None else f"{r:.2f} s" for r in rec)
        return s, f"survived, recovery {txt}"
    if sc.grade == "terrain":
        cmd = sc.segments[0][1]
        cs = m.get("course_speed_mps")
        if cs is None:
            return 0.0, "never on the course"
        stay = m.get("course_stay_frac", 0.0)
        s = (_clamp01(cs / cmd) if cmd > 0 else 1.0) * _clamp01(stay / COURSE_STAY)
        return s, f"{cs:.2f} of {cmd:g} m/s on course, stayed in the strip {stay * 100:.0f} %"
    if sc.grade == "survive":
        return 1.0, "survived"
    # tracking (default)
    if ts is None:
        return 1.0, "survived (no steady window)"
    return ts, f"tracking {ts:.2f} (lin RMS {m['rms_lin']:.2f}, yaw RMS {m['rms_wz']:.2f})"


def summarize(scenarios: list[Scenario], results: dict, ref_speed: float) -> dict:
    rows = []
    for sc in scenarios:
        r = results.get(sc.name) or {"error": "not run"}
        m = dict(r.get("metrics") or {})
        m["error"] = r.get("error")
        if m["error"]:
            m.setdefault("failed", True)
        score, note = grade(sc, m, ref_speed) if not m["error"] else (0.0, m["error"])
        rows.append({"scenario": sc, "metrics": m, "score": score, "note": note})

    scored = [r for r in rows if r["scenario"].scored and not r["metrics"].get("error")]
    cats: dict[str, list[float]] = {}
    for r in scored:
        cats.setdefault(r["scenario"].category, []).append(r["score"])
    cat_scores = {k: float(np.mean(v)) for k, v in cats.items()}
    if scored:
        cat_scores["stability"] = float(np.mean([0.0 if r["metrics"]["failed"] else 1.0 for r in scored]))
        sc_f = [r["metrics"].get("self_collision_frac", 0.0) for r in scored]
        cat_scores["self_collision"] = float(np.mean([_clamp01(1 - f / 0.02) for f in sc_f]))
    avail = {k: w for k, w in CATEGORY_WEIGHTS.items() if k in cat_scores}
    wsum = sum(avail.values())
    total = 100.0 * sum(cat_scores[k] * w for k, w in avail.items()) / wsum if wsum else 0.0

    gate_rows = [r for r in rows if r["scenario"].gate]
    # A gate dash that never reaches 100 m (stall, or wrong way) fails too.
    gate_fail = [r["scenario"].name for r in gate_rows if r["metrics"].get("failed")
                 or r["metrics"].get("error")
                 or (r["scenario"].grade == "dash" and not r["metrics"].get("dash_time_s"))]
    dash = next((r for r in rows if r["scenario"].name == "dash_100m_step"), None)
    headline = {}
    if dash and dash["metrics"].get("top_speed_mps") is not None:
        dm = dash["metrics"]
        headline = {"top_speed_mps": dm.get("top_speed_mps"), "dash_time_s": dm.get("dash_time_s"),
                    "dash_avg_speed_mps": dm.get("dash_avg_speed_mps"),
                    "cot_p_top_speed": dm.get("cot_p")}
    return {"rows": rows, "categories": cat_scores, "total": total,
            "weights_used": avail, "gate_pass": not gate_fail and bool(gate_rows),
            "gate_failures": gate_fail, "headline": headline}


# --------------------------------------------------------------------------- #
# Report.
# --------------------------------------------------------------------------- #
def _f(v, nd=2, unit=""):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "–"
    if isinstance(v, (list, tuple)):
        return ", ".join(_f(x, nd) for x in v) or "–"
    return f"{v:.{nd}f}{unit}" if isinstance(v, (float, int)) and not isinstance(v, bool) else str(v)


def make_plots(summary: dict, results: dict) -> dict[str, str]:
    """{title: base64 PNG}. Empty if matplotlib is missing."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return {}
    out = {}

    def png(fig):
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
        plt.close(fig)
        return base64.b64encode(buf.getvalue()).decode()

    def lg(name):
        r = results.get(name)
        return None if not r or r.get("error") else r["log"]

    cats = summary["categories"]
    keys = [k for k in CATEGORY_WEIGHTS if k in cats]
    if keys:
        fig, ax = plt.subplots(figsize=(7, 0.42 * len(keys) + 0.8))
        vals = [cats[k] * 100 for k in keys]
        colors = ["#2a9d8f" if v >= 70 else "#e9c46a" if v >= 40 else "#e76f51" for v in vals]
        ax.barh([CATEGORY_LABELS[k] for k in keys][::-1], vals[::-1], color=colors[::-1])
        ax.set_xlim(0, 100); ax.set_xlabel("score (0-100)")
        for i, v in enumerate(vals[::-1]):
            ax.text(min(v + 1, 92), i, f"{v:.0f}", va="center", fontsize=9)
        ax.set_title("Category scores")
        out["Category scores"] = png(fig)

    dash_names = [n for n in ("dash_100m_step", "dash_100m_ramp", "payload_dash",
                              "friction_low_dash", "friction_high_dash", "weak_motors") if lg(n) is not None]
    if dash_names:
        fig, ax = plt.subplots(figsize=(8, 3.6))
        for n in dash_names:
            L = lg(n)
            ax.plot(L["t"], _pad_movavg(L["speed"], 25), label=n)
        ax.set_xlabel("time (s)"); ax.set_ylabel("speed (m/s, 0.5 s avg)")
        ax.set_title("100 m dash: speed from standing start"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
        out["Dash speed"] = png(fig)

    lad = next((r for r in summary["rows"] if r["scenario"].name == "speed_ladder"), None)
    if lad and lad["metrics"].get("ladder"):
        c, a = zip(*lad["metrics"]["ladder"])
        fig, ax = plt.subplots(figsize=(4.6, 4))
        mx = max(max(c), max(a)) * 1.1
        ax.plot([0, mx], [0, mx], "k--", lw=0.8, label="ideal")
        ax.plot([0, mx], [0, 0.9 * mx], ":", color="grey", lw=0.8, label="90 %")
        ax.plot(c, a, "o-", color="#264653", label="achieved")
        ax.set_xlabel("commanded vx (m/s)"); ax.set_ylabel("steady vx (m/s)")
        ax.set_title("Speed ladder"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
        out["Speed ladder"] = png(fig)

    ctl = [n for n in ("turn_at_speed", "slalom_fast", "payload_com_fl", "friction_low_turn") if lg(n) is not None]
    if ctl:
        fig, axes = plt.subplots(len(ctl), 1, figsize=(8, 2.2 * len(ctl)), sharex=False, squeeze=False)
        for ax, n in zip(axes[:, 0], ctl):
            L = lg(n)
            ax.plot(L["t"], L["cmd_wz"], "k--", lw=1, label="cmd wz")
            ax.plot(L["t"], L["wz"], lw=1, label="wz")
            ax2 = ax.twinx()
            ax2.plot(L["t"], L["vx"], color="#e76f51", lw=0.8, alpha=0.7)
            ax2.set_ylabel("vx", color="#e76f51")
            ax.set_ylabel("wz (rad/s)"); ax.set_title(n, fontsize=9); ax.grid(alpha=0.3)
        axes[0, 0].legend(fontsize=7, loc="upper left")
        axes[-1, 0].set_xlabel("time (s)")
        fig.tight_layout()
        out["Yaw control at speed"] = png(fig)

    push = [r for r in summary["rows"] if r["scenario"].pushes and lg(r["scenario"].name) is not None]
    if push:
        fig, ax = plt.subplots(figsize=(8, 3.6))
        for r in push:
            L = lg(r["scenario"].name)
            tp = r["scenario"].pushes[0][0]
            sel = (L["t"] >= tp - 1) & (L["t"] <= tp + 4)
            ax.plot(L["t"][sel] - tp, L["vy"][sel] - L["cmd_vy"][sel], lw=1, label=r["scenario"].name)
        ax.axvspan(0, PUSH_DUR_S, color="red", alpha=0.15)
        ax.set_xlabel("time after first push (s)"); ax.set_ylabel("vy error (m/s)")
        ax.set_title("Push response (250 N, 0.1 s)"); ax.grid(alpha=0.3); ax.legend(fontsize=7, ncol=2)
        out["Push response"] = png(fig)

    ter = [r for r in summary["rows"] if r["scenario"].category == "terrain" and lg(r["scenario"].name) is not None]
    if ter:
        fig, ax = plt.subplots(figsize=(8, 3.6))
        for r in ter:
            L = lg(r["scenario"].name)
            ax.plot(L["px"], _pad_movavg(L["vx"], 25), lw=1, label=r["scenario"].name)
        ax.axvline(COURSE_X0, color="k", lw=0.6, ls=":")
        ax.set_xlabel("x position (m)"); ax.set_ylabel("vx (m/s, 0.5 s avg)")
        ax.set_title("Terrain runs (course starts at the dotted line)"); ax.grid(alpha=0.3)
        ax.legend(fontsize=7, ncol=2)
        out["Terrain speed"] = png(fig)

    rows = [r for r in summary["rows"] if r["metrics"].get("max_roll_deg") is not None]
    if rows:
        fig, ax = plt.subplots(figsize=(9, 3.6))
        names = [r["scenario"].name for r in rows]
        tilt = [max(r["metrics"]["max_roll_deg"], r["metrics"]["max_pitch_deg"]) for r in rows]
        ax.bar(range(len(rows)), tilt, color=["#e76f51" if v >= FALL_DEG else "#2a9d8f" for v in tilt])
        ax.axhline(FALL_DEG, color="red", lw=1, ls="--", label="70 deg safety trip")
        ax.set_xticks(range(len(rows))); ax.set_xticklabels(names, rotation=75, fontsize=7)
        ax.set_ylabel("max |roll|/|pitch| (deg)"); ax.set_title("Tilt margin per scenario")
        ax.legend(fontsize=8)
        out["Tilt margin"] = png(fig)

    cot = [(r["scenario"].name, r["metrics"].get("cot_p")) for r in summary["rows"]
           if r["metrics"].get("cot_p") is not None]
    if cot:
        fig, ax = plt.subplots(figsize=(9, 3.2))
        ax.bar(range(len(cot)), [c for _, c in cot], color="#264653")
        ax.axhline(COT_GOOD, color="green", ls=":", lw=1); ax.axhline(COT_BAD, color="red", ls=":", lw=1)
        ax.set_xticks(range(len(cot))); ax.set_xticklabels([n for n, _ in cot], rotation=75, fontsize=7)
        ax.set_ylabel("CoT_P = P / (m g v)"); ax.set_title("Cost of transport (steady window)")
        out["Cost of transport"] = png(fig)
    return out


def _pad_movavg(x, n):
    y = _movavg(x, n)
    return np.concatenate([np.full(len(x) - len(y), np.nan), y]) if len(y) < len(x) else y


def _row_cells(r: dict) -> dict:
    m, sc = r["metrics"], r["scenario"]
    status = ("ERROR" if m.get("error") else "FELL" if m.get("fell")
              else "TRUNK HIT" if m.get("trunk_contact_at_s") is not None else "ok")
    return {
        "scenario": sc.name, "category": sc.category, "scored": sc.scored, "gate": sc.gate,
        "status": status, "score": round(r["score"] * 100, 1), "note": r["note"],
        "desc": sc.desc,
        "top_speed": m.get("top_speed_mps"), "dist_m": m.get("distance_m"),
        "rms_lin": m.get("rms_lin"), "rms_wz": m.get("rms_wz"),
        "cot_p": m.get("cot_p"), "cot_e": m.get("cot_e"),
        "max_tilt_deg": (max(m["max_roll_deg"], m["max_pitch_deg"])
                         if m.get("max_roll_deg") is not None else None),
        "self_coll_frac": m.get("self_collision_frac"),
        "leg_ground_frac": m.get("leg_ground_frac"),
        "torque_sat_frac": m.get("torque_sat_frac"),
    }


def write_outputs(out: Path, policy: Path, deploy: Path, summary: dict, results: dict,
                  meta: dict, plots: bool) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "traces").mkdir(exist_ok=True)
    for name, r in results.items():
        if r.get("log"):
            np.savez_compressed(out / "traces" / f"{name}.npz", **r["log"])

    cells = [_row_cells(r) for r in summary["rows"]]
    with open(out / "scenarios.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(cells[0].keys()))
        w.writeheader()
        w.writerows(cells)

    def clean(o):
        # NaN/inf are not valid JSON; numpy scalars and tuples become plain types
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, np.generic):
            o = o.item()
        if isinstance(o, float) and not math.isfinite(o):
            return None
        return o
    js = {"meta": meta, "total": summary["total"], "categories": summary["categories"],
          "weights_used": summary["weights_used"], "gate_pass": summary["gate_pass"],
          "gate_failures": summary["gate_failures"], "headline": summary["headline"],
          "scenarios": [{"scenario": asdict(r["scenario"]), "score": r["score"], "note": r["note"],
                         "metrics": r["metrics"]} for r in summary["rows"]]}
    (out / "results.json").write_text(json.dumps(clean(js), indent=2), encoding="utf-8")

    hl = summary["headline"]
    gate = "PASS" if summary["gate_pass"] else "FAIL"
    md = [f"# Custom evaluation: `{policy.name}`", "",
          f"- policy: `{policy}`", f"- deploy.yaml: `{deploy}`",
          f"- commanded ceiling: vx {meta['vmax']:g} m/s, vy {meta['vymax']:g} m/s, "
          f"wz {meta['wzmax']:g} rad/s; reference speed {meta['ref_speed']:g} m/s", "",
          f"## Total: {summary['total']:.1f} / 100   |   safety gate: {gate}", ""]
    if summary["gate_failures"]:
        md.append("Gate failures: " + ", ".join(summary["gate_failures"]))
        md.append("")
    if hl:
        md += [f"- top speed (1 s avg): {_f(hl.get('top_speed_mps'))} m/s",
               f"- 100 m time: {_f(hl.get('dash_time_s'), 1)} s "
               f"(avg {_f(hl.get('dash_avg_speed_mps'))} m/s)",
               f"- CoT at top speed: {_f(hl.get('cot_p_top_speed'), 3)}", ""]
    md += ["| category | weight | score |", "|---|---|---|"]
    for k, wgt in CATEGORY_WEIGHTS.items():
        if k in summary["categories"]:
            md.append(f"| {CATEGORY_LABELS[k]} | {wgt:g} | {summary['categories'][k] * 100:.0f} |")
    md += ["", "| scenario | cat | status | score | note | top v | tilt | self-coll |",
           "|---|---|---|---|---|---|---|---|"]
    for c in cells:
        md.append(f"| {c['scenario']}{'' if c['scored'] else ' (unscored)'} | {c['category']} | "
                  f"{c['status']} | {c['score']:.0f} | {c['note']} | {_f(c['top_speed'])} | "
                  f"{_f(c['max_tilt_deg'], 0)} | {_f(c['self_coll_frac'], 4)} |")
    (out / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    imgs = make_plots(summary, results) if plots else {}
    (out / "report.html").write_text(render_html(policy, deploy, summary, cells, imgs, meta),
                                     encoding="utf-8")


def render_html(policy, deploy, summary, cells, imgs, meta) -> str:
    e = html.escape
    hl = summary["headline"]
    gate_ok = summary["gate_pass"]
    cat_rows = "".join(
        f"<tr><td>{e(CATEGORY_LABELS[k])}</td><td class=n>{w:g}</td>"
        f"<td><div class=bar><span style='width:{summary['categories'][k] * 100:.0f}%'></span></div></td>"
        f"<td class=n>{summary['categories'][k] * 100:.0f}</td></tr>"
        for k, w in CATEGORY_WEIGHTS.items() if k in summary["categories"])
    sc_rows = "".join(
        f"<tr class='{'bad' if c['status'] != 'ok' else ''}'>"
        f"<td><b>{e(c['scenario'])}</b>{'' if c['scored'] else ' <i>(unscored)</i>'}"
        f"{' <span class=tag>gate</span>' if c['gate'] else ''}<div class=d>{e(c['desc'])}</div></td>"
        f"<td>{e(c['category'])}</td><td class='st {e(c['status'].split()[0].lower())}'>{e(c['status'])}</td>"
        f"<td class=n>{c['score']:.0f}</td><td>{e(c['note'])}</td>"
        f"<td class=n>{_f(c['top_speed'])}</td><td class=n>{_f(c['dist_m'], 1)}</td>"
        f"<td class=n>{_f(c['cot_p'], 3)}</td><td class=n>{_f(c['max_tilt_deg'], 0)}</td>"
        f"<td class=n>{_f(c['self_coll_frac'], 4)}</td><td class=n>{_f(c['torque_sat_frac'], 3)}</td></tr>"
        for c in cells)
    plots = "".join(f"<figure><figcaption>{e(k)}</figcaption><img src='data:image/png;base64,{v}'></figure>"
                    for k, v in imgs.items())
    fails = ("<p class=fail>Gate failures: " + e(", ".join(summary["gate_failures"])) + "</p>"
             if summary["gate_failures"] else "")
    return f"""<!doctype html><html><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Custom Eval Report</title>
<style>
:root{{--bg:#fbfbfa;--fg:#1d2327;--mut:#5f6b73;--card:#fff;--line:#e3e6e8;--ok:#2a9d8f;--bad:#d1495b;--acc:#264653}}
@media (prefers-color-scheme:dark){{:root{{--bg:#15191c;--fg:#e6e9eb;--mut:#9aa5ad;--card:#1d2226;--line:#2d3439;--acc:#8ecae6}}}}
body{{background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,Segoe UI,sans-serif;margin:0;padding:24px 16px}}
main{{max-width:1180px;margin:auto}} h1{{font-size:22px;margin:0 0 4px}} .mut{{color:var(--mut)}}
.cards{{display:flex;flex-wrap:wrap;gap:12px;margin:18px 0}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 16px;min-width:150px}}
.card b{{display:block;font-size:24px}} .gate-ok b{{color:var(--ok)}} .gate-bad b{{color:var(--bad)}}
table{{border-collapse:collapse;width:100%;background:var(--card);border:1px solid var(--line);border-radius:8px}}
th,td{{padding:6px 8px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}}
th{{font-size:12px;color:var(--mut);font-weight:600}} td.n{{text-align:right;font-variant-numeric:tabular-nums}}
.d{{color:var(--mut);font-size:12px}} .tag{{font-size:10px;border:1px solid var(--line);border-radius:4px;padding:0 4px;color:var(--mut)}}
.st.ok{{color:var(--ok);font-weight:600}} .st.fell,.st.trunk,.st.error{{color:var(--bad);font-weight:700}}
tr.bad td{{background:color-mix(in srgb,var(--bad) 7%,transparent)}}
.bar{{background:var(--line);height:8px;border-radius:4px;min-width:120px}} .bar span{{display:block;height:8px;border-radius:4px;background:var(--acc)}}
.fail{{color:var(--bad);font-weight:600}} figure{{background:#fff;border:1px solid var(--line);border-radius:8px;padding:8px;margin:12px 0}}
figure img{{max-width:100%}} figcaption{{color:#333;font-weight:600;margin-bottom:4px}} .wrap{{overflow-x:auto}}
h2{{font-size:17px;margin:26px 0 8px}}
</style></head><body><main>
<h1>Custom evaluation report</h1>
<div class=mut>{e(str(policy))}<br>deploy.yaml: {e(str(deploy))}<br>
ceiling vx {meta['vmax']:g} m/s · vy {meta['vymax']:g} m/s · wz {meta['wzmax']:g} rad/s · reference speed {meta['ref_speed']:g} m/s ·
{meta['n_scenarios']} scenarios · sim dt {e(str(meta.get('sim_dt')))} s · {meta['wall_s']:.0f} s wall</div>
<div class=cards>
<div class=card><span class=mut>Total score</span><b>{summary['total']:.1f}</b><span class=mut>/ 100</span></div>
<div class="card {'gate-ok' if gate_ok else 'gate-bad'}"><span class=mut>Safety gate</span><b>{'PASS' if gate_ok else 'FAIL'}</b></div>
<div class=card><span class=mut>Top speed</span><b>{_f(hl.get('top_speed_mps'))}</b><span class=mut>m/s (1 s avg)</span></div>
<div class=card><span class=mut>100 m time</span><b>{_f(hl.get('dash_time_s'), 1)}</b><span class=mut>s from standing</span></div>
<div class=card><span class=mut>CoT at top speed</span><b>{_f(hl.get('cot_p_top_speed'), 3)}</b><span class=mut>P / (m g v)</span></div>
</div>
{fails}
<h2>Categories</h2>
<table><tr><th>category</th><th>weight</th><th></th><th>score</th></tr>{cat_rows}</table>
<p class=mut>Weights are this script's reading of the problem statement, not the organisers' hidden formula.
Stability = share of scored scenarios with no 70&deg; trip and no trunk-ground contact.</p>
<h2>Scenarios</h2>
<div class=wrap><table><tr><th>scenario</th><th>cat</th><th>status</th><th>score</th><th>note</th>
<th>top v</th><th>dist m</th><th>CoT_P</th><th>max tilt&deg;</th><th>self-coll</th><th>torque sat</th></tr>
{sc_rows}</table></div>
<h2>Plots</h2>{plots or '<p class=mut>matplotlib not installed: no plots.</p>'}
</main></body></html>"""


# --------------------------------------------------------------------------- #
# Main.
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-p", "--policy", help="checkpoint .pt (its run dir must hold params/deploy.yaml)")
    ap.add_argument("--deploy-cfg", default=None, help="explicit deploy.yaml")
    ap.add_argument("--out", default=None, help="output dir (default analysis/custom_eval/<run>_<ckpt>)")
    ap.add_argument("--suite", choices=("full", "quick"), default="full")
    ap.add_argument("--only", nargs="+", default=None, help="run just these scenarios")
    ap.add_argument("--skip", nargs="+", default=[], help="drop these scenarios")
    ap.add_argument("--jobs", type=int, default=max(1, min(6, (os.cpu_count() or 2) - 1)),
                    help="parallel worker processes")
    ap.add_argument("--vmax", type=float, default=None,
                    help="full-stick forward command (default: deploy.yaml twist lin_vel_x max)")
    ap.add_argument("--vymax", type=float, default=None, help="default: deploy.yaml lin_vel_y max")
    ap.add_argument("--wzmax", type=float, default=None, help="default: deploy.yaml ang_vel_z max")
    ap.add_argument("--ref-speed", type=float, default=4.0,
                    help="forward speed that scores 100 %% in the speed category (m/s)")
    ap.add_argument("--sim-timestep", type=float, default=None,
                    help="override the MJCF solver step (default: the robot XML's)")
    ap.add_argument("--viewer", action="store_true", help="watch the scenarios one by one (jobs=1)")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--list", action="store_true", help="print the scenarios and exit")
    args = ap.parse_args()

    if args.policy:
        policy = Path(args.policy).resolve()
        if not policy.exists():
            raise SystemExit(f"no such checkpoint: {policy}")
        deploy = resolve_deploy(policy, args.deploy_cfg)
        dcfg = load_yaml(deploy)
    elif args.list:
        policy, deploy, dcfg = None, None, {}
    else:
        raise SystemExit("--policy is required (or use --list)")

    tw = dcfg.get("twist_command") or {}
    vmax = args.vmax if args.vmax is not None else float((tw.get("lin_vel_x") or [0, 3.0])[1])
    vymax = args.vymax if args.vymax is not None else float((tw.get("lin_vel_y") or [0, 0.5])[1])
    wzmax = args.wzmax if args.wzmax is not None else float((tw.get("ang_vel_z") or [0, 1.0])[1])

    scenarios = build_scenarios(vmax, vymax, wzmax)
    if args.only:
        unknown = set(args.only) - {s.name for s in scenarios}
        if unknown:
            raise SystemExit(f"unknown scenario(s): {' '.join(sorted(unknown))}")
        scenarios = [s for s in scenarios if s.name in args.only]
    elif args.suite == "quick":
        scenarios = [s for s in scenarios if s.name in QUICK]
    scenarios = [s for s in scenarios if s.name not in set(args.skip)]

    if args.list:
        for s in scenarios:
            print(f"{s.name:22s} {s.category:10s} {s.scene:11s} {s.duration:5.1f}s "
                  f"{'gate ' if s.gate else '     '}{'' if s.scored else '(unscored) '}{s.desc}")
        return

    course_len = min(160.0, vmax * 16.0 + 12.0)
    scene_paths = {}
    import _scene_builder as sb
    for key in sorted({s.scene for s in scenarios}):
        scene_paths[key] = str(sb.write_scene(scene_xml(key, course_len), f"scene_ceval_{key}.xml"))

    out = Path(args.out) if args.out else (REPO / "analysis" / "custom_eval"
                                          / f"{policy.parent.name}_{policy.stem}")
    run_policy = stage_policy(policy, deploy)   # what the workers load
    print(f"[eval] policy   {policy}\n[eval] deploy   {deploy}\n"
          f"[eval] ceiling  vx {vmax:g}  vy {vymax:g}  wz {wzmax:g}   ref speed {args.ref_speed:g} m/s\n"
          f"[eval] {len(scenarios)} scenarios, {args.jobs if not args.viewer else 1} worker(s) -> {out}")

    jobs = [{"scenario": s, "scene_path": scene_paths[s.scene], "sim_timestep": args.sim_timestep,
             "course": course_bounds(s.scene, course_len)} for s in scenarios]
    results: dict = {}
    wall0 = time.perf_counter()

    def report(r):
        m = r.get("metrics") or {}
        status = ("ERROR " + r["error"] if r.get("error") else "FELL" if m.get("fell")
                  else "TRUNK" if m.get("trunk_contact_at_s") is not None else "ok")
        print(f"  {r['name']:22s} {status:8s} dist {_f(m.get('distance_m'), 1):>6s} m  "
              f"top {_f(m.get('top_speed_mps')):>5s} m/s  ({r['wall_s']:.0f} s)", flush=True)
        results[r["name"]] = r

    if args.viewer or args.jobs <= 1:
        _worker_init(str(run_policy), str(deploy), quiet=False)
        for j in jobs:
            if args.viewer:
                print(f"[viewer] {j['scenario'].name}: {j['scenario'].desc}")
            report(_run_job(j, viewer=args.viewer))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs, initializer=_worker_init,
                                 initargs=(str(run_policy), str(deploy), True)) as ex:
            for r in ex.map(_run_job, jobs):
                report(r)

    wall = time.perf_counter() - wall0
    summary = summarize(scenarios, results, args.ref_speed)
    any_res = next((r for r in results.values() if not r.get("error")), {})
    meta = {"policy": str(policy), "deploy": str(deploy), "vmax": vmax, "vymax": vymax,
            "wzmax": wzmax, "ref_speed": args.ref_speed, "n_scenarios": len(scenarios),
            "sim_dt": any_res.get("sim_dt"), "decimation": any_res.get("decimation"),
            "wall_s": wall, "course_len_m": course_len, "suite": args.suite,
            "date": time.strftime("%Y-%m-%d %H:%M")}
    write_outputs(out, policy, deploy, summary, results, meta, plots=not args.no_plots)
    errs = [n for n, r in results.items() if r.get("error")]
    print(f"\n[eval] TOTAL {summary['total']:.1f}/100   safety gate "
          f"{'PASS' if summary['gate_pass'] else 'FAIL'}")
    for k, w in CATEGORY_WEIGHTS.items():
        if k in summary["categories"]:
            print(f"  {CATEGORY_LABELS[k]:32s} {summary['categories'][k] * 100:5.0f}   (weight {w:g})")
    if summary["gate_failures"]:
        print("[eval] gate failures: " + ", ".join(summary["gate_failures"]))
    if errs:
        print("[eval] scenarios with errors (see results.json): " + ", ".join(errs))
    print(f"[eval] report: {out / 'report.html'}")


if __name__ == "__main__":
    main()
