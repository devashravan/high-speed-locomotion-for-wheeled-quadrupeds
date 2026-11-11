"""Leaderboard-style evaluation of a DHAV-Hy policy (v3): our stand-in for xTerra's hidden sim eval.

    python scripts/leaderboard_eval_dhav1w.py --submission submission/
    python scripts/leaderboard_eval_dhav1w.py --policy logs/.../model_300_jit.pt --vmax 7.0 --workers 8
    python scripts/leaderboard_eval_dhav1w.py --policy ... --quick                 # ~1/3 of the rollouts
    python scripts/leaderboard_eval_dhav1w.py --policy ... --only ladder_nominal   # one family
    python scripts/leaderboard_eval_dhav1w.py --policy ... --ladder-max 7.0 --ladder-step 0.25

WHAT IT RUNS. Every rollout goes through the SAME policy loader, observation
builder, DC-motor torque-speed clip and ``deploy.yaml`` contract as xTerra's
``eval_policy_dhav1w.py`` / ``sim2sim_mujoco_dhav1w.py`` (imported, not edited).
On top of that harness, a scenario may perturb the world the way hardware
does (``World``): ground friction / rolling resistance / contact softness,
per-joint motor strength, Kp/Kd error, action latency, IMU and encoder noise
and bias. Nominal scenarios use none of these, so they stay comparable with
the public leaderboard.

Problem statement -> scenario families (``--only`` takes name prefixes)::

  SPEED      dash100*            100 m from standing, RC throttle to vmax, a calm
             (gate)              driver holds the line with yaw only. Variants: 10 kg
                                 payload (+14 cm, rear-left and front-right COM),
                                 stick released at 100 m (braking from top speed),
                                 throttle slammed, driver yaw corrections, a
                                 football-field world (grass + 2 cm bumps + sensor
                                 / actuator realism), sim-to-real world on flat
  LADDER     ladder_<world>_v*   constant forward command at every speed 0.5 .. vmax
                                 (default step 0.5): tracking, attitude, gait
                                 (trot / bounce / flight), joint stops, saturation and
                                 CoT per speed, graded PASS / WARN / FAIL. Worlds:
                                 ``nominal`` (gate for falls) and ``field`` (grass +
                                 latency + noise + bias + weak motors, reported)
  STABILITY  stand, payload_*,   zero command posture; 10 kg at the four COM corners;
  (gate)     push_*, friction_*, 250 N x 0.1 s lateral pushes at 0 / mid / near-top
             terrain_*, yaw_*,   speed, applied once the robot is AT speed; friction
             slalom_*            0.4 / 0.6 / 1.2; long 10 cm and 5 cm rough strips,
                                 full-width curbs, scattered 10 cm blocks; yaw steps
                                 and a slalom at 0.9 vmax
  STRESS     stress_*            beyond the problem statement (reported, not gated):
                                 full yaw at 0.9 vmax, 375 N push, 40 ms latency,
                                 15 kg, friction 0.3, 2x sensor noise, 10 cm at 4 m/s
  TRACKING   track_*             lateral / yaw / combined commands (gated for falls)
  ROBUSTNESS mc_*                Monte-Carlo worlds (every perturbation at once)
             series_*            N randomised 100 m dashes in field-like worlds ->
                                 P(fall per dash attempt) with a 95 % interval
  AUDIT      every rollout       self-collisions and clearance, joint-stop margin and
                                 time past the stop, leg torque saturation, action
                                 power above 10 Hz, inference time, obstacle contacts

FALLS (``_stability.py``): |roll| or |pitch| >= 70 deg (the hardware cutoff) or
the trunk touching the ground / an obstacle. A gate scenario also FAILS on a
near-fall (|roll| or |pitch| >= 45 deg), a dash that does not finish, < 70 %
of the commanded distance on terrain, an uncleared curb, or any self-contact.
Every fall gets a forensic record (where, speed, command, phase, which axis
diverged and how fast, and the precursors: push, yaw command, airborne wheel,
hard touchdown, joint past its stop, torque saturation, leg hitting an
obstacle), printed live and written to ``falls.md`` / ``falls.json`` with a
policy-rate trace CSV of the last 4 s under ``traces/``.

Outputs (``--out``, default ``analysis/leaderboard/<label>/``): ``scorecard.md``
(verdict first), ``falls.md``, ``ladder.csv``, ``scenarios.csv``,
``results.json``, ``run.log``, ``traces/*.csv``, ``dash.png``, ``ladder.png``,
``yaw_speed.png``, ``falls.png``. The last console line is the leaderboard line
``<label> | top speed | 100 m | stability PASS/FAIL (k/n) | ladder | P(fall) | sim score``.

``sim_score`` (0-100) is OUR weighting, gated by stability (README: "a great
top speed with one fall scores zero"); the hidden weights are unknown, change
them with ``--weights``. Thresholds: ``--limits '{"near_fall_deg": 50}'``.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import shutil
import sys
import tempfile
import time
from collections import deque
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable

os.environ.setdefault("MPLBACKEND", "Agg")
for _stream in (sys.stdout, sys.stderr):          # Windows consoles default to cp1252
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))

import mujoco  # noqa: E402

import eval_policy_dhav1w as ev  # noqa: E402  (xTerra's harness: runtime + index)
import sim2sim_mujoco_dhav1w as drv  # noqa: E402
import _scene_builder as scenebuild  # noqa: E402
import _stability as stab  # noqa: E402
from _contacts import SelfContactProbe  # noqa: E402

EVAL_VERSION = "v3"
G = 9.81
NUM_JOINTS = drv.NUM_JOINTS
WHEEL_COLS = drv.WHEEL_COLUMN_IDX
LEG_COLS = [i for i in range(NUM_JOINTS) if i not in WHEEL_COLS]
JOINT_NAMES = list(drv.POLICY_JOINT_NAMES)
FALL_TILT_DEG = stab.FALL_DEG     # problem statement: 70 deg pitch/roll = fall = run over
PUSH_FORCE_N = 250.0              # problem statement: lateral push 250 N for 0.1 s
PUSH_DURATION_S = 0.1
DASH_DISTANCE_M = 100.0
SPEED_REF = 7.0                   # m/s that maps to a full speed component (our choice; --speed-ref)
CON_EVERY = 2                     # physics steps between contact scans (1 ms at dt 0.5 ms)
CLEAR_EVERY = 64                  # physics steps between self-clearance queries
TRACE_S = 4.0                     # seconds of trace written before a fall

# Training observation noise (env.yaml actor group, uniform +-n added to the raw
# term before clip and scale). World.obs_noise multiplies these.
TRAIN_NOISE = {"base_ang_vel": 0.2, "projected_gravity": 0.05, "joint_pos_rel": 0.01, "joint_vel_rel": 0.5}
# Grass-like ground (the watcher's 100 m grass course): softer, draggier, less grip.
GRASS = {"friction": 0.6, "rolling": 0.02, "solref_tc": 0.035}

DEFAULT_WEIGHTS = {               # our estimate; the hidden weights are unknown
    "speed": 30.0, "cot": 5.0, "tracking": 10.0, "yaw_at_speed": 10.0, "disturbance": 10.0,
    "robustness": 15.0, "gait": 10.0, "hardware": 10.0,
}

# Every threshold the checks use (override with --limits JSON).
LIMITS = {
    "near_fall_deg": stab.NEAR_FALL_DEG,  # gate FAIL: came within 25 deg of the cutoff
    "min_progress": 0.70,                 # terrain: fraction of the commanded distance
    "posture_err_rad": 0.15,              # stand: rms leg offset from default_joint_pos (WARN)
    "stand_drift_m": 0.30,                # stand: base drift over 6 s (WARN)
    "stand_tilt_deg": 5.0,                # stand: tilt at rest (WARN)
    "push_recover_s": 2.0,                # push: back to |vy| < 0.2 within this (WARN)
    "dash_lat_dev_m": 2.0,                # dash: max deviation from the line (WARN)
    "stop_residual_mps": 0.3,             # dash_stop: |vx| at the end (WARN)
    "brake_tilt_deg": 25.0,               # dash_stop: tilt while braking (WARN)
    # ladder grading (steady window); FAIL = unsafe, WARN = not a clean gait
    "ladder_tilt_fail_deg": 25.0,
    "ladder_roll_std_deg": 2.0,
    "ladder_pitch_std_deg": 2.5,
    "ladder_roll_max_deg": 10.0,
    "ladder_pitch_max_deg": 12.0,
    "ladder_bounce_share": 0.30,
    "ladder_flight_s": 0.15,
    "ladder_vy_abs": 0.15,
    "ladder_wz_drift": 0.10,
    "ladder_track_tol": 0.10,             # |vx - cmd| <= tol * cmd (+0.05) counts as tracking
    "ladder_window_s": 6.0,
    # yaw at speed: safe target = min(cmd, yaw_lat_acc_safe / v) (gait_sprint5's envelope)
    "yaw_lat_acc_safe": 3.5,
    "yaw_safe_ratio": 0.7,
    # hardware audit (WARN everywhere)
    "joint_margin_rad": 0.0,
    "past_stop_frac": 0.01,
    "leg_sat_frac": 0.30,
    "action_hf_frac": 0.15,
    # real-run readiness
    "series_min_success": 0.90,
}


# =========================================================================== #
# World (sim-to-real perturbations) and scenario description
# =========================================================================== #
@dataclass
class World:
    """Everything that differs between this simulator and the real robot / field."""
    label: str = "nominal"
    friction: float | None = None      # sliding mu on ground + wheels (MJCF 0.8)
    rolling: float | None = None       # wheel rolling friction [m] (MJCF 0.01)
    solref_tc: float | None = None     # wheel contact time constant [s] (MJCF 0.02; larger = softer)
    motor_scale: tuple | None = None   # per-joint torque scale (16)
    kp_scale: tuple | None = None      # per-joint stiffness error (16)
    kd_scale: tuple | None = None      # per-joint damping error (16)
    latency_s: float = 0.0             # action delay (training: 5-20 ms)
    obs_noise: float = 0.0             # x the training observation noise
    gyro_bias: tuple = (0.0, 0.0, 0.0) # rad/s
    imu_tilt_deg: tuple = (0.0, 0.0)   # IMU mounting error (roll, pitch)
    encoder_bias: tuple | None = None  # rad per joint (16; wheels ignored)
    seed: int = 0

    def is_nominal(self) -> bool:
        return self.describe() == "nominal"

    def describe(self) -> str:
        p = []
        if self.friction is not None:
            p.append(f"mu {self.friction:.2f}")
        if self.rolling is not None:
            p.append(f"roll {self.rolling:.3f} m")
        if self.solref_tc is not None:
            p.append(f"contact tc {self.solref_tc:.3f} s")
        if self.motor_scale is not None:
            m = np.asarray(self.motor_scale)
            p.append(f"motor x{m.min():.2f}-{m.max():.2f}" if np.ptp(m) > 1e-6 else f"motor x{m[0]:.2f}")
        if self.kp_scale is not None:
            p.append(f"kp x{np.min(self.kp_scale):.2f}-{np.max(self.kp_scale):.2f}")
        if self.kd_scale is not None:
            p.append(f"kd x{np.min(self.kd_scale):.2f}-{np.max(self.kd_scale):.2f}")
        if self.latency_s > 0:
            p.append(f"latency {self.latency_s * 1e3:.0f} ms")
        if self.obs_noise > 0:
            p.append(f"noise x{self.obs_noise:.1f}")
        if any(abs(v) > 0 for v in self.gyro_bias):
            p.append("gyro bias " + "/".join(f"{v:+.2f}" for v in self.gyro_bias))
        if any(abs(v) > 0 for v in self.imu_tilt_deg):
            p.append("imu tilt " + "/".join(f"{v:+.1f}" for v in self.imu_tilt_deg) + " deg")
        if self.encoder_bias is not None:
            p.append(f"encoder bias <= {np.max(np.abs(self.encoder_bias)) * 1e3:.0f} mrad")
        return ", ".join(p) if p else "nominal"


def _rand_world(label: str, rng: np.random.Generator, *, friction=(0.4, 1.2), rolling=(0.005, 0.02),
                solref=(0.02, 0.035), motor=(0.88, 1.1), gains=(0.9, 1.1), latency=(0.0, 0.02),
                noise=(0.0, 1.5), gyro=0.03, tilt=1.5, enc=0.015, seed: int = 0) -> World:
    return World(
        label=label, friction=float(rng.uniform(*friction)), rolling=float(rng.uniform(*rolling)),
        solref_tc=float(rng.uniform(*solref)),
        motor_scale=tuple(float(v) for v in rng.uniform(*motor, size=NUM_JOINTS)),
        kp_scale=tuple(float(v) for v in rng.uniform(*gains, size=NUM_JOINTS)),
        kd_scale=tuple(float(v) for v in rng.uniform(*gains, size=NUM_JOINTS)),
        latency_s=float(rng.uniform(*latency)), obs_noise=float(rng.uniform(*noise)),
        gyro_bias=tuple(float(v) for v in rng.uniform(-gyro, gyro, size=3)),
        imu_tilt_deg=tuple(float(v) for v in rng.uniform(-tilt, tilt, size=2)),
        encoder_bias=tuple(float(v) for v in rng.uniform(-enc, enc, size=NUM_JOINTS)), seed=seed)


def field_world(seed: int = 0) -> World:
    """The real run: a football field (grass) with the robot's own sensor and
    actuator imperfections. Fixed values, so checkpoints compare on one world."""
    rng = np.random.default_rng(4242 + seed)
    return World(label="field", **GRASS, motor_scale=(0.9,) * NUM_JOINTS,
                 kp_scale=tuple(float(v) for v in rng.uniform(0.92, 1.08, NUM_JOINTS)),
                 kd_scale=tuple(float(v) for v in rng.uniform(0.92, 1.08, NUM_JOINTS)),
                 latency_s=0.010, obs_noise=1.0, gyro_bias=(0.02, -0.02, 0.01), imu_tilt_deg=(1.0, -1.0),
                 encoder_bias=tuple(float(v) for v in rng.uniform(-0.01, 0.01, NUM_JOINTS)), seed=seed)


def s2r_world(seed: int = 0, scale: float = 1.0, latency: float = 0.015) -> World:
    """Sensor / actuator realism on the simulator's own ground."""
    rng = np.random.default_rng(777 + seed)
    return World(label="s2r", motor_scale=tuple(float(v) for v in rng.uniform(0.88, 0.95, NUM_JOINTS)),
                 kp_scale=tuple(float(v) for v in rng.uniform(0.9, 1.1, NUM_JOINTS)),
                 kd_scale=tuple(float(v) for v in rng.uniform(0.9, 1.1, NUM_JOINTS)),
                 latency_s=latency, obs_noise=1.0 * scale, gyro_bias=(0.03 * scale, 0.03 * scale, -0.02 * scale),
                 imu_tilt_deg=(1.5 * scale, 1.5 * scale),
                 encoder_bias=tuple(float(v) for v in rng.uniform(-0.015 * scale, 0.015 * scale, NUM_JOINTS)),
                 seed=seed)


@dataclass
class Scenario:
    name: str
    group: str                    # speed | ladder | gate | stress | tracking | mc | series | diag
    scene: str = "flat"           # flat | rough:<h>[:<len>[:<half width>[:<seed>]]] | curbs | blocks[:<seed>] | _scene_builder token
    duration: float = 8.0         # seconds AFTER the settle
    settle: float = 1.0           # zero-command seconds first (standing start)
    cmd: tuple | None = None      # constant (vx, vy, wz); else `program`
    program: str | None = None    # named command program (see command_program)
    program_args: dict = field(default_factory=dict)
    payload_kg: float = 0.0
    payload_com: tuple = (0.0, 0.0, 0.14)
    friction: float | None = None       # legacy alias of world.friction
    motor_scale: tuple | None = None    # legacy alias of world.motor_scale
    world: World = field(default_factory=World)
    push_at: float | None = None  # seconds after settle (latest time if push_when_steady)
    push_dir: float = 1.0         # +1 = push toward body +y (left), -1 = right
    push_force: float = PUSH_FORCE_N
    push_when_steady: bool = False  # push once vx >= 0.9 cmd for 0.5 s (or at push_at)
    stop_at_distance: float | None = None
    min_progress: float | None = None   # terrain: fraction of the commanded distance to cover
    gate: bool = False            # counts toward "stability met"
    transient: float = 2.0        # seconds after settle ignored by steady-state stats
    seed: int = 0
    spawn_yaw: float = 0.0
    ladder_v: float | None = None
    ladder_world: str | None = None
    note: str = ""

    def eff_world(self) -> World:
        w = self.world
        if self.friction is not None and w.friction is None:
            w = replace(w, friction=self.friction)
        if self.motor_scale is not None and w.motor_scale is None:
            w = replace(w, motor_scale=self.motor_scale)
        return w


# =========================================================================== #
# Scenes
# =========================================================================== #
CURB_X = [3.0 + 3.0 * k for k in range(6)]        # every heading must cross them
CURB_H = [0.05, 0.08, 0.10, 0.10, 0.08, 0.10]


def _scene_name(token: str) -> str:
    return "scene_lb3_" + "".join(c if c.isalnum() else "_" for c in token) + ".xml"


def _parse_rough(token: str) -> dict:
    parts = token.split(":")[1:]
    vals = [float(p) for p in parts]
    keys = ("h", "length", "half_width", "seed")
    d = {"h": 0.05, "length": 120.0, "half_width": 2.5, "seed": 0.0}
    d.update(dict(zip(keys, vals)))
    return d


def _course_xml(token: str) -> str:
    geoms = []
    if token.startswith("rough"):
        # A long strip of half-buried spheres (the training random_rough look,
        # as _scene_builder's 'uneven'), so every metre of a fast run is rough.
        # _scene_builder's 'uneven:<h>' field is only +-8 m: a 5 m/s run leaves it
        # after 1.6 s and the rest is flat ground.
        d = _parse_rough(token)
        rng = np.random.default_rng(int(d["seed"]) + 11)
        sp = 0.55
        k = 0
        for x in np.arange(1.2, d["length"], sp):
            for y in np.arange(-d["half_width"], d["half_width"] + 1e-9, sp):
                xx = x + float(rng.uniform(-0.35, 0.35)) * sp
                yy = y + float(rng.uniform(-0.35, 0.35)) * sp
                h = float(rng.uniform(0.35, 1.0)) * d["h"]
                r = 0.28 * float(rng.uniform(0.8, 1.4))
                geoms.append(f'    <geom name="bump_{k}" type="sphere" size="{r:.3f}" pos="{xx:.3f} {yy:.3f} '
                             f'{h - r:.4f}" material="stair" contype="1" conaffinity="1"/>')
                k += 1
    elif token == "curbs":
        for k, (x, h) in enumerate(zip(CURB_X, CURB_H)):
            geoms.append(f'    <geom name="curb_{k}" type="box" size="0.15 6.0 {h / 2:.4f}"'
                         f' pos="{x:.2f} 0 {h / 2:.4f}" material="stair" contype="1" conaffinity="1"/>')
    elif token.startswith("blocks"):
        seed = int(token.split(":")[1]) if ":" in token else 7
        rng = np.random.default_rng(seed)
        k = 0
        while k < 90:
            x = float(rng.uniform(2.5, 40.0)); y = float(rng.uniform(-3.0, 3.0))
            sx, sy = (float(v) for v in rng.uniform(0.15, 0.30, size=2))
            h = float(rng.choice([0.06, 0.08, 0.10]))
            geoms.append(f'    <geom name="block_{k}" type="box" size="{sx:.3f} {sy:.3f} {h / 2:.4f}"'
                         f' pos="{x:.3f} {y:.3f} {h / 2:.4f}" material="stair" contype="1" conaffinity="1"/>')
            k += 1
    else:
        raise ValueError(token)
    return (scenebuild._scene_header(f"dhav1w_lb3_{token}") + "  <worldbody>\n"
            + scenebuild._SCENE_LIGHT + scenebuild._FLOOR_GEOM + "\n".join(geoms)
            + "\n  </worldbody>\n</mujoco>\n")


def resolve_scene(token: str, write: bool = True) -> Path:
    """Scene MJCF for a token. Our own courses are written once (deterministic
    content) next to the robot MJCF; ``write=False`` reuses an existing file
    (worker processes, so parallel workers never write the same file)."""
    if token.startswith("rough") or token == "curbs" or token.startswith("blocks"):
        path = scenebuild.ROBOTS["dhav1w"][0] / _scene_name(token)
        if path.exists() and not write:
            return path
        xml = _course_xml(token)
        if path.exists() and path.read_text(encoding="utf-8") == xml:
            return path
        return scenebuild.write_scene(xml, _scene_name(token))
    return scenebuild.resolve_scene(token)


def build_model(sc: Scenario, world: World | None = None, write: bool = True) -> mujoco.MjModel:
    world = world or sc.eff_world()
    spec = mujoco.MjSpec.from_file(str(resolve_scene(sc.scene, write=write)))
    if sc.payload_kg > 0:
        body = spec.body("base").add_body(name="lb_payload", pos=list(map(float, sc.payload_com)))
        geom = body.add_geom(name="lb_payload_geom", type=mujoco.mjtGeom.mjGEOM_BOX,
                             size=[0.10, 0.08, 0.05], contype=0, conaffinity=0)
        geom.mass = float(sc.payload_kg)
    model = spec.compile()
    wheels = set(drv.FOOT_GEOM_NAMES)
    for g in range(model.ngeom):
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        is_wheel = nm in wheels
        # The wheel geoms carry priority 1, so their friction (all axes) and
        # solref are the contact's; sliding friction also goes on the world
        # geoms (equal priority takes the max, e.g. the trunk hitting the ground).
        if world.friction is not None and (is_wheel or model.geom_bodyid[g] == 0):
            model.geom_friction[g, 0] = float(world.friction)
        if is_wheel and world.rolling is not None:
            model.geom_friction[g, 2] = float(world.rolling)
        if is_wheel and world.solref_tc is not None:
            model.geom_solref[g, 0] = float(world.solref_tc)
    return model


# =========================================================================== #
# Command programs (closed loop: they see the robot state every policy tick).
# A program may set s["phase"] (e.g. "braking") and s["end"] (stop the rollout).
# =========================================================================== #
def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _ramp(t, v, ramp):
    return v * min(1.0, t / ramp) if ramp > 0 else v


def default_lead(v: float) -> float:
    """Seconds of straight running before a turn so the robot is at speed."""
    return 3.0 + 0.6 * abs(v)


def command_program(sc: Scenario, limits: dict) -> Callable:
    vx_max = limits["vx_max"]; wz_max = limits["wz_max"]
    a = sc.program_args
    if sc.cmd is not None:
        c = np.asarray(sc.cmd, dtype=np.float32)
        return lambda t, s: c
    if sc.program == "ramp":
        # RC stick pushed to a fixed position over `ramp` s, no steering.
        v = float(a.get("v", vx_max)); vy = float(a.get("vy", 0.0)); wz = float(a.get("wz", 0.0))
        ramp = float(a.get("ramp", 0.5))
        return lambda t, s: np.array([_ramp(t, v, ramp), _ramp(t, vy, ramp), _ramp(t, wz, ramp)],
                                     dtype=np.float32)
    if sc.program == "dash":
        # RC driver: throttle to `v` over `ramp` s, steers with yaw only to hold
        # the start line (pure pursuit, look-ahead grows with speed), like a calm
        # human. Options: `wobble` (rad/s) adds the small, late corrections of a
        # real driver; `brake_at` (m) releases the stick there (command -> 0
        # over `brake_ramp` s) and ends `hold` s later.
        v_set = float(a.get("v", vx_max)); ramp = float(a.get("ramp", 0.5))
        k_head = float(a.get("k_heading", 1.0)); wz_lim = min(wz_max, float(a.get("wz_lim", 0.6)))
        t_look = float(a.get("lookahead_s", 2.0))
        wob = float(a.get("wobble", 0.0)); wob_T = float(a.get("wobble_period", 3.0))
        wob_t0 = float(a.get("wobble_after", 3.0))
        brake_at = a.get("brake_at"); brake_ramp = float(a.get("brake_ramp", 0.2)); hold = float(a.get("hold", 4.0))
        st = {"tb": None}

        def f(t, s):
            vx = _ramp(t, v_set, ramp)
            if brake_at is not None and st["tb"] is None and s["x"] >= float(brake_at):
                st["tb"] = t
            if st["tb"] is not None:
                vx = v_set * max(0.0, 1.0 - (t - st["tb"]) / max(brake_ramp, 1e-3))
                s["phase"] = "braking"
                if t - st["tb"] >= hold:
                    s["end"] = True
            look = max(3.0, t_look * abs(s["vx_world"]))
            psi_d = math.atan2(-s["y"], look)
            wz = k_head * _wrap(psi_d - s["heading"])
            if wob > 0 and t > wob_t0 and st["tb"] is None:
                wz += wob * math.sin(2 * math.pi * (t - wob_t0) / wob_T)
            lim = wz_max if wob > 0 else wz_lim       # corrections may use the full stick
            return np.array([vx, 0.0, float(np.clip(wz, -lim, lim))], dtype=np.float32)
        return f
    if sc.program == "yaw_steps":
        # accelerate, then +w, 0, -w, 0 windows at constant forward command
        v = float(a["v"]); w = float(a["w"]); t0 = float(a.get("lead", default_lead(v)))
        win = float(a.get("win", 3.0)); ramp = float(a.get("ramp", 0.5))

        def f(t, s):
            wz = 0.0 if t < t0 else (w, 0.0, -w, 0.0)[int((t - t0) // win) % 4]
            return np.array([_ramp(t, v, ramp), 0.0, wz], dtype=np.float32)
        return f
    if sc.program == "slalom":
        v = float(a["v"]); w = float(a["w"]); period = float(a.get("period", 4.0))
        t0 = float(a.get("lead", default_lead(v))); ramp = float(a.get("ramp", 0.5))
        return lambda t, s: np.array(
            [_ramp(t, v, ramp), 0.0, w * math.sin(2 * math.pi * (t - t0) / period) if t > t0 else 0.0],
            dtype=np.float32)
    raise ValueError(f"unknown program {sc.program!r}")


def program_target_vx(sc: Scenario, limits: dict) -> float:
    if sc.cmd is not None:
        return float(sc.cmd[0])
    return float(sc.program_args.get("v", limits["vx_max"]))


# =========================================================================== #
# Rollout (mirrors eval_policy_dhav1w.rollout's obs / action / torque path)
# =========================================================================== #
def _short_geom(name: str) -> str:
    """'RL_calf_collision2' -> 'RL_calf', 'trunk_front_left_collision' -> 'trunk_front_left'."""
    s = name.replace("_collision", "")
    return s.rstrip("0123456789").rstrip("_") or name


def _scaled_actuator(rt, scale):
    actuator = copy.deepcopy(rt.actuator)
    s = np.asarray(scale, dtype=np.float64)
    actuator.effort = actuator.effort * s
    actuator.sat = actuator.sat * s
    with np.errstate(invalid="ignore", divide="ignore"):
        actuator.v_corner = np.where(actuator.active,
                                     actuator.v_nl * (1.0 + actuator.effort / actuator.sat), np.inf)
    return actuator


def _imu_rot(tilt_deg) -> np.ndarray:
    """IMU frame relative to the base for a (roll, pitch) mounting error."""
    r, p = (math.radians(float(v)) for v in tilt_deg)
    rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    return ry @ rx


def run(sc: Scenario, rt: "ev.PolicyRuntime", limits: dict, write_scene: bool = True) -> dict:
    """One rollout. Returns the policy-rate log (state at the start of each tick,
    plus contacts / power / saturation over the physics steps that follow it),
    the physics-rate wheel contacts (``con_hi``, every CON_EVERY steps) and the
    rollout's outcome (fall, finish, DNF, push time, self-contacts ...)."""
    world = sc.eff_world()
    model = build_model(sc, world, write=write_scene)
    data = mujoco.MjData(model)
    idx = ev.index_model(model)
    mass = float(mujoco.mj_getTotalmass(model))
    actuator = _scaled_actuator(rt, world.motor_scale) if world.motor_scale is not None else rt.actuator
    kp = np.asarray(rt.kp, dtype=np.float64) * (np.asarray(world.kp_scale) if world.kp_scale is not None else 1.0)
    kd = np.asarray(rt.kd, dtype=np.float64) * (np.asarray(world.kd_scale) if world.kd_scale is not None else 1.0)
    cmd_fn = command_program(sc, limits)
    target_vx = program_target_vx(sc, limits)
    rng = np.random.default_rng(10007 * (world.seed + 1) + 31 * sc.seed + 5)

    sim_dt = model.opt.timestep
    dec = max(1, int(round(rt.policy_dt / sim_dt)))
    n_settle = int(round(sc.settle / rt.policy_dt))
    n_ticks = n_settle + int(round(sc.duration / rt.policy_dt))
    lat_steps = int(round(world.latency_s / sim_dt))
    pos_mask = np.array([k == "position" for k in rt.per_joint_kind], dtype=bool)
    qi = np.asarray(idx.qpos_idx, dtype=int); di = np.asarray(idx.dof_idx, dtype=int)
    ai = np.asarray(idx.act_idx, dtype=int)
    jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINT_NAMES]
    jrange = np.array([model.jnt_range[j] for j in jids])
    jlimited = np.array([bool(model.jnt_limited[j]) for j in jids])
    enc = np.zeros(NUM_JOINTS)
    if world.encoder_bias is not None:
        enc = np.asarray(world.encoder_bias, dtype=np.float64).copy()
        enc[WHEEL_COLS] = 0.0
    gyro_b = np.asarray(world.gyro_bias, dtype=np.float64)
    imu_on = any(abs(v) > 0 for v in world.imu_tilt_deg)
    r_imu = _imu_rot(world.imu_tilt_deg)
    nz = float(world.obs_noise)

    gbody = np.asarray(model.geom_bodyid)
    robot_geom = gbody != 0
    gname = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}" for g in range(model.ngeom)]
    wheel_slot = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n): i
                  for i, n in enumerate(drv.FOOT_GEOM_NAMES)}
    trunk_geoms = {g for g in range(model.ngeom) if gname[g].startswith("trunk")}
    short = [_short_geom(n) for n in gname]
    clear_pairs = SelfContactProbe(model).clear_pairs
    f6 = np.zeros(6); fromto = np.zeros(6)

    mujoco.mj_resetData(model, data)
    qa = idx.floating_base_qadr
    data.qpos[qa + 2] = rt.spawn_z
    data.qpos[qa + 3:qa + 7] = (math.cos(0.5 * sc.spawn_yaw), 0.0, 0.0, math.sin(0.5 * sc.spawn_yaw))
    data.qpos[qi] = rt.default_joint_pos
    mujoco.mj_forward(model, data)

    import torch
    hist = np.zeros(rt.num_obs_history, dtype=np.float32); primed = False
    last_action = np.zeros(NUM_JOINTS, dtype=np.float32)
    targets = np.where(pos_mask, rt.default_joint_pos, 0.0).astype(np.float64)
    ctrl = targets.copy()
    pending: deque = deque()

    L = {k: [] for k in ("t", "x", "y", "z", "heading", "roll_deg", "pitch_deg", "tilt_deg", "vx_b", "vy_b",
                         "wz_b", "vx_world", "cmd_vx", "cmd_vy", "cmd_wz", "power", "power_pos", "self_hits")}
    phase_log, hits_log = [], []
    con_log, fn_log, tau_log, act_log, sat_log, q_log = [], [], [], [], [], []
    con_hi: list[int] = []
    con_t: list[float] = []
    self_contacts = 0; self_fmax = 0.0; self_pairs: dict = {}
    min_clear = float("inf"); min_clear_pair = None
    body_hit_counts: dict = {}
    fell = False; fell_at = None; fall_reason = None; finish_t = None; dnf = False
    push_world = np.zeros(3); push_t = None; push_k0 = None
    push_steps = int(round(PUSH_DURATION_S / sim_dt))
    launched = target_vx < 0.3; launched_t = 0.0 if launched else None
    vx_hist: list[float] = []
    x0 = y0 = None; infer_t = []
    s_state: dict = {}
    gstep = 0

    for tick in range(n_ticks):
        jpos = data.qpos[qi].astype(np.float64); jvel = data.qvel[di].astype(np.float64)
        rot = drv._rot_from_quat(data.xquat[idx.base_id])
        grav = rot.T @ np.array([0.0, 0.0, -1.0])
        angv = rot.T @ data.cvel[idx.base_id][:3]
        linv = drv.root_link_lin_vel_b(data, idx.base_id, rot)
        pos = data.xpos[idx.base_id].copy()
        heading = math.atan2(rot[1, 0], rot[0, 0])
        vw = rot @ np.asarray(linv, dtype=np.float64)
        roll, pitch = stab.roll_pitch(rot)
        t_rel = (tick - n_settle) * rt.policy_dt
        if tick == n_settle:
            x0, y0 = float(pos[0]), float(pos[1])
        s_state.update(x=float(pos[0]) - (x0 or 0.0), y=float(pos[1]) - (y0 or 0.0), heading=heading,
                       vx_world=float(vw[0]), vx_b=float(linv[0]), t=t_rel)
        s_state.pop("phase", None)
        cmd = np.zeros(3, dtype=np.float32) if tick < n_settle else np.asarray(cmd_fn(t_rel, s_state), np.float32)

        # ---- phase (for forensics): settle / launch / cruise / turn / push / braking / stand ----
        if tick >= n_settle:
            vx_hist.append(float(linv[0]))
            if not launched:
                n05 = int(round(0.5 / rt.policy_dt))
                plateau = (t_rel >= 2.0 and len(vx_hist) >= 2 * n05
                           and np.mean(vx_hist[-n05:]) - np.mean(vx_hist[-2 * n05:-n05]) < 0.05)
                if linv[0] >= 0.9 * target_vx or plateau or t_rel > 15.0:
                    launched, launched_t = True, t_rel
        if tick < n_settle:
            phase = "settle"
        elif "phase" in s_state:
            phase = s_state["phase"]
        elif push_t is not None and push_t <= t_rel < push_t + 1.5:
            phase = "push"
        elif abs(cmd[2]) > 0.15:
            phase = "turn"
        elif not launched:
            phase = "launch"
        elif abs(cmd[0]) < 0.05 and abs(cmd[1]) < 0.05 and abs(cmd[2]) < 0.05:
            phase = "stand"
        else:
            phase = "cruise"

        # ---- push (250 N x 0.1 s, perpendicular to the heading at push time) ----
        if sc.push_at is not None and push_t is None and tick >= n_settle:
            ready = (sc.push_when_steady and target_vx >= 0.3 and launched and launched_t is not None
                     and t_rel - launched_t >= 0.5)
            if ready or t_rel >= sc.push_at:
                push_t, push_k0 = t_rel, gstep
                push_world = sc.push_force * sc.push_dir * np.array([-math.sin(heading), math.cos(heading), 0.0])

        # ---- observation: training order raw -> (noise) -> clip -> scale, as eval_policy ----
        grav_m = grav.copy(); angv_m = angv.copy()
        if imu_on:
            grav_m = r_imu.T @ grav_m; angv_m = r_imu.T @ angv_m
        angv_m = angv_m + gyro_b
        jrel = jpos + enc - rt.default_joint_pos
        jv = jvel.copy()
        if nz > 0:
            angv_m = angv_m + rng.uniform(-1, 1, 3) * TRAIN_NOISE["base_ang_vel"] * nz
            grav_m = grav_m + rng.uniform(-1, 1, 3) * TRAIN_NOISE["projected_gravity"] * nz
            jrel = jrel + rng.uniform(-1, 1, NUM_JOINTS) * TRAIN_NOISE["joint_pos_rel"] * nz
            jv = jv + rng.uniform(-1, 1, NUM_JOINTS) * TRAIN_NOISE["joint_vel_rel"] * nz
        jrel = jrel.astype(np.float32); jrel[WHEEL_COLS] = 0.0
        jv = jv.astype(np.float32)
        jv_obs = jv[rt.legacy_jvel_perm] if rt.legacy_jvel_perm is not None else jv

        def term(name, raw, scale=1.0):
            c = rt.term_clips.get(name)
            if c is not None:
                raw = np.clip(raw, c[0], c[1])
            return raw * scale
        parts = [term("velocity_commands", cmd), term("base_ang_vel", angv_m.astype(np.float32), rt.ang_vel_scale),
                 term("projected_gravity", grav_m.astype(np.float32)), term("joint_pos_rel", jrel),
                 term("joint_vel_rel", jv_obs, rt.joint_vel_scale), term("last_action", last_action)]
        if rt.has_pose_cmd:
            parts.append(term("pose_commands", rt.cmd_pose))
        cur = np.concatenate(parts).astype(np.float32)
        if not primed and rt.backfill_history:
            hist = np.tile(cur, rt.num_obs_history // rt.num_one_step_obs)
        else:
            hist = np.concatenate([cur, hist[: rt.num_obs_history - rt.num_one_step_obs]])
        primed = True
        if not rt.is_v2:
            hist = np.clip(hist, -100.0, 100.0)
        net_in = drv._policy_input(hist.astype(np.float32), rt.history_layout,
                                   rt.num_one_step_obs, rt.has_pose_cmd)
        t_inf = time.perf_counter()
        with torch.no_grad():
            o = torch.from_numpy(net_in).unsqueeze(0)
            a = rt.policy.act_inference(o) if rt.kind == "mlp" else rt.policy(o)
        infer_t.append(time.perf_counter() - t_inf)
        act = a.squeeze(0).cpu().numpy().astype(np.float32)
        if not np.all(np.isfinite(act)):
            act = np.zeros(NUM_JOINTS, dtype=np.float32)
        if rt.raw_action_clip is not None:
            act = np.clip(act, -rt.raw_action_clip, rt.raw_action_clip)
        last_action = act.copy()
        new_t = targets.copy()
        for k in range(NUM_JOINTS):
            j = int(rt.action_to_joint[k])
            raw_t = (float(rt.default_joint_pos[j]) + float(act[k]) * float(rt.per_joint_scale[j])
                     if rt.per_joint_kind[j] == "position" else float(act[k]) * float(rt.per_joint_scale[j]))
            new_t[j] = float(np.clip(raw_t, rt.target_lo[j], rt.target_hi[j]))
        targets = new_t
        if lat_steps > 0:
            pending.append((gstep + lat_steps, new_t.copy()))
        else:
            ctrl = new_t

        # ---- physics for one policy tick ----
        p_acc = pp_acc = 0.0; tau_acc = np.zeros(NUM_JOINTS); sat_acc = np.zeros(NUM_JOINTS)
        con_cnt = np.zeros(4); n_cs = 0; fn_pk = np.zeros(4); hits: set = set(); self_n = 0
        trunk_hit = None
        for k in range(dec):
            while pending and pending[0][0] <= gstep:
                ctrl = pending.popleft()[1]
            q = data.qpos[qi]; dq = data.qvel[di]
            tau_des = np.where(pos_mask, kp * (ctrl - (q + enc)) - kd * dq, kd * (ctrl - dq))
            tau, lo, hi = actuator.clip(tau_des, dq)
            sat_acc += (np.abs(tau - tau_des) > 1e-6)
            data.ctrl[ai] = tau
            if push_k0 is not None and push_k0 <= gstep < push_k0 + push_steps:
                data.xfrc_applied[idx.base_id, :3] = push_world
            else:
                data.xfrc_applied[idx.base_id, :3] = 0.0
            mujoco.mj_step(model, data)
            pw = tau * dq
            p_acc += float(np.abs(pw).sum()); pp_acc += float(np.clip(pw, 0, None).sum())
            tau_acc += np.abs(tau)
            if gstep % CON_EVERY == 0:
                cn = 0
                fn_now = np.zeros(4)
                for ci in range(data.ncon):
                    c = data.contact[ci]
                    g1, g2 = c.geom1, c.geom2
                    r1, r2 = robot_geom[g1], robot_geom[g2]
                    if r1 and r2:                         # robot-robot = self-collision
                        self_n += 1
                        mujoco.mj_contactForce(model, data, ci, f6)
                        self_fmax = max(self_fmax, abs(float(f6[0])))
                        key = " | ".join(sorted((gname[g1], gname[g2])))
                        self_pairs[key] = self_pairs.get(key, 0) + 1
                        continue
                    if not (r1 or r2):
                        continue
                    g = g1 if r1 else g2
                    sl = wheel_slot.get(g)
                    if sl is not None:
                        cn |= 1 << sl
                        mujoco.mj_contactForce(model, data, ci, f6)
                        fn_now[sl] += abs(float(f6[0]))
                    elif g in trunk_geoms:
                        trunk_hit = short[g]
                    else:
                        hits.add(short[g])
                con_hi.append(cn); con_t.append(t_rel + k * sim_dt)
                for b in range(4):
                    if cn >> b & 1:
                        con_cnt[b] += 1
                n_cs += 1
                fn_pk = np.maximum(fn_pk, fn_now)
            if clear_pairs and gstep % CLEAR_EVERY == 0:
                for a_, b_ in clear_pairs:
                    d = mujoco.mj_geomDistance(model, data, a_, b_, 0.10, fromto)
                    if d == 0.0:
                        # cylinder-cylinder queries can return exactly 0 with the
                        # witness points apart: use their distance
                        d = float(np.linalg.norm(fromto[3:] - fromto[:3]))
                    if d < min_clear:
                        min_clear = d
                        min_clear_pair = " | ".join(sorted((gname[a_], gname[b_])))
            gstep += 1
            if trunk_hit:
                break
        nk = k + 1
        self_contacts += self_n
        for h in hits:
            body_hit_counts[h] = body_hit_counts.get(h, 0) + 1

        # ---- log (state at the start of the tick, window stats after it) ----
        L["t"].append(t_rel); L["x"].append(s_state["x"]); L["y"].append(s_state["y"]); L["z"].append(float(pos[2]))
        L["heading"].append(heading)
        L["roll_deg"].append(math.degrees(roll)); L["pitch_deg"].append(math.degrees(pitch))
        L["tilt_deg"].append(math.degrees(math.acos(max(-1.0, min(1.0, float(-grav[2]))))))
        L["vx_b"].append(float(linv[0])); L["vy_b"].append(float(linv[1])); L["wz_b"].append(float(angv[2]))
        L["vx_world"].append(float(vw[0]))
        L["cmd_vx"].append(float(cmd[0])); L["cmd_vy"].append(float(cmd[1])); L["cmd_wz"].append(float(cmd[2]))
        L["power"].append(p_acc / nk); L["power_pos"].append(pp_acc / nk); L["self_hits"].append(self_n)
        phase_log.append(phase); hits_log.append(";".join(sorted(hits)))
        con_log.append(con_cnt / max(n_cs, 1)); fn_log.append(fn_pk)
        tau_log.append(tau_acc / nk); act_log.append(act); sat_log.append(sat_acc / nk)
        q_log.append(data.qpos[qi].copy())

        # ---- fall / finish / stall ----
        att = stab.attitude_fall(roll, pitch, FALL_TILT_DEG)
        if trunk_hit:
            fell, fall_reason = True, f"trunk ({trunk_hit}) touched the ground / an obstacle"
        elif att:
            fell, fall_reason = True, att
        if fell:
            fell_at = t_rel
            break
        if s_state.get("end"):
            break
        if sc.stop_at_distance and tick >= n_settle:
            if finish_t is None and s_state["x"] >= sc.stop_at_distance:
                finish_t = t_rel
                if sc.program_args.get("brake_at") is None:
                    break
            back = int(round(10.0 / rt.policy_dt))
            if (finish_t is None and t_rel > 15.0 and len(L["x"]) > back
                    and s_state["x"] - L["x"][-back] < 1.0):
                dnf = True
                break
    if sc.stop_at_distance and finish_t is None and not fell:
        dnf = True

    out = {k: np.asarray(v, dtype=np.float64) for k, v in L.items()}
    out.update(
        phase=phase_log, body_hits=hits_log, con_frac=np.asarray(con_log), fn_peak=np.asarray(fn_log),
        tau=np.asarray(tau_log), actions=np.asarray(act_log), sat=np.asarray(sat_log), q=np.asarray(q_log),
        con_hi=np.asarray(con_hi, dtype=np.uint8), con_t=np.asarray(con_t, dtype=np.float64),
        con_dt=CON_EVERY * sim_dt, mass=mass, weight_n=mass * G, fell=fell, fell_at=fell_at,
        fall_reason=fall_reason, finish_t=finish_t, dnf=dnf, push_t=push_t, push_dir=sc.push_dir,
        self_contacts=int(self_contacts), self_fmax=float(self_fmax), self_clearance=float(min_clear),
        self_clearance_pair=min_clear_pair, self_pairs=self_pairs, body_hit_counts=body_hit_counts,
        jrange=jrange, jlimited=jlimited,
        infer_ms=float(np.median(infer_t) * 1e3) if infer_t else float("nan"),
        infer_ms_p99=float(np.percentile(infer_t, 99) * 1e3) if infer_t else float("nan"),
        policy_dt=rt.policy_dt, sim_dt=sim_dt, world=world.describe(), latency_steps=lat_steps,
        launched_t=launched_t, target_vx=target_vx,
    )
    return out


# =========================================================================== #
# Per-scenario metrics and checks
# =========================================================================== #
def _f(v, nd=4):
    return stab._fin(v, nd)


def _win(log, t0, t1):
    t = log["t"]
    return (t >= t0) & (t < t1)


def _moving_max(v, n):
    if len(v) == 0:
        return float("nan")
    if len(v) < n or n < 1:
        return float(np.max(v))
    c = np.convolve(v, np.ones(n) / n, mode="valid")
    return float(c.max())


def _check(checks: list, name: str, ok, level: str, value=None, limit=None, msg: str = "") -> None:
    checks.append({"check": name, "ok": bool(ok), "level": level, "value": _f(value, 3)
                   if isinstance(value, (int, float, np.floating)) else value, "limit": limit, "msg": msg})


def joint_audit(log: dict, mask: np.ndarray) -> dict:
    """Joint-stop margin (min over the window), share of ticks with any joint past
    its stop, which joints and how deep, rear calves separately."""
    q = log["q"][mask] if mask.any() else log["q"]
    if not len(q):
        return {}
    jr = log["jrange"]; lim = log["jlimited"]
    names = [n for n, l in zip(JOINT_NAMES, lim) if l]
    marg = np.minimum(q[:, lim] - jr[lim, 0], jr[lim, 1] - q[:, lim])
    col = int(np.unravel_index(int(np.argmin(marg)), marg.shape)[1])
    past = marg < 0
    by = {names[c]: _f(past[:, c].mean(), 3) for c in range(marg.shape[1]) if past[:, c].any()}
    rear = [c for c, n in enumerate(names) if n in ("RL_calf_joint", "RR_calf_joint")]
    return {"joint_margin_min_rad": _f(marg.min()), "joint_margin_min_joint": names[col],
            "past_stop_frac": _f(past.any(1).mean()), "past_stop_by_joint": by,
            "past_stop_depth_max_rad": _f(max(0.0, -float(marg.min()))),
            "rear_calf_past_frac": _f(past[:, rear].any(1).mean()) if rear else None}


def gait_window(log: dict, t0: float, t1: float) -> dict:
    """``_stability.contact_gait`` on the physics-rate wheel contacts in [t0, t1)."""
    ct = log["con_t"]; ch = log["con_hi"]
    m = (ct >= t0) & (ct < t1)
    if m.sum() < 50:
        return {}
    bits = ch[m]
    con = np.stack([(bits >> b) & 1 for b in range(4)], axis=1)
    return stab.contact_gait(con, log["con_dt"])


def _steady_mask(sc: Scenario, log: dict, L: dict) -> np.ndarray:
    t = log["t"]
    if sc.group == "ladder" or sc.ladder_v is not None:
        return t >= max(sc.transient, sc.duration - L["ladder_window_s"])
    if sc.program == "dash":
        ph = np.asarray(log["phase"])
        m = (ph == "cruise") | (ph == "turn")
        if m.sum() > 25:
            return m
    m = t >= sc.transient
    return m if m.any() else t >= 0


def metrics(sc: Scenario, log: dict, L: dict | None = None) -> dict:
    L = L or LIMITS
    t = log["t"]
    m = {"name": sc.name, "group": sc.group, "gate": sc.gate, "scene": sc.scene, "world": log["world"],
         "note": sc.note, "ladder_v": sc.ladder_v, "ladder_world": sc.ladder_world,
         "fell": bool(log["fell"]), "fell_at": log["fell_at"], "fall_reason": log["fall_reason"],
         "dnf": bool(log.get("dnf", False)), "push_t": _f(log.get("push_t"), 2),
         "self_contacts": log["self_contacts"], "self_fmax_n": _f(log["self_fmax"], 1),
         "self_clearance_m": _f(log["self_clearance"], 4) if np.isfinite(log["self_clearance"]) else None,
         "self_clearance_pair": log.get("self_clearance_pair"),
         "self_top_pair": (max(log["self_pairs"].items(), key=lambda kv: kv[1])[0] if log["self_pairs"] else None),
         "body_hits": dict(sorted(log["body_hit_counts"].items(), key=lambda kv: -kv[1])[:6]),
         "infer_ms": _f(log["infer_ms"], 3), "infer_ms_p99": _f(log["infer_ms_p99"], 3)}
    if len(t) == 0:
        m["checks"] = []; m["status"] = "FAIL"; m["fail_reasons"] = ["no ticks"]
        return m
    dt = log["policy_dt"]
    run_mask = t >= 0
    if not run_mask.any():
        run_mask = np.ones_like(t, dtype=bool)
    ss = _steady_mask(sc, log, L) & run_mask
    if not ss.any():
        ss = run_mask
    m["steady_window_s"] = _f(ss.sum() * dt, 2)

    # ---- attitude: worst roll / pitch, margin to the 70 deg cutoff, near-fall episodes ----
    r, p = log["roll_deg"], log["pitch_deg"]
    m.update(stab.attitude_summary(t, r, p, log["x"]))
    m["max_tilt_deg"] = _f(log["tilt_deg"].max(), 2)
    m["near_fall_episodes"] = stab.near_fall_episodes(t, r, p, stab.WARN_TILT_DEG, log["x"], log["y"],
                                                      log["phase"], log["vx_b"])[:8]

    # ---- hardware audit ----
    leg_sat = log["sat"][run_mask][:, LEG_COLS]
    whl_sat = log["sat"][run_mask][:, WHEEL_COLS]
    m["leg_sat_frac_max"] = _f(leg_sat.mean(0).max()) if leg_sat.size else 0.0
    m["leg_sat_joint"] = JOINT_NAMES[LEG_COLS[int(np.argmax(leg_sat.mean(0)))]] if leg_sat.size else None
    m["wheel_sat_frac_mean"] = _f(whl_sat.mean()) if whl_sat.size else 0.0
    m.update(joint_audit(log, run_mask))
    a = log["actions"][run_mask]
    if len(a) > 32:
        f = np.fft.rfftfreq(len(a), dt); P = np.abs(np.fft.rfft(a - a.mean(0), axis=0)) ** 2
        m["action_hf_frac"] = _f((P[f > 10.0].sum(0) / np.maximum(P.sum(0), 1e-12)).max())
        m["action_rate_rms"] = _f(np.sqrt(np.mean(np.diff(a, axis=0) ** 2)))
    m["action_abs_max"] = _f(np.abs(a).max()) if len(a) else None

    # ---- tracking, steadiness, CoT ----
    vx, vy, wz = log["vx_b"], log["vy_b"], log["wz_b"]
    cvx, cvy, cwz = log["cmd_vx"], log["cmd_vy"], log["cmd_wz"]
    m["vx_mean"] = _f(vx[ss].mean()); m["vy_mean"] = _f(vy[ss].mean()); m["wz_mean"] = _f(wz[ss].mean())
    m["vx_p05"] = _f(np.percentile(vx[ss], 5)); m["vx_p95"] = _f(np.percentile(vx[ss], 95))
    m["vx_err_rms"] = _f(np.sqrt(np.mean((vx - cvx)[ss] ** 2)))
    m["vy_err_rms"] = _f(np.sqrt(np.mean((vy - cvy)[ss] ** 2)))
    m["wz_err_rms"] = _f(np.sqrt(np.mean((wz - cwz)[ss] ** 2)))
    m["cmd_vx"] = _f(cvx[ss].mean()); m["cmd_vy"] = _f(cvy[ss].mean()); m["cmd_wz"] = _f(cwz[ss].mean())
    m["roll_std_deg"] = _f(r[ss].std(), 3); m["pitch_std_deg"] = _f(p[ss].std(), 3)
    m["roll_mean_deg"] = _f(r[ss].mean(), 3); m["pitch_mean_deg"] = _f(p[ss].mean(), 3)
    m["steady_roll_max_deg"] = _f(np.abs(r[ss]).max(), 2); m["steady_pitch_max_deg"] = _f(np.abs(p[ss]).max(), 2)
    m["height_mean_m"] = _f(log["z"][ss].mean()); m["height_std_m"] = _f(log["z"][ss].std())
    m["vz_rms"] = _f(np.sqrt(np.mean(np.gradient(log["z"][ss], dt) ** 2))) if ss.sum() > 3 else None
    P = log["power"]
    e = float(P[run_mask].sum() * dt)
    xr, yr = log["x"][run_mask], log["y"][run_mask]
    dist = float(np.hypot(xr[-1] - xr[0], yr[-1] - yr[0])) if len(xr) > 1 else 0.0
    m["distance_m"] = _f(dist, 2)
    m["x_final_m"] = _f(log["x"][-1], 2)
    m["cot_energy"] = _f(e / (log["mass"] * G * dist)) if dist > 1.0 else None
    m["cot_energy_pos"] = _f(float(log["power_pos"][run_mask].sum() * dt) / (log["mass"] * G * dist)) \
        if dist > 1.0 else None
    v_ss = float(np.hypot(log["vx_world"][ss], np.gradient(log["y"], dt)[ss] if len(t) > 2 else 0.0).mean())
    m["cot_power"] = _f(float(P[ss].mean()) / (log["mass"] * G * v_ss)) if v_ss > 0.2 else None
    m["power_mean_w"] = _f(P[ss].mean(), 1)
    gt = t[ss]
    m["gait"] = gait_window(log, float(gt[0]), float(gt[-1]) + dt) if gt.size else {}

    # ---- scenario-specific ----
    checks: list = []
    if sc.program == "dash":
        vxw = log["vx_world"][run_mask]
        m["top_speed_1s"] = _f(_moving_max(vxw, int(round(1.0 / dt))), 3)
        m["finish_s"] = _f(log["finish_t"], 2)
        m["avg_speed_100m"] = _f(sc.stop_at_distance / log["finish_t"], 3) \
            if (log["finish_t"] and sc.stop_at_distance) else None
        m["lateral_dev_max_m"] = _f(np.abs(log["y"][run_mask]).max(), 3)
        top = m["top_speed_1s"] or 0.0
        reach = np.flatnonzero(vxw >= 0.9 * top) if top > 0 else np.array([])
        m["t_to_90pct_s"] = _f(t[run_mask][reach[0]], 2) if reach.size else None
        m["launch_max_pitch_deg"] = _f(np.abs(p[run_mask][: int(2.0 / dt)]).max(), 2)
        m["launch_max_tilt_deg"] = _f(log["tilt_deg"][run_mask][: int(2.0 / dt)].max(), 2)
        if sc.stop_at_distance:
            _check(checks, "finished the dash", not m["dnf"], "FAIL",
                   msg="did not reach the line (stalled or timed out)" if m["dnf"] else "")
        _check(checks, "line holding", (m["lateral_dev_max_m"] or 0) <= L["dash_lat_dev_m"], "WARN",
               m["lateral_dev_max_m"], L["dash_lat_dev_m"], "max |y| from the start line [m]")
        ph = np.asarray(log["phase"])
        brk = ph == "braking"
        if brk.any():
            kb = int(np.flatnonzero(brk)[0])
            m["brake_from_mps"] = _f(log["vx_b"][kb], 2)
            vb = np.abs(log["vx_b"][kb:])
            stop = np.flatnonzero(vb < 0.3)
            m["stop_time_s"] = _f(t[kb + stop[0]] - t[kb], 2) if stop.size else None
            m["stop_distance_m"] = _f(log["x"][kb + stop[0]] - log["x"][kb], 2) if stop.size else None
            m["brake_max_pitch_deg"] = _f(np.abs(p[kb:]).max(), 2)
            m["brake_max_tilt_deg"] = _f(log["tilt_deg"][kb:].max(), 2)
            m["residual_vx"] = _f(np.abs(log["vx_b"][-25:]).mean(), 3)
            _check(checks, "stops after the stick is released", (m["residual_vx"] or 0) <= L["stop_residual_mps"],
                   "WARN", m["residual_vx"], L["stop_residual_mps"], "|vx| over the last 0.5 s")
            _check(checks, "braking attitude", (m["brake_max_tilt_deg"] or 0) <= L["brake_tilt_deg"], "WARN",
                   m["brake_max_tilt_deg"], L["brake_tilt_deg"], "max tilt while braking [deg]")
    if sc.program == "yaw_steps":
        a_ = sc.program_args; v_ = float(a_["v"])
        t0, win, w = a_.get("lead", default_lead(v_)), a_.get("win", 3.0), a_["w"]

        def wmean(k0, key="wz_b"):
            msk = _win(log, t0 + k0 * win + 1.0, t0 + (k0 + 1) * win)
            return float(log[key][msk].mean()) if msk.any() else float("nan")
        left, zero1, right, zero2 = wmean(0), wmean(1), wmean(2), wmean(3)
        base = np.nanmean([zero1, zero2]) if np.isfinite([zero1, zero2]).any() else 0.0
        m["yaw_left_ratio"] = _f((left - base) / w) if np.isfinite(left) else None
        m["yaw_right_ratio"] = _f((base - right) / w) if np.isfinite(right) else None
        m["yaw_drift_rads"] = _f(base)
        # against the safe target too: the command clipped to lat_acc_safe / v
        # (what gait_sprint5's yaw rewards pay for), so a policy that turns as
        # hard as is safe at 6 m/s is not read as unresponsive
        w_safe = min(w, L["yaw_lat_acc_safe"] / max(v_, 0.1))
        m["yaw_safe_target"] = _f(w_safe, 3)
        m["yaw_left_ratio_safe"] = _f((left - base) / w_safe) if np.isfinite(left) else None
        m["yaw_right_ratio_safe"] = _f((base - right) / w_safe) if np.isfinite(right) else None
        pre = _win(log, t0 - 1.5, t0); turn = _win(log, t0 + 1.0, t0 + win) | _win(log, t0 + 2 * win + 1.0, t0 + 3 * win)
        m["speed_kept_in_turn"] = (_f(log["vx_b"][turn].mean() / max(log["vx_b"][pre].mean(), 1e-3))
                                   if pre.any() and turn.any() else None)
        tw = t >= t0
        if tw.any():
            alat = np.abs(log["vx_b"][tw] * log["wz_b"][tw])
            m["lat_accel_peak"] = _f(alat.max(), 2)
            m["turn_roll_max_deg"] = _f(np.abs(r[tw]).max(), 2)
        if not m["fell"]:
            for side in ("left", "right"):
                v = m.get(f"yaw_{side}_ratio_safe")
                _check(checks, f"turns {side} at speed", v is not None and v >= L["yaw_safe_ratio"], "WARN", v,
                       L["yaw_safe_ratio"], f"achieved / safe yaw rate (raw ratio {m.get(f'yaw_{side}_ratio')})")
    if sc.program == "slalom" and not m["fell"]:
        tw = t >= sc.program_args.get("lead", default_lead(float(sc.program_args["v"])))
        if tw.any():
            m["lat_accel_peak"] = _f(np.abs(log["vx_b"][tw] * log["wz_b"][tw]).max(), 2)
            m["wz_track_err_rms"] = _f(np.sqrt(np.mean((log["wz_b"] - log["cmd_wz"])[tw] ** 2)), 3)
    if sc.push_at is not None and log.get("push_t") is not None and not m["fell"]:
        tp = log["push_t"]
        after = t >= tp
        win_ = after & (t <= tp + 1.5)
        if win_.any():
            m["push_peak_vy"] = _f(np.abs(log["vy_b"][win_]).max(), 3)
            m["push_max_tilt_deg"] = _f(log["tilt_deg"][win_].max(), 2)
            calm = after & (np.abs(log["vy_b"]) < 0.2) & (np.abs(log["wz_b"] - log["cmd_wz"]) < 0.3) & (t > tp + 0.2)
            m["push_recovery_s"] = _f(t[calm][0] - tp, 2) if calm.any() else None
            m["push_heading_change_rad"] = _f(np.abs(_wrap(log["heading"][win_] - np.interp(tp, t, log["heading"]))).max(), 3)
            m["push_vx_dip"] = _f(np.interp(tp, t, log["vx_b"]) - log["vx_b"][win_].min(), 3)
            rec = m["push_recovery_s"]
            _check(checks, "recovers from the push", rec is not None and rec <= L["push_recover_s"], "WARN",
                   rec, L["push_recover_s"], "s to |vy| < 0.2 m/s")
    if sc.name == "stand":
        qf = log["q"][-25:].mean(0)
        m["posture_err_rms_rad"] = _f(np.sqrt(np.mean((qf[LEG_COLS] - _DEFAULT_POSE[LEG_COLS]) ** 2)))
        worst = int(np.argmax(np.abs(qf[LEG_COLS] - _DEFAULT_POSE[LEG_COLS])))
        m["posture_worst_joint"] = JOINT_NAMES[LEG_COLS[worst]]
        m["posture_worst_err_rad"] = _f(qf[LEG_COLS][worst] - _DEFAULT_POSE[LEG_COLS][worst])
        m["stand_drift_m"] = _f(np.hypot(log["x"][-1], log["y"][-1]))
        m["stand_tilt_deg"] = _f(log["tilt_deg"][-25:].mean(), 2)
        m["stand_height_m"] = _f(log["z"][-25:].mean())
        _check(checks, "stands in the calibrated pose", m["posture_err_rms_rad"] <= L["posture_err_rad"], "WARN",
               m["posture_err_rms_rad"], L["posture_err_rad"],
               f"rms leg offset from default_joint_pos [rad], worst {m['posture_worst_joint']}")
        _check(checks, "no drift at zero command", m["stand_drift_m"] <= L["stand_drift_m"], "WARN",
               m["stand_drift_m"], L["stand_drift_m"], "[m] over the run")
        _check(checks, "level at rest", m["stand_tilt_deg"] <= L["stand_tilt_deg"], "WARN",
               m["stand_tilt_deg"], L["stand_tilt_deg"], "[deg]")
    if sc.min_progress is not None:
        cmd_dist = float(np.sum(np.clip(cvx[run_mask], 0, None)) * dt)
        m["progress_frac"] = _f(max(0.0, log["x"][-1]) / max(cmd_dist, 1e-6), 3)
        _check(checks, "terrain progress", m["fell"] or (m["progress_frac"] or 0) >= sc.min_progress, "FAIL",
               m["progress_frac"], sc.min_progress, "fraction of the commanded distance covered")
    if sc.scene == "curbs":
        xf = float(log["x"][-1])
        m["curbs_cleared"] = int(sum(1 for cx in CURB_X if xf > cx + 0.4))
        _check(checks, "clears every curb", m["fell"] or m["curbs_cleared"] == len(CURB_X), "FAIL",
               m["curbs_cleared"], len(CURB_X), "curbs with the base 0.4 m past them")
    if sc.scene.startswith(("curbs", "blocks", "rough")):
        m["obstacle_body_contacts"] = int(sum(log["body_hit_counts"].values()))

    # ---- generic checks ----
    _check(checks, "no fall", not m["fell"], "FAIL", None, None, m["fall_reason"] or "")
    tw = m.get("tilt_worst_deg") or 0.0
    if sc.group != "tracking":
        _check(checks, "no near-fall", m["fell"] or tw < L["near_fall_deg"], "FAIL", tw, L["near_fall_deg"],
               "max |roll| or |pitch| [deg]")
    _check(checks, "no self-collision", m["self_contacts"] == 0, "FAIL", m["self_contacts"], 0,
           m["self_top_pair"] or "")
    jm = m.get("joint_margin_min_rad")
    _check(checks, "joint stops respected", jm is None or jm >= L["joint_margin_rad"], "WARN", jm,
           L["joint_margin_rad"], f"min margin [rad] ({m.get('joint_margin_min_joint')}), "
                                  f"past the stop {100 * (m.get('past_stop_frac') or 0):.1f} % of the run")
    _check(checks, "leg torque headroom", (m["leg_sat_frac_max"] or 0) <= L["leg_sat_frac"], "WARN",
           m["leg_sat_frac_max"], L["leg_sat_frac"], f"saturated share ({m['leg_sat_joint']})")
    _check(checks, "smooth actions", (m.get("action_hf_frac") or 0) <= L["action_hf_frac"], "WARN",
           m.get("action_hf_frac"), L["action_hf_frac"], "action power above 10 Hz")
    if sc.ladder_v is not None:
        ladder_grade(m, sc, checks, L)
    m["checks"] = checks
    finalize_status(m)
    return m


def finalize_status(m: dict) -> None:
    fails = [c for c in m["checks"] if c["level"] == "FAIL" and not c["ok"]]
    warns = [c for c in m["checks"] if c["level"] == "WARN" and not c["ok"]]
    m["status"] = "FAIL" if fails else ("WARN" if warns else "PASS")
    m["fail_reasons"] = [_check_text(c) for c in fails]
    m["warn_reasons"] = [_check_text(c) for c in warns]


def _check_text(c: dict) -> str:
    s = c["check"]
    if c.get("value") is not None and c.get("limit") is not None:
        s += f" ({c['value']} vs {c['limit']})"
    if c.get("msg"):
        s += f": {c['msg']}"
    return s


def ladder_grade(m: dict, sc: Scenario, checks: list, L: dict) -> None:
    """Grade one ladder rung. FAIL = unsafe at this speed; WARN = not a clean
    gait; tracking is reported separately (a rung the policy cannot reach is
    'under', not unstable)."""
    v = float(sc.ladder_v)
    g = m.get("gait") or {}
    _check(checks, "steady attitude bounded", m["fell"] or (m.get("steady_roll_max_deg") or 0) <= L["ladder_tilt_fail_deg"]
           and (m.get("steady_pitch_max_deg") or 0) <= L["ladder_tilt_fail_deg"], "FAIL",
           max(m.get("steady_roll_max_deg") or 0, m.get("steady_pitch_max_deg") or 0), L["ladder_tilt_fail_deg"],
           "max |roll|/|pitch| at steady speed [deg]")
    _check(checks, "roll steadiness", (m.get("roll_std_deg") or 0) <= L["ladder_roll_std_deg"], "WARN",
           m.get("roll_std_deg"), L["ladder_roll_std_deg"], "roll std [deg]")
    _check(checks, "pitch steadiness", (m.get("pitch_std_deg") or 0) <= L["ladder_pitch_std_deg"], "WARN",
           m.get("pitch_std_deg"), L["ladder_pitch_std_deg"], "pitch std [deg]")
    _check(checks, "roll peaks", (m.get("steady_roll_max_deg") or 0) <= L["ladder_roll_max_deg"], "WARN",
           m.get("steady_roll_max_deg"), L["ladder_roll_max_deg"], "max |roll| [deg]")
    _check(checks, "pitch peaks", (m.get("steady_pitch_max_deg") or 0) <= L["ladder_pitch_max_deg"], "WARN",
           m.get("steady_pitch_max_deg"), L["ladder_pitch_max_deg"], "max |pitch| [deg]")
    if g:
        if g.get("bounce_share") is not None:
            _check(checks, "no landing bounce", g["bounce_share"] <= L["ladder_bounce_share"], "WARN",
                   g["bounce_share"], L["ladder_bounce_share"], "re-touches 10-40 ms after lift-off / all touchdowns")
        _check(checks, "no long flight", (g.get("longest_flight_s") or 0) <= L["ladder_flight_s"], "WARN",
               g.get("longest_flight_s"), L["ladder_flight_s"], "all four wheels off [s]")
    _check(checks, "no side slip", abs(m.get("vy_mean") or 0) <= L["ladder_vy_abs"], "WARN",
           m.get("vy_mean"), L["ladder_vy_abs"], "mean vy [m/s]")
    _check(checks, "no yaw drift", abs(m.get("wz_mean") or 0) <= L["ladder_wz_drift"], "WARN",
           m.get("wz_mean"), L["ladder_wz_drift"], "mean yaw rate at zero yaw command [rad/s]")
    _check(checks, "joint time past the stop", (m.get("past_stop_frac") or 0) <= L["past_stop_frac"], "WARN",
           m.get("past_stop_frac"), L["past_stop_frac"], "share of ticks with a joint past its stop")
    vxm = m.get("vx_mean") or 0.0
    tol = L["ladder_track_tol"] * v + 0.05
    m["tracks"] = bool(not m["fell"] and abs(vxm - v) <= tol)
    m["track_ratio"] = _f(vxm / v, 3) if v > 0 else None


_DEFAULT_POSE = np.zeros(NUM_JOINTS)


# =========================================================================== #
# Suite
# =========================================================================== #
def ladder_speeds(vmax: float, step: float, top: float | None = None) -> list[float]:
    top = float(top if top is not None else vmax)
    vs = [round(float(v), 3) for v in np.arange(step, top + 1e-6, step)]
    if not vs or abs(vs[-1] - top) > 1e-6:
        vs.append(round(top, 3))
    return vs


def _t_reach(v: float) -> float:
    """Generous time to reach a forward speed from standing (plateau detection
    handles policies that get there sooner)."""
    return 3.0 + abs(v) / 1.5


def build_suite(limits: dict, args) -> list[Scenario]:
    vmax = limits["vx_max"]; ymax = limits["vy_max"]; wmax = limits["wz_max"]
    quick = bool(getattr(args, "quick", False))
    v_hi = round(0.8 * vmax, 2); v_mid = round(0.5 * vmax, 2); v_top = round(0.9 * vmax, 2)
    L = getattr(args, "_limits", LIMITS)
    S: list[Scenario] = []
    t_dash = min(240.0, 1.5 * DASH_DISTANCE_M / max(vmax, 0.3) + 10.0)

    def dash(name, gate=True, **kw):
        pa = dict(kw.pop("program_args", {}))
        S.append(Scenario(name, "speed", program="dash", program_args=pa, duration=kw.pop("duration", t_dash),
                          stop_at_distance=kw.pop("stop_at_distance", DASH_DISTANCE_M), gate=gate, **kw))

    # ---- SPEED: the real run, 100 m from standing ----
    dash("dash100", note="nominal 100 m dash (the leaderboard number)")
    dash("dash100_pl10", payload_kg=10.0, payload_com=(0.0, 0.0, 0.14), note="10 kg on top, COM +14 cm")
    if not quick:
        dash("dash100_pl10_rear", payload_kg=10.0, payload_com=(-0.07, 0.07, 0.14), note="10 kg, COM rear-left corner")
        dash("dash100_pl10_front", payload_kg=10.0, payload_com=(0.07, -0.07, 0.14), note="10 kg, COM front-right corner")
    dash("dash100_stop", program_args={"brake_at": DASH_DISTANCE_M, "brake_ramp": 0.2, "hold": 4.0},
         duration=t_dash + 5.0, note="stick released at 100 m: braking from top speed, then standing")
    if not quick:
        dash("dash100_slam", program_args={"ramp": 0.05}, note="throttle slammed to full (0.05 s)")
        dash("dash100_wobble", program_args={"wobble": 0.3, "wobble_period": 3.0},
             note="driver yaw corrections +-0.3 rad/s at speed")
    dash("dash100_field", scene="rough:0.02:120:2.5:1", world=field_world(0),
         note="football field: grass, 2 cm bumps, latency, sensor noise/bias, motors x0.9")
    dash("dash100_s2r", world=s2r_world(0), note="sim-to-real on flat: latency 15 ms, noise, IMU/encoder bias, "
                                                 "gain error, motors x0.88-0.95")

    # ---- LADDER: every speed up to vmax (or --ladder-max) ----
    step = float(getattr(args, "ladder_step", None) or (1.0 if quick else 0.5))
    top = getattr(args, "ladder_max", None)
    worlds = list(getattr(args, "ladder_worlds", None) or ["nominal", "field"])
    for wname in worlds:
        wobj = {"nominal": World(), "field": field_world(0), "s2r": s2r_world(0),
                "grass": World(label="grass", **GRASS, motor_scale=(0.9,) * NUM_JOINTS)}[wname]
        for v in ladder_speeds(vmax, step, top):
            win = L["ladder_window_s"]
            dur = _t_reach(v) + win
            S.append(Scenario(f"ladder_{wname}_v{v:g}", "ladder", program="ramp", program_args={"v": v, "ramp": 0.5},
                              duration=dur, transient=dur - win, world=wobj, ladder_v=v, ladder_world=wname,
                              gate=(wname == "nominal" and v <= vmax + 1e-6),
                              note=f"constant {v:g} m/s, {wobj.describe()}"))

    # ---- STABILITY GATE ----
    S.append(Scenario("stand", "gate", cmd=(0.0, 0.0, 0.0), duration=6.0, gate=True,
                      note="zero command: back to the calibrated stance"))
    coms = [(0.07, 0.0, 0.14), (-0.07, 0.0, 0.14), (0.0, 0.07, 0.14), (0.0, -0.07, 0.14)]
    for cx, cy, cz in (coms[:2] if quick else coms):
        dur = _t_reach(v_hi) + 5.0
        S.append(Scenario(f"payload_com_x{cx:+.2f}_y{cy:+.2f}", "gate", program="ramp", program_args={"v": v_hi},
                          duration=dur, transient=dur - 5.0, payload_kg=10.0, payload_com=(cx, cy, cz), gate=True,
                          note=f"10 kg, COM ({cx:+.2f}, {cy:+.2f}, {cz:+.2f}) at {v_hi:g} m/s"))
    push_speeds = (0.0, v_top) if quick else (0.0, v_mid, v_top)
    for v in push_speeds:
        for d in ((1.0,) if quick and v == 0.0 else (1.0, -1.0)):
            if v == 0.0:
                S.append(Scenario(f"push_{'L' if d > 0 else 'R'}_v0", "gate", cmd=(0.0, 0.0, 0.0), duration=6.0,
                                  push_at=2.5, push_dir=d, gate=True, note="250 N x 0.1 s while standing"))
            else:
                late = _t_reach(v) + 2.0
                S.append(Scenario(f"push_{'L' if d > 0 else 'R'}_v{v:g}", "gate", program="ramp",
                                  program_args={"v": v}, duration=late + 4.0, transient=late, push_at=late,
                                  push_when_steady=True, push_dir=d, gate=True,
                                  note=f"250 N x 0.1 s once at {v:g} m/s"))
    for mu in ((0.4,) if quick else (0.4, 0.6, 1.2)):
        dur = _t_reach(v_hi) + 5.0
        S.append(Scenario(f"friction_{mu:g}", "gate", program="ramp", program_args={"v": v_hi}, duration=dur,
                          transient=dur - 5.0, world=World(label=f"mu {mu:g}", friction=mu), gate=True,
                          note=f"ground friction {mu:g} at {v_hi:g} m/s"))
    mp = L["min_progress"]
    S.append(Scenario("terrain_rough10_v1", "gate", scene="rough:0.1:30:2.5:2", program="dash",
                      program_args={"v": min(1.0, vmax)}, duration=20.0, min_progress=mp, gate=True,
                      note="10 cm rough strip at 1 m/s"))
    if not quick:
        S.append(Scenario("terrain_rough10_v2", "gate", scene="rough:0.1:40:2.5:3", program="dash",
                          program_args={"v": min(2.0, vmax)}, duration=15.0, min_progress=mp, gate=True,
                          note="10 cm rough strip at 2 m/s"))
    S.append(Scenario(f"terrain_rough5_v{v_hi:g}", "gate", scene="rough:0.05:100:2.5:4", program="dash",
                      program_args={"v": v_hi}, duration=1.5 * 80.0 / max(v_hi, 0.3) + 10.0, stop_at_distance=80.0,
                      gate=True, note=f"5 cm rough strip, 80 m at {v_hi:g} m/s"))
    S.append(Scenario("terrain_curbs_v1", "gate", scene="curbs", program="dash", program_args={"v": min(1.0, vmax)},
                      duration=24.0, gate=True, note="six full-width 5-10 cm curbs at 1 m/s"))
    if not quick:
        S.append(Scenario("terrain_blocks_v1.5", "gate", scene="blocks:7", program="dash",
                          program_args={"v": min(1.5, vmax)}, duration=20.0, min_progress=mp, gate=True,
                          note="90 scattered 6-10 cm blocks at 1.5 m/s"))
    w1 = min(1.0, wmax); w05 = min(0.5, wmax)
    yaw_set = [(w05, v_top)] + ([] if quick else [(w1, round(0.6 * vmax, 2))])
    for w, v in yaw_set:
        lead = default_lead(v)
        S.append(Scenario(f"yaw_w{w:g}_v{v:g}", "gate", program="yaw_steps",
                          program_args={"v": v, "w": w, "lead": lead, "win": 3.0}, duration=lead + 13.0, gate=True,
                          note=f"yaw steps +-{w:g} rad/s at {v:g} m/s"))
    if not quick:
        lead = default_lead(v_top)
        S.append(Scenario(f"slalom_v{v_top:g}_w{w05:g}", "gate", program="slalom",
                          program_args={"v": v_top, "w": w05, "period": 4.0, "lead": lead}, duration=lead + 12.0,
                          gate=True, note=f"slalom +-{w05:g} rad/s at {v_top:g} m/s"))

    # ---- STRESS (beyond the problem statement; reported, not gated) ----
    if not quick and not getattr(args, "no_stress", False):
        lead = default_lead(v_top)
        S.append(Scenario(f"stress_yaw_w{w1:g}_v{v_top:g}", "stress", program="yaw_steps",
                          program_args={"v": v_top, "w": w1, "lead": lead, "win": 3.0}, duration=lead + 13.0,
                          note=f"full yaw +-{w1:g} rad/s at {v_top:g} m/s"))
        late = _t_reach(v_top) + 2.0
        S.append(Scenario(f"stress_push375_v{v_top:g}", "stress", program="ramp", program_args={"v": v_top},
                          duration=late + 4.0, transient=late, push_at=late, push_when_steady=True, push_force=375.0,
                          note="375 N x 0.1 s at speed (1.5x the spec)"))
        S.append(Scenario("stress_latency40", "stress", program="dash", duration=t_dash,
                          stop_at_distance=DASH_DISTANCE_M, world=World(label="latency 40 ms", latency_s=0.040),
                          note="100 m with 40 ms action latency (2x the training maximum)"))
        S.append(Scenario("stress_pl15", "stress", program="dash", duration=t_dash, stop_at_distance=DASH_DISTANCE_M,
                          payload_kg=15.0, payload_com=(-0.05, 0.05, 0.14), note="100 m with 15 kg"))
        dur = _t_reach(v_hi) + 5.0
        S.append(Scenario("stress_friction0.3", "stress", program="ramp", program_args={"v": v_hi}, duration=dur,
                          transient=dur - 5.0, world=World(label="mu 0.3", friction=0.3), note="wet grass / dust"))
        S.append(Scenario("stress_noise2", "stress", program="dash", duration=t_dash, stop_at_distance=DASH_DISTANCE_M,
                          world=s2r_world(1, scale=2.0, latency=0.02), note="100 m with 2x sensor noise and bias"))
        if vmax >= 4.0:
            S.append(Scenario("stress_rough10_v4", "stress", scene="rough:0.1:80:2.5:5", program="dash",
                              program_args={"v": 4.0}, duration=1.5 * 60 / 4.0 + 10.0, stop_at_distance=60.0,
                              note="10 cm rough strip at 4 m/s"))

    # ---- TRACKING (low speed; gated for falls) ----
    tr = [(0, 0.5, 0), (0, -0.5, 0), (0, min(1.0, ymax), 0), (0, -min(1.0, ymax), 0),
          (0, 0, 0.5), (0, 0, -0.5), (0, 0, min(1.0, wmax)), (0, 0, -min(1.0, wmax)), (1.0, 0, 0.5),
          (min(2.0, vmax), min(0.5, ymax), 0), (min(2.0, vmax), -min(0.5, ymax), 0)]
    if wmax >= 1.5:
        tr += [(0, 0, 1.5), (0, 0, -1.5)]
    if quick:
        tr = [tr[0], tr[1], tr[4], tr[5], tr[8]]
    seen = set()
    for c in tr:
        c = (float(c[0]), float(np.clip(c[1], -ymax, ymax)), float(np.clip(c[2], -wmax, wmax)))
        if c in seen:
            continue
        seen.add(c)
        S.append(Scenario(f"track_vx{c[0]:g}_vy{c[1]:+g}_wz{c[2]:+g}", "tracking", cmd=c, duration=6.0, gate=True,
                          note="low-speed command tracking"))

    # ---- ROBUSTNESS: Monte-Carlo worlds (everything at once) ----
    rng = np.random.default_rng(12345)
    n_mc = int(getattr(args, "mc", 16) if getattr(args, "mc", None) is not None else 16)
    for k in range(n_mc):
        w = _rand_world(f"mc{k}", rng, seed=100 + k)
        rough = rng.uniform() < 0.25
        v = float(rng.uniform(0.3, 1.0) * vmax)
        common = dict(world=w, payload_kg=float(rng.uniform(0.0, 12.0)),
                      payload_com=(float(rng.uniform(-0.07, 0.07)), float(rng.uniform(-0.07, 0.07)),
                                   float(rng.uniform(0.0, 0.14))),
                      push_at=float(rng.uniform(2.0, 6.0)), push_dir=float(rng.choice([-1.0, 1.0])), seed=k)
        if rough:
            S.append(Scenario(f"mc_{k:02d}", "mc", scene=f"rough:0.03:80:2.5:{20 + k}", program="dash",
                              program_args={"v": v}, duration=10.0, note=f"rough 3 cm, {v:.1f} m/s", **common))
        else:
            wz = float(rng.uniform(-0.6, 0.6) * min(1.0, wmax))
            S.append(Scenario(f"mc_{k:02d}", "mc", program="ramp", program_args={"v": v, "wz": wz}, duration=10.0,
                              note=f"flat, {v:.1f} m/s, wz {wz:+.2f}", **common))

    # ---- ROBUSTNESS: randomised 100 m dashes (P(fall) per real attempt) ----
    rng = np.random.default_rng(54321)
    n_series = int(getattr(args, "series", 12) if getattr(args, "series", None) is not None else 12)
    for k in range(n_series):
        w = _rand_world(f"series{k}", rng, friction=(0.5, 1.0), rolling=(0.01, 0.025), solref=(0.02, 0.04),
                        motor=(0.88, 1.0), latency=(0.005, 0.02), noise=(0.5, 1.5), seed=200 + k)
        pl = rng.uniform() < 1 / 3
        scene = f"rough:0.02:120:2.5:{40 + k}" if k % 2 == 0 else "flat"
        S.append(Scenario(f"series_{k:02d}", "series", scene=scene, program="dash",
                          program_args={"ramp": float(rng.uniform(0.05, 0.5)), "wobble": float(rng.uniform(0.0, 0.25))},
                          duration=t_dash, stop_at_distance=DASH_DISTANCE_M, world=w,
                          payload_kg=10.0 if pl else 0.0,
                          payload_com=(float(rng.uniform(-0.07, 0.07)), float(rng.uniform(-0.07, 0.07)), 0.14),
                          spawn_yaw=0.0, seed=k,
                          note=f"{'2 cm bumps' if k % 2 == 0 else 'flat'}{', 10 kg' if pl else ''}"))
    return S


# =========================================================================== #
# Scoring and verdict
# =========================================================================== #
def _clip01(x):
    return float(min(1.0, max(0.0, x))) if x is not None and np.isfinite(x) else 0.0


def ladder_summary(results: list[dict], world: str) -> dict:
    """Highest speed reached with no FAIL / all PASS / tracking, counting up from
    the bottom rung (the first bad rung ends the run of good ones)."""
    rungs = sorted((r for r in results if r.get("ladder_world") == world), key=lambda r: r["ladder_v"])
    if not rungs:
        return {}
    out = {"world": world, "rungs": len(rungs), "stable_up_to": 0.0, "clean_up_to": 0.0, "tracks_up_to": 0.0,
           "first_fail": None, "first_warn": None, "first_untracked": None}
    ok_s = ok_c = ok_t = True
    for r in rungs:
        v = r["ladder_v"]
        if r["status"] == "FAIL":
            ok_s = ok_c = False
            out["first_fail"] = out["first_fail"] or {"v": v, "reasons": r["fail_reasons"]}
        if r["status"] == "WARN":
            ok_c = False
            out["first_warn"] = out["first_warn"] or {"v": v, "reasons": r["warn_reasons"]}
        if not r.get("tracks"):
            ok_t = False
            out["first_untracked"] = out["first_untracked"] or {"v": v, "achieved": r.get("vx_mean")}
        if ok_s:
            out["stable_up_to"] = v
        if ok_c:
            out["clean_up_to"] = v
        if ok_t:
            out["tracks_up_to"] = v
    ach = [r.get("vx_mean") or 0.0 for r in rungs if not r["fell"]]
    out["top_achieved"] = _f(max(ach), 3) if ach else None
    out["falls"] = [r["ladder_v"] for r in rungs if r["fell"]]
    return out


def score(results: list[dict], limits: dict, weights: dict, L: dict, speed_ref: float) -> dict:
    by = {r["name"]: r for r in results}
    gate = [r for r in results if r["gate"]]
    gate_fail = [r for r in gate if r["status"] == "FAIL"]
    selfc = sum(r["self_contacts"] for r in gate)
    stability_met = (not gate_fail) and selfc == 0 and bool(gate)
    self_runs = [{"scenario": r["name"], "group": r["group"], "samples": r["self_contacts"], "pair": r["self_top_pair"]}
                 for r in results if r["self_contacts"]]
    dash = by.get("dash100", {})
    top = dash.get("top_speed_1s")
    lad = {w: ladder_summary(results, w) for w in sorted({r["ladder_world"] for r in results if r.get("ladder_world")})}
    tracking = [r for r in results if r["group"] == "tracking"]

    def trk_score(r):
        if r["fell"]:
            return 0.0
        e = (r.get("vx_err_rms") or 1) ** 2 + (r.get("vy_err_rms") or 1) ** 2 + (0.5 * (r.get("wz_err_rms") or 1)) ** 2
        return float(np.exp(-e / 0.25))
    yaw = [r for r in results if r["group"] == "gate" and (r["name"].startswith("yaw_") or r["name"].startswith("slalom"))]

    def yaw_score(r):
        if r["fell"]:
            return 0.0
        if r["name"].startswith("slalom"):
            return float(np.exp(-((r.get("wz_track_err_rms") or 1.0) / 0.3) ** 2))
        resp = min(_clip01(r.get("yaw_left_ratio")), _clip01(r.get("yaw_right_ratio")))
        drift = math.exp(-abs(r.get("yaw_drift_rads") or 0.0) / 0.1)
        return 0.7 * resp + 0.3 * drift
    mc = [r for r in results if r["group"] == "mc"]
    push = [r for r in results if r["name"].startswith("push_")]

    def dist_ok(r):
        if r["fell"]:
            return 0.0
        return 0.5 if (r.get("tilt_worst_deg") or 0) >= L["near_fall_deg"] else 1.0
    dist_score = float(np.mean([dist_ok(r) for r in push + mc])) if (push + mc) else float("nan")
    ser = [r for r in results if r["group"] == "series"]
    n_ok = sum(1 for r in ser if not r["fell"] and not r["dnf"])
    p_ok, lo_ok, hi_ok = stab.wilson(n_ok, len(ser))
    series = {"n": len(ser), "ok": n_ok, "falls": sum(1 for r in ser if r["fell"]),
              "self_contact_runs": sum(1 for r in ser if r["self_contacts"]),
              "dnf": sum(1 for r in ser if r["dnf"] and not r["fell"]),
              "success": _f(p_ok, 3), "success_ci95": [_f(lo_ok, 3), _f(hi_ok, 3)],
              "p_fall_per_attempt": _f(1 - p_ok, 3) if ser else None,
              "p_fall_upper95": _f(1 - lo_ok, 3) if ser else None,
              "p_both_attempts_fail": _f((1 - p_ok) ** 2, 4) if ser else None,
              "median_100m_s": _f(np.median([r["finish_s"] for r in ser if r.get("finish_s")]), 2)
              if any(r.get("finish_s") for r in ser) else None}
    mc_ok = sum(1 for r in mc if not r["fell"])
    p_mc, lo_mc, hi_mc = stab.wilson(mc_ok, len(mc))
    hw = [r for r in results if r["group"] not in ("mc", "series", "stress")]
    margin = min((r.get("joint_margin_min_rad") if r.get("joint_margin_min_rad") is not None else 1.0 for r in hw),
                 default=1.0)
    hf = max((r.get("action_hf_frac") or 0.0 for r in hw), default=0.0)
    leg_sat = max((r.get("leg_sat_frac_max") or 0.0 for r in hw), default=0.0)
    # joint margin: 1 at >= +0.05 rad, 0 at <= -0.05 rad (past the real stop)
    hw_score = 0.4 * _clip01((margin + 0.05) / 0.10) + 0.3 * _clip01(1 - hf / 0.3) + 0.3 * _clip01(1 - leg_sat / 0.4)
    if selfc:
        hw_score = 0.0
    cot = dash.get("cot_energy")
    nom = lad.get("nominal", {})
    nom_rungs = [r for r in results if r.get("ladder_world") == "nominal" and r["ladder_v"] <= limits["vx_max"] + 1e-6]
    fld = lad.get("field", {})
    rob_parts = []
    if ser:
        rob_parts.append(lo_ok)
    if fld:
        rob_parts.append(_clip01((fld.get("stable_up_to") or 0) / max(limits["vx_max"], 1e-6)))
    comp = {
        "speed": _clip01((top or 0) / speed_ref) if dash and dash.get("status") != "FAIL" else 0.0,
        "cot": _clip01((1.0 - cot) / 0.8) if cot is not None else 0.0,
        "tracking": float(np.mean([trk_score(r) for r in tracking])) if tracking else 0.0,
        "yaw_at_speed": float(np.mean([yaw_score(r) for r in yaw])) if yaw else 0.0,
        "disturbance": dist_score if np.isfinite(dist_score) else 0.0,
        "robustness": float(np.mean(rob_parts)) if rob_parts else 0.0,
        "gait": float(np.mean([r["status"] == "PASS" for r in nom_rungs])) if nom_rungs else 0.0,
        "hardware": hw_score,
    }
    wsum = sum(weights.values())
    raw = 100.0 * sum(weights[k] * comp.get(k, 0.0) for k in weights) / wsum
    sim_score = raw if stability_met else 0.0
    warnings = []
    if top is not None and top > limits["vx_max"] * 1.02:
        warnings.append(f"measured top speed {top:.2f} m/s exceeds the RC limit {limits['vx_max']:.2f}")
    if nom and nom.get("top_achieved") and limits["vx_max"] < 0.9 * nom["top_achieved"]:
        warnings.append("deploy.yaml lin_vel_x max is below the speed the policy can track; an evaluator that "
                        "clamps RC input to it will cap the dash")
    if limits["vx_max"] < 2.0:
        warnings.append(f"deploy.yaml twist_command.lin_vel_x max = {limits['vx_max']:.2f} m/s: the dash here (and "
                        "probably theirs) commands only up to that value")
    if nom and nom.get("tracks_up_to", 0) < limits["vx_max"] - 0.3 and nom.get("top_achieved"):
        fu = nom.get("first_untracked") or {}
        fv, fa = fu.get("v"), fu.get("achieved")
        how = (f"first miss at {fv:g} m/s: runs {fa:.2f} ({'OVERSPEED' if fa > fv else 'too slow'})"
               if fv is not None and fa is not None else "")
        warnings.append(f"speed tracking holds only up to {nom['tracks_up_to']:g} m/s ({how}); reaches "
                        f"{nom['top_achieved']:.2f}. Rungs above the top speed read 'under' (a ceiling, not "
                        "instability); 'over' rungs run faster than commanded")
    ng = [x for x in self_runs if not by[x["scenario"]]["gate"]]
    if ng:
        warnings.append(f"self-collisions outside the gate in {len(ng)} rollouts ("
                        + ", ".join(f"{x['scenario']}: {x['samples']} x {x['pair']}" for x in ng[:4]) + ")")
    falls = [{"scenario": r["name"], "group": r["group"], "gate": r["gate"],
              "narrative": (r.get("forensics") or {}).get("narrative", r.get("fall_reason"))}
             for r in results if r["fell"]]
    near = [{"scenario": r["name"], "tilt_worst_deg": r.get("tilt_worst_deg"),
             "episode": (r.get("near_fall_episodes") or [None])[0]}
            for r in results if not r["fell"] and (r.get("tilt_worst_deg") or 0) >= L["near_fall_deg"]]
    stand = by.get("stand", {})
    readiness = {
        "field_dash": by.get("dash100_field", {}).get("status"),
        "s2r_dash": by.get("dash100_s2r", {}).get("status"),
        "stop_from_top_speed": by.get("dash100_stop", {}).get("status"),
        "standing_posture": stand.get("status"),
        "series_success": series["success"],
        "field_ladder_stable_up_to": fld.get("stable_up_to") if fld else None,
    }
    ready_items = [readiness["field_dash"], readiness["s2r_dash"], readiness["stop_from_top_speed"]]
    readiness["self_collision_free"] = not any(x["group"] in ("series", "speed", "ladder") for x in self_runs)
    readiness["ready"] = bool(stability_met and all(s in ("PASS", "WARN") for s in ready_items if s is not None)
                              and (not ser or (p_ok >= L["series_min_success"]))
                              and readiness["self_collision_free"])
    return {
        "leaderboard": {"top_speed_mps": top, "dash_100m_s": dash.get("finish_s"),
                        "avg_speed_100m_mps": dash.get("avg_speed_100m"), "stability_met": stability_met,
                        "gate_passed": f"{len(gate) - len(gate_fail)}/{len(gate)}"},
        "gate_failures": [{"scenario": r["name"], "reasons": r["fail_reasons"]} for r in gate_fail],
        "self_contacts_total": selfc, "self_contact_runs": self_runs, "ladder": lad, "series": series,
        "mc": {"n": len(mc), "ok": mc_ok, "success": _f(p_mc, 3), "success_ci95": [_f(lo_mc, 3), _f(hi_mc, 3)]},
        "falls": falls, "near_falls": near, "readiness": readiness,
        "components": comp, "weights": weights, "sim_score_ungated": raw, "sim_score": sim_score,
        "warnings": warnings,
    }


# =========================================================================== #
# Reports
# =========================================================================== #
def _fmt(v, nd=2):
    if v is None:
        return "-"
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return f"{v:.{nd}f}" if np.isfinite(v) else "-"
    return str(v)


def _table(headers: list[str], rows: list[list]) -> list[str]:
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    out += ["| " + " | ".join(str(c).replace("|", "/") for c in r) + " |" for r in rows]
    return out


def key_numbers(r: dict) -> str:
    n = r["name"]
    g = r.get("gait") or {}
    if r["fell"]:
        fr = r.get("forensics") or {}
        return (f"fell t={_fmt(r['fell_at'])} s at x={_fmt(fr.get('x_m'))} m, "
                f"vx {_fmt(fr.get('vx_at_fall'))} ({fr.get('phase_at_fall', '')})")
    if n.startswith("dash") or n.startswith("series") or n.startswith("stress_latency") or n.startswith("stress_pl") \
            or n.startswith("stress_noise"):
        s = (f"100 m {_fmt(r.get('finish_s'), 1)} s, top {_fmt(r.get('top_speed_1s'))}, "
             f"|y| {_fmt(r.get('lateral_dev_max_m'))} m, worst tilt {_fmt(r.get('tilt_worst_deg'), 1)}")
        if r.get("stop_distance_m") is not None or r.get("brake_from_mps") is not None:
            s += (f", brake {_fmt(r.get('brake_from_mps'))} m/s -> stop in {_fmt(r.get('stop_distance_m'))} m / "
                  f"{_fmt(r.get('stop_time_s'))} s, brake tilt {_fmt(r.get('brake_max_tilt_deg'), 1)}")
        return s
    if n.startswith("push") or "push" in n:
        return (f"peak vy {_fmt(r.get('push_peak_vy'))}, tilt {_fmt(r.get('push_max_tilt_deg'), 1)}, "
                f"recovery {_fmt(r.get('push_recovery_s'))} s, vx dip {_fmt(r.get('push_vx_dip'))}")
    if n.startswith("yaw") or n.startswith("stress_yaw"):
        return (f"L/R {_fmt(r.get('yaw_left_ratio'))}/{_fmt(r.get('yaw_right_ratio'))} (safe target "
                f"{_fmt(r.get('yaw_safe_target'))}: {_fmt(r.get('yaw_left_ratio_safe'))}/"
                f"{_fmt(r.get('yaw_right_ratio_safe'))}), drift "
                f"{_fmt(r.get('yaw_drift_rads'), 3)}, a_lat {_fmt(r.get('lat_accel_peak'), 1)} m/s2, roll max "
                f"{_fmt(r.get('turn_roll_max_deg'), 1)}, speed kept {_fmt(r.get('speed_kept_in_turn'))}")
    if n.startswith("slalom"):
        return (f"wz err {_fmt(r.get('wz_track_err_rms'), 3)}, a_lat {_fmt(r.get('lat_accel_peak'), 1)} m/s2, "
                f"worst tilt {_fmt(r.get('tilt_worst_deg'), 1)}")
    if n == "stand":
        return (f"posture err {_fmt(r.get('posture_err_rms_rad'), 3)} rad (worst {r.get('posture_worst_joint')} "
                f"{_fmt(r.get('posture_worst_err_rad'), 3)}), drift {_fmt(r.get('stand_drift_m'), 3)} m, "
                f"tilt {_fmt(r.get('stand_tilt_deg'), 1)}")
    if n.startswith("terrain") or n.startswith("stress_rough"):
        s = f"vx {_fmt(r.get('vx_mean'))}, worst tilt {_fmt(r.get('tilt_worst_deg'), 1)}"
        if r.get("progress_frac") is not None:
            s += f", progress {_fmt(r.get('progress_frac'))}"
        if r.get("curbs_cleared") is not None:
            s += f", curbs {r['curbs_cleared']}/{len(CURB_X)}"
        if r.get("finish_s") is not None:
            s += f", {_fmt(r.get('finish_s'), 1)} s"
        if r.get("obstacle_body_contacts"):
            s += f", leg/body hits {r['obstacle_body_contacts']} ({', '.join(list(r.get('body_hits') or {})[:2])})"
        return s
    s = f"vx {_fmt(r.get('vx_mean'))} (cmd {_fmt(r.get('cmd_vx'))}), worst tilt {_fmt(r.get('tilt_worst_deg'), 1)}"
    if g.get("gait"):
        s += f", {g['gait']}"
    return s


def write_reports(out: Path, label: str, limits: dict, S: dict, results: list[dict], series: dict, meta: dict,
                  L: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    clean = lambda o: o if not isinstance(o, float) or np.isfinite(o) else None  # noqa: E731

    def jdefault(o):
        if isinstance(o, (np.floating,)):
            return clean(float(o))
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.bool_,)):
            return bool(o)
        return str(o)
    (out / "results.json").write_text(json.dumps(
        {"label": label, "eval_version": EVAL_VERSION, "limits": limits, "thresholds": L, "score": S, "meta": meta,
         "scenarios": results}, indent=2, default=jdefault), encoding="utf-8")

    # ---- scenarios.csv (flat) ----
    def flat(r):
        d = {}
        for k, v in r.items():
            if k in ("checks", "near_fall_episodes", "forensics", "fail_reasons", "warn_reasons", "body_hits",
                     "past_stop_by_joint"):
                continue
            if k == "gait" and isinstance(v, dict):
                for gk in ("gait", "bounce_share", "flight_share", "longest_flight_s", "diag_corr", "strides_per_s",
                           "bounces_per_s", "chatter_per_s", "contact_ms_p50", "air_ms_p50", "footfall_order"):
                    d[f"gait_{gk}"] = v.get(gk)
                continue
            d[k] = v if not isinstance(v, (dict, list)) else json.dumps(v, default=jdefault)
        d["fail_reasons"] = "; ".join(r.get("fail_reasons") or [])
        d["warn_reasons"] = "; ".join(r.get("warn_reasons") or [])
        return d
    rows = [flat(r) for r in results]
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(out / "scenarios.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for r in rows:
            w.writerow(r)
    lad_rows = [flat(r) for r in results if r.get("ladder_world")]
    if lad_rows:
        lk = ["ladder_world", "ladder_v", "status", "tracks", "vx_mean", "track_ratio", "vx_p05", "vx_p95",
              "roll_std_deg", "pitch_std_deg", "steady_roll_max_deg", "steady_pitch_max_deg", "tilt_worst_deg",
              "vy_mean", "wz_mean", "height_std_m", "vz_rms", "gait_gait", "gait_bounce_share", "gait_flight_share",
              "gait_longest_flight_s", "gait_diag_corr", "gait_strides_per_s", "gait_chatter_per_s", "gait_contact_ms_p50",
              "gait_air_ms_p50", "gait_footfall_order", "joint_margin_min_rad",
              "joint_margin_min_joint", "past_stop_frac", "rear_calf_past_frac", "leg_sat_frac_max", "leg_sat_joint",
              "action_hf_frac", "cot_power", "power_mean_w", "fell", "fall_reason", "fail_reasons", "warn_reasons"]
        with open(out / "ladder.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=lk, extrasaction="ignore"); w.writeheader()
            for r in lad_rows:
                w.writerow(r)

    lb = S["leaderboard"]; by = {r["name"]: r for r in results}
    lad = S["ladder"]; ser = S["series"]; rd = S["readiness"]
    lines = [f"# Leaderboard evaluation ({EVAL_VERSION}): {label}", "",
             f"**{leaderboard_line(label, S)}**", "",
             f"RC full throttle {limits['vx_max']:g} m/s ({limits['source']}); policy {meta.get('policy')}; "
             f"{meta.get('n_rollouts')} rollouts in {_fmt(meta.get('wall_s'), 0)} s. Sim score is our weighting "
             f"(ungated {_fmt(S['sim_score_ungated'], 1)}), not xTerra's.", "", "## Verdict", ""]
    gf = S["gate_failures"]
    lines.append(f"- **Stability gate: {'PASS' if lb['stability_met'] else 'FAIL'}** ({lb['gate_passed']} gate "
                 f"scenarios, {S['self_contacts_total']} self-contact samples)."
                 + ("" if not gf else " Failed: " + "; ".join(f"`{g['scenario']}` ({g['reasons'][0]})" for g in gf[:8])
                    + (f" and {len(gf) - 8} more" if len(gf) > 8 else "") + "."))
    for wname, ls in lad.items():
        if not ls:
            continue
        s = (f"- **Velocity ladder ({wname}): stable up to {_fmt(ls['stable_up_to'], 2)} m/s, clean gait up to "
             f"{_fmt(ls['clean_up_to'], 2)}, tracks up to {_fmt(ls['tracks_up_to'], 2)}, reaches "
             f"{_fmt(ls.get('top_achieved'))} m/s.**")
        if ls.get("first_fail"):
            s += f" First FAIL at {ls['first_fail']['v']:g} m/s: {ls['first_fail']['reasons'][0]}."
        if ls.get("first_warn"):
            s += f" First gait warning at {ls['first_warn']['v']:g} m/s: {ls['first_warn']['reasons'][0]}."
        lines.append(s)
    if ser["n"]:
        lines.append(f"- **Real-run odds: {ser['ok']}/{ser['n']} randomised field dashes without a fall or DNF** "
                     f"({ser['self_contact_runs']} with self-contact) "
                     f"(success {_fmt(ser['success'])}, 95 % CI {_fmt(ser['success_ci95'][0])}-"
                     f"{_fmt(ser['success_ci95'][1])}); estimated P(fall per attempt) {_fmt(ser['p_fall_per_attempt'])} "
                     f"(upper bound {_fmt(ser['p_fall_upper95'])}), P(both attempts fail) "
                     f"{_fmt(ser['p_both_attempts_fail'], 3)}; median 100 m {_fmt(ser['median_100m_s'], 1)} s.")
    lines.append(f"- **Real-run readiness: {'READY' if rd['ready'] else 'NOT READY'}**: field dash {rd['field_dash']}, "
                 f"sim-to-real dash {rd['s2r_dash']}, stop from top speed {rd['stop_from_top_speed']}, "
                 f"standing posture {rd['standing_posture']}, field ladder stable to "
                 f"{_fmt(rd['field_ladder_stable_up_to'])} m/s, self-collision free in the dashes / ladder / series: "
                 f"{'yes' if rd['self_collision_free'] else 'NO'}.")
    if S["self_contact_runs"]:
        lines.append(f"- **Self-collisions in {len(S['self_contact_runs'])} rollouts** (problem statement: none allowed): "
                     + ", ".join(f"`{x['scenario']}` {x['samples']} samples ({x['pair']})"
                                 for x in S["self_contact_runs"][:6]) + ".")
    if S["mc"]["n"]:
        lines.append(f"- Monte-Carlo worlds: {S['mc']['ok']}/{S['mc']['n']} without a fall (95 % CI "
                     f"{_fmt(S['mc']['success_ci95'][0])}-{_fmt(S['mc']['success_ci95'][1])}).")
    if S["near_falls"]:
        lines.append(f"- Near-falls (>= {L['near_fall_deg']:g} deg, no fall): "
                     + ", ".join(f"`{n['scenario']}` {_fmt(n['tilt_worst_deg'], 0)} deg" for n in S["near_falls"][:8]))
    lines.append("")
    if S["warnings"]:
        lines += ["## Warnings", ""] + [f"- {w}" for w in S["warnings"]] + [""]

    # ---- falls ----
    fallen = [r for r in results if r["fell"]]
    lines += ["## Where it falls, and why", ""]
    if not fallen:
        lines += ["No rollout fell.", ""]
    else:
        rows = []
        for r in sorted(fallen, key=lambda r: (not r["gate"], r["name"])):
            fr = r.get("forensics") or {}
            rows.append([f"`{r['name']}`", "gate" if r["gate"] else r["group"], _fmt(r["fell_at"]),
                         f"{_fmt(fr.get('x_m'), 1)}, {_fmt(fr.get('y_m'), 2)}",
                         f"{_fmt(fr.get('vx_at_fall'))} / {_fmt((fr.get('cmd_at_fall') or [None])[0])}",
                         fr.get("phase_at_fall", ""), fr.get("how", r.get("fall_reason")),
                         _fmt(fr.get("divergence_s")), "; ".join((fr.get("precursors") or [])[:2]) or "none found"])
        lines += _table(["scenario", "set", "t [s]", "x, y [m]", "vx / cmd", "phase", "how", "diverged in [s]",
                         "precursors"], rows)
        lines += ["", "Full narratives, onset, joints and traces: `falls.md`, `traces/`.", ""]

    # ---- ladder ----
    for wname, ls in lad.items():
        rungs = sorted((r for r in results if r.get("ladder_world") == wname), key=lambda r: r["ladder_v"])
        if not rungs:
            continue
        lines += [f"## Velocity ladder: {wname} ({rungs[0]['world']})", "",
                  f"Constant forward command from standing (stick ramp 0.5 s); statistics over the last "
                  f"{L['ladder_window_s']:g} s. FAIL = unsafe at that speed, WARN = not a clean gait, track = within "
                  f"{100 * L['ladder_track_tol']:.0f} % of the command (over = faster than commanded). Contact/air = median wheel contact and air "
                  "time; bounce = share of touchdowns that re-touch 10-40 ms after lift-off (with >= 1 stride/s); "
                  "chatter = air runs < 10 ms per wheel per second (contact buzz faster than the 50 Hz policy).", ""]
        rows = []
        for r in rungs:
            g = r.get("gait") or {}
            issues = (r.get("fail_reasons") or []) + (r.get("warn_reasons") or [])
            rows.append([_fmt(r["ladder_v"]), _fmt(r.get("vx_mean")), _track_word(r),
                         r["status"] if not r["fell"] else "FALL", g.get("gait", "-"),
                         f"{_fmt(g.get('contact_ms_p50'), 0)}/{_fmt(g.get('air_ms_p50'), 0)}",
                         _fmt(r.get("roll_std_deg")), _fmt(r.get("pitch_std_deg")),
                         f"{_fmt(r.get('steady_roll_max_deg'), 1)}/{_fmt(r.get('steady_pitch_max_deg'), 1)}",
                         _fmt(r.get("tilt_worst_deg"), 1), _fmt(g.get("bounce_share")), _fmt(g.get("chatter_per_s"), 0),
                         _fmt(g.get("flight_share")),
                         _fmt(g.get("diag_corr")), _fmt(r.get("joint_margin_min_rad"), 3),
                         _fmt(r.get("leg_sat_frac_max")), _fmt(r.get("cot_power")),
                         "; ".join(i.split(":")[0] for i in issues[:3])])
        lines += _table(["cmd", "vx", "track", "status", "gait", "contact/air ms", "roll sd", "pitch sd", "max roll/pitch",
                         "worst tilt", "bounce", "chatter /s", "flight", "diag corr", "joint margin", "leg sat", "CoT",
                         "issues"], rows)
        lines.append("")

    # ---- speed ----
    dashes = [r for r in results if r["group"] == "speed"]
    if dashes:
        lines += ["## Speed: 100 m dashes", ""]
        rows = [[f"`{r['name']}`", r["status"] if not r["fell"] else "FALL", _fmt(r.get("finish_s"), 1),
                 _fmt(r.get("top_speed_1s")), _fmt(r.get("avg_speed_100m")), _fmt(r.get("t_to_90pct_s")),
                 _fmt(r.get("launch_max_tilt_deg"), 1), _fmt(r.get("lateral_dev_max_m")), _fmt(r.get("cot_energy"), 3),
                 _fmt(r.get("tilt_worst_deg"), 1), r.get("note", "")] for r in dashes]
        lines += _table(["scenario", "result", "100 m [s]", "top 1 s", "avg", "t to 90 %", "launch tilt",
                         "max |y|", "CoT", "worst tilt", "what"], rows)
        st = by.get("dash100_stop")
        if st and not st["fell"]:
            lines += ["", f"Stick released at 100 m from {_fmt(st.get('brake_from_mps'))} m/s: stops in "
                          f"{_fmt(st.get('stop_distance_m'))} m / {_fmt(st.get('stop_time_s'))} s, max tilt while "
                          f"braking {_fmt(st.get('brake_max_tilt_deg'), 1)} deg, residual {_fmt(st.get('residual_vx'))} m/s."]
        lines.append("")

    # ---- gate ----
    def sec(title, rs):
        if not rs:
            return []
        rows = [[f"`{r['name']}`", r["status"] if not r["fell"] else "FALL", key_numbers(r),
                 "; ".join((r.get("fail_reasons") or []) + (r.get("warn_reasons") or []))[:300]] for r in rs]
        return [f"## {title}", ""] + _table(["scenario", "result", "key numbers", "failed / warned checks"], rows) + [""]
    lines += sec("Stability gate", [r for r in results if r["group"] == "gate"])
    lines += sec("Stress tests (beyond the problem statement, not gated)", [r for r in results if r["group"] == "stress"])
    lines += sec("Monte-Carlo worlds", [r for r in results if r["group"] == "mc"])
    lines += sec("Randomised dash series", [r for r in results if r["group"] == "series"])

    # ---- tracking ----
    trk = [r for r in results if r["group"] == "tracking"]
    if trk:
        lines += ["## Low-speed tracking", ""]
        rows = [[f"{_fmt(r.get('cmd_vx'))}, {_fmt(r.get('cmd_vy'))}, {_fmt(r.get('cmd_wz'))}",
                 f"{_fmt(r.get('vx_mean'))}, {_fmt(r.get('vy_mean'))}, {_fmt(r.get('wz_mean'))}",
                 f"{_fmt(r.get('vx_err_rms'))}, {_fmt(r.get('vy_err_rms'))}, {_fmt(r.get('wz_err_rms'))}",
                 "FALL" if r["fell"] else "ok"] for r in trk]
        lines += _table(["command (vx, vy, wz)", "achieved", "rms error", "fell"], rows) + [""]

    # ---- hardware audit ----
    hw = [r for r in results if r["group"] not in ("mc", "series", "stress")]
    if hw:
        worst_m = min(hw, key=lambda r: r.get("joint_margin_min_rad") if r.get("joint_margin_min_rad") is not None else 9)
        worst_s = max(hw, key=lambda r: r.get("leg_sat_frac_max") or 0)
        worst_h = max(hw, key=lambda r: r.get("action_hf_frac") or 0)
        clear = [r["self_clearance_m"] for r in hw if r.get("self_clearance_m") is not None]
        lines += ["## Hardware audit (worst over the nominal rollouts)", "",
                  f"- self-collision contacts: {S['self_contacts_total']}"
                  + "".join(f"\n  - {r['name']}: {r['self_contacts']} ({r['self_top_pair']})"
                            for r in results if r['self_contacts']),
                  f"- min self clearance: {_fmt(min(clear), 3) + ' m' if clear else '> 0.10 m'}",
                  f"- min joint-stop margin: {_fmt(worst_m.get('joint_margin_min_rad'), 3)} rad "
                  f"({worst_m.get('joint_margin_min_joint')}, `{worst_m['name']}`, past the stop "
                  f"{100 * (worst_m.get('past_stop_frac') or 0):.1f} % of that run)",
                  f"- max leg torque-saturation share: {_fmt(worst_s.get('leg_sat_frac_max'))} "
                  f"({worst_s.get('leg_sat_joint')}, `{worst_s['name']}`)",
                  f"- max action power above 10 Hz: {_fmt(worst_h.get('action_hf_frac'))} (`{worst_h['name']}`)",
                  f"- policy: {meta.get('policy_params')} parameters, inference median {_fmt(meta.get('infer_ms'), 3)} ms, "
                  f"p99 {_fmt(meta.get('infer_ms_p99'), 3)} ms on this machine (1 thread; a Raspberry Pi is ~5-10x "
                  "slower, budget 20 ms per tick)",
                  f"- static tip-over lateral acceleration (track {_fmt(meta.get('track_width_m'), 3)} m, COM "
                  f"{_fmt(meta.get('com_height_m'), 3)} m): {_fmt(meta.get('tip_lat_accel'), 1)} m/s2; "
                  "a turn at v [m/s] and w [rad/s] needs v*w", ""]
    lines += ["## Components (our weighting)", ""]
    lines += _table(["component", "score 0-1", "weight"],
                    [[k, f"{v:.2f}", f"{S['weights'].get(k, 0):g}"] for k, v in S["components"].items()]) + [""]
    lines += ["## Worlds", "", "- nominal: xTerra's harness as is (no latency, noise or bias)",
              f"- field: {field_world(0).describe()}", f"- s2r: {s2r_world(0).describe()}", "",
              "Rules: fall = |roll| or |pitch| >= 70 deg or trunk contact; gate FAIL also on a near-fall "
              f"(>= {L['near_fall_deg']:g} deg), DNF, < {100 * L['min_progress']:.0f} % terrain progress, an uncleared "
              "curb or a self-contact. Full numbers: `results.json`, `scenarios.csv`, `ladder.csv`."]
    if meta.get("partial"):
        lines += ["", "**Partial run (`--only`)**: missing families score 0 and the gate covers only what ran."]
    (out / "scorecard.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_falls_md(out / "falls.md", label, results, L)
    try:
        make_figures(out, results, series, limits)
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] figures skipped: {exc}")


def write_falls_md(path: Path, label: str, results: list[dict], L: dict) -> None:
    lines = [f"# Falls and near-falls: {label}", "",
             "A fall is |roll| or |pitch| >= 70 deg or the trunk touching the ground / an obstacle. The onset is the "
             f"last tick with both below {stab.STABLE_DEG:g} deg; precursors are searched from 1 s before it. Roll > 0 "
             "= right side down, pitch > 0 = nose down.", ""]
    fallen = sorted((r for r in results if r["fell"]), key=lambda r: (not r["gate"], r["name"]))
    if not fallen:
        lines += ["No rollout fell.", ""]
    for r in fallen:
        fr = r.get("forensics") or {}
        lines += [f"## `{r['name']}` ({'gate' if r['gate'] else r['group']}; {r.get('world')}; scene {r['scene']})", "",
                  fr.get("narrative", r.get("fall_reason") or ""), ""]
        rows = [["fall reason", r.get("fall_reason")], ["time / place", f"t={_fmt(fr.get('t_fall_s'))} s, "
                f"x={_fmt(fr.get('x_m'))} m, y={_fmt(fr.get('y_m'))} m, z={_fmt(fr.get('z_m'), 3)} m"],
                ["speed", f"vx {_fmt(fr.get('vx_at_fall'))} (1 s before {_fmt(fr.get('vx_1s_before'))}), "
                 f"vy {_fmt(fr.get('vy_at_fall'))}, wz {_fmt(fr.get('wz_at_fall'))}"],
                ["command at fall", fr.get("cmd_at_fall")],
                ["phase at onset / fall", f"{fr.get('phase_at_onset')} / {fr.get('phase_at_fall')}"],
                ["attitude at fall", f"roll {_fmt(fr.get('roll_at_fall_deg'), 1)}, pitch "
                 f"{_fmt(fr.get('pitch_at_fall_deg'), 1)} deg ({fr.get('how')})"],
                ["divergence", f"{_fmt(fr.get('divergence_s'))} s from t={_fmt(fr.get('t_onset_s'))}; peak rates "
                 f"roll {_fmt(fr.get('peak_roll_rate_dps'), 0)}, pitch {_fmt(fr.get('peak_pitch_rate_dps'), 0)} deg/s"],
                ["wheels in the air", f"at onset {fr.get('wheels_air_at_onset')}, at fall {fr.get('wheels_air_at_fall')}"],
                ["joints past their stop", ", ".join(f"{j['joint']} {_fmt(j['margin_rad'], 3)}"
                                                     for j in fr.get("joints_past_stop") or []) or "none"],
                ["torque-saturated joints", ", ".join(f"{j['joint']} {_fmt(j['frac'])}"
                                                      for j in fr.get("saturated_joints") or []) or "none"],
                ["terrain contact (non-wheel)", ", ".join(f"{h['geom']} t={_fmt(h['t'])}"
                                                          for h in fr.get("body_hits") or []) or "none"],
                ["trace", f"`traces/{r['name']}.csv`"]]
        lines += _table(["", ""], rows) + [""]
        if fr.get("precursors"):
            lines += ["Precursors:", ""] + [f"- {p}" for p in fr["precursors"]] + [""]
    lines += ["## Near-fall episodes (|roll| or |pitch| >= 30 deg)", ""]
    rows = []
    for r in results:
        for ep in r.get("near_fall_episodes") or []:
            rows.append([f"`{r['name']}`", "FALL" if r["fell"] else r["status"], _fmt(ep.get("t_peak")),
                         _fmt(ep.get("x_m"), 1), _fmt(ep.get("vx")), ep.get("phase"), f"{ep['axis']} {ep['direction']}",
                         _fmt(ep.get("peak_deg"), 1), _fmt(ep.get("duration_s"))])
    lines += (_table(["scenario", "result", "t peak", "x [m]", "vx", "phase", "axis", "peak [deg]", "duration [s]"], rows)
              if rows else ["None."])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    js = [{"scenario": r["name"], "group": r["group"], "gate": r["gate"], "world": r.get("world"),
           "scene": r["scene"], **(r.get("forensics") or {})} for r in fallen]
    (path.parent / "falls.json").write_text(json.dumps(js, indent=2, default=str), encoding="utf-8")


def make_figures(out: Path, results: list[dict], series: dict, limits: dict) -> None:
    import matplotlib.pyplot as plt
    dk = [k for k in series if k.startswith("dash100")]
    if dk:
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
        for k in dk:
            s = series[k]
            ax[0].plot(s["t"], s["vx_world"], lw=1, label=k)
            ax[1].plot(s["x"], s["y"], lw=1, label=k)
        ax[0].axhline(limits["vx_max"], color="k", ls="--", lw=0.8, label="RC full throttle")
        ax[0].axhline(3.44, color="grey", lw=0.8, ls=":", label="rolling limit 3.44")
        ax[0].set_xlabel("time from start (s)"); ax[0].set_ylabel("forward speed (m/s)"); ax[0].legend(fontsize=7)
        ax[1].set_xlabel("x (m)"); ax[1].set_ylabel("y (m)"); ax[1].set_title("paths")
        for a_ in ax:
            a_.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(out / "dash.png", dpi=120); plt.close(fig)
    worlds = sorted({r["ladder_world"] for r in results if r.get("ladder_world")})
    if worlds:
        fig, ax = plt.subplots(2, 2, figsize=(13, 8))
        col = {"PASS": "tab:green", "WARN": "tab:orange", "FAIL": "tab:red"}
        wcol = ["tab:blue", "tab:purple", "tab:brown", "tab:gray"]
        for wi, wname in enumerate(worlds):
            rs = sorted((r for r in results if r.get("ladder_world") == wname), key=lambda r: r["ladder_v"])
            v = [r["ladder_v"] for r in rs]
            mk = "o" if wi == 0 else "s"
            ax[0, 0].plot(v, [r.get("vx_mean") or np.nan for r in rs], "-", lw=1, color=wcol[wi % 4], label=wname)
            ax[0, 0].scatter(v, [r.get("vx_mean") or np.nan for r in rs], c=[col[r["status"]] for r in rs],
                             marker=mk, zorder=3)
            ax[0, 1].plot(v, [r.get("roll_std_deg") or np.nan for r in rs], f"-{mk}", color=wcol[wi % 4], label=f"{wname} roll sd")
            ax[0, 1].plot(v, [r.get("pitch_std_deg") or np.nan for r in rs], f"--{mk}", color=wcol[wi % 4], label=f"{wname} pitch sd")
            ax[1, 0].plot(v, [r.get("tilt_worst_deg") or np.nan for r in rs], f"-{mk}", color=wcol[wi % 4], label=wname)
            ax[1, 1].plot(v, [(r.get("gait") or {}).get("bounce_share") or 0 for r in rs], f"-{mk}", color=wcol[wi % 4],
                          label=f"{wname} bounce share")
            ax[1, 1].plot(v, [(r.get("gait") or {}).get("flight_share") or 0 for r in rs], f"--{mk}", color=wcol[wi % 4],
                          label=f"{wname} flight share")
        lim = max(r["ladder_v"] for r in results if r.get("ladder_world"))
        ax[0, 0].plot([0, lim], [0, lim], "k:", lw=0.8, label="perfect tracking")
        ax[0, 0].set_title("achieved vs commanded (green PASS, orange WARN, red FAIL)")
        ax[0, 1].set_title("attitude steadiness"); ax[1, 0].set_title("worst |roll| / |pitch| in the run")
        ax[1, 0].axhline(70, color="r", lw=0.8); ax[1, 0].axhline(45, color="orange", lw=0.8, ls="--")
        ax[1, 1].set_title("landing bounce and flight")
        for a_ in ax.ravel():
            a_.set_xlabel("commanded speed (m/s)"); a_.grid(alpha=0.3); a_.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(out / "ladder.png", dpi=120); plt.close(fig)
    ys = [k for k in series if k.startswith(("yaw_", "stress_yaw"))]
    if ys:
        fig, ax = plt.subplots(len(ys), 1, figsize=(10, 2.8 * len(ys)), squeeze=False)
        for a_, k in zip(ax[:, 0], ys):
            s = series[k]
            a_.plot(s["t"], s["wz_b"], label="yaw rate"); a_.plot(s["t"], s["cmd_wz"], "--", label="command")
            a2 = a_.twinx(); a2.plot(s["t"], s["vx_b"], color="grey", lw=0.8); a2.set_ylabel("vx", color="grey")
            a_.set_title(k); a_.set_xlabel("s"); a_.set_ylabel("rad/s"); a_.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(out / "yaw_speed.png", dpi=120); plt.close(fig)
    fk = [k for k in series if k.startswith("fall:")][:9]
    if fk:
        n = len(fk); c = min(3, n); rws = int(math.ceil(n / c))
        fig, ax = plt.subplots(rws, c, figsize=(5 * c, 3.2 * rws), squeeze=False)
        for a_, k in zip(ax.ravel(), fk):
            s = series[k]
            a_.plot(s["t"], s["roll_deg"], label="roll"); a_.plot(s["t"], s["pitch_deg"], label="pitch")
            a_.axhline(70, color="r", lw=0.7); a_.axhline(-70, color="r", lw=0.7)
            a2 = a_.twinx(); a2.plot(s["t"], s["vx_b"], color="grey", lw=0.8)
            a_.set_title(k[5:], fontsize=9); a_.set_xlabel("s"); a_.legend(fontsize=7)
        for a_ in ax.ravel()[n:]:
            a_.axis("off")
        fig.tight_layout(); fig.savefig(out / "falls.png", dpi=120); plt.close(fig)


def leaderboard_line(label: str, S: dict) -> str:
    lb = S["leaderboard"]
    nom = S["ladder"].get("nominal") or {}
    ser = S["series"]
    s = (f"{label} | top speed {_fmt(lb['top_speed_mps'])} m/s | 100 m {_fmt(lb['dash_100m_s'], 1)} s | "
         f"stability {'PASS' if lb['stability_met'] else 'FAIL'} ({lb['gate_passed']})")
    if nom:
        s += f" | ladder stable to {_fmt(nom.get('stable_up_to'))}, clean to {_fmt(nom.get('clean_up_to'))} m/s"
    if ser["n"]:
        s += f" | series {ser['ok']}/{ser['n']}"
    return s + f" | sim score {_fmt(S['sim_score'], 1)}/100"


# =========================================================================== #
# Runtime setup (submission folder or a training run's checkpoint)
# =========================================================================== #
def stage_policy(args) -> tuple[str, Path | None]:
    """xTerra's loader looks for deploy.yaml next to the .pt and for the activation
    in params/agent.yaml. A ``submission/`` folder has final.pt, deploy.yaml and
    agent.yaml side by side, so stage them as a run dir it can read."""
    if args.policy:
        return args.policy, None
    sub = Path(args.submission)
    pt = sub / "final.pt"
    for f in ("final.pt", "deploy.yaml"):
        if not (sub / f).exists():
            raise SystemExit(f"[ERROR] {sub} has no {f}")
    if not (sub / "agent.yaml").exists():
        print("[WARN] submission has no agent.yaml: the actor activation defaults to elu")
    tmp = Path(tempfile.mkdtemp(prefix="lb_sub_"))
    (tmp / "params").mkdir()
    shutil.copy(pt, tmp / "final.pt")
    for f in ("deploy.yaml", "agent.yaml"):
        if (sub / f).exists():
            shutil.copy(sub / f, tmp / "params" / f)
            shutil.copy(sub / f, tmp / f)
    return str(tmp / "final.pt"), tmp


def deploy_limits(policy_path: str, args) -> dict:
    cfg = drv._resolve_deploy_cfg(policy_path, None) or {}
    tc = cfg.get("twist_command") or {}
    lim = {"vx_max": float((tc.get("lin_vel_x") or [0, 1.0])[1]),
           "vy_max": float(abs((tc.get("lin_vel_y") or [0, 1.0])[1])),
           "wz_max": float(abs((tc.get("ang_vel_z") or [0, 1.0])[1])),
           "deploy_vx_max": float((tc.get("lin_vel_x") or [0, 1.0])[1]),
           "source": "deploy.yaml twist_command"}
    if args.vmax is not None:
        lim["vx_max"] = float(args.vmax); lim["source"] = "--vmax override"
    return lim


def robot_geometry(rt) -> dict:
    """Track width, COM height and the static tip-over lateral acceleration
    g * (track / 2) / h_COM at the default stance on flat ground."""
    model = build_model(Scenario("geom", "diag"))
    data = mujoco.MjData(model)
    idx = ev.index_model(model)
    data.qpos[idx.floating_base_qadr + 2] = rt.spawn_z
    data.qpos[np.asarray(idx.qpos_idx)] = rt.default_joint_pos
    mujoco.mj_forward(model, data)
    ys = []
    for w in ("FL", "FR", "RL", "RR"):
        b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{w}_wheel")
        if b >= 0:
            ys.append(float(data.xpos[b][1]))
    zmin = min(float(data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{w}_wheel")][2])
               for w in ("FL", "FR", "RL", "RR")) - 0.086
    com = data.subtree_com[1]
    track = (max(ys) - min(ys)) if ys else float("nan")
    h = float(com[2] - zmin)
    return {"track_width_m": _f(track, 3), "com_height_m": _f(h, 3),
            "tip_lat_accel": _f(G * track / 2 / h, 2) if h > 0 else None}


_RT = None


def _worker_init(policy_path, actuator_model):
    global _RT, _DEFAULT_POSE
    import torch
    torch.set_num_threads(1)
    aa = argparse.Namespace(actuator_model=actuator_model, actuator_report=False)
    _RT = ev.build_runtime("lb", policy_path, None, False, None, ev.HEIGHT_MIN, aa)
    _DEFAULT_POSE = np.asarray(_RT.default_joint_pos, dtype=np.float64)


SERIES_KEYS = ("t", "x", "y", "vx_world", "vx_b", "wz_b", "cmd_vx", "cmd_wz", "power", "roll_deg", "pitch_deg")


def _run_one(payload):
    """Worker: one rollout -> metrics (+ forensics, traces and plot series)."""
    sc, limits, L, out_dir, save_traces = payload
    t0 = time.time()
    log = run(sc, _RT, limits, write_scene=False)
    m = metrics(sc, log, L)
    keep = {}
    if m["fell"]:
        m["forensics"] = stab.fall_forensics(
            log, joint_names=JOINT_NAMES, jrange=log["jrange"], jlimited=log["jlimited"], weight_n=log["weight_n"],
            reason=log["fall_reason"], push_t=log.get("push_t"), push_dir=log.get("push_dir"),
            push_force=sc.push_force, scenario=sc.name,
            extra={"world": log["world"], "scene": sc.scene, "payload_kg": sc.payload_kg})
        k1 = len(log["t"]); k0 = max(0, k1 - int(round(TRACE_S / log["policy_dt"])))
        keep[f"fall:{sc.name}"] = {k: log[k][k0:k1].tolist() for k in ("t", "roll_deg", "pitch_deg", "vx_b")}
        if out_dir and save_traces != "none":
            stab.write_trace(Path(out_dir) / "traces" / f"{sc.name}.csv", log, k0, k1, JOINT_NAMES)
    elif out_dir and save_traces != "none" and (m.get("tilt_worst_deg") or 0) >= L["near_fall_deg"]:
        kp = int(np.argmax(np.maximum(np.abs(log["roll_deg"]), np.abs(log["pitch_deg"]))))
        n2 = int(round(2.0 / log["policy_dt"]))
        stab.write_trace(Path(out_dir) / "traces" / f"{sc.name}_nearfall.csv", log, kp - n2, kp + n2, JOINT_NAMES)
    if out_dir and save_traces == "all" and not m["fell"]:
        stab.write_trace(Path(out_dir) / "traces" / f"{sc.name}.csv", log, 0, None, JOINT_NAMES)
    if sc.name.startswith(("dash100", "yaw_", "stress_yaw")):
        step = 2 if len(log["t"]) > 1500 else 1
        keep[sc.name] = {k: log[k][::step].tolist() for k in SERIES_KEYS}
    m["wall_s"] = round(time.time() - t0, 1)
    return m, keep


class Tee:
    """Console + run.log."""

    def __init__(self, path: Path | None):
        self.f = open(path, "w", encoding="utf-8") if path else None

    def __call__(self, msg: str = "") -> None:
        print(msg, flush=True)
        if self.f:
            self.f.write(msg + "\n"); self.f.flush()

    def close(self):
        if self.f:
            self.f.close()


def _track_word(m: dict) -> str:
    """'ok', 'over' (faster than commanded) or 'under' for a ladder rung."""
    if m.get("tracks"):
        return "ok"
    return "over" if (m.get("vx_mean") or 0.0) > (m.get("ladder_v") or 0.0) else "under"


def _status_line(sc: Scenario, m: dict) -> str:
    st = "FALL" if m["fell"] else m["status"]
    extra = ""
    if m["fell"]:
        fr = m.get("forensics") or {}
        extra = f"t={_fmt(m['fell_at'])} x={_fmt(fr.get('x_m'), 1)} vx={_fmt(fr.get('vx_at_fall'))}: {m['fall_reason']}"
    elif m["status"] == "FAIL":
        extra = m["fail_reasons"][0]
    elif m["status"] == "WARN":
        extra = "; ".join(w.split(":")[0] for w in m["warn_reasons"][:3])
    if sc.ladder_v is not None and not m["fell"]:
        g = m.get("gait") or {}
        extra = (f"vx {_fmt(m.get('vx_mean'))} {_track_word(m)}, {g.get('gait', '-')}, "
                 f"roll sd {_fmt(m.get('roll_std_deg'))}, tilt {_fmt(m.get('tilt_worst_deg'), 1)}"
                 + (f" | {extra}" if extra else ""))
    return f"  {sc.name:34s} {st:4s} {m['wall_s']:6.1f}s  {extra}"


def _cost(sc: Scenario) -> float:
    c = sc.duration + sc.settle
    if sc.scene.startswith("rough"):
        c *= 1.8
    return c


# =========================================================================== #
# Main
# =========================================================================== #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--submission", help="folder with final.pt, deploy.yaml, agent.yaml")
    src.add_argument("--policy", help="a training checkpoint (deploy.yaml / agent.yaml under its params/)")
    ap.add_argument("--label", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--vmax", type=float, default=None,
                    help="RC full-throttle forward speed; default = deploy.yaml lin_vel_x max")
    ap.add_argument("--ladder-max", type=float, default=None, help="top ladder rung (default vmax), e.g. 7.0")
    ap.add_argument("--ladder-step", type=float, default=None, help="ladder spacing (default 0.5, --quick 1.0)")
    ap.add_argument("--ladder-worlds", nargs="+", default=None, choices=["nominal", "field", "s2r", "grass"],
                    help="ladder worlds (default nominal field)")
    ap.add_argument("--sweep-beyond", action="store_true", help="(v1 flag) ladder up to max(vmax, 7.0)")
    ap.add_argument("--quick", action="store_true", help="reduced suite (~1/3 of the rollouts)")
    ap.add_argument("--mc", type=int, default=None, help="Monte-Carlo worlds (default 16, --quick 6; 0 = off)")
    ap.add_argument("--series", type=int, default=None, help="randomised 100 m dashes (default 12, --quick 4; 0 = off)")
    ap.add_argument("--no-stress", action="store_true", help="skip the stress tests")
    ap.add_argument("--only", nargs="*", default=None, help="run only scenarios whose name starts with these")
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--start-method", choices=["spawn", "fork", "forkserver"], default="spawn",
                    help="worker start method for --workers > 1 (spawn works on Windows and Linux)")
    ap.add_argument("--actuator-model", choices=["auto", "dcmotor", "ideal"], default="auto")
    ap.add_argument("--weights", type=str, default=None, help="JSON dict overriding the component weights")
    ap.add_argument("--limits", type=str, default=None, help="JSON dict overriding check thresholds (see LIMITS)")
    ap.add_argument("--speed-ref", type=float, default=SPEED_REF, help="top speed that scores 1.0 (m/s)")
    ap.add_argument("--save-traces", choices=["falls", "all", "none"], default="falls",
                    help="policy-rate trace CSVs: falls + near-falls (default), every rollout, or none")
    ap.add_argument("--strict", action="store_true", help="exit code 1 if stability is not met")
    args = ap.parse_args()

    policy_path, tmp = stage_policy(args)
    label = args.label or (Path(args.submission).resolve().name if args.submission
                           else f"{Path(args.policy).resolve().parent.name}/{Path(args.policy).stem}")
    out = Path(args.out) if args.out else _SCRIPT_DIR.parent / "analysis" / "leaderboard" / label.replace("/", "__")
    out.mkdir(parents=True, exist_ok=True)
    if (out / "traces").exists():
        shutil.rmtree(out / "traces", ignore_errors=True)
    log = Tee(out / "run.log")
    limits = deploy_limits(policy_path, args)
    L = dict(LIMITS)
    if args.limits:
        L.update(json.loads(args.limits))
    args._limits = L
    if args.sweep_beyond and args.ladder_max is None:
        args.ladder_max = max(limits["vx_max"], 7.0)
    if args.mc is None:
        args.mc = 6 if args.quick else 16
    if args.series is None:
        args.series = 4 if args.quick else 12
    weights = dict(DEFAULT_WEIGHTS)
    if args.weights:
        weights.update(json.loads(args.weights))
    suite = build_suite(limits, args)
    if args.only:
        suite = [s for s in suite if any(s.name.startswith(p) for p in args.only)]
    if not suite:
        raise SystemExit("[ERROR] no scenario matches --only")
    log(f"[lb {EVAL_VERSION}] {label}: {len(suite)} rollouts, RC limits {limits}, {args.workers} worker(s) -> {out}")

    # scenes once, in this process (workers only read them)
    for tok in sorted({s.scene for s in suite}):
        resolve_scene(tok, write=True)
    _worker_init(policy_path, args.actuator_model)
    try:
        n_params = int(sum(p.numel() for p in (_RT.policy.mlp.parameters() if hasattr(_RT.policy, "mlp")
                                               else _RT.policy.parameters())))
    except Exception:  # noqa: BLE001
        n_params = None
    geo = robot_geometry(_RT)
    log(f"[lb] robot: track {geo['track_width_m']} m, COM height {geo['com_height_m']} m -> static tip-over at "
        f"{geo['tip_lat_accel']} m/s2 lateral; field world: {field_world(0).describe()}")

    t0 = time.time()
    results: list = [None] * len(suite)
    series: dict = {}
    payloads = [(s, limits, L, str(out), args.save_traces) for s in suite]
    order = sorted(range(len(suite)), key=lambda i: -_cost(suite[i]))
    done = 0

    def handle(i, m, keep):
        nonlocal done
        results[i] = m; series.update(keep); done += 1
        log(f"[{done:3d}/{len(suite)}]" + _status_line(suite[i], m)[1:])
        if m["fell"] and m.get("forensics"):
            log("        " + m["forensics"]["narrative"])
    if args.workers > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor, as_completed
        ctx = mp.get_context(args.start_method)
        with ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=_worker_init,
                                 initargs=(policy_path, args.actuator_model)) as ex:
            futs = {ex.submit(_run_one, payloads[i]): i for i in order}
            for fu in as_completed(futs):
                m, keep = fu.result()
                handle(futs[fu], m, keep)
    else:
        for i in order:
            m, keep = _run_one(payloads[i])
            handle(i, m, keep)

    S = score(results, limits, weights, L, args.speed_ref)
    infer = [r["infer_ms"] for r in results if r.get("infer_ms") is not None]
    meta = {"policy": policy_path if tmp is None else args.submission, "policy_params": n_params,
            "infer_ms": float(np.median(infer)) if infer else None,
            "infer_ms_p99": float(np.max([r["infer_ms_p99"] for r in results if r.get("infer_ms_p99") is not None]))
            if infer else None,
            "wall_s": round(time.time() - t0, 1), "quick": args.quick, "mc": args.mc, "series": args.series,
            "n_rollouts": len(suite), "fall_tilt_deg": FALL_TILT_DEG, "partial": bool(args.only),
            "push": f"{PUSH_FORCE_N:g} N x {PUSH_DURATION_S:g} s", **geo}
    write_reports(out, label, limits, S, results, series, meta, L)
    lb_ = S["leaderboard"]
    log("")
    log("=" * 100)
    log(f"STABILITY {'PASS' if lb_['stability_met'] else 'FAIL'} ({lb_['gate_passed']} gate scenarios)")
    for g in S["gate_failures"]:
        log(f"  FAIL {g['scenario']}: {'; '.join(g['reasons'][:2])}")
    for wname, ls in S["ladder"].items():
        if ls:
            log(f"LADDER {wname:8s}: stable to {_fmt(ls['stable_up_to'])} | clean to {_fmt(ls['clean_up_to'])} | "
                f"tracks to {_fmt(ls['tracks_up_to'])} | reaches {_fmt(ls.get('top_achieved'))} m/s"
                + (f" | first FAIL {ls['first_fail']['v']:g}: {ls['first_fail']['reasons'][0]}" if ls.get('first_fail') else ""))
    ser = S["series"]
    if ser["n"]:
        log(f"SERIES  {ser['ok']}/{ser['n']} dashes ok, P(fall/attempt) {_fmt(ser['p_fall_per_attempt'])} "
            f"(<= {_fmt(ser['p_fall_upper95'])} at 95 %)")
    log(f"READY   {'yes' if S['readiness']['ready'] else 'no'}  {S['readiness']}")
    for f_ in S["falls"]:
        log(f"FALL    {f_['scenario']} ({'gate' if f_['gate'] else f_['group']})")
    for w in S["warnings"]:
        log(f"[WARN] {w}")
    log("=" * 100)
    log(leaderboard_line(label, S))
    log(f"[lb] wrote {out}/scorecard.md, falls.md, ladder.csv, results.json, scenarios.csv, run.log")
    log.close()
    if tmp is not None:
        shutil.rmtree(tmp, ignore_errors=True)
    if args.strict and not lb_["stability_met"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
