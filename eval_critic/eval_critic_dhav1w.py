"""CRITIC build of eval_scenario_dhav1w.py (same rollout, more ways to attack the policy).

Added on top of the scenario evaluator:
  --push-body / --push-angle-deg / --push-elev-deg   push any body (trunk, thigh, calf, wheel) from any direction
  --brake-flip          measured leg curve also limits BRAKING torque (review meet: "flip the curve")
  --wheel-torque-scale / --leg-torque-scale          derate one motor family only
  --floor-friction      also set the ground friction (default: wheel geom only)
  per-joint saturation / utilisation, wheel and knee positions, wheel contact state in timeseries.npz

Evaluate one DHAV-1W (wheeled) policy on ONE scenario in MuJoCo.

A scenario is a single rollout under one set of conditions: a velocity command
timeline, a base-pose command, a payload and its centre-of-mass shift, pushes, a
terrain, wheel friction, actuator latency and a few sim-to-real perturbations.
It writes one ``metrics.json`` (what the problem statement scores: speed, cost
of transport, tracking, falls, self collisions, push recovery) plus the logged
time series. Sweeps over scenarios belong in a wrapper script; this file runs
exactly one.

Policy loading, the ``deploy.yaml`` contract, observations and the actuator
model are ``eval_policy_dhav1w``'s (imported, or mirrored in :func:`rollout`).
What is new:

* the command is a timeline: ``--settle-s`` of zero command (standing start),
  then ``--cmd-vel`` or ``--cmd-schedule`` keyframes, slewed over ``--ramp-s``;
* the run ends after ``--duration`` or once ``--distance`` metres are covered,
  when the robot falls (70 deg roll/pitch, or the trunk touching the ground),
  or when a ``--distance`` run stops making progress (stuck on an obstacle);
* the robot is spawned facing so that its commanded travel direction points
  down the track (+x), so backward and lateral commands cross the terrain too;
* ``--heading-hold`` stands in for the driver: a yaw-rate correction that keeps
  the heading (``heading``) or the track centre line (``line``).

::

    # 100 m dash from standing at the deploy.yaml forward limit, 10 kg on top
    python scripts/eval_scenario_dhav1w.py --policy runA/model_900_jit.pt \\
        --cmd-vel max 0 0 --distance 100 --payload-kg 10 --heading-hold line

    # 250 N lateral pushes at 2 m/s on 8 cm bumps, 10 ms actuator latency
    python scripts/eval_scenario_dhav1w.py --policy runA/model_900_jit.pt \\
        --cmd-vel 2 0 0 --duration 20 --terrain uneven --terrain-height 0.08 \\
        --push-force 250 --push-count 3 --push-side alternate --latency-ms 10

    # yaw while at speed: 3 m/s straight, then add 0.8 rad/s at t = 6 s
    python scripts/eval_scenario_dhav1w.py --policy runA/model_900_jit.pt \\
        --cmd-schedule 0:3,0,0 6:3,0,0.8 --duration 12
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")  # headless: save figures, never show

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))

# The shared loaders print non-ASCII (arrows, ±); a Windows console defaults to
# cp1252 and would raise mid-run.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

# --video renders offscreen; with no DISPLAY fall back to EGL (GPU) before
# importing mujoco, as sim2sim_mujoco_dhav1w.py does. An explicit MUJOCO_GL wins.
if "--video" in sys.argv and "MUJOCO_GL" not in os.environ and not os.environ.get("DISPLAY") \
        and sys.platform.startswith("linux"):
    os.environ["MUJOCO_GL"] = "egl"

import mujoco  # noqa: E402

import sim2sim_mujoco_dhav1w as drv  # noqa: E402
import _track_builder as track_builder  # noqa: E402
from _actuator import add_actuator_args  # noqa: E402
from _contacts import ContactProbe, SelfContactProbe  # noqa: E402
from _scene_load import PAYLOAD_BODY, PAYLOAD_HALF_SIZE  # noqa: E402
from eval_policy_dhav1w import (  # noqa: E402
    LEG_COLS, NUM_JOINTS, WHEEL_COLS, ModelIndex, PolicyRuntime,
    _safe, _setup_viewer_cam, build_runtime, index_model,
)

G = 9.81
WHEEL_MAX_SPEED = 40.0     # wheel free-spin speed [rad/s] (README section 5); 45 is the no-load intercept
HELD_WINDOW_S = 0.5        # a speed counts as "held" if kept for this long
PUSH_WINDOW_S = 4.0        # push recovery is judged over this long after a push
PUSH_SETTLED_S = 0.5       # velocity error must stay inside tolerance this long to count as recovered
PUSH_VEL_TOL = 0.2         # recovered = planar velocity error below this [m/s] (or 1.5x the pre-push level)
STAND_SKIP_S = 0.5         # the spawn drop-in is left out of the standing stats
PAYLOAD_POS = (0.0, 0.0, 0.10)  # default payload box position in the base frame (load_model's default)
SIDES = ("left", "right", "front", "back")

# --leg-replay (r8l attribution, plans/rl_ownfast/28): {"bins": {segment: [12 leg actions]}, "ramps": [(x0, x1, seg)]}.
# The policy runs live; its 12 leg actions (policy order, wheels 3 / 7 / 11 / 15 excluded) are replaced by the mean
# of the bin of the track segment under the base. Set in main().
LEG_REPLAY: dict | None = None
_LEG_ACT = np.array([i for i in range(16) if i % 4 != 3])


def _leg_replay_bin(px: float) -> str:
    for x0, x1, seg in LEG_REPLAY["ramps"]:
        if x0 <= px <= x1:
            return seg
    return "flat"


def slope_bins(segments, ramp: float, plateau: float = 1.0):
    """(x0, x1, 'asc' / 'top' / 'desc') ranges of the slope hills of a track (same layout as _track_builder)."""
    out = []
    for kind, x0, x1 in segments:
        if kind != "slope":
            continue
        hill = 2 * ramp + plateau
        xp = x0 + 1.0
        while xp + hill <= x1 - 0.5:
            out += [(xp, xp + ramp, "asc"), (xp + ramp, xp + ramp + plateau, "top"),
                    (xp + ramp + plateau, xp + hill, "desc")]
            xp += hill + plateau
    return out


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _rms(x) -> float:
    x = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean(np.square(x)))) if x.size else float("nan")


def _held(x, n: int) -> float:
    """Highest value ``x`` stays above for ``n`` consecutive samples."""
    x = np.asarray(x, dtype=np.float64)
    if x.size < n or n < 1:
        return float("nan")
    return float(np.lib.stride_tricks.sliding_window_view(x, n).min(axis=1).max())


def _peak(x) -> float:
    """The sample with the largest magnitude, sign kept."""
    x = np.asarray(x, dtype=np.float64)
    return float(x[np.argmax(np.abs(x))]) if x.size else float("nan")


# --------------------------------------------------------------------------- #
# Scenario pieces.
# --------------------------------------------------------------------------- #
class CommandProfile:
    """Velocity command (vx, vy, wz) against profile time (0 = end of settle).

    Keyframes are piecewise constant; each change is slewed linearly over
    ``ramp_s`` from whatever the command was at that moment. Zero before the
    first keyframe.
    """

    def __init__(self, keyframes, ramp_s: float = 0.0):
        keyframes = sorted(keyframes, key=lambda kf: kf[0])
        self.times = np.array([kf[0] for kf in keyframes], dtype=np.float64)
        self.values = np.array([kf[1] for kf in keyframes], dtype=np.float64).reshape(-1, 3)
        self.ramp_s = float(ramp_s)
        self.starts = np.zeros_like(self.values)  # command at the moment each keyframe begins
        for k in range(1, len(self.times)):
            self.starts[k] = self._eval(k - 1, self.times[k])

    def _eval(self, k: int, t: float) -> np.ndarray:
        frac = 1.0 if self.ramp_s <= 0 else float(np.clip((t - self.times[k]) / self.ramp_s, 0.0, 1.0))
        return self.starts[k] + (self.values[k] - self.starts[k]) * frac

    def index(self, t):
        """Active keyframe at ``t`` (-1 before the first)."""
        return np.searchsorted(self.times, t, side="right") - 1

    def __call__(self, t: float) -> np.ndarray:
        k = int(self.index(t))
        return np.zeros(3) if k < 0 else self._eval(k, t)

    @property
    def peak_speed(self) -> float:
        return float(np.hypot(self.values[:, 0], self.values[:, 1]).max())

    @property
    def travel_yaw(self) -> float:
        """Body-frame direction of the first non-zero linear command [rad]."""
        for v in self.values:
            if np.hypot(v[0], v[1]) > 1e-6:
                return float(np.arctan2(v[1], v[0]))
        return 0.0


class FrictionMap:
    """Wheel sliding friction against world position: ``base`` everywhere except
    inside the ``(x0, x1, y0, y1, mu)`` patches. Where patches overlap, the last
    one wins (lanes are added after strips, so a lane overrides a strip)."""

    def __init__(self, base: float, patches=()):
        self.base = float(base)
        self.p = np.array(patches, dtype=np.float64).reshape(-1, 5)

    def __call__(self, x: float, y: float) -> float:
        p = self.p
        hit = np.flatnonzero((p[:, 0] <= x) & (x < p[:, 1]) & (p[:, 2] <= y) & (y < p[:, 3]))
        return float(p[hit[-1], 4]) if hit.size else self.base


@dataclass
class Case:
    """Everything one rollout needs besides the model and the policy."""
    profile: CommandProfile
    settle_s: float = 1.0
    duration: float = 10.0                 # profile-time cap [s]
    distance: float | None = None          # stop after this much progress along the track [m]
    stuck_s: float = 5.0                   # distance runs: give up after this long without progress
    transient_s: float = 2.0               # discarded after each command change for steady stats
    heading_hold: str = "off"              # off | heading | line
    heading_gain: float = 2.0
    heading_wz_max: float = 1.0
    lookahead: float = 2.0
    push_force: float = 0.0
    push_dur: float = 0.1
    pushes: list = field(default_factory=list)   # (by: "time" | "dist", at, side)
    push_body: str = "base"
    push_angle: float | None = None        # force azimuth in the heading frame [rad]; None = use side
    push_elev: float = 0.0                 # force elevation [rad], +up
    latency_ms: tuple[float, float] = (0.0, 0.0)
    latency_jumps: list = field(default_factory=list)  # (t0, t1, ms): fixed latency inside [t0, t1) [s]
    obs_noise: dict = field(default_factory=dict)  # obs term -> (n_min, n_max) on the raw value
    encoder_bias: np.ndarray = field(default_factory=lambda: np.zeros(NUM_JOINTS, dtype=np.float32))
    gyro_bias: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    imu_rot: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float32))  # IMU mount error
    obs_lag_steps: int = 0                 # sensor (observation) delay in physics steps
    friction: FrictionMap | None = None
    fall_tilt: float = math.radians(70.0)
    track_half_width: float = 2.0
    seed: int = 0


class BodyContactScan:
    """Robot-vs-terrain contacts on anything that is not a wheel.

    Terrain hangs off the worldbody (body 0). A contact between a world geom and
    a non-wheel robot geom is a leg or the trunk hitting the ground or an
    obstacle; a trunk geom is the hardware's "base contact".
    """

    def __init__(self, model, wheel_gids, base_id: int) -> None:
        body = np.asarray(model.geom_bodyid)
        self.world = body == 0
        self.wheel = np.zeros(model.ngeom, dtype=bool)
        self.wheel[list(wheel_gids)] = True
        self.trunk = body == base_id
        self.counts = np.zeros(model.ngeom, dtype=np.int64)

    def read(self, data) -> tuple[int, bool]:
        """(number of body contacts, trunk touching terrain) this step."""
        n, base = 0, False
        for ci in range(data.ncon):
            con = data.contact[ci]
            g1, g2 = con.geom1, con.geom2
            if self.world[g1] == self.world[g2]:
                continue
            g = g2 if self.world[g1] else g1
            if self.wheel[g]:
                continue
            n += 1
            self.counts[g] += 1
            base = base or bool(self.trunk[g])
        return n, base


# --------------------------------------------------------------------------- #
# Model: scene + payload.
# --------------------------------------------------------------------------- #
def robot_com_in_base(model, rt: PolicyRuntime, idx: ModelIndex) -> np.ndarray:
    """Whole-robot centre of mass at the default stance, in the base frame [m]."""
    data = mujoco.MjData(model)
    for i in range(NUM_JOINTS):
        data.qpos[idx.qpos_idx[i]] = rt.default_joint_pos[i]
    mujoco.mj_forward(model, data)
    rot = data.xmat[idx.base_id].reshape(3, 3)
    return rot.T @ (data.subtree_com[idx.base_id] - data.xpos[idx.base_id])


def load_scene(path, payload_kg: float = 0.0, payload_pos=PAYLOAD_POS) -> mujoco.MjModel:
    """Compile ``path``, optionally with a payload box rigidly on the base.

    Same construction as ``_scene_load.load_model`` (a child body of ``base``,
    so nq / nv / nu and the policy's joint indices are untouched), with the box
    placed anywhere in the base frame instead of only along z. The box sits in
    geom group 1 so the ground-height ray (group 0) never hits it.
    """
    if payload_kg <= 0:
        return mujoco.MjModel.from_xml_path(str(path))
    spec = mujoco.MjSpec.from_file(str(path))
    base = spec.body("base")
    if base is None:
        raise RuntimeError(f"{path}: no body named 'base' to mount a payload on")
    body = base.add_body(name=PAYLOAD_BODY, pos=[float(v) for v in payload_pos])
    geom = body.add_geom(name=f"{PAYLOAD_BODY}_geom", type=mujoco.mjtGeom.mjGEOM_BOX,
                         size=list(PAYLOAD_HALF_SIZE), contype=0, conaffinity=0, group=1,
                         rgba=[0.9, 0.4, 0.1, 1.0])
    geom.mass = float(payload_kg)
    return spec.compile()


def _imu_rot(roll_deg: float, pitch_deg: float) -> np.ndarray:
    """Body-to-IMU rotation for a mount error of roll then pitch (vectors in the body frame map to the IMU frame)."""
    r, p = math.radians(roll_deg), math.radians(pitch_deg)
    rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    return (ry @ rx).T.astype(np.float32)


def obs_noise_from_deploy(deploy_cfg: dict, scale: float) -> dict:
    """Per-term uniform noise the policy trained with (deploy.yaml), times ``scale``."""
    out = {}
    if scale <= 0:
        return out
    for term in (deploy_cfg or {}).get("observations") or []:
        nz = term.get("noise") or {}
        if "n_min" in nz and "n_max" in nz:
            out[term["name"]] = (scale * float(nz["n_min"]), scale * float(nz["n_max"]))
    return out


# --------------------------------------------------------------------------- #
# Rollout: one policy, one scenario.
# --------------------------------------------------------------------------- #
def rollout(model, data, rt: PolicyRuntime, idx: ModelIndex, case: Case,
            viewer=None, recorder=None) -> dict:
    """Run the scenario once and return the logged time series and events.

    The observation -> policy -> joint target path mirrors
    ``eval_policy_dhav1w.rollout``. Per policy tick the command comes from the
    profile (plus the heading-hold correction), pushes are triggered, wheel
    friction follows the track and the new targets are queued behind the
    actuator latency. Torque, power, saturation and contacts are sampled at the
    PHYSICS rate and reduced over each policy tick.
    """
    import torch

    rng = np.random.default_rng(case.seed)
    sim_dt = model.opt.timestep
    decimation = max(1, int(round(rt.policy_dt / sim_dt)))
    max_steps = int(round((case.settle_s + case.duration) / sim_dt))
    push_steps = max(1, int(round(case.push_dur / sim_dt)))
    pos_mask = np.array([k == "position" for k in rt.per_joint_kind], dtype=bool)
    qpos_idx = np.asarray(idx.qpos_idx, dtype=int)
    dof_idx = np.asarray(idx.dof_idx, dtype=int)
    act_idx = np.asarray(idx.act_idx, dtype=int)
    act_joint = np.asarray(rt.action_to_joint, dtype=int)
    leg_cols, wheel_cols = np.asarray(LEG_COLS), np.asarray(WHEEL_COLS)
    pose_cmd = rt.cmd_pose
    stop_derate = getattr(rt, "stop_derate", None)
    _jid = np.asarray(model.dof_jntid)[dof_idx]
    j_lo = np.where(pos_mask, model.jnt_range[_jid, 0], -np.inf)
    j_hi = np.where(pos_mask, model.jnt_range[_jid, 1], np.inf)

    probe = ContactProbe(model, drv.FOOT_GEOM_NAMES, None)
    self_probe = SelfContactProbe(model)
    body_scan = BodyContactScan(model, probe.gids, idx.base_id)
    # Height above the ground: a ray straight down that only sees geom group 0
    # (terrain; the robot is groups 2/3, the friction overlays group 1).
    ray_grp = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
    ray_gid = np.array([-1], dtype=np.int32)
    down = np.array([0.0, 0.0, -1.0])

    mujoco.mj_resetData(model, data)
    qadr = idx.floating_base_qadr
    data.qpos[qadr + 2] = rt.spawn_z
    data.qpos[qadr + 3:qadr + 7] = (np.cos(0.5 * rt.spawn_yaw), 0.0, 0.0, np.sin(0.5 * rt.spawn_yaw))
    data.qpos[qpos_idx] = rt.default_joint_pos
    mujoco.mj_forward(model, data)

    obs_history = np.zeros(rt.num_obs_history, dtype=np.float32)
    history_primed = False
    last_action = np.zeros(NUM_JOINTS, dtype=np.float32)
    targets = np.where(pos_mask, rt.default_joint_pos, 0.0)
    ctrl_targets = targets
    pending: deque = deque()          # (physics step to apply at, targets): the latency queue
    last_apply = 0

    tick_keys = ("t", "px", "py", "pz", "height", "yaw", "roll", "pitch", "vx", "vy", "wz",
                 "ref_vx", "ref_vy", "ref_wz", "cmd_vx", "cmd_vy", "cmd_wz", "heading_ref",
                 "progress", "pushing", "mu", "target_clipped", "latency_ms")
    win_keys = ("power", "power_pos", "leg_sat", "wheel_sat", "grf_total", "grf_foot_max",
                "self_contacts", "body_contacts")
    log = {k: [] for k in tick_keys + win_keys}
    jpos_hist, jvel_hist, act_hist, tau_hist = [], [], [], []
    tau_peak = np.zeros(NUM_JOINTS)
    dq_peak = np.zeros(NUM_JOINTS)
    win = {k: 0.0 for k in ("power", "power_pos", "leg_sat", "wheel_sat", "grf_total",
                            "self_contacts", "body_contacts")}
    win_foot_max, win_n = 0.0, 0
    sat_j_win = np.zeros(NUM_JOINTS); util_j_win = np.zeros(NUM_JOINTS); taumax_j_win = np.zeros(NUM_JOINTS)
    air_win = np.zeros(4)
    sat_j_hist, util_j_hist, taumax_j_hist, air_hist = [], [], [], []
    wheel_b_hist, knee_z_hist, hip_b_hist, wheel_z_hist = [], [], [], []
    legs = ("FL", "FR", "RL", "RR")
    wheel_bid = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{l}_wheel") for l in legs]
    calf_bid = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{l}_calf_link") for l in legs]
    thigh_bid = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{l}_thigh_link") for l in legs]
    push_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, case.push_body)
    if push_bid < 0:
        raise SystemExit(f"[ERROR] no body named {case.push_body!r}")

    origin_x = None                   # track position when the command profile starts
    best_progress, best_progress_t = 0.0, 0.0
    heading_ref = float(rt.spawn_yaw)
    next_push, push_left, push_vec = 0, 0, np.zeros(3)
    push_events: list[dict] = []
    base_contact = False
    self_first = body_first = None
    end_reason, fall_cause = "duration", None

    sens_hist: deque = deque(maxlen=case.obs_lag_steps + 1)   # (jpos, jvel, proj_grav, ang_vel) per physics step

    def _sense():
        r = drv._rot_from_quat(data.xquat[idx.base_id])
        return (data.qpos[qpos_idx].astype(np.float32), data.qvel[dof_idx].astype(np.float32),
                (r.T @ down).astype(np.float32), (r.T @ data.cvel[idx.base_id][:3]).astype(np.float32))

    wall_start = time.perf_counter()
    sim_anchor = data.time
    step = 0
    while step < max_steps:
        if step % decimation == 0:
            t = float(data.time)
            tp = t - case.settle_s    # profile time; negative while settling
            jpos = data.qpos[qpos_idx].astype(np.float32)
            jvel = data.qvel[dof_idx].astype(np.float32)
            rot = drv._rot_from_quat(data.xquat[idx.base_id])
            proj_grav = (rot.T @ down).astype(np.float32)
            ang_vel = (rot.T @ data.cvel[idx.base_id][:3]).astype(np.float32)
            lin_vel = drv.root_link_lin_vel_b(data, idx.base_id, rot)
            pos = data.xpos[idx.base_id].astype(np.float64).copy()
            yaw = float(np.arctan2(rot[1, 0], rot[0, 0]))
            roll = float(np.arctan2(rot[2, 1], rot[2, 2]))
            pitch = float(np.arcsin(np.clip(-rot[2, 0], -1.0, 1.0)))
            d = mujoco.mj_ray(model, data, pos, down, ray_grp, 1, -1, ray_gid)
            height = float(d) if d >= 0 else float(pos[2])
            if tp >= 0 and origin_x is None:
                origin_x = float(pos[0])
            progress = float(pos[0]) - origin_x if origin_x is not None else 0.0

            # ---- command: profile, plus the heading-hold correction ----
            ref = case.profile(tp)
            cmd_vel = ref.astype(np.float32)
            if tp >= 0 and case.heading_hold != "off":
                target = heading_ref
                if case.heading_hold == "line" and np.hypot(ref[0], ref[1]) > 1e-3:
                    # Aim at the centre line `lookahead` metres ahead.
                    target -= float(np.arctan2(pos[1], case.lookahead))
                cmd_vel[2] += float(np.clip(case.heading_gain * _wrap(target - yaw),
                                            -case.heading_wz_max, case.heading_wz_max))

            # ---- push trigger (the force itself is applied per physics step) ----
            if case.push_force > 0 and tp >= 0 and push_left == 0 and next_push < len(case.pushes):
                by, at, side = case.pushes[next_push]
                if (tp if by == "time" else progress) >= at:
                    c, s = np.cos(yaw), np.sin(yaw)
                    if case.push_angle is not None:
                        az = yaw + case.push_angle
                        ce = np.cos(case.push_elev)
                        push_vec = np.array([np.cos(az) * ce, np.sin(az) * ce, np.sin(case.push_elev)]) * case.push_force
                    else:
                        unit = {"left": (-s, c), "right": (s, -c), "front": (c, s), "back": (-c, -s)}[side]
                        push_vec = np.array([unit[0], unit[1], 0.0]) * case.push_force
                    push_left = push_steps
                    push_events.append({"t": t, "side": side, "progress_m": progress})
                    next_push += 1

            # ---- wheel friction follows the track ----
            mu_now = float("nan")
            if case.friction is not None:
                mus = [case.friction(float(data.geom_xpos[g][0]), float(data.geom_xpos[g][1])) for g in probe.gids]
                for g, mu in zip(probe.gids, mus):
                    model.geom_friction[g, 0] = mu
                mu_now = float(np.mean(mus))

            # ---- observation (raw -> noise -> clip -> scale, the training order) ----
            # sensor delay: the state `obs_lag_steps` physics steps ago; IMU mount error and gyro bias
            o_jpos, o_jvel, o_grav, o_angv = sens_hist[0] if case.obs_lag_steps > 0 and sens_hist else \
                (jpos, jvel, proj_grav, ang_vel)
            o_grav = case.imu_rot @ o_grav
            o_angv = case.imu_rot @ o_angv + case.gyro_bias
            joint_pos_rel = o_jpos + case.encoder_bias - rt.default_joint_pos
            joint_pos_rel[wheel_cols] = 0.0
            jvel_for_obs = o_jvel[rt.legacy_jvel_perm] if rt.legacy_jvel_perm is not None else o_jvel

            def _term(name: str, raw: np.ndarray, scale: float = 1.0) -> np.ndarray:
                noise = case.obs_noise.get(name)
                if noise is not None:
                    raw = raw + rng.uniform(noise[0], noise[1], size=raw.shape)
                clip = rt.term_clips.get(name)
                if clip is not None:
                    raw = np.clip(raw, clip[0], clip[1])
                return raw * scale

            parts = [
                _term("velocity_commands", cmd_vel),
                _term("base_ang_vel", o_angv, rt.ang_vel_scale),
                _term("projected_gravity", o_grav),
                _term("joint_pos_rel", joint_pos_rel),
                _term("joint_vel_rel", jvel_for_obs, rt.joint_vel_scale),
                _term("last_action", last_action),
            ]
            if rt.has_pose_cmd:
                parts.append(_term("pose_commands", pose_cmd))
            current_obs = np.concatenate(parts).astype(np.float32)

            if not history_primed and rt.backfill_history:
                obs_history = np.tile(current_obs, rt.num_obs_history // rt.num_one_step_obs)
            else:
                obs_history = np.concatenate([
                    current_obs, obs_history[: rt.num_obs_history - rt.num_one_step_obs]])
            history_primed = True
            if not rt.is_v2:
                obs_history = np.clip(obs_history, -100.0, 100.0)
            obs_history = obs_history.astype(np.float32)

            net_in = drv._policy_input(obs_history, rt.history_layout, rt.num_one_step_obs, rt.has_pose_cmd)
            with torch.no_grad():
                obs_t = torch.from_numpy(net_in).unsqueeze(0)
                a = rt.policy.act_inference(obs_t) if rt.kind == "mlp" else rt.policy(obs_t)
                actions = a.squeeze(0).cpu().numpy().astype(np.float32)
            if not np.all(np.isfinite(actions)):
                actions = np.zeros(NUM_JOINTS, dtype=np.float32)
            if rt.raw_action_clip is not None:
                actions = np.clip(actions, -rt.raw_action_clip, rt.raw_action_clip)
            if LEG_REPLAY is not None and tp >= 0.0:
                actions[_LEG_ACT] = LEG_REPLAY["bins"][_leg_replay_bin(float(pos[0]))]
            last_action = actions.copy()

            raw_t = actions * rt.per_joint_scale[act_joint] + np.where(
                pos_mask[act_joint], rt.default_joint_pos[act_joint], 0.0)
            clipped_t = np.clip(raw_t, rt.target_lo[act_joint], rt.target_hi[act_joint])
            targets = targets.copy()
            targets[act_joint] = clipped_t

            # ---- actuator latency: the new targets take effect `lag` later ----
            lag_ms = float(rng.uniform(*case.latency_ms)) if case.latency_ms[1] > case.latency_ms[0] \
                else float(case.latency_ms[0])
            for j0, j1, jms in case.latency_jumps:
                if j0 <= t < j1:
                    lag_ms = jms
            last_apply = max(last_apply, step + int(round(lag_ms * 1e-3 / sim_dt)))
            pending.append((last_apply, targets))

            log["t"].append(t)
            log["px"].append(pos[0]); log["py"].append(pos[1]); log["pz"].append(pos[2])
            log["height"].append(height); log["yaw"].append(yaw)
            log["roll"].append(roll); log["pitch"].append(pitch)
            log["vx"].append(float(lin_vel[0])); log["vy"].append(float(lin_vel[1]))
            log["wz"].append(float(ang_vel[2]))
            log["ref_vx"].append(ref[0]); log["ref_vy"].append(ref[1]); log["ref_wz"].append(ref[2])
            log["cmd_vx"].append(float(cmd_vel[0])); log["cmd_vy"].append(float(cmd_vel[1]))
            log["cmd_wz"].append(float(cmd_vel[2]))
            log["heading_ref"].append(heading_ref)
            log["progress"].append(progress)
            log["pushing"].append(int(push_left > 0))
            log["mu"].append(mu_now)
            log["target_clipped"].append(int(np.any(np.abs(raw_t - clipped_t) > 1e-9)))
            log["latency_ms"].append(lag_ms)
            jpos_hist.append(jpos.copy()); jvel_hist.append(jvel.copy()); act_hist.append(actions.copy())
            wheel_b_hist.append((data.xpos[wheel_bid] - pos) @ rot)
            hip_b_hist.append((data.xpos[thigh_bid] - pos) @ rot)
            knee_z_hist.append(data.xpos[calf_bid][:, 2].copy())
            wheel_z_hist.append(data.xpos[wheel_bid][:, 2].copy())
            if tp >= 0:
                heading_ref += float(ref[2]) * rt.policy_dt

            # ---- termination ----
            if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
                end_reason, fall_cause = "fell", "sim_unstable"
            elif abs(roll) > case.fall_tilt:
                end_reason, fall_cause = "fell", "roll"
            elif abs(pitch) > case.fall_tilt:
                end_reason, fall_cause = "fell", "pitch"
            elif base_contact:
                end_reason, fall_cause = "fell", "base_contact"
            elif case.distance is not None and progress >= case.distance:
                end_reason = "distance"
            elif case.distance is not None and case.stuck_s > 0:
                # Stuck: commanded to move, yet no new ground for `stuck_s`.
                if progress > best_progress + 0.05 or np.hypot(ref[0], ref[1]) < 0.05:
                    best_progress, best_progress_t = max(progress, best_progress), tp
                elif tp - best_progress_t > case.stuck_s:
                    end_reason = "stuck"
            if end_reason != "duration":
                break

        # ---- physics step: PD + torque-speed limit on the (delayed) targets ----
        while pending and pending[0][0] <= step:
            ctrl_targets = pending.popleft()[1]
        q_step = data.qpos[qpos_idx]
        dq_step = data.qvel[dof_idx]
        kp_now = rt.kp
        if stop_derate is not None:              # assumed driver law: kp cut near either end of the joint range
            near = pos_mask & ((q_step > j_hi - stop_derate[0]) | (q_step < j_lo + stop_derate[0]))
            kp_now = np.where(near, rt.kp * stop_derate[1], rt.kp)
        tau_des = np.where(pos_mask,
                           kp_now * (ctrl_targets - q_step) + rt.kd * (-dq_step),
                           rt.kd * (ctrl_targets - dq_step))
        tau_step, tau_lo, tau_hi = rt.actuator.clip(tau_des, dq_step)
        data.ctrl[act_idx] = np.nan_to_num(tau_step)
        data.xfrc_applied[push_bid, :3] = push_vec if push_left > 0 else 0.0
        mujoco.mj_step(model, data)
        if case.obs_lag_steps > 0:
            sens_hist.append(_sense())
        if push_left > 0:
            push_left -= 1

        mech = tau_step * dq_step
        saturated = (tau_des > tau_hi + 1e-9) | (tau_des < tau_lo - 1e-9)
        np.maximum(tau_peak, np.abs(tau_step), out=tau_peak)
        np.maximum(dq_peak, np.abs(dq_step), out=dq_peak)
        normal, _, _ = probe.read(model, data)
        n_self, _, _ = self_probe.read(model, data)
        n_body, base_hit = body_scan.read(data)
        base_contact = base_contact or base_hit
        if n_self and self_first is None:
            self_first = float(data.time)
        if n_body and body_first is None:
            body_first = float(data.time)
        sat_j_win += saturated
        avail = np.where(tau_step >= 0, tau_hi, -tau_lo)
        with np.errstate(divide="ignore", invalid="ignore"):
            u = np.where(avail > 1e-6, np.abs(tau_step) / avail, 1.0)
        np.maximum(util_j_win, u, out=util_j_win)
        np.maximum(taumax_j_win, np.abs(tau_step), out=taumax_j_win)
        air_win += (normal <= 1e-6)
        win["power"] += float(np.abs(mech).sum())
        win["power_pos"] += float(np.maximum(mech, 0.0).sum())
        win["leg_sat"] += float(saturated[leg_cols].any())
        win["wheel_sat"] += float(saturated[wheel_cols].any())
        win["grf_total"] += float(normal.sum())
        win["self_contacts"] += float(n_self > 0)
        win["body_contacts"] += float(n_body > 0)
        win_foot_max = max(win_foot_max, float(normal.max()))
        win_n += 1

        if step % decimation == decimation - 1:
            # Close the policy-tick window: physics-rate means (and the foot-force max).
            for k in win:
                log[k].append(win[k] / win_n)
                win[k] = 0.0
            log["grf_foot_max"].append(win_foot_max)
            tau_hist.append(tau_step.copy())
            sat_j_hist.append(sat_j_win / win_n); util_j_hist.append(util_j_win.copy())
            taumax_j_hist.append(taumax_j_win.copy()); air_hist.append(air_win / win_n)
            sat_j_win[:] = 0; util_j_win[:] = 0; taumax_j_win[:] = 0; air_win[:] = 0
            win_foot_max, win_n = 0.0, 0
            if recorder is not None:
                recorder(data)
            if viewer is not None:
                if not viewer.is_running():
                    end_reason = "viewer_closed"
                    break
                viewer.sync()
                target_wall = wall_start + (data.time - sim_anchor)
                now = time.perf_counter()
                if now < target_wall:
                    time.sleep(target_wall - now)
        step += 1

    data.xfrc_applied[push_bid, :] = 0.0
    n = len(log["t"])

    def _pad(vals, width=None):
        """Window series are one short when the run ends on a tick: pad with zeros."""
        arr = np.asarray(vals, dtype=np.float64).reshape((len(vals),) + ((width,) if width else ()))
        if len(arr) < n:
            arr = np.concatenate([arr, np.zeros((n - len(arr),) + arr.shape[1:])])
        return arr[:n]

    out = {k: np.asarray(log[k], dtype=np.float64) for k in tick_keys}
    out.update({k: _pad(log[k]) for k in win_keys})
    out["jpos"] = np.asarray(jpos_hist, dtype=np.float64)
    out["jvel"] = np.asarray(jvel_hist, dtype=np.float64)
    out["actions"] = np.asarray(act_hist, dtype=np.float64)
    out["tau"] = _pad(tau_hist, NUM_JOINTS)
    out["sat_j"] = _pad(sat_j_hist, NUM_JOINTS)
    out["util_j"] = _pad(util_j_hist, NUM_JOINTS)
    out["taumax_j"] = _pad(taumax_j_hist, NUM_JOINTS)
    out["wheel_air"] = _pad(air_hist, 4)
    out["wheel_b"] = np.asarray(wheel_b_hist, dtype=np.float64)
    out["hip_b"] = np.asarray(hip_b_hist, dtype=np.float64)
    out["knee_z"] = np.asarray(knee_z_hist, dtype=np.float64)
    out["wheel_z"] = np.asarray(wheel_z_hist, dtype=np.float64)
    out["events"] = {
        "end_reason": end_reason, "fall_cause": fall_cause, "pushes": push_events,
        "tau_peak": tau_peak, "dq_peak": dq_peak,
        "self_first_t": self_first, "body_first_t": body_first,
        "self_pairs": dict(sorted(self_probe.pair_counts.items(), key=lambda kv: -kv[1])[:5]),
        "min_clearance_m": self_probe.min_clearance, "min_clearance_pair": self_probe.min_clearance_pair,
        "body_geoms": {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g): int(c)
                       for g, c in enumerate(body_scan.counts) if c},
    }
    return out


# --------------------------------------------------------------------------- #
# Reduction: time series -> metrics.
# --------------------------------------------------------------------------- #
def summarize(log: dict, case: Case, rt: PolicyRuntime, mass_total: float, mass_robot: float):
    """Returns ``(metrics, segments, pushes)``: flat scalars, one row per command
    keyframe, one row per push."""
    ev = log["events"]
    t = log["t"]
    dt = rt.policy_dt
    tp = t - case.settle_s
    prof = tp >= 0
    nan = float("nan")
    m: dict = {}
    if prof.sum() < 3:
        return {"end_reason": ev["end_reason"], "fell": ev["fall_cause"] is not None,
                "fall_cause": ev["fall_cause"], "completed": False}, [], []

    # Steady state: past the ramp and `transient_s` after the active keyframe began.
    kidx = case.profile.index(tp)
    since = tp - case.profile.times[np.clip(kidx, 0, None)]
    steady = (kidx >= 0) & (since >= case.profile.ramp_s + case.transient_s)
    if steady.sum() < 5:
        steady = prof & (kidx >= 0)
    if steady.sum() < 1:
        steady = prof

    vel = {"vx": log["vx"], "vy": log["vy"], "wz": log["wz"]}
    cmd = {"vx": log["cmd_vx"], "vy": log["cmd_vy"], "wz": log["cmd_wz"]}
    speed = np.hypot(log["vx"], log["vy"])
    cmd_peak = {"vx": _peak(case.profile.values[:, 0]), "vy": _peak(case.profile.values[:, 1]),
                "wz": _peak(case.profile.values[:, 2])}
    n_held = max(1, int(round(HELD_WINDOW_S / dt)))
    path_len = float(np.hypot(np.diff(log["px"][prof]), np.diff(log["py"][prof])).sum())

    # ---- result ----
    fell = ev["fall_cause"] is not None
    m["end_reason"] = ev["end_reason"]
    m["fell"] = fell
    m["fall_cause"] = ev["fall_cause"]
    m["fall_time_s"] = float(tp[-1]) if fell else nan
    m["fall_distance_m"] = float(log["progress"][-1]) if fell else nan
    m["completed"] = (not fell) and ev["end_reason"] in ("duration", "distance") and (
        case.distance is None or ev["end_reason"] == "distance")
    m["run_time_s"] = float(tp[-1])
    m["distance_m"] = float(log["progress"][-1])
    m["path_len_m"] = path_len

    # ---- velocities ----
    for ax in ("vx", "vy", "wz"):
        v = vel[ax]
        sign = np.sign(cmd_peak[ax])
        m[f"{ax}_mean"] = float(v[steady].mean())
        m[f"{ax}_peak"] = _peak(v[prof])
        # Along the commanded direction; magnitude for an axis that is never commanded.
        m[f"{ax}_held"] = _held(sign * v[prof], n_held) * sign if sign != 0 else _held(np.abs(v[prof]), n_held)
        m[f"{ax}_err_rms"] = _rms((v - cmd[ax])[steady])
    m["speed_mean"] = float(speed[steady].mean())
    m["speed_peak"] = float(speed[prof].max())
    m["speed_held"] = _held(speed[prof], n_held)

    # ---- dash: time over the distance, and acceleration off the line ----
    s = log["progress"]
    for key in ("dash_time_s", "dash_mean_speed", "split_25_s", "split_50_s", "split_75_s"):
        m[key] = nan
    if case.distance is not None:
        def _time_at(dist):
            hit = np.nonzero(prof & (s >= dist))[0]
            if not hit.size:
                return nan
            i = int(hit[0])
            if i == 0 or s[i] <= s[i - 1]:
                return float(tp[i])
            return float(tp[i - 1] + (dist - s[i - 1]) / (s[i] - s[i - 1]) * (tp[i] - tp[i - 1]))
        m["dash_time_s"] = _time_at(case.distance)
        if np.isfinite(m["dash_time_s"]) and m["dash_time_s"] > 0:
            m["dash_mean_speed"] = case.distance / m["dash_time_s"]
        for frac in (25, 50, 75):
            m[f"split_{frac}_s"] = _time_at(case.distance * frac / 100.0)
    # Time and distance to 90 % of the first commanded value on its dominant axis.
    m["accel_t90_s"] = m["accel_dist90_m"] = nan
    first = case.profile.values[0]
    ax_i = int(np.argmax(np.abs(first[:2]))) if np.abs(first[:2]).max() > 1e-6 else 2
    target = first[ax_i]
    if abs(target) > 1e-6:
        v = (log["vx"], log["vy"], log["wz"])[ax_i] * np.sign(target)
        hit = np.nonzero(prof & (tp >= case.profile.times[0]) & (v >= 0.9 * abs(target)))[0]
        if hit.size:
            m["accel_t90_s"] = float(tp[hit[0]] - case.profile.times[0])
            m["accel_dist90_m"] = float(s[hit[0]])

    # ---- pose ----
    roll, pitch, height = log["roll"], log["pitch"], log["height"]
    m["height_mean"] = float(height[steady].mean())
    m["height_min"] = float(height[prof].min())
    m["height_max"] = float(height[prof].max())
    m["roll_mean_deg"] = float(np.degrees(roll[steady].mean()))
    m["roll_peak_deg"] = float(np.degrees(_peak(roll)))
    m["pitch_mean_deg"] = float(np.degrees(pitch[steady].mean()))
    m["pitch_peak_deg"] = float(np.degrees(_peak(pitch)))
    tilt_peak = float(np.degrees(max(np.abs(roll).max(), np.abs(pitch).max())))
    m["tilt_peak_deg"] = tilt_peak
    m["tilt_margin_deg"] = float(np.degrees(case.fall_tilt)) - tilt_peak
    m["height_err_rms"] = m["pitch_err_rms_deg"] = m["roll_err_rms_deg"] = nan
    if rt.has_pose_cmd:
        # Training convention (mdp/rewards.py): the height command is a deviation
        # from nominal_height; pitch = asin(g_x), roll = atan2(-g_y, -g_z).
        nominal = float((rt.pose_meta or {}).get("nominal_height", nan))
        m["height_err_rms"] = _rms((height - (nominal + float(rt.cmd_pose[0])))[steady])
        m["pitch_err_rms_deg"] = float(np.degrees(_rms((pitch - float(rt.cmd_pose[1]))[steady])))
        m["roll_err_rms_deg"] = float(np.degrees(_rms((roll - float(rt.cmd_pose[2]))[steady])))

    # ---- energy and cost of transport: CoT = E / (m g d) = P / (m g v) ----
    power = log["power"]
    energy = float(power[prof].sum() * dt)
    m["power_mean_W"] = float(power[steady].mean())
    m["power_peak_W"] = float(power[prof].max())
    m["energy_J"] = energy
    has_dist = path_len > 0.5
    m["cot"] = energy / (mass_total * G * path_len) if has_dist else nan
    m["cot_robot_mass"] = energy / (mass_robot * G * path_len) if has_dist else nan
    m["cot_pos_work"] = float(log["power_pos"][prof].sum() * dt) / (mass_total * G * path_len) if has_dist else nan
    v_ss = float(speed[steady].mean())
    m["cot_steady"] = m["power_mean_W"] / (mass_total * G * v_ss) if v_ss > 0.1 else nan
    # Worst 1 s window that still moved at least 0.3 m: instantaneous CoT diverges at rest.
    m["cot_worst_1s"] = nan
    n_win = int(round(1.0 / dt))
    p_prof, v_prof = power[prof], speed[prof]
    if p_prof.size > n_win:
        e_win = np.convolve(p_prof * dt, np.ones(n_win), mode="valid")
        d_win = np.convolve(v_prof * dt, np.ones(n_win), mode="valid")
        ok = d_win >= 0.3
        if ok.any():
            m["cot_worst_1s"] = float((e_win[ok] / (mass_total * G * d_win[ok])).max())

    # ---- heading and lateral drift ----
    head_err = _wrap(log["yaw"] - log["heading_ref"])
    m["heading_err_final_deg"] = float(np.degrees(head_err[-1]))
    m["heading_err_peak_deg"] = float(np.degrees(_peak(head_err[prof])))
    straight = bool(np.all(np.abs(case.profile.values[:, 2]) < 1e-9))
    y = log["py"] - log["py"][prof][0]
    m["lateral_final_m"] = float(y[-1]) if straight else nan
    m["lateral_peak_m"] = _peak(y[prof]) if straight else nan
    m["off_track_frac"] = float((np.abs(log["py"][prof]) > case.track_half_width).mean()) if straight else nan
    m["hold_wz_mean_abs"] = float(np.abs(log["cmd_wz"] - log["ref_wz"])[prof].mean())

    # ---- actuator limits ----
    wheel_speed = np.abs(log["jvel"][:, WHEEL_COLS])
    m["wheel_speed_peak"] = float(ev["dq_peak"][WHEEL_COLS].max())
    m["wheel_over_max_frac"] = float((wheel_speed[prof] > WHEEL_MAX_SPEED).any(axis=1).mean())
    m["leg_tau_peak"] = float(ev["tau_peak"][LEG_COLS].max())
    m["wheel_tau_peak"] = float(ev["tau_peak"][WHEEL_COLS].max())
    m["leg_sat_frac"] = float(log["leg_sat"][prof].mean())
    m["wheel_sat_frac"] = float(log["wheel_sat"][prof].mean())
    v_nl = rt.actuator.v_nl[LEG_COLS]
    with np.errstate(invalid="ignore"):
        m["leg_speed_peak_frac"] = float(np.nanmax(ev["dq_peak"][LEG_COLS] / v_nl)) \
            if np.isfinite(v_nl).any() else nan
    m["target_clip_frac"] = float(log["target_clipped"][prof].mean())

    # ---- smoothness and loading ----
    d_act = np.abs(np.diff(log["actions"], axis=0))[steady[1:]]
    m["action_rate_mean"] = float(d_act.mean()) if d_act.size else nan
    wheel_surf = log["jvel"][:, WHEEL_COLS] * drv.WHEEL_RADIUS
    m["wheel_slip_mean"] = float(np.abs(wheel_surf - log["vx"][:, None])[steady].mean())
    m["grf_foot_peak_N"] = float(log["grf_foot_max"].max())
    m["grf_foot_peak_bw"] = m["grf_foot_peak_N"] / (mass_total * G)

    # ---- contacts ----
    # The contact series hold, per tick, the fraction of physics steps in contact.
    m["self_collision"] = ev["self_first_t"] is not None
    m["self_collision_s"] = float(log["self_contacts"].sum() * dt)
    m["self_collision_first_s"] = ev["self_first_t"] - case.settle_s if ev["self_first_t"] is not None else nan
    m["min_clearance_m"] = float(ev["min_clearance_m"]) if np.isfinite(ev["min_clearance_m"]) else nan
    m["body_contact"] = ev["body_first_t"] is not None
    m["body_contact_s"] = float(log["body_contacts"].sum() * dt)
    m["body_contact_first_s"] = ev["body_first_t"] - case.settle_s if ev["body_first_t"] is not None else nan

    # ---- standing: every tick with a zero command, spawn drop-in left out ----
    zero_cmd = (np.abs(log["cmd_vx"]) + np.abs(log["cmd_vy"]) + np.abs(log["cmd_wz"]) < 1e-9) & (t >= STAND_SKIP_S)
    for key in ("stand_joint_dev_rms", "stand_joint_dev_max", "stand_creep_m", "stand_speed_rms"):
        m[key] = nan
    if zero_cmd.sum() >= 5:
        dev = (log["jpos"] - rt.default_joint_pos)[zero_cmd][:, LEG_COLS]
        m["stand_joint_dev_rms"] = _rms(dev)
        m["stand_joint_dev_max"] = float(np.abs(dev).max())
        m["stand_creep_m"] = float((speed * dt)[zero_cmd].sum())
        m["stand_speed_rms"] = _rms(speed[zero_cmd])

    # ---- one row per command keyframe ----
    segments = []
    for k in range(len(case.profile.times)):
        in_seg = kidx == k
        ss = in_seg & steady
        if not in_seg.any():
            continue
        use = ss if ss.sum() >= 5 else in_seg
        v_seg = float(speed[use].mean())
        segments.append({
            "t0": float(case.profile.times[k]), "t1": float(tp[in_seg][-1]),
            "cmd_vx": float(case.profile.values[k, 0]), "cmd_vy": float(case.profile.values[k, 1]),
            "cmd_wz": float(case.profile.values[k, 2]), "steady_samples": int(ss.sum()),
            "vx_mean": float(log["vx"][use].mean()), "vy_mean": float(log["vy"][use].mean()),
            "wz_mean": float(log["wz"][use].mean()),
            "vx_err_rms": _rms((log["vx"] - log["cmd_vx"])[use]),
            "vy_err_rms": _rms((log["vy"] - log["cmd_vy"])[use]),
            "wz_err_rms": _rms((log["wz"] - log["cmd_wz"])[use]),
            "roll_peak_deg": float(np.degrees(_peak(roll[in_seg]))),
            "pitch_peak_deg": float(np.degrees(_peak(pitch[in_seg]))),
            "cot": float(power[use].mean() / (mass_total * G * v_seg)) if v_seg > 0.1 else nan,
        })

    # ---- one row per push ----
    pushes = []
    v_err = np.hypot(log["vx"] - log["cmd_vx"], log["vy"] - log["cmd_vy"])
    n_set = max(1, int(round(PUSH_SETTLED_S / dt)))
    for j, pe in enumerate(ev["pushes"]):
        i0 = int(np.searchsorted(t, pe["t"]))
        t_next = ev["pushes"][j + 1]["t"] if j + 1 < len(ev["pushes"]) else np.inf
        w = (t >= pe["t"]) & (t <= min(pe["t"] + PUSH_WINDOW_S, t_next))
        pre = (t >= pe["t"] - 1.0) & (t < pe["t"])
        tol = max(PUSH_VEL_TOL, 1.5 * float(v_err[pre].mean())) if pre.any() else PUSH_VEL_TOL
        after = np.nonzero(w & (t >= pe["t"] + case.push_dur))[0]
        recover = nan
        if after.size >= n_set:
            # First moment from which the error stays inside the tolerance for n_set ticks.
            worst = np.lib.stride_tricks.sliding_window_view(v_err[after], n_set).max(axis=1)
            ok = np.nonzero(worst <= tol)[0]
            if ok.size:
                recover = float(t[after[ok[0]]] - (pe["t"] + case.push_dur))
        pushes.append({
            "t_s": pe["t"] - case.settle_s, "side": pe["side"], "progress_m": pe["progress_m"],
            "survived": not (fell and t[-1] <= pe["t"] + PUSH_WINDOW_S),
            "peak_lateral_m": float(np.abs(log["py"][w] - log["py"][min(i0, len(t) - 1)]).max()),
            "peak_roll_deg": float(np.degrees(np.abs(roll[w]).max())),
            "peak_pitch_deg": float(np.degrees(np.abs(pitch[w]).max())),
            "peak_vel_err": float(v_err[w].max()),
            "recover_s": recover,
        })
    m["push_count"] = len(pushes)
    m["push_survived"] = int(sum(p["survived"] for p in pushes))
    rec = [p["recover_s"] for p in pushes]
    m["push_recover_s_max"] = float(np.max(rec)) if rec and np.all(np.isfinite(rec)) else nan
    m["push_peak_lateral_m"] = float(max((p["peak_lateral_m"] for p in pushes), default=nan))
    m["push_peak_tilt_deg"] = float(max((max(p["peak_roll_deg"], p["peak_pitch_deg"]) for p in pushes),
                                        default=nan))
    return m, segments, pushes


# --------------------------------------------------------------------------- #
# Output.
# --------------------------------------------------------------------------- #
def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return float(obj) if np.isfinite(obj) else None  # strict JSON has no NaN
    if isinstance(obj, Path):
        return str(obj)
    return obj


def make_figure(log: dict, case: Case, title: str, path: Path) -> None:
    import matplotlib.pyplot as plt

    tp = log["t"] - case.settle_s
    fig, axes = plt.subplots(5, 1, figsize=(11, 13), sharex=True)
    for ax_name, color in (("vx", "tab:blue"), ("vy", "tab:orange")):
        axes[0].plot(tp, log[ax_name], color=color, label=ax_name)
        axes[0].plot(tp, log[f"cmd_{ax_name}"], color=color, ls="--", lw=1)
    axes[0].set_ylabel("lin vel [m/s]"); axes[0].legend(loc="upper right")
    axes[1].plot(tp, log["wz"], color="tab:green", label="wz")
    axes[1].plot(tp, log["cmd_wz"], color="tab:green", ls="--", lw=1, label="command")
    axes[1].set_ylabel("yaw rate [rad/s]"); axes[1].legend(loc="upper right")
    axes[2].plot(tp, np.degrees(log["roll"]), label="roll")
    axes[2].plot(tp, np.degrees(log["pitch"]), label="pitch")
    lim = np.degrees(case.fall_tilt)
    axes[2].axhline(lim, color="r", lw=0.8, ls=":"); axes[2].axhline(-lim, color="r", lw=0.8, ls=":")
    axes[2].set_ylabel("tilt [deg]"); axes[2].legend(loc="upper right")
    axes[3].plot(tp[:-1], log["power"][:-1], color="tab:red")  # the closing tick has no window after it
    axes[3].set_ylabel("power [W]")
    axes[4].plot(tp, log["py"], label="lateral y [m]")
    axes[4].plot(tp, _wrap(log["yaw"] - log["heading_ref"]), label="heading error [rad]")
    axes[4].set_ylabel("drift"); axes[4].legend(loc="upper right")
    axes[4].set_xlabel("time since the command started [s]")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.axvspan(tp[0], 0.0, color="0.9", zorder=0)             # settle
        for pe in log["events"]["pushes"]:
            ax.axvline(pe["t"] - case.settle_s, color="k", lw=0.8, ls="--")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _make_recorder(model, base_id, width, height, writer, fixed=False):
    """Render one frame per policy tick straight into ``writer``."""
    # The offscreen framebuffer defaults to 640 x 480; grow it to the frame size.
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
    model.vis.global_.offheight = max(model.vis.global_.offheight, height)
    renderer = mujoco.Renderer(model, height=height, width=width)
    cam = mujoco.MjvCamera()
    if fixed:   # a still camera beside the spawn point: drift while standing is visible
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = (0.0, 0.0, 0.3)
        cam.distance, cam.elevation, cam.azimuth = 2.2, -15.0, 90.0
    else:
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = base_id
        cam.distance, cam.elevation, cam.azimuth = 3.0, -20.0, 135.0

    def rec(data):
        renderer.update_scene(data, camera=cam)
        writer.append_data(renderer.render())

    return rec


def print_summary(m: dict, segments, pushes) -> None:
    def f(key, fmt="{:.3f}"):
        v = m.get(key)
        return "-" if v is None or (isinstance(v, float) and not np.isfinite(v)) else fmt.format(v)

    print("\n[scenario] result")
    print(f"  end            : {m['end_reason']}" + (f" ({m['fall_cause']})" if m.get("fell") else "")
          + f"   completed={m.get('completed')}")
    if "run_time_s" not in m:
        return
    print(f"  time, distance : {f('run_time_s', '{:.2f}')} s, {f('distance_m', '{:.2f}')} m"
          f"   dash {f('dash_time_s', '{:.2f}')} s ({f('dash_mean_speed', '{:.2f}')} m/s)")
    print(f"  {'':<5}{'mean':>8}{'peak':>8}{'held':>8}{'err rms':>9}")
    for ax in ("vx", "vy", "wz"):
        print(f"  {ax:<5}{f(ax + '_mean', '{:8.3f}')}{f(ax + '_peak', '{:8.3f}')}"
              f"{f(ax + '_held', '{:8.3f}')}{f(ax + '_err_rms', '{:9.3f}')}")
    print(f"  accel          : 90% of command in {f('accel_t90_s', '{:.2f}')} s, {f('accel_dist90_m', '{:.2f}')} m")
    print(f"  pose           : height {f('height_mean')} m, roll peak {f('roll_peak_deg', '{:.1f}')} deg, "
          f"pitch peak {f('pitch_peak_deg', '{:.1f}')} deg, margin to fall {f('tilt_margin_deg', '{:.1f}')} deg")
    print(f"  cot            : run {f('cot')}  steady {f('cot_steady')}  worst 1 s {f('cot_worst_1s')}"
          f"   power mean {f('power_mean_W', '{:.0f}')} W, peak {f('power_peak_W', '{:.0f}')} W")
    print(f"  drift          : heading {f('heading_err_final_deg', '{:.1f}')} deg (peak "
          f"{f('heading_err_peak_deg', '{:.1f}')}), lateral {f('lateral_final_m', '{:.2f}')} m (peak "
          f"{f('lateral_peak_m', '{:.2f}')})")
    print(f"  limits         : wheel peak {f('wheel_speed_peak', '{:.1f}')} rad/s, over {WHEEL_MAX_SPEED:g} for "
          f"{f('wheel_over_max_frac', '{:.1%}')}; torque saturated legs {f('leg_sat_frac', '{:.1%}')}, "
          f"wheels {f('wheel_sat_frac', '{:.1%}')}")
    print(f"  contacts       : self collision={m['self_collision']} ({f('self_collision_s', '{:.2f}')} s), "
          f"body contact={m['body_contact']} ({f('body_contact_s', '{:.2f}')} s), "
          f"min clearance {f('min_clearance_m')} m")
    print(f"  standing       : joint dev rms {f('stand_joint_dev_rms')} rad, creep {f('stand_creep_m')} m")
    for p in pushes:
        rec = "-" if not np.isfinite(p["recover_s"]) else f"{p['recover_s']:.2f} s"
        print(f"  push @{p['t_s']:6.2f} s {p['side']:<5}: survived={p['survived']}, lateral "
              f"{p['peak_lateral_m']:.2f} m, roll {p['peak_roll_deg']:.1f} deg, recovered in {rec}")
    if len(segments) > 1:
        print("  segments (cmd vx, vy, wz -> measured mean):")
        for sg in segments:
            print(f"    t={sg['t0']:5.1f}..{sg['t1']:5.1f}  ({sg['cmd_vx']:+.2f}, {sg['cmd_vy']:+.2f}, "
                  f"{sg['cmd_wz']:+.2f}) -> ({sg['vx_mean']:+.2f}, {sg['vy_mean']:+.2f}, {sg['wz_mean']:+.2f})")


# --------------------------------------------------------------------------- #
# Main.
# --------------------------------------------------------------------------- #
def _resolve_cmd(tokens, limits: dict) -> np.ndarray:
    """(vx, vy, wz) from floats or ``min`` / ``max`` (the deploy.yaml command limit)."""
    out = []
    for tok, key in zip(tokens, ("lin_vel_x", "lin_vel_y", "ang_vel_z")):
        if tok in ("min", "max"):
            if key not in limits:
                raise SystemExit(f"[ERROR] '{tok}' needs deploy.yaml twist_command.{key}, which is missing.")
            out.append(float(limits[key][0 if tok == "min" else 1]))
        else:
            out.append(float(tok))
    return np.asarray(out, dtype=np.float64)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", "-p", required=True, help="One .pt checkpoint (TorchScript or raw).")
    ap.add_argument("--label", default=None, help="Display label (default: policy filename stem).")
    ap.add_argument("--name", default="case", help="Scenario name: the output subfolder.")
    ap.add_argument("--deploy-cfg", type=str, default=None)
    ap.add_argument("--legacy", action="store_true")
    ap.add_argument("--seed", type=int, default=0, help="Seeds the terrain, push times, noise and latency.")

    g = ap.add_argument_group("command")
    g.add_argument("--cmd-vel", nargs=3, default=["0", "0", "0"], metavar=("VX", "VY", "WZ"),
                   help="Velocity command [m/s, m/s, rad/s]. 'min' / 'max' = the deploy.yaml limit.")
    g.add_argument("--cmd-schedule", nargs="+", default=None, metavar="T:VX,VY,WZ",
                   help="Command keyframes against time since the end of settle; replaces --cmd-vel.")
    g.add_argument("--cmd-random", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                   help="Random commands: a new one every U[LO, HI] s, each axis uniform within the "
                        "deploy.yaml limits (seeded by --seed). Needs --duration; replaces --cmd-vel.")
    g.add_argument("--cmd-pose", type=float, nargs=3, default=None, metavar=("HEIGHT", "PITCH", "ROLL"),
                   help="Base-pose command (height deviation [m], pitch, roll [rad]) for pose-command policies.")
    g.add_argument("--settle-s", type=float, default=1.0, help="Seconds of zero command first (standing start).")
    g.add_argument("--ramp-s", type=float, default=0.0, help="Slew each command change over this long [s]; 0 = step.")
    g.add_argument("--duration", type=float, default=None,
                   help="Run length after settle [s] (default 10; with --distance, a time cap).")
    g.add_argument("--distance", type=float, default=None, help="Stop once this far down the track [m].")
    g.add_argument("--stuck-s", type=float, default=5.0,
                   help="With --distance: end the run after this long without progress [s]; 0 disables.")
    g.add_argument("--transient-s", type=float, default=2.0,
                   help="Seconds discarded after each command change before steady-state stats.")
    g.add_argument("--spawn-yaw", type=float, default=None,
                   help="Spawn heading [rad]. Default: turned so the commanded travel direction is +x.")
    g.add_argument("--heading-hold", choices=("off", "heading", "line"), default="off",
                   help="Driver stand-in: yaw-rate correction holding the heading, or the track centre line.")
    g.add_argument("--heading-gain", type=float, default=2.0, help="Heading-hold gain [1/s].")
    g.add_argument("--heading-wz-max", type=float, default=1.0, help="Heading-hold correction cap [rad/s].")
    g.add_argument("--lookahead", type=float, default=2.0, help="Line-hold look-ahead [m].")

    g = ap.add_argument_group("payload")
    g.add_argument("--payload-kg", type=float, default=0.0, help="Extra mass rigidly on the base [kg].")
    g.add_argument("--payload-pos", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                   help="Payload position in the base frame [m] (default 0 0 0.10).")
    g.add_argument("--com-shift", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                   help="Shift of the WHOLE robot's centre of mass [m]; the payload is placed to produce it.")

    g = ap.add_argument_group("push")
    g.add_argument("--push-force", type=float, default=0.0, help="Push force on the base [N]; 0 disables.")
    g.add_argument("--push-dur", type=float, default=0.1, help="Push duration [s].")
    g.add_argument("--push-count", type=int, default=1, help="Number of pushes, spread over the run.")
    g.add_argument("--push-times", type=float, nargs="+", default=None,
                   help="Explicit push times [s since the end of settle]; replaces --push-count.")
    g.add_argument("--push-side", choices=SIDES + ("alternate", "random"), default="left",
                   help="Direction in the robot's heading frame.")

    g.add_argument("--push-body", default="base", help="Body the push acts on (base, FL_calf_link, RR_thigh_link, FL_wheel, ...).")
    g.add_argument("--push-angle-deg", type=float, default=None,
                   help="Force azimuth in the heading frame: 0 pushes the robot forward, 90 to its left. Overrides --push-side.")
    g.add_argument("--push-elev-deg", type=float, default=0.0, help="Force elevation, +up (-90 = straight down).")

    g = ap.add_argument_group("terrain and friction")
    g.add_argument("--terrain", nargs="+", default=["flat"], choices=track_builder.TERRAINS,
                   help="Terrain kind; several are chained, --segment-len each.")
    g.add_argument("--terrain-height", type=float, default=None,
                   help="Bump / obstacle height [m] (default: 0.06 uneven, 0.10 otherwise).")
    g.add_argument("--pothole-depth", type=float, default=None,
                   help="Pothole depth on uneven terrain [m] (default: the bump height; 0 = bumps only).")
    g.add_argument("--terrain-spacing", type=float, default=2.0, help="Gap between bars / platforms [m].")
    g.add_argument("--slope-deg", type=float, default=10.0)
    g.add_argument("--slope-ramp", type=float, default=2.0, help="Slope: horizontal length of each ramp [m].")
    g.add_argument("--leg-replay", default=None, help="JSON of mean leg actions per slope segment (asc / top / desc / flat).")
    g.add_argument("--segment-len", type=float, default=10.0)
    g.add_argument("--runup", type=float, default=3.0, help="Flat ground before the terrain [m].")
    g.add_argument("--track-len", type=float, default=None, help="Terrain length [m] (default: fits the run).")
    g.add_argument("--track-width", type=float, default=4.0)
    g.add_argument("--friction", type=float, default=None,
                   help="Wheel sliding friction (default: the MJCF value, 0.8).")
    g.add_argument("--friction-strips", nargs="+", default=None, metavar="X0:X1:MU",
                   help="Friction patches across the whole track width between x0 and x1 [m].")
    g.add_argument("--friction-lanes", nargs="+", action="extend", default=None, metavar="Y0:Y1:MU[:X0:X1]",
                   help="Friction lanes along the track between world y0 and y1 [m] (+y is the "
                        "robot's left at the start), over x0..x1 (default: the whole terrain). "
                        "E.g. 0:2:0.2 puts the left wheels on ice and leaves the right on base "
                        "friction (split-mu). Lanes override strips where they overlap. Repeatable; "
                        "write a lane that starts with a minus as --friction-lanes=-2:0:0.2.")
    g.add_argument("--friction-random", type=float, nargs=3, default=None, metavar=("LO", "HI", "LEN"),
                   help="Random friction in [LO, HI], a new value every LEN metres of track.")

    g = ap.add_argument_group("sim-to-real perturbations")
    g.add_argument("--latency-ms", type=float, nargs="+", default=[0.0], metavar="MS",
                   help="Actuator latency: one value, or LO HI resampled for every action.")
    g.add_argument("--latency-jump", type=float, nargs=3, action="append", default=None, metavar=("T0", "DUR", "MS"),
                   help="Latency held at MS for DUR seconds from time T0 (overrides --latency-ms there); repeatable.")
    g.add_argument("--obs-noise", type=float, default=0.0,
                   help="Observation noise as a multiple of the training noise in deploy.yaml (1 = same).")
    g.add_argument("--encoder-bias", type=float, default=0.0,
                   help="Per-joint encoder offset, uniform in +-this [rad] (training: 0.015).")
    g.add_argument("--kp-scale", type=float, default=1.0, help="Leg position gain multiplier.")
    g.add_argument("--kd-scale", type=float, default=1.0, help="Damping gain multiplier (legs and wheels).")
    g.add_argument("--torque-scale", type=float, default=1.0, help="Motor torque limit multiplier.")
    g.add_argument("--brake-flip", action="store_true", help="Measured curve limits braking torque too.")
    g.add_argument("--wheel-torque-scale", type=float, default=1.0)
    g.add_argument("--leg-torque-scale", type=float, default=1.0)
    g.add_argument("--floor-friction", type=float, default=None, help="Ground (world geoms) sliding friction.")
    g.add_argument("--joint-limit-solref", type=float, nargs=2, default=None, metavar=("TIMECONST", "DAMPRATIO"),
                   help="Leg joint-limit stiffness (MJCF sets none: MuJoCo default 0.02 1, a soft stop). A smaller time "
                        "constant (e.g. 0.004) approximates a hard mechanical stop (6 Dec, knee-stop check).")
    g.add_argument("--joint-limit-solimp", type=float, nargs=3, default=None, metavar=("DMIN", "DMAX", "WIDTH"),
                   help="Leg joint-limit solimp (MuJoCo default 0.9 0.95 0.001).")
    g.add_argument("--leg-target-clip-range", action="store_true",
                   help="Clamp leg position targets to the joint range (a driver that refuses targets past a stop); "
                        "training and deploy schema v2 send them unclamped.")
    g.add_argument("--stop-derate", type=float, nargs=2, default=None, metavar=("MARGIN", "KP_FACTOR"),
                   help="Driver stop protection (assumed law): leg kp x KP_FACTOR while the joint is within MARGIN rad "
                        "of (or past) either end of its range.")
    g.add_argument("--ground-solref", type=float, nargs=2, default=None, metavar=("TIMECONST", "DAMPRATIO"),
                   help="Soft ground (grass): contact solref of the ground and the wheels (MJCF default 0.02 1).")
    g.add_argument("--ground-solimp", type=float, nargs=3, default=None, metavar=("DMIN", "DMAX", "WIDTH"),
                   help="Soft ground: contact solimp of the ground and the wheels (MJCF default 0.9 0.95 0.001).")
    g.add_argument("--wheel-rolling", type=float, default=None,
                   help="Wheel rolling friction [m] (MJCF 0.01, i.e. rolling resistance ~0.12 x load at r 0.086).")
    g.add_argument("--sim-timestep", type=float, default=None, help="Override the physics timestep [s].")
    g = ap.add_argument_group("robot model mismatch (plan 38)")
    g.add_argument("--joint-damping-scale", type=float, nargs=2, default=(1.0, 1.0), metavar=("LEG", "WHEEL"),
                   help="Passive joint damping multiplier (MJCF: legs 0.1, wheels 0.034 N.m.s/rad).")
    g.add_argument("--frictionloss-scale", type=float, nargs=2, default=(1.0, 1.0), metavar=("LEG", "WHEEL"),
                   help="Joint dry friction multiplier (MJCF: 0.2 N.m on every joint).")
    g.add_argument("--armature-scale", type=float, default=1.0, help="Rotor inertia (armature) multiplier, all joints.")
    g.add_argument("--mass-scale", type=float, default=1.0, help="Mass and inertia multiplier of every robot body.")
    g.add_argument("--leg-mass-scale", type=float, default=1.0,
                   help="Extra mass and inertia multiplier of the thigh / calf / wheel bodies.")
    g.add_argument("--wheel-radius-scale", type=float, default=1.0, help="Wheel collision radius multiplier (0.086 m).")
    g.add_argument("--motor-speed-scale", type=float, default=1.0,
                   help="Speed axis of every torque-speed curve (no-load speed) multiplier: battery sag, back-EMF.")
    g.add_argument("--wheel-speed-scale", type=float, default=1.0,
                   help="Extra no-load speed multiplier for the wheels only (0.809 = free spin 33 rad/s at MJCF damping).")
    g.add_argument("--gain-spread", type=float, default=0.0,
                   help="Per-joint kp and kd multipliers, independent, uniform in 1 +- this.")
    g.add_argument("--torque-spread", type=float, default=0.0,
                   help="Per-joint torque-limit multiplier, uniform in 1 +- this (motor-to-motor variation).")
    g.add_argument("--gyro-bias", type=float, default=0.0, help="Constant gyro bias per axis, uniform in +- this [rad/s].")
    g.add_argument("--imu-tilt-deg", type=float, nargs=2, default=(0.0, 0.0), metavar=("ROLL", "PITCH"),
                   help="IMU mounting error: the IMU frame is rotated by this roll / pitch [deg].")
    g.add_argument("--obs-latency-ms", type=float, default=0.0,
                   help="Sensor delay: joint states and IMU are this old when the policy reads them [ms].")
    g.add_argument("--fall-tilt-deg", type=float, default=70.0, help="Roll / pitch that counts as a fall.")

    g = ap.add_argument_group("output")
    g.add_argument("--out", type=str, default=None,
                   help="Output dir (default analysis/scenario_dhav1w/<run>/<checkpoint>/<name>).")
    g.add_argument("--no-plot", action="store_true", help="Skip timeseries.png.")
    g.add_argument("--no-timeseries", action="store_true", help="Skip timeseries.npz.")
    g.add_argument("--viewer", action="store_true", help="Watch live (needs a display).")
    g.add_argument("--video", action="store_true", help="Record video.mp4 in the output dir (headless OK).")
    g.add_argument("--video-width", type=int, default=960)
    g.add_argument("--video-fixed", action="store_true", help="Still camera at the spawn point instead of following the robot.")
    g.add_argument("--video-height", type=int, default=544)
    add_actuator_args(ap)
    return ap


def main():
    ap = build_parser()
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed + 1)  # scenario layout; the rollout draws from `seed`
    label = args.label or Path(args.policy).stem

    if args.com_shift is not None and args.payload_pos is not None:
        ap.error("--com-shift and --payload-pos both place the payload; give one")
    if args.com_shift is not None and args.payload_kg <= 0:
        ap.error("--com-shift needs --payload-kg: the shift is produced by where the payload sits")
    if len(args.latency_ms) > 2:
        ap.error("--latency-ms takes one value or LO HI")

    print(f"[scenario] loading policy from {args.policy}")
    rt = build_runtime(label, args.policy, args.deploy_cfg, args.legacy, args.cmd_pose,
                       height_min=None, actuator_args=args)
    if args.actuator_report:
        return
    deploy_cfg = drv._resolve_deploy_cfg(args.policy, args.deploy_cfg)
    limits = deploy_cfg.get("twist_command") or {}

    # ---- command profile ----
    if args.cmd_schedule:
        keyframes = []
        for tok in args.cmd_schedule:
            try:
                t_str, v_str = tok.split(":")
                parts = v_str.split(",")
                if len(parts) != 3:
                    raise ValueError(tok)
                keyframes.append((float(t_str), _resolve_cmd(parts, limits)))
            except ValueError:
                ap.error(f"--cmd-schedule entry {tok!r} is not T:VX,VY,WZ")
    elif args.cmd_random:
        if args.duration is None:
            ap.error("--cmd-random needs --duration")
        missing = [k for k in ("lin_vel_x", "lin_vel_y", "ang_vel_z") if k not in limits]
        if missing:
            ap.error(f"--cmd-random needs deploy.yaml twist_command limits; missing {missing}")
        lo_s, hi_s = sorted(args.cmd_random)
        keyframes, tk = [], 0.0
        while tk < args.duration:
            cmd = [rng.uniform(*sorted(float(v) for v in limits[k])) for k in ("lin_vel_x", "lin_vel_y", "ang_vel_z")]
            keyframes.append((tk, np.asarray(cmd, dtype=np.float64)))
            tk += float(rng.uniform(lo_s, max(hi_s, lo_s + 1e-3)))
    else:
        keyframes = [(0.0, _resolve_cmd(args.cmd_vel, limits))]
    profile = CommandProfile(keyframes, args.ramp_s)
    for key, col in (("lin_vel_x", 0), ("lin_vel_y", 1), ("ang_vel_z", 2)):
        if key in limits:
            lo, hi = float(limits[key][0]), float(limits[key][1])
            vals = profile.values[:, col]
            if vals.min() < lo - 1e-9 or vals.max() > hi + 1e-9:
                print(f"[WARN] command {key} reaches [{vals.min():g}, {vals.max():g}], outside the "
                      f"deploy.yaml limit [{lo:g}, {hi:g}]: the policy is extrapolating.")
    if args.heading_hold == "line" and np.any(np.abs(profile.values[:, 2]) > 1e-9):
        ap.error("--heading-hold line follows a straight track; it cannot be combined with a yaw command")
    wz_lim = limits.get("ang_vel_z")
    if args.heading_hold != "off" and wz_lim and args.heading_wz_max > max(abs(float(v)) for v in wz_lim) + 1e-9:
        print(f"[WARN] heading hold may command up to {args.heading_wz_max:g} rad/s, outside the "
              f"deploy.yaml yaw limit {list(wz_lim)}.")
    rt.spawn_yaw = float(args.spawn_yaw) if args.spawn_yaw is not None else -profile.travel_yaw

    v_peak = profile.peak_speed
    if args.duration is not None:
        duration = args.duration
    elif args.distance is not None:
        duration = 3.0 * args.distance / max(v_peak, 0.3) + 10.0
    else:
        duration = 10.0

    # ---- track ----
    if args.track_len is not None:
        track_len = args.track_len
    elif args.distance is not None:
        track_len = max(args.distance + 3.0 - args.runup, 2.0)
    else:
        track_len = float(np.clip(v_peak * duration + 3.0, 5.0, 200.0))
    # Friction patches (x0, x1, y0, y1, mu): strips span the full width, lanes run
    # along the track. Lanes go last so they win where the two overlap.
    big = 1e3
    patches = []
    for tok in args.friction_strips or []:
        try:
            x0, x1, mu = (float(v) for v in tok.split(":"))
        except ValueError:
            ap.error(f"--friction-strips entry {tok!r} is not X0:X1:MU")
        patches.append((x0, x1, -big, big, mu))
    if args.friction_random is not None:
        lo, hi, seg = args.friction_random
        for x0 in np.arange(args.runup, args.runup + track_len, seg):
            patches.append((float(x0), float(x0 + seg), -big, big, float(rng.uniform(lo, hi))))
    for tok in args.friction_lanes or []:
        try:
            vals = [float(v) for v in tok.split(":")]
            if len(vals) not in (3, 5):
                raise ValueError
        except ValueError:
            ap.error(f"--friction-lanes entry {tok!r} is not Y0:Y1:MU or Y0:Y1:MU:X0:X1")
        y0, y1, mu = vals[:3]
        x0, x1 = vals[3:] if len(vals) == 5 else (args.runup, args.runup + track_len)
        patches.append((x0, x1, min(y0, y1), max(y0, y1), mu))
    track = track_builder.build_track(track_builder.TrackCfg(
        terrains=tuple(args.terrain), length=track_len, runup=args.runup, width=args.track_width,
        segment_len=args.segment_len, height=args.terrain_height, pothole_depth=args.pothole_depth,
        spacing=args.terrain_spacing,
        slope_deg=args.slope_deg, slope_ramp=args.slope_ramp, seed=args.seed, friction_patches=tuple(patches)))
    scene = track_builder.write_track(track)
    print(f"[scenario] track {scene.name}: " + ", ".join(f"{k} {a:g}..{b:g} m" for k, a, b in track.segments))
    if args.leg_replay:
        global LEG_REPLAY
        bins = json.loads(Path(args.leg_replay).read_text())["bins"]
        LEG_REPLAY = {"bins": {k: np.asarray(v, dtype=np.float32) for k, v in bins.items()},
                      "ramps": slope_bins(track.segments, args.slope_ramp)}
        print(f"[scenario] leg replay from {args.leg_replay}: bins {sorted(bins)}")

    # ---- model: scene + payload ----
    bare = load_scene(scene)
    idx = index_model(bare)
    mass_robot = idx.mass
    com = robot_com_in_base(bare, rt, idx)
    payload_pos, com_shift = None, np.zeros(3)
    if args.payload_kg > 0:
        m_ratio = (mass_robot + args.payload_kg) / args.payload_kg
        if args.com_shift is not None:
            payload_pos = com + np.asarray(args.com_shift) * m_ratio
        else:
            payload_pos = np.asarray(args.payload_pos if args.payload_pos is not None else PAYLOAD_POS, dtype=float)
        com_shift = (payload_pos - com) / m_ratio
        print(f"[scenario] payload {args.payload_kg:g} kg at base-frame ({payload_pos[0]:+.3f}, "
              f"{payload_pos[1]:+.3f}, {payload_pos[2]:+.3f}) m -> whole-robot COM shift "
              f"({com_shift[0]:+.3f}, {com_shift[1]:+.3f}, {com_shift[2]:+.3f}) m")
    model = load_scene(scene, args.payload_kg, payload_pos) if args.payload_kg > 0 else bare
    if args.sim_timestep:
        model.opt.timestep = args.sim_timestep
    data = mujoco.MjData(model)
    idx = index_model(model)

    # ---- friction ----
    wheel_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, drv.FOOT_GEOM_NAMES[0])
    base_mu = float(args.friction) if args.friction is not None else float(model.geom_friction[wheel_gid][0])
    friction = FrictionMap(base_mu, patches) if (args.friction is not None or patches) else None

    # ---- perturbations on the runtime ----
    rt.kp = rt.kp * args.kp_scale
    rt.stop_derate = tuple(args.stop_derate) if args.stop_derate is not None else None
    if args.leg_target_clip_range:
        _ix = index_model(model)
        for _c in LEG_COLS:
            _r = model.jnt_range[int(model.dof_jntid[_ix.dof_idx[_c]])]
            rt.target_lo[_c], rt.target_hi[_c] = max(rt.target_lo[_c], _r[0]), min(rt.target_hi[_c], _r[1])
    rt.kd = rt.kd * args.kd_scale
    rt.actuator.effort = rt.actuator.effort * args.torque_scale
    rt.actuator.sat = rt.actuator.sat * args.torque_scale
    fam = np.ones(NUM_JOINTS); fam[LEG_COLS] = args.leg_torque_scale; fam[WHEEL_COLS] = args.wheel_torque_scale
    rt.actuator.effort = rt.actuator.effort * fam
    rt.actuator.sat = rt.actuator.sat * fam
    if args.gain_spread > 0:
        rt.kp = rt.kp * rng.uniform(1 - args.gain_spread, 1 + args.gain_spread, NUM_JOINTS)
        rt.kd = rt.kd * rng.uniform(1 - args.gain_spread, 1 + args.gain_spread, NUM_JOINTS)
    if args.torque_spread > 0:
        _sp = rng.uniform(1 - args.torque_spread, 1 + args.torque_spread, NUM_JOINTS)
        fam = fam * _sp
        rt.actuator.effort = rt.actuator.effort * _sp
        rt.actuator.sat = rt.actuator.sat * _sp
    _tscale = args.torque_scale * fam
    _vs = np.full(NUM_JOINTS, float(args.motor_speed_scale))
    _vs[WHEEL_COLS] *= args.wheel_speed_scale
    _act = rt.actuator
    _mm = np.isfinite(_act.curve_ratio)
    if _mm.any() and (args.brake_flip or np.any(_tscale[_mm] != 1.0) or np.any(_vs != 1.0)):
        import _actuator as _am
        _orig_limits = _act.limits
        def _limits(dq, _o=_orig_limits):
            lo, hi = _o(np.asarray(dq) / _vs)
            dqa = np.asarray(dq, dtype=np.float64)
            motor = np.minimum(_am.measured_motor_limit(dqa[_mm] / _vs[_mm], _act.curve_ratio[_mm]) * _tscale[_mm],
                               _act.effort[_mm])
            if args.brake_flip:
                hi[_mm] = motor; lo[_mm] = -motor
            else:
                hi[_mm] = np.where(dqa[_mm] >= 0.0, motor, _act.effort[_mm])
                lo[_mm] = -np.where(dqa[_mm] <= 0.0, motor, _act.effort[_mm])
            return lo, hi
        _act.limits = _limits
    if args.floor_friction is not None:
        for _g in range(model.ngeom):
            if model.geom_bodyid[_g] == 0:
                model.geom_friction[_g, 0] = args.floor_friction
    # Grass / turf (1 Dec): soft contact and higher rolling resistance. The wheel geoms carry priority="1", so their
    # solref / rolling friction decide the wheel-ground contact; the world geoms get the same solref for body contacts.
    _wheels = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in drv.FOOT_GEOM_NAMES]
    if args.ground_solref is not None:
        for _g in range(model.ngeom):
            if model.geom_bodyid[_g] == 0 or _g in _wheels:
                model.geom_solref[_g] = args.ground_solref
    _legj = [int(model.dof_jntid[d]) for d in np.asarray(index_model(model).dof_idx)[LEG_COLS]]
    if args.joint_limit_solref is not None:
        model.jnt_solref[_legj] = args.joint_limit_solref
    if args.joint_limit_solimp is not None:
        model.jnt_solimp[_legj, :3] = args.joint_limit_solimp
    if args.ground_solimp is not None:          # turf: soft over the first `width` of sinkage, firm soil below
        for _g in range(model.ngeom):
            if model.geom_bodyid[_g] == 0 or _g in _wheels:
                model.geom_solimp[_g, :3] = args.ground_solimp
    if args.wheel_rolling is not None:
        for _g in _wheels:
            model.geom_friction[_g, 2] = args.wheel_rolling
    # ---- robot model mismatch (plan 38) ----
    for _j in range(model.njnt):
        if model.jnt_type[_j] != mujoco.mjtJoint.mjJNT_HINGE:
            continue
        _d = model.jnt_dofadr[_j]
        _w = "wheel" in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, _j) or "")
        model.dof_damping[_d] *= args.joint_damping_scale[1 if _w else 0]
        model.dof_frictionloss[_d] *= args.frictionloss_scale[1 if _w else 0]
        model.dof_armature[_d] *= args.armature_scale
    for _b in range(1, model.nbody):
        _bn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, _b) or ""
        if _bn == PAYLOAD_BODY:
            continue
        _k = args.mass_scale * (args.leg_mass_scale if any(x in _bn for x in ("thigh", "calf", "wheel")) else 1.0)
        model.body_mass[_b] *= _k
        model.body_inertia[_b] *= _k
    if args.wheel_radius_scale != 1.0:
        for _g in _wheels:
            model.geom_size[_g, 0] *= args.wheel_radius_scale
            model.geom_rbound[_g] = float(np.hypot(model.geom_size[_g, 0], model.geom_size[_g, 1]))
    bias = np.zeros(NUM_JOINTS, dtype=np.float32)
    if args.encoder_bias > 0:
        bias[LEG_COLS] = rng.uniform(-args.encoder_bias, args.encoder_bias, len(LEG_COLS))
    latency = (args.latency_ms[0], args.latency_ms[-1])
    latency_jumps = [(t0, t0 + dur, ms) for t0, dur, ms in (args.latency_jump or [])]

    # ---- pushes: explicit times, or spread evenly (with jitter) over the run ----
    pushes = []
    if args.push_force > 0:
        if args.push_times:
            triggers = [("time", float(tt)) for tt in args.push_times]
        else:
            span, by = (args.distance, "dist") if args.distance is not None else (duration, "time")
            fracs = (np.arange(args.push_count) + 0.5 + rng.uniform(-0.25, 0.25, args.push_count)) / args.push_count
            triggers = [(by, float(fr * span)) for fr in fracs]
        for k, (by, at) in enumerate(triggers):
            side = args.push_side
            if side == "alternate":
                side = ("left", "right")[k % 2]
            elif side == "random":
                side = ("left", "right")[int(rng.integers(2))]
            pushes.append((by, at, side))

    case = Case(
        profile=profile, settle_s=args.settle_s, duration=duration, distance=args.distance,
        stuck_s=args.stuck_s, transient_s=args.transient_s, heading_hold=args.heading_hold, heading_gain=args.heading_gain,
        heading_wz_max=args.heading_wz_max, lookahead=args.lookahead,
        push_force=args.push_force, push_dur=args.push_dur, pushes=pushes, latency_ms=latency, latency_jumps=latency_jumps,
        push_body=args.push_body, push_angle=None if args.push_angle_deg is None else math.radians(args.push_angle_deg),
        push_elev=math.radians(args.push_elev_deg),
        obs_noise=obs_noise_from_deploy(deploy_cfg, args.obs_noise), encoder_bias=bias,
        gyro_bias=rng.uniform(-args.gyro_bias, args.gyro_bias, 3).astype(np.float32),
        imu_rot=_imu_rot(*args.imu_tilt_deg),
        obs_lag_steps=int(round(args.obs_latency_ms * 1e-3 / model.opt.timestep)),
        friction=friction, fall_tilt=math.radians(args.fall_tilt_deg),
        track_half_width=track.half_width, seed=args.seed,
    )

    if args.out:
        out = Path(args.out)
    else:
        run_name = _safe(Path(args.policy).resolve().parent.name) or _safe(Path(args.policy).stem)
        out = _SCRIPT_DIR.parent / "analysis" / "scenario_dhav1w" / run_name / _safe(Path(args.policy).stem) \
            / _safe(args.name)
    out.mkdir(parents=True, exist_ok=True)

    viewer = writer = recorder = None
    if args.viewer:
        from mujoco import viewer as _mjviewer
        viewer = _mjviewer.launch_passive(model, data)
        _setup_viewer_cam(viewer, model, idx.base_id)
    if args.video:
        import imageio.v2 as imageio
        writer = imageio.get_writer(out / "video.mp4", fps=int(round(1.0 / rt.policy_dt)))
        recorder = _make_recorder(model, idx.base_id, args.video_width, args.video_height, writer,
                                  fixed=args.video_fixed)

    stop = f"{args.distance:g} m (cap {duration:.0f} s)" if args.distance is not None else f"{duration:g} s"
    print(f"[scenario] {args.name}: settle {args.settle_s:g} s, then "
          + "; ".join(f"t={tk:g}: ({v[0]:g}, {v[1]:g}, {v[2]:g})" for tk, v in zip(profile.times, profile.values))
          + f"; stop at {stop}", flush=True)
    wall = time.perf_counter()
    try:
        log = rollout(model, data, rt, idx, case, viewer=viewer, recorder=recorder)
    finally:
        if viewer is not None:
            viewer.close()
        if writer is not None:
            writer.close()
    wall = time.perf_counter() - wall

    metrics, segments, push_rows = summarize(log, case, rt, idx.mass, mass_robot)
    ev = log["events"]
    report = {
        "meta": {
            "name": args.name, "label": label, "policy": str(Path(args.policy).resolve()),
            "args": vars(args), "scene": scene.name, "track_segments": track.segments,
            "terrain_heights": track.heights, "mass_robot_kg": mass_robot, "mass_total_kg": idx.mass,
            "payload_pos_base": payload_pos, "com_shift_m": com_shift, "wheel_friction": base_mu,
            "friction_patches": patches, "spawn_yaw": rt.spawn_yaw, "duration_cap_s": duration,
            "sim_dt": float(model.opt.timestep), "policy_dt": rt.policy_dt, "wall_time_s": wall,
            "deploy_twist_limits": limits,
        },
        "metrics": metrics,
        "segments": segments,
        "pushes": push_rows,
        "contacts": {"self_pairs": ev["self_pairs"], "min_clearance_pair": ev["min_clearance_pair"],
                     "body_geoms": ev["body_geoms"]},
    }
    with open(out / "metrics.json", "w") as fh:
        json.dump(_jsonable(report), fh, indent=2)
    if not args.no_timeseries:
        np.savez_compressed(out / "timeseries.npz", **{k: v for k, v in log.items() if k != "events"})
    if not args.no_plot:
        try:
            make_figure(log, case, f"{label} / {args.name}", out / "timeseries.png")
        except Exception as e:  # noqa: BLE001
            print(f"[WARN] figure generation failed: {e}")

    print_summary(metrics, segments, push_rows)
    print(f"\n[scenario] wrote {out / 'metrics.json'}  ({wall:.0f} s wall)")


if __name__ == "__main__":
    main()
