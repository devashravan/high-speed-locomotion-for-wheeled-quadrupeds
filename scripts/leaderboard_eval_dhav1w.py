"""Leaderboard-style evaluation of a DHAV-Hy submission (a stand-in for xTerra's hidden sim eval).

    python scripts/leaderboard_eval_dhav1w.py --submission submission/
    python scripts/leaderboard_eval_dhav1w.py --policy logs/.../model_2499.pt --quick
    python scripts/leaderboard_eval_dhav1w.py --submission submission/ --workers 4 --mc 16

WHAT THIS IS. xTerra's sim evaluation is hidden. The problem statement says
what it judges, and this script measures each item in MuJoCo with the SAME
policy loader, observation builder, actuator torque-speed model and
``deploy.yaml`` contract as ``eval_policy_dhav1w.py`` / ``sim2sim_mujoco_dhav1w.py``.
It does not edit or replace those. The judged items:

  public leaderboard : top forward velocity + "is stability met"
  policy expectations: 1 fast forward velocity (main criterion)  2 low CoT
                       3 lateral / yaw tracking  4 no falls, handles minor
                       disturbances  5 no self-collisions  6 yaw comfortably at
                       high speed  7 >= 10 kg payload  8 sim-to-real measures
  operating envelope : payload COM +-7 cm x/y, +14 cm z; 250 N lateral push for
                       0.1 s; unknown friction; ~10 cm obstacles + uneven
                       ground; 70 deg pitch/roll = fall = run over
  real run (60%)     : 100 m dash from a standing pose, RC-driven

The scenario suite (each one a MuJoCo rollout; any fall ends that rollout):

  SPEED     dash100        100 m from standing, RC throttle to the deploy.yaml
                           forward limit, a closed-loop "driver" holds the line
                           with yaw only (the real run's procedure)
            dash100_pl10   the same carrying 10 kg at +14 cm
            sweep_vx_*     constant forward commands -> max trackable speed
  STABILITY stand          zero command: no drift, back to default_joint_pos
  (gate)    payload_com_*  10 kg with the COM at the envelope corners
            push_*         250 N x 0.1 s lateral, both sides, standing / mid /
                           high speed
            friction_*     mu 0.4 / 0.6 / 1.2 at high speed
            terrain_*      uneven 10 cm, full-width 5-10 cm curbs, 10 cm blocks
            yaw_speed_*    yaw steps and a slalom at high speed
  TRACKING  track_*        lateral and yaw sweeps, a combined command
  ROBUSTNESS mc_*          Monte-Carlo worlds (friction, payload, COM, motor
                           strength, push, command), success rate
  AUDIT     every rollout  self-collisions, torque saturation, joint-limit
                           margin, action jitter (> 10 Hz), policy size and
                           inference time; deploy.yaml vs measured speed

Stability is MET when every gate scenario passes and no rollout self-collides.
A gate scenario fails if the robot falls (|roll| or |pitch| >= 70 deg, the
hardware cutoff, or the trunk touches the ground), if a dash does not finish
(stalls), or if a terrain run covers < --min-progress (0.7) of its commanded
distance or stops before a reachable curb.
The leaderboard line is ``top speed | 100 m time | stability PASS/FAIL``.
The composite ``sim_score`` (0-100) is OUR estimate of a reasonable weighting
(speed-led, gated by stability). The real weights are unknown; change them
with ``--weights``.

Outputs (``--out``, default ``analysis/leaderboard/<label>/``): ``results.json``
(everything), ``scorecard.md`` (human summary), ``scenarios.csv`` (one row per
rollout), ``dash.png`` / ``yaw_speed.png`` (if matplotlib is available).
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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))

import mujoco  # noqa: E402

import eval_policy_dhav1w as ev  # noqa: E402  (xTerra's harness: runtime + index)
import sim2sim_mujoco_dhav1w as drv  # noqa: E402
import _scene_builder as scenebuild  # noqa: E402
from _contacts import SelfContactProbe  # noqa: E402

G = 9.81
NUM_JOINTS = drv.NUM_JOINTS
WHEEL_COLS = drv.WHEEL_COLUMN_IDX
LEG_COLS = [i for i in range(NUM_JOINTS) if i not in WHEEL_COLS]
FALL_TILT_DEG = 70.0          # problem statement: |pitch| or |roll| >= 70 deg = fall (hardware cutoff)
PUSH_FORCE_N = 250.0          # problem statement: lateral push 250 N for 0.1 s
PUSH_DURATION_S = 0.1
DASH_DISTANCE_M = 100.0
REFERENCE_TOP_SPEED = 4.0     # m/s that maps to a full speed score (our choice)
CURB_X = (3.0, 6.0, 9.0, 12.0, 15.0, 18.0)          # curb course: x of each curb (m)
CURB_H = (0.05, 0.08, 0.10, 0.10, 0.08, 0.10)       # and its height (m)
CURB_CLEAR_M = 0.4            # base this far past a curb = the robot is over it
CURBS_DURATION_S = 24.0       # 1 m/s for 24 s reaches 24 m: every curb is reachable with slack
BLOCKS_Y = 3.0                # blocks course corridor half-width (m)
MIN_PROGRESS = 0.7            # terrain gate: fraction of the commanded distance that must be covered

DEFAULT_WEIGHTS = {           # our estimate; the hidden weights are unknown
    "speed": 40.0, "cot": 10.0, "tracking": 15.0, "yaw_at_speed": 15.0,
    "disturbance": 10.0, "hardware": 10.0,
}


# =========================================================================== #
# Scenario description
# =========================================================================== #
@dataclass
class Scenario:
    name: str
    group: str                    # speed | gate | tracking | mc
    scene: str = "flat"           # _scene_builder token or our own course token
    duration: float = 8.0         # seconds AFTER the settle
    settle: float = 1.0           # zero-command seconds first (standing start)
    cmd: tuple | None = None      # constant (vx, vy, wz); else `program`
    program: str | None = None    # named command program (see command_program)
    program_args: dict = field(default_factory=dict)
    payload_kg: float = 0.0
    payload_com: tuple = (0.0, 0.0, 0.14)
    friction: float | None = None
    push_at: float | None = None  # seconds after settle
    push_dir: float = 1.0         # +1 = push toward body +y (left), -1 = right
    motor_scale: tuple | None = None   # per-joint torque scale (MC)
    stop_at_distance: float | None = None
    gate: bool = False            # counts toward "stability met"
    transient: float = 2.0        # seconds after settle ignored by steady-state stats
    seed: int = 0


# =========================================================================== #
# Model construction: scene + payload (with COM offset) + friction
# =========================================================================== #
def _course_scene(token: str) -> Path:
    """Our extra obstacle courses (written next to the robot MJCF like
    _scene_builder's): ``curbs`` = full-width box curbs (CURB_H) at CURB_X,
    all inside the distance the 1 m/s, CURBS_DURATION_S rollout can cover;
    ``blocks`` = scattered 6-10 cm blocks 0.3-0.6 m wide along a 40 m corridor
    |y| <= BLOCKS_Y (the rollout holds its heading, so it stays in it)."""
    rng = np.random.default_rng(7)
    geoms = []
    if token == "curbs":
        for k, (x, h) in enumerate(zip(CURB_X, CURB_H)):
            geoms.append(
                f'    <geom name="curb_{k}" type="box" size="0.15 6.0 {h / 2:.4f}"'
                f' pos="{x:.2f} 0 {h / 2:.4f}" material="stair" contype="1" conaffinity="1"/>')
    elif token == "blocks":
        for k in range(90):
            x = float(rng.uniform(2.5, 40.0)); y = float(rng.uniform(-BLOCKS_Y, BLOCKS_Y))
            sx, sy = (float(v) for v in rng.uniform(0.15, 0.30, size=2))
            h = float(rng.choice([0.06, 0.08, 0.10]))
            geoms.append(
                f'    <geom name="block_{k}" type="box" size="{sx:.3f} {sy:.3f} {h / 2:.4f}"'
                f' pos="{x:.3f} {y:.3f} {h / 2:.4f}" material="stair" contype="1" conaffinity="1"/>')
    else:
        raise ValueError(token)
    xml = (scenebuild._scene_header(f"dhav1w_lb_{token}") + "  <worldbody>\n"
           + scenebuild._SCENE_LIGHT + scenebuild._FLOOR_GEOM + "\n".join(geoms)
           + "\n  </worldbody>\n</mujoco>\n")
    return scenebuild.write_scene(xml, f"scene_lb_{token}.xml")


def resolve_scene(token: str) -> Path:
    if token in ("curbs", "blocks"):
        return _course_scene(token)
    return scenebuild.resolve_scene(token)


def build_model(sc: Scenario) -> mujoco.MjModel:
    path = str(resolve_scene(sc.scene))
    spec = mujoco.MjSpec.from_file(path)
    if sc.payload_kg > 0:
        body = spec.body("base").add_body(name="lb_payload", pos=list(map(float, sc.payload_com)))
        geom = body.add_geom(name="lb_payload_geom", type=mujoco.mjtGeom.mjGEOM_BOX,
                             size=[0.10, 0.08, 0.05], contype=0, conaffinity=0)
        geom.mass = float(sc.payload_kg)
    model = spec.compile()
    if sc.friction is not None:
        for g in range(model.ngeom):
            nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            # MuJoCo takes the max of the two geoms' sliding friction, so set both
            # the ground (world-body geoms) and the wheels.
            if model.geom_bodyid[g] == 0 or nm in drv.FOOT_GEOM_NAMES:
                model.geom_friction[g, 0] = float(sc.friction)
    return model


# =========================================================================== #
# Command programs (closed loop: they see the robot state every policy tick)
# =========================================================================== #
def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def command_program(sc: Scenario, limits: dict) -> Callable:
    vx_max = limits["vx_max"]; wz_max = limits["wz_max"]
    a = sc.program_args
    if sc.cmd is not None:
        c = np.asarray(sc.cmd, dtype=np.float32)
        return lambda t, s: c
    if sc.program in ("dash", "line"):
        # RC driver: throttle stick to full over `ramp` s; steers with yaw only to
        # hold the start line (pure pursuit, lookahead grows with speed).
        # "line" = the same driver at a set speed (obstacle courses: it keeps the
        # robot in the obstacle corridor instead of drifting out of it).
        v_set = float(a.get("v", vx_max)); ramp = float(a.get("ramp", 0.5))
        # A calm human: aims ~2 s ahead, gentle gain, small yaw corrections.
        k_head = float(a.get("k_heading", 1.0)); wz_lim = min(wz_max, float(a.get("wz_lim", 0.6)))
        t_look = float(a.get("lookahead_s", 2.0))

        def f(t, s):
            vx = v_set * min(1.0, t / ramp) if ramp > 0 else v_set
            look = max(3.0, t_look * abs(s["vx_world"]))
            psi_d = math.atan2(-s["y"], look)
            wz = float(np.clip(k_head * _wrap(psi_d - s["heading"]), -wz_lim, wz_lim))
            return np.array([vx, 0.0, wz], dtype=np.float32)
        return f
    if sc.program == "yaw_steps":
        # accelerate, then +w, 0, -w, 0 windows at constant forward command
        v = float(a["v"]); w = float(a["w"]); t0 = float(a.get("lead", 4.0)); win = float(a.get("win", 3.0))

        def f(t, s):
            if t < t0:
                wz = 0.0
            else:
                k = int((t - t0) // win) % 4
                wz = (w, 0.0, -w, 0.0)[k]
            return np.array([v, 0.0, wz], dtype=np.float32)
        return f
    if sc.program == "slalom":
        v = float(a["v"]); w = float(a["w"]); period = float(a.get("period", 4.0)); t0 = float(a.get("lead", 3.0))
        return lambda t, s: np.array(
            [v, 0.0, w * math.sin(2 * math.pi * (t - t0) / period) if t > t0 else 0.0], dtype=np.float32)
    raise ValueError(f"unknown program {sc.program!r}")


# =========================================================================== #
# Attitude: the hardware cutoff is on pitch OR roll, not total tilt
# =========================================================================== #
def roll_pitch_tilt_deg(rot: np.ndarray) -> tuple[float, float, float]:
    """Body-to-world rotation -> (roll, pitch, total tilt) in degrees.

    Z-Y-X (yaw-pitch-roll) angles, so both are independent of heading. Upside
    down reads as |roll| ~ 180. Tilt = angle between body z and world z (logged
    only; it is >= max(|roll|, |pitch|) and is NOT the fall rule)."""
    roll = math.degrees(math.atan2(rot[2, 1], rot[2, 2]))
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, -rot[2, 0]))))
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, rot[2, 2]))))
    return roll, pitch, tilt


def is_fall_attitude(roll_deg: float, pitch_deg: float) -> bool:
    return abs(roll_deg) >= FALL_TILT_DEG or abs(pitch_deg) >= FALL_TILT_DEG


# =========================================================================== #
# Rollout (mirrors eval_policy_dhav1w.rollout's obs / action / torque path)
# =========================================================================== #
def run(sc: Scenario, rt: "ev.PolicyRuntime", limits: dict) -> dict:
    model = build_model(sc)
    data = mujoco.MjData(model)
    idx = ev.index_model(model)
    mass = float(mujoco.mj_getTotalmass(model))
    actuator = rt.actuator
    if sc.motor_scale is not None:
        actuator = copy.deepcopy(rt.actuator)
        s = np.asarray(sc.motor_scale, dtype=np.float64)
        actuator.effort = actuator.effort * s
        actuator.sat = actuator.sat * s
        with np.errstate(invalid="ignore", divide="ignore"):
            actuator.v_corner = np.where(actuator.active,
                                         actuator.v_nl * (1.0 + actuator.effort / actuator.sat), np.inf)
    cmd_fn = command_program(sc, limits)

    sim_dt = model.opt.timestep
    dec = max(1, int(round(rt.policy_dt / sim_dt)))
    n_settle = int(round(sc.settle / rt.policy_dt))
    n_ticks = n_settle + int(round(sc.duration / rt.policy_dt))
    pos_mask = np.array([k == "position" for k in rt.per_joint_kind], dtype=bool)
    qi = np.asarray(idx.qpos_idx, dtype=int); di = np.asarray(idx.dof_idx, dtype=int)
    ai = np.asarray(idx.act_idx, dtype=int)
    jrange = np.array([model.jnt_range[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]
                       for n in drv.POLICY_JOINT_NAMES])
    jlimited = np.array([bool(model.jnt_limited[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)])
                         for n in drv.POLICY_JOINT_NAMES])
    trunk_geoms = {g for g in range(model.ngeom)
                   if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("trunk")}
    obstacle_geoms = {g for g in range(model.ngeom)
                      if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith(("curb_", "block_"))}
    self_probe = SelfContactProbe(model)

    mujoco.mj_resetData(model, data)
    data.qpos[idx.floating_base_qadr + 2] = rt.spawn_z
    data.qpos[qi] = rt.default_joint_pos
    mujoco.mj_forward(model, data)

    import torch
    hist = np.zeros(rt.num_obs_history, dtype=np.float32); primed = False
    last_action = np.zeros(NUM_JOINTS, dtype=np.float32)
    targets = np.where(pos_mask, rt.default_joint_pos, 0.0).astype(np.float64)
    L = {k: [] for k in ("t", "x", "y", "z", "x_abs", "heading", "vx_b", "vy_b", "wz_b", "vx_world",
                         "cmd_vx", "cmd_vy", "cmd_wz", "power", "power_pos",
                         "tilt_deg", "roll_deg", "pitch_deg")}
    tau_log, act_log, sat_log, q_log = [], [], [], []
    self_contacts = 0; self_fmax = 0.0; obstacle_ticks = 0
    fell = False; fell_at = None; fall_reason = None; stalled = False
    push_world = np.zeros(3)
    push_tick0 = None if sc.push_at is None else n_settle + int(round(sc.push_at / rt.policy_dt))
    push_ticks = int(round(PUSH_DURATION_S / sim_dt))
    x0 = y0 = None; finish_t = None; infer_t = []

    for tick in range(n_ticks):
        jpos = data.qpos[qi].astype(np.float32); jvel = data.qvel[di].astype(np.float32)
        rot = drv._rot_from_quat(data.xquat[idx.base_id])
        grav = (rot.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)
        angv = (rot.T @ data.cvel[idx.base_id][:3]).astype(np.float32)
        linv = drv.root_link_lin_vel_b(data, idx.base_id, rot)
        pos = data.xpos[idx.base_id].copy()
        heading = math.atan2(rot[1, 0], rot[0, 0])
        vw = rot @ np.asarray(linv, dtype=np.float64)
        t_rel = (tick - n_settle) * rt.policy_dt
        if tick == n_settle:
            x0, y0 = float(pos[0]), float(pos[1])
        state = {"x": float(pos[0]) - (x0 or 0.0), "y": float(pos[1]) - (y0 or 0.0),
                 "heading": heading, "vx_world": float(vw[0])}
        cmd = np.zeros(3, dtype=np.float32) if tick < n_settle else cmd_fn(t_rel, state)

        # ---- observation (training order: raw -> clip -> scale), as eval_policy ----
        jrel = jpos - rt.default_joint_pos
        jrel[WHEEL_COLS] = 0.0
        jv_obs = jvel[rt.legacy_jvel_perm] if rt.legacy_jvel_perm is not None else jvel

        def term(name, raw, scale=1.0):
            c = rt.term_clips.get(name)
            if c is not None:
                raw = np.clip(raw, c[0], c[1])
            return raw * scale
        parts = [term("velocity_commands", cmd), term("base_ang_vel", angv, rt.ang_vel_scale),
                 term("projected_gravity", grav), term("joint_pos_rel", jrel),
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
        for k in range(NUM_JOINTS):
            j = int(rt.action_to_joint[k])
            raw_t = (float(rt.default_joint_pos[j]) + float(act[k]) * float(rt.per_joint_scale[j])
                     if rt.per_joint_kind[j] == "position" else float(act[k]) * float(rt.per_joint_scale[j]))
            targets[j] = float(np.clip(raw_t, rt.target_lo[j], rt.target_hi[j]))

        # ---- physics for one policy tick ----
        p_acc = pp_acc = 0.0; tau_acc = np.zeros(NUM_JOINTS); sat_acc = np.zeros(NUM_JOINTS)
        for k in range(dec):
            q = data.qpos[qi]; dq = data.qvel[di]
            tau_des = np.where(pos_mask, rt.kp * (targets - q) - rt.kd * dq, rt.kd * (targets - dq))
            tau, lo, hi = actuator.clip(tau_des, dq)
            sat_acc += (np.abs(tau - tau_des) > 1e-6)
            data.ctrl[ai] = tau
            if push_tick0 is not None and push_tick0 * dec <= tick * dec + k < push_tick0 * dec + push_ticks:
                if not push_world.any():
                    yaw_now = math.atan2(rot[1, 0], rot[0, 0])
                    push_world = PUSH_FORCE_N * sc.push_dir * np.array([-math.sin(yaw_now), math.cos(yaw_now), 0.0])
                data.xfrc_applied[idx.base_id, :3] = push_world
            else:
                data.xfrc_applied[idx.base_id, :3] = 0.0
            mujoco.mj_step(model, data)
            pw = tau * dq
            p_acc += float(np.abs(pw).sum()); pp_acc += float(np.clip(pw, 0, None).sum())
            tau_acc += np.abs(tau)
            if k % 4 == 0:
                n_sc, f_sc, _ = self_probe.read(model, data)
                self_contacts += n_sc; self_fmax = max(self_fmax, f_sc)

        # ---- log + fall / finish checks ----
        L["t"].append(t_rel); L["x"].append(state["x"]); L["y"].append(state["y"])
        L["z"].append(float(pos[2])); L["heading"].append(heading)
        # attitude AFTER this tick's physics (the state the fall check judges)
        rot_now = drv._rot_from_quat(data.xquat[idx.base_id])
        L["x_abs"].append(float(data.xpos[idx.base_id][0]))
        L["vx_b"].append(float(linv[0])); L["vy_b"].append(float(linv[1])); L["wz_b"].append(float(angv[2]))
        L["vx_world"].append(float(vw[0]))
        L["cmd_vx"].append(float(cmd[0])); L["cmd_vy"].append(float(cmd[1])); L["cmd_wz"].append(float(cmd[2]))
        L["power"].append(p_acc / dec); L["power_pos"].append(pp_acc / dec)
        roll_d, pitch_d, tilt_d = roll_pitch_tilt_deg(rot_now)
        L["roll_deg"].append(roll_d); L["pitch_deg"].append(pitch_d); L["tilt_deg"].append(tilt_d)
        tau_log.append(tau_acc / dec); act_log.append(act); sat_log.append(sat_acc / dec)
        q_log.append(data.qpos[qi].copy())
        trunk_ground = False; on_obstacle = False
        for c in range(data.ncon):
            g1, g2 = data.contact[c].geom1, data.contact[c].geom2
            if (g1 in trunk_geoms and model.geom_bodyid[g2] == 0) or (g2 in trunk_geoms and model.geom_bodyid[g1] == 0):
                trunk_ground = True
            if (g1 in obstacle_geoms and model.geom_bodyid[g2] != 0) or (g2 in obstacle_geoms and model.geom_bodyid[g1] != 0):
                on_obstacle = True
        obstacle_ticks += int(on_obstacle)
        if is_fall_attitude(roll_d, pitch_d):
            fell, fall_reason = True, (f"roll {roll_d:+.0f} deg" if abs(roll_d) >= FALL_TILT_DEG
                                       else f"pitch {pitch_d:+.0f} deg") + f" past the {FALL_TILT_DEG:.0f} deg cutoff"
        elif trunk_ground:
            fell, fall_reason = True, "trunk touched the ground"
        if fell:
            fell_at = t_rel
            break
        if sc.stop_at_distance and tick >= n_settle:
            if state["x"] >= sc.stop_at_distance:
                finish_t = t_rel
                break
            # stalled (< 1 m of progress in the last 10 s): a DNF, stop early
            back = int(round(10.0 / rt.policy_dt))
            if t_rel > 15.0 and len(L["x"]) > back and state["x"] - L["x"][-back] < 1.0:
                stalled = True
                break

    out = {k: np.asarray(v, dtype=np.float64) for k, v in L.items()}
    out.update(tau=np.asarray(tau_log), actions=np.asarray(act_log), sat=np.asarray(sat_log),
               q=np.asarray(q_log), mass=mass, fell=fell, fell_at=fell_at, fall_reason=fall_reason,
               finish_t=finish_t, stalled=stalled, obstacle_contact_ticks=int(obstacle_ticks),
               self_contacts=int(self_contacts), self_fmax=float(self_fmax),
               self_clearance=float(self_probe.min_clearance),
               self_pairs=dict(self_probe.pair_counts), jrange=jrange, jlimited=jlimited,
               infer_ms=float(np.median(infer_t) * 1e3) if infer_t else float("nan"),
               policy_dt=rt.policy_dt)
    return out


# =========================================================================== #
# Per-scenario metrics
# =========================================================================== #
def _win(log, t0, t1):
    t = log["t"]
    return (t >= t0) & (t < t1)


def _moving_max(v, n):
    if len(v) < n or n < 1:
        return float(np.max(v)) if len(v) else float("nan")
    c = np.convolve(v, np.ones(n) / n, mode="valid")
    return float(c.max())


def commanded_distance(sc: Scenario) -> float | None:
    """Forward distance a perfectly tracking robot covers (constant command or
    the "line" driver); None where it is not defined (dash, turning programs)."""
    if sc.cmd is not None:
        return float(sc.cmd[0]) * sc.duration
    if sc.program == "line":
        v = float(sc.program_args["v"]); ramp = float(sc.program_args.get("ramp", 0.5))
        return v * max(0.0, sc.duration - 0.5 * ramp)
    return None


def metrics(sc: Scenario, log: dict) -> dict:
    t = log["t"]; m = {"name": sc.name, "group": sc.group, "gate": sc.gate, "scene": sc.scene,
                       "fell": bool(log["fell"]), "fell_at": log["fell_at"], "fall_reason": log["fall_reason"],
                       "self_contacts": log["self_contacts"], "self_clearance_m": log["self_clearance"],
                       "self_top_pair": (max(log["self_pairs"].items(), key=lambda kv: kv[1])[0]
                                         if log["self_pairs"] else None)}
    run_mask = t >= 0
    ss = t >= sc.transient
    dt = log["policy_dt"]
    if not ss.any():
        ss = run_mask
    # a fall during the zero-command settle leaves an empty run window: every
    # run-window metric below must cope with that (NaN, not a crash)
    m["fell_during_settle"] = bool(log["fell"] and log["fell_at"] is not None and log["fell_at"] < 0)
    m["stalled"] = bool(log.get("stalled", False))
    m["obstacle_contact_ticks"] = int(log.get("obstacle_contact_ticks", 0))
    has_run = bool(run_mask.any())
    cmd_dist = commanded_distance(sc)
    if has_run and run_mask.sum() > 1:
        xr, yr = log["x"][run_mask], log["y"][run_mask]
        m["distance_m"] = float(np.hypot(xr[-1] - xr[0], yr[-1] - yr[0]))
        m["forward_progress_m"] = float(xr.max())
    else:
        m["distance_m"] = 0.0; m["forward_progress_m"] = 0.0
    m["commanded_distance_m"] = cmd_dist
    m["progress_ratio"] = (m["forward_progress_m"] / cmd_dist) if cmd_dist and cmd_dist > 0.5 else float("nan")
    if sc.scene == "curbs":
        x_reach = float(log["x_abs"].max()) if len(log["x_abs"]) else 0.0
        m["curbs_total"] = len(CURB_X)
        m["curbs_cleared"] = int(sum(x_reach > cx + CURB_CLEAR_M for cx in CURB_X))
    # hardware audit
    leg_sat = log["sat"][run_mask][:, LEG_COLS] if run_mask.any() else np.zeros((1, 12))
    whl_sat = log["sat"][run_mask][:, WHEEL_COLS] if run_mask.any() else np.zeros((1, 4))
    m["leg_sat_frac_max"] = float(leg_sat.mean(0).max()) if leg_sat.size else 0.0
    m["wheel_sat_frac_mean"] = float(whl_sat.mean()) if whl_sat.size else 0.0
    q = log["q"]; jr = log["jrange"]; lim = log["jlimited"]
    if len(q):
        margin = np.minimum(q[:, lim] - jr[lim, 0], jr[lim, 1] - q[:, lim])
        m["joint_margin_min_rad"] = float(margin.min())
    a = log["actions"][run_mask]
    if len(a) > 32:
        f = np.fft.rfftfreq(len(a), dt); P = np.abs(np.fft.rfft(a - a.mean(0), axis=0)) ** 2
        hi = f > 10.0
        m["action_hf_frac"] = float((P[hi].sum(0) / np.maximum(P.sum(0), 1e-12)).max())
    m["action_abs_max"] = float(np.abs(a).max()) if len(a) else float("nan")
    m["max_tilt_deg"] = float(log["tilt_deg"].max()) if len(log["tilt_deg"]) else float("nan")
    m["max_abs_roll_deg"] = float(np.abs(log["roll_deg"]).max()) if len(log["roll_deg"]) else float("nan")
    m["max_abs_pitch_deg"] = float(np.abs(log["pitch_deg"]).max()) if len(log["pitch_deg"]) else float("nan")
    m["infer_ms"] = log["infer_ms"]
    vx, vy, wz = log["vx_b"], log["vy_b"], log["wz_b"]
    cvx, cvy, cwz = log["cmd_vx"], log["cmd_vy"], log["cmd_wz"]
    if ss.any():
        m["vx_mean"] = float(vx[ss].mean()); m["vy_mean"] = float(vy[ss].mean()); m["wz_mean"] = float(wz[ss].mean())
        m["vx_err_rms"] = float(np.sqrt(np.mean((vx - cvx)[ss] ** 2)))
        m["vy_err_rms"] = float(np.sqrt(np.mean((vy - cvy)[ss] ** 2)))
        m["wz_err_rms"] = float(np.sqrt(np.mean((wz - cwz)[ss] ** 2)))
        m["cmd_vx"] = float(cvx[ss].mean()); m["cmd_vy"] = float(cvy[ss].mean()); m["cmd_wz"] = float(cwz[ss].mean())
        sp = np.hypot(log["vx_world"], np.gradient(log["y"], dt) if len(t) > 2 else 0.0)
        v_ss = float(sp[ss].mean())
        dist = m["distance_m"]
        # Two CoT definitions (the PDF asks for a low CoT but gives no formula):
        #   abs : sum |tau*qdot|        -- braking/regen counted as spent (conservative)
        #   pos : sum max(0, tau*qdot)  -- positive mechanical work only (Phase 3 mechanical_cot)
        for key, P in (("", log["power"]), ("_pos", log["power_pos"])):
            e = float(P[run_mask].sum() * dt)
            m[f"cot_energy{key}"] = e / (log["mass"] * G * dist) if dist > 1.0 else float("nan")
            m[f"cot_power{key}"] = float(P[ss].mean()) / (log["mass"] * G * v_ss) if v_ss > 0.2 else float("nan")
    # scenario-specific
    if sc.program == "dash":
        m["finish_s"] = log["finish_t"]
        m["avg_speed_100m"] = (DASH_DISTANCE_M / log["finish_t"]) if log["finish_t"] else float("nan")
        m["dnf"] = log["finish_t"] is None
        for k in ("top_speed_1s", "lateral_dev_max_m", "t_to_90pct_s", "launch_max_tilt_deg", "launch_max_pitch_deg"):
            m[k] = float("nan")
        if has_run:
            vxw = log["vx_world"][run_mask]
            m["top_speed_1s"] = _moving_max(vxw, int(round(1.0 / dt)))
            m["lateral_dev_max_m"] = float(np.abs(log["y"][run_mask]).max())
            # acceleration off the line: time to 90% of the top speed it reaches
            tgt = 0.9 * m["top_speed_1s"]
            reach = np.flatnonzero(vxw >= tgt)
            m["t_to_90pct_s"] = float(t[run_mask][reach[0]]) if reach.size else float("nan")
            n2 = max(1, int(2.0 / dt))
            m["launch_max_tilt_deg"] = float(log["tilt_deg"][run_mask][:n2].max())
            m["launch_max_pitch_deg"] = float(np.abs(log["pitch_deg"][run_mask][:n2]).max())
    if sc.program == "yaw_steps":
        a_ = sc.program_args; t0, win, w = a_.get("lead", 4.0), a_.get("win", 3.0), a_["w"]
        L_ = log
        def wmean(k0):
            msk = _win(L_, t0 + k0 * win + 1.0, t0 + (k0 + 1) * win)
            return float(L_["wz_b"][msk].mean()) if msk.any() else float("nan")
        left, zero1, right, zero2 = wmean(0), wmean(1), wmean(2), wmean(3)
        base = float(np.nanmean([zero1, zero2])) if np.isfinite([zero1, zero2]).any() else float("nan")
        m["yaw_left_ratio"] = (left - base) / w if np.isfinite(left) else float("nan")
        m["yaw_right_ratio"] = (base - right) / w if np.isfinite(right) else float("nan")
        m["yaw_drift_rads"] = base
        pre = _win(log, t0 - 1.5, t0); turn = _win(log, t0 + 1.0, t0 + win)
        m["speed_kept_in_turn"] = (float(log["vx_b"][turn].mean() / max(log["vx_b"][pre].mean(), 1e-3))
                                   if pre.any() and turn.any() else float("nan"))
    if sc.push_at is not None and not log["fell"]:
        tp = sc.push_at
        after = t >= tp
        if after.any():
            win = after & (t <= tp + 1.5)       # the push response, not later drift
            m["push_peak_vy"] = float(np.abs(log["vy_b"][win]).max())
            m["push_max_tilt_deg"] = float(log["tilt_deg"][win].max())
            calm = after & (np.abs(log["vy_b"]) < 0.2) & (np.abs(log["wz_b"] - log["cmd_wz"]) < 0.3) & (t > tp + 0.2)
            m["push_recovery_s"] = float(t[calm][0] - tp) if calm.any() else float("nan")
            m["push_heading_change_rad"] = float(np.abs(_wrap(log["heading"][win] - np.interp(tp, t, log["heading"]))).max())
    if sc.name == "stand":
        qf = log["q"][-25:].mean(0)
        m["posture_err_rms_rad"] = float(np.sqrt(np.mean((qf[LEG_COLS] - _DEFAULT_POSE[LEG_COLS]) ** 2)))
        m["stand_drift_m"] = float(np.hypot(log["x"][-1], log["y"][-1]))
    return m


_DEFAULT_POSE = np.zeros(NUM_JOINTS)


# =========================================================================== #
# Suite
# =========================================================================== #
def _uniq(items) -> list:
    """Order-preserving de-duplication (rounded so 0.5 and 0.50000001 match)."""
    out, seen = [], set()
    for it in items:
        key = tuple(round(float(v), 6) for v in it) if isinstance(it, tuple) else round(float(it), 6)
        if key not in seen:
            seen.add(key); out.append(it)
    return out


def build_suite(limits: dict, quick: bool, mc: int, sweep_beyond: bool) -> list[Scenario]:
    vmax = limits["vx_max"]; ymax = limits["vy_max"]; wmax = limits["wz_max"]
    v_hi = round(0.8 * vmax, 2); v_mid = round(min(1.5, 0.5 * vmax), 2)
    S: list[Scenario] = []
    # ---- SPEED ----
    t_dash = min(240.0, 1.5 * DASH_DISTANCE_M / max(vmax, 0.3) + 10.0)
    S.append(Scenario("dash100", "speed", program="dash", duration=t_dash,
                      stop_at_distance=DASH_DISTANCE_M, gate=True))
    S.append(Scenario("dash100_pl10", "speed", program="dash", duration=t_dash, payload_kg=10.0,
                      payload_com=(0.0, 0.0, 0.14), stop_at_distance=DASH_DISTANCE_M, gate=True))
    sweep_top = 5.0 if sweep_beyond else vmax
    vs = [v for v in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.25, 3.5, 3.75, 4.0, 4.5, 5.0) if v <= sweep_top + 1e-6]
    if quick:
        vs = [v for v in vs if v in (1.0, 2.0, 3.0, 3.5, 4.0)] or vs[-2:]
    for v in vs:
        S.append(Scenario(f"sweep_vx_{v:g}", "speed", cmd=(v, 0.0, 0.0), duration=8.0, transient=3.0))
    # ---- STABILITY GATE ----
    S.append(Scenario("stand", "gate", cmd=(0.0, 0.0, 0.0), duration=6.0, gate=True))
    coms = [(0.07, 0.0, 0.14), (-0.07, 0.0, 0.14), (0.0, 0.07, 0.14), (0.0, -0.07, 0.14)]
    if quick:
        coms = coms[:2]
    for cx, cy, cz in coms:
        S.append(Scenario(f"payload_com_x{cx:+.2f}_y{cy:+.2f}", "gate", cmd=(v_hi, 0.0, 0.0), duration=8.0,
                          payload_kg=10.0, payload_com=(cx, cy, cz), gate=True))
    for v in ((0.0, v_mid, v_hi) if not quick else (0.0, v_hi)):
        for d in (1.0, -1.0):
            S.append(Scenario(f"push_{'L' if d > 0 else 'R'}_v{v:g}", "gate", cmd=(v, 0.0, 0.0), duration=6.0,
                              push_at=2.5, push_dir=d, gate=True))
    for mu in ((0.4, 0.6, 1.2) if not quick else (0.4,)):
        S.append(Scenario(f"friction_{mu:g}", "gate", cmd=(v_hi, 0.0, 0.0), duration=8.0, friction=mu, gate=True))
    S.append(Scenario("terrain_uneven10_v1", "gate", scene="uneven:0.10", cmd=(1.0, 0.0, 0.0), duration=8.0, gate=True))
    S.append(Scenario("terrain_curbs_v1", "gate", scene="curbs", cmd=(min(1.0, vmax), 0.0, 0.0),
                      duration=CURBS_DURATION_S, gate=True))
    if not quick:
        S.append(Scenario("terrain_uneven10_v2", "gate", scene="uneven:0.10", cmd=(min(2.0, vmax), 0.0, 0.0),
                          duration=8.0, gate=True))
        # heading hold keeps it inside the block corridor (open loop drifts out)
        S.append(Scenario("terrain_blocks_v1.5", "gate", scene="blocks", program="line",
                          program_args={"v": min(1.5, vmax)}, duration=20.0, gate=True))
    v_turn = round(min(vmax, 3.0) * 0.9, 2)
    # yaw rates actually commanded (clamped to the deploy limit), without repeats
    for w in _uniq(min(w, wmax) for w in ((0.5, 1.0) if not quick else (0.5,))):
        S.append(Scenario(f"yaw_speed_w{w:g}", "gate", program="yaw_steps",
                          program_args={"v": v_turn, "w": w, "lead": 4.0, "win": 3.0},
                          duration=16.0, gate=True))
    if not quick:
        S.append(Scenario("slalom", "gate", program="slalom",
                          program_args={"v": v_turn, "w": min(1.0, wmax), "period": 4.0}, duration=14.0, gate=True))
    # ---- TRACKING (low speed) ----
    # Commands are clamped to the deploy.yaml limits and de-duplicated: with
    # lin_vel_y or ang_vel_z max = 0.5 the "0.5" and "1.0" rows are the same command.
    lat = _uniq(c for y in (0.5, 1.0) for c in ((0.0, min(y, ymax), 0.0), (0.0, -min(y, ymax), 0.0)))
    yaw = _uniq(c for w in (0.5, 1.0) + ((1.5,) if wmax >= 1.5 else ())
                for c in ((0.0, 0.0, min(w, wmax)), (0.0, 0.0, -min(w, wmax))))
    combo = [(min(1.0, vmax), 0.0, min(0.5, wmax))]
    tr = (lat[:2] + yaw[:2] + combo) if quick else (lat + yaw + combo)
    tr = _uniq(tr)
    for c in tr:
        S.append(Scenario(f"track_vx{c[0]:g}_vy{c[1]:+g}_wz{c[2]:+g}", "tracking", cmd=tuple(map(float, c)),
                          duration=6.0))
    # ---- ROBUSTNESS (Monte-Carlo) ----
    rng = np.random.default_rng(12345)
    for k in range(mc):
        S.append(Scenario(
            f"mc_{k:02d}", "mc", cmd=(float(rng.uniform(0.3, 1.0) * vmax), 0.0, float(rng.uniform(-0.6, 0.6) * min(1.0, wmax))),
            duration=8.0, friction=float(rng.uniform(0.4, 1.2)), payload_kg=float(rng.uniform(0.0, 12.0)),
            payload_com=(float(rng.uniform(-0.07, 0.07)), float(rng.uniform(-0.07, 0.07)), float(rng.uniform(0.0, 0.14))),
            push_at=float(rng.uniform(2.0, 6.0)), push_dir=float(rng.choice([-1.0, 1.0])),
            motor_scale=tuple(float(v) for v in rng.uniform(0.9, 1.1, size=NUM_JOINTS)), seed=k))
    return S


# =========================================================================== #
# Scoring
# =========================================================================== #
def _clip01(x):
    return float(min(1.0, max(0.0, x))) if np.isfinite(x) else 0.0


def gate_failure_reason(r: dict, min_progress: float = MIN_PROGRESS) -> str | None:
    """Why a gate scenario fails, or None if it passes. Not falling is not
    enough: a dash that never finishes, or a robot parked in front of an
    obstacle, has not shown it can drive there."""
    if r["fell"]:
        when = "during the settle" if r.get("fell_during_settle") else f"at {_fmt(r.get('fell_at'), 1)} s"
        return f"fell {when} ({r.get('fall_reason')})"
    if r.get("dnf"):
        return f"DNF: stalled after {_fmt(r.get('forward_progress_m'), 1)} m"
    if r["name"].startswith("terrain_"):
        pr = r.get("progress_ratio", float("nan"))
        if isinstance(pr, float) and np.isfinite(pr) and pr < min_progress:
            return (f"stuck: {_fmt(r.get('forward_progress_m'), 1)} of {_fmt(r.get('commanded_distance_m'), 1)} m "
                    f"({pr * 100:.0f}% < {min_progress * 100:.0f}%)")
        if r.get("curbs_total") and r.get("curbs_cleared", 0) < r["curbs_total"]:
            return f"stopped before curb {r.get('curbs_cleared', 0) + 1} of {r['curbs_total']}"
    return None


def score(results: list[dict], limits: dict, weights: dict, cot_mode: str = "abs",
          min_progress: float = MIN_PROGRESS) -> dict:
    by = {r["name"]: r for r in results}
    gate = [r for r in results if r["gate"]]
    reasons = {r["name"]: gate_failure_reason(r, min_progress) for r in gate}
    gate_fail = [n for n, why in reasons.items() if why]
    selfc = sum(r["self_contacts"] for r in results)
    stability_met = (not gate_fail) and selfc == 0
    dash = by.get("dash100", {})
    top = dash.get("top_speed_1s", float("nan"))
    sweep = [r for r in results if r["name"].startswith("sweep_vx_")]
    trackable = [r["cmd_vx"] for r in sweep
                 if not r["fell"] and abs(r.get("vx_mean", 0) - r["cmd_vx"]) <= 0.1 * r["cmd_vx"]]
    max_trackable = max(trackable) if trackable else float("nan")
    tracking = [r for r in results if r["group"] == "tracking"]
    def trk_score(r):
        if r["fell"]:
            return 0.0
        e = r.get("vx_err_rms", 1) ** 2 + r.get("vy_err_rms", 1) ** 2 + (0.5 * r.get("wz_err_rms", 1)) ** 2
        return float(np.exp(-e / 0.25))
    yaw = [r for r in results if r["name"].startswith("yaw_speed_")]
    def yaw_score(r):
        if r["fell"]:
            return 0.0
        lr, rr = r.get("yaw_left_ratio", 0), r.get("yaw_right_ratio", 0)
        resp = min(_clip01(lr), _clip01(rr))         # the weaker side decides
        drift = math.exp(-abs(r.get("yaw_drift_rads", 0.0)) / 0.1)
        return 0.7 * resp + 0.3 * drift
    mc = [r for r in results if r["group"] == "mc"]
    push = [r for r in results if r["name"].startswith("push_")]
    dist_score = np.mean([0.0 if r["fell"] else 1.0 for r in push + mc]) if (push + mc) else float("nan")
    hw = [r for r in results if r["group"] != "mc"]
    margin = min((r.get("joint_margin_min_rad", 1.0) for r in hw), default=1.0)
    hf = max((r.get("action_hf_frac", 0.0) for r in hw), default=0.0)
    leg_sat = max((r.get("leg_sat_frac_max", 0.0) for r in hw), default=0.0)
    hw_score = (0.4 * _clip01(margin / 0.05) + 0.3 * _clip01(1 - hf / 0.3) + 0.3 * _clip01(1 - leg_sat / 0.2))
    if selfc:
        hw_score = 0.0
    cot_key = "cot_energy" if cot_mode == "abs" else "cot_energy_pos"
    cot = dash.get(cot_key, float("nan"))
    cot = float("nan") if cot is None else cot
    comp = {
        "speed": _clip01(top / REFERENCE_TOP_SPEED) if not dash.get("fell") else 0.0,
        "cot": _clip01((1.0 - cot) / 0.8) if np.isfinite(cot) else 0.0,     # 1.0 -> 0, 0.2 -> 1
        "tracking": float(np.mean([trk_score(r) for r in tracking])) if tracking else 0.0,
        "yaw_at_speed": float(np.mean([yaw_score(r) for r in yaw])) if yaw else 0.0,
        "disturbance": float(dist_score) if np.isfinite(dist_score) else 0.0,
        "hardware": hw_score,
    }
    wsum = sum(weights.values())
    raw = 100.0 * sum(weights[k] * comp[k] for k in weights) / wsum
    sim_score = raw if stability_met else 0.0       # "a great top speed with one fall scores zero"
    warnings = []
    if np.isfinite(top) and top > limits["vx_max"] * 1.02:
        warnings.append(f"measured top speed {top:.2f} m/s exceeds deploy.yaml lin_vel_x max {limits['vx_max']:.2f}")
    if np.isfinite(max_trackable) and limits["vx_max"] < 0.9 * max_trackable:
        warnings.append("deploy.yaml lin_vel_x max is below the speed the policy can track; "
                        "an evaluator that clamps RC input to it will cap the dash")
    if limits["vx_max"] < 2.0:
        warnings.append(f"deploy.yaml twist_command.lin_vel_x max = {limits['vx_max']:.2f} m/s: the dash "
                        "here (and probably theirs) commands only up to that value")
    for r in results:
        if r["name"].startswith("terrain_") and r.get("scene") in ("curbs", "blocks") \
                and not r["fell"] and r.get("obstacle_contact_ticks", 0) == 0:
            warnings.append(f"{r['name']}: the robot never touched an obstacle, so the course was not tested")
    return {
        "leaderboard": {"top_speed_mps": top, "dash_100m_s": dash.get("finish_s"),
                        "avg_speed_100m_mps": dash.get("avg_speed_100m"),
                        "stability_met": stability_met,
                        "gate_passed": f"{len(gate) - len(gate_fail)}/{len(gate)}"},
        "gate_failures": gate_fail, "gate_failure_reasons": {n: reasons[n] for n in gate_fail},
        "cot_mode": cot_mode, "min_progress": min_progress, "self_contacts_total": selfc,
        "max_trackable_vx": max_trackable, "components": comp, "weights": weights,
        "sim_score_ungated": raw, "sim_score": sim_score,
        "mc_success_rate": float(np.mean([0.0 if r["fell"] else 1.0 for r in mc])) if mc else None,
        "warnings": warnings,
    }


# =========================================================================== #
# Runtime setup (submission folder or a training run's checkpoint)
# =========================================================================== #
def stage_policy(args) -> tuple[str, Path | None]:
    """Stage a ``submission/`` folder (final.pt, deploy.yaml, agent.yaml side by
    side) as a run dir xTerra's loader reads: it looks for deploy.yaml next to
    the .pt, in params/, or in ../params/, and for the activation in
    params/agent.yaml. deploy.yaml is copied both next to final.pt and into
    params/, so every lookup finds the same file."""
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
    shutil.copy(sub / "deploy.yaml", tmp / "deploy.yaml")
    shutil.copy(sub / "deploy.yaml", tmp / "params" / "deploy.yaml")
    if (sub / "agent.yaml").exists():
        shutil.copy(sub / "agent.yaml", tmp / "params" / "agent.yaml")
    return str(tmp / "final.pt"), tmp


def deploy_limits(policy_path: str, args) -> dict:
    cfg = drv._resolve_deploy_cfg(policy_path, None) or {}
    tc = cfg.get("twist_command") or {}
    lim = {"vx_max": float((tc.get("lin_vel_x") or [0, 1.0])[1]),
           "vy_max": float(abs((tc.get("lin_vel_y") or [0, 1.0])[1])),
           "wz_max": float(abs((tc.get("ang_vel_z") or [0, 1.0])[1])),
           "source": "deploy.yaml twist_command"}
    if args.vmax is not None:
        lim["vx_max"] = float(args.vmax); lim["source"] = "--vmax override"
    return lim


_RT = None


def count_policy_params(policy_path: str) -> dict:
    """Parameter counts for the audit, without building the rollout runtime.

    ``actor``: every parameter of the module the loader runs (plain MLP or a
    TorchScript module such as VPIES; the action-noise std is not counted).
    ``extra``: other network state dicts saved in the checkpoint (an estimator,
    say), listed separately because xTerra's loader does not run them."""
    import torch
    torch.set_num_threads(1)
    out = {"actor": None, "extra": {}}
    import warnings
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")      # torch.load notes TorchScript archives
            ckpt = torch.load(policy_path, map_location="cpu", weights_only=False)
    except Exception:  # noqa: BLE001  (a TorchScript archive)
        ckpt = None
    if isinstance(ckpt, dict) and "actor_state_dict" in ckpt:
        out["actor"] = int(sum(v.numel() for k, v in ckpt["actor_state_dict"].items()
                               if torch.is_tensor(v) and "std" not in k.split(".")[-1]))
        for k, sd in ckpt.items():
            if (k.endswith("_state_dict") and isinstance(sd, dict)
                    and not any(s in k for s in ("actor", "critic", "optimizer", "normalizer"))):
                n = int(sum(v.numel() for v in sd.values() if torch.is_tensor(v)))
                if n:
                    out["extra"][k.removesuffix("_state_dict")] = n
        return out
    try:
        mod = torch.jit.load(policy_path, map_location="cpu")
        out["actor"] = int(sum(p.numel() for n, p in mod.named_parameters() if "std" not in n.split(".")[-1]))
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] could not count policy parameters: {exc}")
    return out


def _fmt_params(pc: dict) -> str:
    if not pc or pc.get("actor") is None:
        return "unknown"
    s = f"actor {pc['actor'] / 1e6:.3f} M"
    for k, n in pc.get("extra", {}).items():
        s += f", {k} {n / 1e6:.3f} M (saved, not run by the loader)"
    return s


def _worker_init(policy_path, actuator_model):
    global _RT, _DEFAULT_POSE
    import torch
    torch.set_num_threads(1)
    aa = argparse.Namespace(actuator_model=actuator_model, actuator_report=False)
    _RT = ev.build_runtime("lb", policy_path, None, False, None, ev.HEIGHT_MIN, aa)
    _DEFAULT_POSE = np.asarray(_RT.default_joint_pos, dtype=np.float64)


def _run_one(payload):
    sc, limits = payload
    t0 = time.time()
    log = run(sc, _RT, limits)
    m = metrics(sc, log)
    m["wall_s"] = round(time.time() - t0, 1)
    keep = None
    if sc.program in ("dash", "yaw_steps") and sc.name in ("dash100", f"yaw_speed_w{sc.program_args.get('w', 0):g}"):
        keep = {k: log[k].tolist() for k in ("t", "x", "y", "vx_world", "vx_b", "wz_b", "cmd_vx", "cmd_wz", "power")}
    return m, keep


# =========================================================================== #
# Reports
# =========================================================================== #
def _fmt(v, nd=2):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "-"
    return f"{v:.{nd}f}" if isinstance(v, float) else str(v)


def write_reports(out: Path, label: str, limits: dict, S: dict, results: list[dict], series: dict, meta: dict):
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(
        {"label": label, "limits": limits, "score": S, "meta": meta, "scenarios": results},
        indent=2, default=lambda o: o if not isinstance(o, float) or np.isfinite(o) else None), encoding="utf-8")
    keys = sorted({k for r in results for k in r})
    with open(out / "scenarios.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for r in results:
            w.writerow({k: r.get(k) for k in keys})
    lb = S["leaderboard"]; by = {r["name"]: r for r in results}
    d = by.get("dash100", {}); dp = by.get("dash100_pl10", {})
    lines = [f"# Leaderboard evaluation — {label}", "",
             f"**{label} | top speed {_fmt(lb['top_speed_mps'])} m/s | 100 m {_fmt(lb['dash_100m_s'], 1)} s | "
             f"stability {'PASS' if lb['stability_met'] else 'FAIL'} ({lb['gate_passed']} gate scenarios)**", "",
             f"Estimated sim score: **{_fmt(S['sim_score'], 1)} / 100** "
             f"(ungated {_fmt(S['sim_score_ungated'], 1)}; our weighting, not xTerra's)", ""]
    if S["warnings"]:
        lines += ["## Warnings", ""] + [f"- {w}" for w in S["warnings"]] + [""]
    lines += ["## Speed (main criterion)", "",
              "| | no payload | 10 kg at +14 cm |", "| --- | --- | --- |",
              f"| 100 m time (s) | {_fmt(d.get('finish_s'), 1)} | {_fmt(dp.get('finish_s'), 1)} |",
              f"| top speed, 1 s average (m/s) | {_fmt(d.get('top_speed_1s'))} | {_fmt(dp.get('top_speed_1s'))} |",
              f"| average speed over 100 m (m/s) | {_fmt(d.get('avg_speed_100m'))} | {_fmt(dp.get('avg_speed_100m'))} |",
              f"| time to 90% of top speed (s) | {_fmt(d.get('t_to_90pct_s'))} | {_fmt(dp.get('t_to_90pct_s'))} |",
              f"| max \\|pitch\\| in the first 2 s (deg) | {_fmt(d.get('launch_max_pitch_deg'), 1)} | {_fmt(dp.get('launch_max_pitch_deg'), 1)} |",
              f"| max total tilt in the first 2 s (deg) | {_fmt(d.get('launch_max_tilt_deg'), 1)} | {_fmt(dp.get('launch_max_tilt_deg'), 1)} |",
              f"| max lateral deviation (m) | {_fmt(d.get('lateral_dev_max_m'))} | {_fmt(dp.get('lateral_dev_max_m'))} |",
              f"| CoT abs = E/(m g d), E = int sum\\|tau qdot\\| | {_fmt(d.get('cot_energy'), 3)} | {_fmt(dp.get('cot_energy'), 3)} |",
              f"| CoT pos = E+/(m g d), E+ = int sum max(0, tau qdot) | {_fmt(d.get('cot_energy_pos'), 3)} | {_fmt(dp.get('cot_energy_pos'), 3)} |",
              f"| finished / fell | {not d.get('dnf', True)} / {d.get('fell')} | {not dp.get('dnf', True)} / {dp.get('fell')} |", "",
              f"CoT in the score: **{S.get('cot_mode', 'abs')}** (the PDF asks for a low CoT but gives no formula; "
              "abs counts braking as spent energy, pos counts positive work only).", "",
              f"Dash command: RC throttle to {limits['vx_max']:.2f} m/s ({limits['source']}), driver holds "
              f"the line with yaw only. Max trackable constant speed (within 10%): "
              f"{_fmt(S['max_trackable_vx'])} m/s.", "",
              "## Stability gate", "", "| scenario | result | detail |", "| --- | --- | --- |"]
    for r in results:
        if not r["gate"]:
            continue
        det = []
        why = S.get("gate_failure_reasons", {}).get(r["name"])
        if why:
            det.append(why)
        for k, lbl in (("push_peak_vy", "peak vy m/s"), ("push_max_tilt_deg", "tilt after push deg"),
                       ("push_heading_change_rad", "heading kick rad"), ("push_recovery_s", "recovery s"),
                       ("yaw_left_ratio", "yaw L ratio"), ("yaw_right_ratio", "yaw R ratio"),
                       ("yaw_drift_rads", "drift rad/s"), ("posture_err_rms_rad", "posture err rad"),
                       ("vx_mean", "vx"), ("progress_ratio", "progress"), ("curbs_cleared", "curbs cleared"),
                       ("obstacle_contact_ticks", "obstacle contact ticks"),
                       ("max_abs_roll_deg", "max roll deg"), ("max_abs_pitch_deg", "max pitch deg")):
            v = r.get(k)
            if v is None or (isinstance(v, float) and not np.isfinite(v)):
                continue
            if k == "obstacle_contact_ticks" and r.get("scene") not in ("curbs", "blocks"):
                continue
            det.append(f"{lbl} {_fmt(v)}")
        res = "FALL" if r["fell"] else ("FAIL" if why else "ok")
        lines.append(f"| {r['name']} | {res} | {', '.join(det)} |")
    lines += ["", "## Components", "", "| component | score 0-1 | weight |", "| --- | --- | --- |"]
    for k, v in S["components"].items():
        lines.append(f"| {k} | {v:.2f} | {S['weights'][k]:g} |")
    lines += ["", "## Low-speed tracking", "", "| command (vx, vy, wz) | achieved | rms error (vx, vy, wz) | fell |",
              "| --- | --- | --- | --- |"]
    for r in results:
        if r["group"] == "tracking":
            lines.append(f"| {_fmt(r.get('cmd_vx'))}, {_fmt(r.get('cmd_vy'))}, {_fmt(r.get('cmd_wz'))} | "
                         f"{_fmt(r.get('vx_mean'))}, {_fmt(r.get('vy_mean'))}, {_fmt(r.get('wz_mean'))} | "
                         f"{_fmt(r.get('vx_err_rms'))}, {_fmt(r.get('vy_err_rms'))}, {_fmt(r.get('wz_err_rms'))} | {r['fell']} |")
    sw = [r for r in results if r["name"].startswith("sweep_vx_")]
    if sw:
        lines += ["", "## Forward speed sweep", "", "| command | achieved | fell |", "| --- | --- | --- |"]
        lines += [f"| {_fmt(r.get('cmd_vx'))} | {_fmt(r.get('vx_mean'))} | {r['fell']} |" for r in sw]
    hw = [r for r in results if r["group"] != "mc"]
    lines += ["", "## Hardware audit (worst over all rollouts)", "",
              f"- self-collision contacts: {S['self_contacts_total']}"
              + "".join(f"\n  - {r['name']}: {r['self_contacts']} ({r['self_top_pair']})"
                        for r in results if r['self_contacts']),
              f"- min self clearance: {_fmt(min(r['self_clearance_m'] for r in hw), 3) if min(r['self_clearance_m'] for r in hw) < 0.1 else '> 0.10'} m",
              f"- min joint-limit margin: {_fmt(min(r.get('joint_margin_min_rad', 9) for r in hw), 3)} rad",
              f"- max leg torque-saturation fraction: {_fmt(max(r.get('leg_sat_frac_max', 0) for r in hw))}",
              f"- max action power above 10 Hz: {_fmt(max(r.get('action_hf_frac', 0) for r in hw))}",
              f"- policy: {meta.get('policy_params_text')} parameters, median inference {_fmt(meta.get('infer_ms'), 3)} ms "
              "(this machine)"]
    if S["mc_success_rate"] is not None:
        lines += [f"- Monte-Carlo robustness: {S['mc_success_rate'] * 100:.0f}% of "
                  f"{len([r for r in results if r['group'] == 'mc'])} randomised worlds without a fall"]
    if meta.get("partial"):
        lines += ["", "**Partial run (`--only`)**: missing components score 0 and the gate covers only the scenarios run."]
    lines += ["", "Full numbers: `results.json`, `scenarios.csv`."]
    (out / "scorecard.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        import matplotlib.pyplot as plt
        if "dash100" in series:
            s = series["dash100"]
            fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
            ax[0].plot(s["t"], s["vx_world"], label="forward speed"); ax[0].plot(s["t"], s["cmd_vx"], "--", label="command")
            ax[0].axhline(3.44, color="grey", lw=0.8, ls=":", label="rolling limit 3.44")
            ax[0].set_xlabel("time from start (s)"); ax[0].set_ylabel("m/s"); ax[0].legend(); ax[0].set_title("dash100")
            ax[1].plot(s["x"], s["y"]); ax[1].set_xlabel("x (m)"); ax[1].set_ylabel("y (m)"); ax[1].set_title("path")
            fig.tight_layout(); fig.savefig(out / "dash.png", dpi=120); plt.close(fig)
        ys = [k for k in series if k.startswith("yaw_speed_")]
        if ys:
            fig, ax = plt.subplots(len(ys), 1, figsize=(9, 2.8 * len(ys)), squeeze=False)
            for a_, k in zip(ax[:, 0], ys):
                s = series[k]
                a_.plot(s["t"], s["wz_b"], label="yaw rate"); a_.plot(s["t"], s["cmd_wz"], "--", label="command")
                a_.set_title(k); a_.set_xlabel("s"); a_.set_ylabel("rad/s"); a_.legend()
            fig.tight_layout(); fig.savefig(out / "yaw_speed.png", dpi=120); plt.close(fig)
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] figures skipped: {exc}")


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
    ap.add_argument("--sweep-beyond", action="store_true",
                    help="also sweep constant commands above the deploy.yaml limit (up to 5 m/s)")
    ap.add_argument("--quick", action="store_true", help="reduced suite (~1/3 of the rollouts)")
    ap.add_argument("--mc", type=int, default=8, help="Monte-Carlo robustness worlds (0 = off)")
    ap.add_argument("--only", nargs="*", default=None, help="run only scenarios whose name starts with these")
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--actuator-model", choices=["auto", "dcmotor", "ideal"], default="auto")
    ap.add_argument("--weights", type=str, default=None, help="JSON dict overriding the component weights")
    ap.add_argument("--cot", choices=["abs", "pos"], default="abs",
                    help="CoT used in the score: abs = sum|tau*qdot| (conservative, default), "
                         "pos = sum max(0, tau*qdot); both are always reported")
    ap.add_argument("--min-progress", type=float, default=MIN_PROGRESS,
                    help="terrain gate: fraction of the commanded distance that must be covered")
    ap.add_argument("--start-method", choices=["spawn", "fork", "forkserver"], default="spawn",
                    help="worker start method for --workers > 1 (spawn works everywhere; fork is Linux-only)")
    args = ap.parse_args()

    policy_path, tmp = stage_policy(args)
    label = args.label or (Path(args.submission).resolve().name if args.submission
                           else f"{Path(args.policy).resolve().parent.name}/{Path(args.policy).stem}")
    out = Path(args.out) if args.out else _SCRIPT_DIR.parent / "analysis" / "leaderboard" / label.replace("/", "__")
    limits = deploy_limits(policy_path, args)
    weights = dict(DEFAULT_WEIGHTS)
    if args.weights:
        weights.update(json.loads(args.weights))
    suite = build_suite(limits, args.quick, args.mc, args.sweep_beyond)
    if args.only:
        suite = [s for s in suite if any(s.name.startswith(p) for p in args.only)]
    print(f"[lb] {label}: {len(suite)} rollouts, RC limits {limits}, {args.workers} worker(s) -> {out}")

    # Count parameters from the checkpoint file only: the parent never builds the
    # rollout runtime when workers are used, so nothing is initialised before
    # the worker processes start.
    params = count_policy_params(policy_path)
    t0 = time.time(); results, series = [], {}

    def _report(sc, m):
        tag = "FALL" if m["fell"] else ("DNF " if m.get("dnf") else "ok  ")
        print(f"  {sc.name:32s} {tag} {m['wall_s']:6.1f}s")

    if args.workers > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        method = args.start_method
        if method not in mp.get_all_start_methods():
            print(f"[WARN] start method {method!r} is not available here; using 'spawn'")
            method = "spawn"
        ctx = mp.get_context(method)
        with ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=_worker_init,
                                 initargs=(policy_path, args.actuator_model)) as ex:
            for sc, (m, keep) in zip(suite, ex.map(_run_one, [(s, limits) for s in suite])):
                results.append(m); series.update({sc.name: keep} if keep else {})
                _report(sc, m)
    else:
        _worker_init(policy_path, args.actuator_model)
        for sc in suite:
            m, keep = _run_one((sc, limits))
            results.append(m); series.update({sc.name: keep} if keep else {})
            _report(sc, m)
    S = score(results, limits, weights, cot_mode=args.cot, min_progress=args.min_progress)
    infer = float(np.median([r["infer_ms"] for r in results if np.isfinite(r.get("infer_ms", np.nan))] or [np.nan]))
    meta = {"policy": policy_path if tmp is None else args.submission, "policy_params": params,
            "policy_params_text": _fmt_params(params),
            "infer_ms": infer, "wall_s": round(time.time() - t0, 1), "quick": args.quick, "mc": args.mc,
            "fall_rule": f"|roll| or |pitch| >= {FALL_TILT_DEG:g} deg, or trunk-ground contact",
            "cot_mode": args.cot, "min_progress": args.min_progress,
            "partial": bool(args.only), "push": f"{PUSH_FORCE_N:g} N x {PUSH_DURATION_S:g} s"}
    write_reports(out, label, limits, S, results, series, meta)
    lb = S["leaderboard"]
    print(f"\n{label} | top speed {_fmt(lb['top_speed_mps'])} m/s | 100 m {_fmt(lb['dash_100m_s'], 1)} s | "
          f"stability {'PASS' if lb['stability_met'] else 'FAIL'} ({lb['gate_passed']}) | "
          f"sim score {_fmt(S['sim_score'], 1)}/100")
    for w in S["warnings"]:
        print(f"[WARN] {w}")
    print(f"[lb] wrote {out}/scorecard.md, results.json, scenarios.csv")
    if tmp is not None:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
