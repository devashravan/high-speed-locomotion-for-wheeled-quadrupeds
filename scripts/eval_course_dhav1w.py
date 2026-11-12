"""Evaluate one DHAV-1W (wheeled) policy on a CONTINUOUS obstacle course in MuJoCo.

Companion to ``eval_policy_dhav1w.py``. That script runs each terrain as its own
short scene; this one builds a single course (``_course_builder.py``) with every
section laid end to end -- start, uneven, random blocks, stairs up, deck + drop,
hurdles, a lateral push, a walled corridor with a 90 deg left turn, finish -- and
drives it from a standing start once per test speed. The transitions between
surfaces are graded as well as the surfaces.

Policy loading, the ``deploy.yaml`` contract, observations, the actuator model
and the control loop are ``eval_policy_dhav1w``'s (imported, or copied verbatim
in :func:`rollout_course`). What is new:

* the velocity command is set per policy tick: forward at the test speed, plus a
  yaw-rate command from a pure-pursuit "operator" that follows the course centre
  line (the policy stays blind; only the command knows the course);
* a lateral push (world-frame force on the base) when the robot enters the push
  section;
* per-section metrics: entry/exit time, mean speed, speed error, roll/pitch,
  slip, lateral deviation, wall contacts, where it fell, push recovery.

::

    python scripts/eval_course_dhav1w.py --policy runA/model_2999.pt
    python scripts/eval_course_dhav1w.py --policy runA/model_1700_jit.pt \\
        --speeds 0.5 1.0 1.5 --hard --viewer
    # 100 m flat dash (start section only, no push): top / steady speed, CoT, yaw
    python scripts/eval_course_dhav1w.py --policy runA/model_1700_jit.pt \\
        --dash 100 --speeds 3 4 5 6
    # step response: 0 -> 3 -> 5 -> 2 -> 5 m/s, 6 s each (rise, overshoot, settle)
    python scripts/eval_course_dhav1w.py --policy runA/model_1700_jit.pt \\
        --step-test 3,5,2,5 --step-hold 6
    # no stairs/drop, 15-20 cm blocks, 250 N x 0.1 s push, corridor at 0.7 m/s
    python scripts/eval_course_dhav1w.py --policy runA/model_1700_jit.pt \\
        --sections start uneven blocks hurdles push corridor finish \\
        --block-height 0.15 0.20 --push-force 250 --push-dur 0.1 --corridor-speed 0.7
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from dataclasses import fields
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

# --video-out renders offscreen; with no DISPLAY fall back to EGL (GPU) before
# importing mujoco, as sim2sim_mujoco_dhav1w.py does. An explicit MUJOCO_GL wins.
if "--video-out" in sys.argv and "MUJOCO_GL" not in os.environ and not os.environ.get("DISPLAY") \
        and sys.platform.startswith("linux"):
    os.environ["MUJOCO_GL"] = "egl"

import mujoco  # noqa: E402

import sim2sim_mujoco_dhav1w as drv  # noqa: E402
import _course_builder as course_builder  # noqa: E402
from _actuator import add_actuator_args  # noqa: E402
from _scene_load import load_model  # noqa: E402
from _contacts import ContactProbe  # noqa: E402
from eval_policy_dhav1w import (  # noqa: E402
    HEIGHT_MIN, LEG_COLS, NUM_JOINTS, WHEEL_COLS, ModelIndex, PolicyRuntime,
    _safe, _setup_viewer_cam, build_runtime, index_model,
)

FALL_TILT_GZ = -0.5      # projected-gravity z above this = tilted > 60 deg
FALL_MIN_CLEARANCE = 0.12  # base this close to the local floor = down
STUCK_S = 6.0            # no progress along the course for this long = stuck


# --------------------------------------------------------------------------- #
# Course geometry helpers.
# --------------------------------------------------------------------------- #
class Path2D:
    """Arc-length parameterised polyline (the course centre line)."""

    def __init__(self, pts: np.ndarray):
        self.p = np.asarray(pts, dtype=np.float64)
        seg = np.diff(self.p, axis=0)
        self.seg_len = np.hypot(seg[:, 0], seg[:, 1])
        self.seg_dir = seg / self.seg_len[:, None]
        self.s0 = np.concatenate([[0.0], np.cumsum(self.seg_len)])[:-1]
        self.length = float(self.seg_len.sum())

    def project(self, xy) -> tuple[float, float]:
        """Arc length of the closest centre-line point, and signed lateral offset (+left)."""
        best = (np.inf, 0.0, 0.0)
        for i in range(len(self.seg_len)):
            d = np.asarray(xy) - self.p[i]
            t = float(np.clip(d @ self.seg_dir[i], 0.0, self.seg_len[i]))
            foot = self.p[i] + t * self.seg_dir[i]
            r = np.asarray(xy) - foot
            dist = float(np.hypot(*r))
            if dist < best[0]:
                lat = float(self.seg_dir[i][0] * r[1] - self.seg_dir[i][1] * r[0])
                best = (dist, self.s0[i] + t, lat)
        return best[1], best[2]

    def point(self, s: float) -> np.ndarray:
        s = float(np.clip(s, 0.0, self.length))
        i = int(np.searchsorted(self.s0, s, side="right") - 1)
        i = min(max(i, 0), len(self.seg_len) - 1)
        return self.p[i] + (s - self.s0[i]) * self.seg_dir[i]


def section_at(sections, s: float) -> str:
    for name, a, b in sections:
        if a <= s < b:
            return name
    return sections[-1][0] if s >= sections[-1][2] else sections[0][0]


def _clearance(model, data, base_id, geomgroup, geomid) -> float:
    """Base height above the terrain directly below it (inf if no terrain hit)."""
    pnt = data.xpos[base_id].astype(np.float64).copy()
    d = mujoco.mj_ray(model, data, pnt, np.array([0.0, 0.0, -1.0]), geomgroup, 1, -1, geomid)
    return float(d) if d >= 0 else float("inf")


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# --------------------------------------------------------------------------- #
# Rollout: one policy, one test speed, the whole course.
# --------------------------------------------------------------------------- #
def rollout_course(model, data, rt: PolicyRuntime, idx: ModelIndex, course, path: Path2D,
                   speed: float, max_duration: float, steer_gain: float, wz_max: float,
                   lookahead: float, push_force: float, push_dur: float,
                   corridor_speed: float | None = None, viewer=None,
                   probe: ContactProbe | None = None, recorder=None,
                   speed_schedule: list[tuple[float, float]] | None = None) -> dict:
    """Drive the course once. The control loop is ``eval_policy_dhav1w.rollout``'s
    verbatim; the command is recomputed every policy tick and a push is applied
    on entering the push section."""
    import torch

    sim_dt = model.opt.timestep
    decimation = max(1, int(round(rt.policy_dt / sim_dt)))
    max_steps = int(max_duration / sim_dt)
    pos_mask = np.array([k == "position" for k in rt.per_joint_kind], dtype=bool)
    qpos_idx_arr = np.asarray(idx.qpos_idx, dtype=int)
    dof_idx_arr = np.asarray(idx.dof_idx, dtype=int)
    pose_cmd = rt.cmd_pose
    wall_ids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in course.wall_geoms}
    wall_ids.discard(-1)
    # Fall check measures the real floor under the base: a ray straight down that
    # only sees geom group 0 (terrain; the robot is groups 2/3). A course-position
    # lookup misreads a robot standing BESIDE the deck as fallen.
    ray_grp = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
    ray_gid = np.array([-1], dtype=np.int32)

    mujoco.mj_resetData(model, data)
    data.qpos[idx.floating_base_qadr + 2] = rt.spawn_z
    qadr = idx.floating_base_qadr
    data.qpos[qadr + 3:qadr + 7] = (1.0, 0.0, 0.0, 0.0)
    for i in range(NUM_JOINTS):
        data.qpos[idx.qpos_idx[i]] = rt.default_joint_pos[i]
    mujoco.mj_forward(model, data)

    obs_history = np.zeros(rt.num_obs_history, dtype=np.float32)
    history_primed = False
    last_action = np.zeros(NUM_JOINTS, dtype=np.float32)
    targets = rt.default_joint_pos.copy()
    for i in range(NUM_JOINTS):
        if rt.per_joint_kind[i] == "velocity":
            targets[i] = 0.0
    ctrl_targets = targets
    cmd_vel = np.zeros(3, dtype=np.float32)

    log = {k: [] for k in ("t", "s", "lat", "px", "py", "pz", "vx", "vy", "wz", "cmd_vx", "cmd_wz",
                           "roll", "pitch", "wheel_slip", "power", "wall_contact", "pushing")}
    sec_names = [n for n, _, _ in course.sections]
    log["section"] = []
    push_t0 = None
    end_reason = "timeout"
    best_s, best_s_t = 0.0, 0.0

    wall_start = time.perf_counter()
    sim_anchor = data.time
    step = 0
    while step < max_steps:
        if step % decimation == 0:
            jpos = np.array([data.qpos[idx.qpos_idx[i]] for i in range(NUM_JOINTS)], dtype=np.float32)
            jvel = np.array([data.qvel[idx.dof_idx[i]] for i in range(NUM_JOINTS)], dtype=np.float32)
            rot = drv._rot_from_quat(data.xquat[idx.base_id])
            proj_grav = (rot.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)
            ang_vel = (rot.T @ data.cvel[idx.base_id][:3]).astype(np.float32)
            lin_vel = drv.root_link_lin_vel_b(data, idx.base_id, rot)

            # ---- course position, termination checks, operator command ----
            bxy = data.xpos[idx.base_id][:2].copy()
            s, lat = path.project(bxy)
            sec = section_at(course.sections, s)
            if s > best_s + 0.05:
                best_s, best_s_t = s, float(data.time)
            if s >= path.length - 0.3:
                end_reason = "finished"
                break
            clearance = _clearance(model, data, idx.base_id, ray_grp, ray_gid)
            if proj_grav[2] > FALL_TILT_GZ or clearance < FALL_MIN_CLEARANCE:
                end_reason = f"fell@{sec}"
                break
            if float(data.time) - best_s_t > STUCK_S:
                end_reason = f"stuck@{sec}"
                break
            yaw = float(np.arctan2(rot[1, 0], rot[0, 0]))
            tgt = path.point(s + lookahead)
            heading_err = _wrap(float(np.arctan2(tgt[1] - bxy[1], tgt[0] - bxy[0])) - yaw)
            v_cmd = corridor_speed if (corridor_speed is not None and sec == "corridor") else speed
            if speed_schedule is not None:  # (t_start, v) steps, time from the run start
                t_run = float(data.time) - sim_anchor
                v_cmd = next(v for t0, v in reversed(speed_schedule) if t_run >= t0)
            cmd_vel = np.array([v_cmd, 0.0, np.clip(steer_gain * heading_err, -wz_max, wz_max)],
                               dtype=np.float32)
            if course.push_s is not None and push_t0 is None and s >= course.push_s:
                push_t0 = float(data.time)
            pushing = push_t0 is not None and float(data.time) - push_t0 < push_dur
            # Left of the travel direction (world frame), same convention as --push-dir.
            tdir = path.point(s + 0.5) - path.point(s)
            tdir = tdir / max(np.hypot(*tdir), 1e-9)
            data.xfrc_applied[idx.base_id, :3] = (
                (-tdir[1] * push_force, tdir[0] * push_force, 0.0) if pushing else (0.0, 0.0, 0.0))

            # ---- observation -> policy -> targets: eval_policy_dhav1w.rollout verbatim ----
            joint_pos_rel = jpos - rt.default_joint_pos
            for j in WHEEL_COLS:
                joint_pos_rel[j] = 0.0
            jvel_for_obs = jvel[rt.legacy_jvel_perm] if rt.legacy_jvel_perm is not None else jvel

            def _term(name: str, raw: np.ndarray, scale: float = 1.0) -> np.ndarray:
                clip = rt.term_clips.get(name)
                if clip is not None:
                    raw = np.clip(raw, clip[0], clip[1])
                return raw * scale

            parts = [
                _term("velocity_commands", cmd_vel),
                _term("base_ang_vel", ang_vel, rt.ang_vel_scale),
                _term("projected_gravity", proj_grav),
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
                    current_obs, obs_history[: rt.num_obs_history - rt.num_one_step_obs],
                ])
            history_primed = True
            if not rt.is_v2:
                obs_history = np.clip(obs_history, -100.0, 100.0)
            obs_history = obs_history.astype(np.float32)
            net_in = drv._policy_input(
                obs_history, rt.history_layout, rt.num_one_step_obs, rt.has_pose_cmd)
            with torch.no_grad():
                obs_t = torch.from_numpy(net_in).unsqueeze(0)
                a = rt.policy.act_inference(obs_t) if rt.kind == "mlp" else rt.policy(obs_t)
                actions = a.squeeze(0).cpu().numpy().astype(np.float32)
            if not np.all(np.isfinite(actions)):
                actions = np.zeros(NUM_JOINTS, dtype=np.float32)
            if rt.raw_action_clip is not None:
                actions = np.clip(actions, -rt.raw_action_clip, rt.raw_action_clip)
            last_action = actions.copy()
            for a_i in range(NUM_JOINTS):
                j = int(rt.action_to_joint[a_i])
                if rt.per_joint_kind[j] == "position":
                    raw_t = float(rt.default_joint_pos[j]) + float(actions[a_i]) * float(rt.per_joint_scale[j])
                else:
                    raw_t = float(actions[a_i]) * float(rt.per_joint_scale[j])
                targets[j] = float(np.clip(raw_t, rt.target_lo[j], rt.target_hi[j]))
            ctrl_targets = targets
            tau = rt.actuator.clip(np.where(pos_mask, rt.kp * (targets - jpos) + rt.kd * (-jvel),
                                            rt.kd * (targets - jvel)), jvel)[0]

            wall_hit = 0
            if wall_ids:
                for c in data.contact[: data.ncon]:
                    if c.geom1 in wall_ids or c.geom2 in wall_ids:
                        wall_hit = 1
                        break
            log["t"].append(float(data.time)); log["s"].append(s); log["lat"].append(lat)
            log["px"].append(float(bxy[0])); log["py"].append(float(bxy[1]))
            log["pz"].append(float(data.xpos[idx.base_id][2]))
            log["vx"].append(float(lin_vel[0])); log["vy"].append(float(lin_vel[1]))
            log["wz"].append(float(ang_vel[2]))
            log["cmd_vx"].append(float(cmd_vel[0])); log["cmd_wz"].append(float(cmd_vel[2]))
            log["roll"].append(float(np.arctan2(rot[2, 1], rot[2, 2])))
            log["pitch"].append(float(np.arcsin(np.clip(-rot[2, 0], -1.0, 1.0))))
            log["wheel_slip"].append(float(np.mean(np.abs(jvel[WHEEL_COLS] * idx.wheel_radius - lin_vel[0]))))
            log["power"].append(float(np.sum(np.abs(tau * jvel))))
            log["wall_contact"].append(wall_hit)
            log["pushing"].append(int(pushing))
            log["section"].append(sec_names.index(sec))

        q_step = data.qpos[qpos_idx_arr]
        dq_step = data.qvel[dof_idx_arr]
        tau_step_des = np.where(
            pos_mask,
            rt.kp * (ctrl_targets - q_step) + rt.kd * (-dq_step),
            rt.kd * (ctrl_targets - dq_step),
        )
        tau_step = rt.actuator.clip(tau_step_des, dq_step)[0]
        for i in range(NUM_JOINTS):
            if idx.act_idx[i] >= 0 and np.isfinite(tau_step[i]):
                data.ctrl[idx.act_idx[i]] = tau_step[i]
        mujoco.mj_step(model, data)

        if step % decimation == 0:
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

    data.xfrc_applied[idx.base_id, :] = 0.0
    out = {k: np.asarray(v, dtype=np.float64) for k, v in log.items()}
    out["end_reason"] = end_reason
    out["push_t0"] = push_t0
    return out


# --------------------------------------------------------------------------- #
# Reduction.
# --------------------------------------------------------------------------- #
def _top_speed(t, v, win: float = 1.0) -> float:
    """Highest mean of ``v`` over any ``win``-second window."""
    if len(t) < 3:
        return float("nan")
    n = max(1, int(round(win / (t[1] - t[0]))))
    if len(v) < n:
        return float(np.mean(v))
    return float(np.convolve(v, np.ones(n) / n, mode="valid").max())


def _yaw_rms(log, m=slice(None)) -> float:
    """RMS of the yaw-rate tracking error (measured wz - operator cmd_wz)."""
    return float(np.sqrt(np.mean((log["wz"][m] - log["cmd_wz"][m]) ** 2)))


def step_response(log: dict, schedule: list[tuple[float, float]], tol_frac: float = 0.1,
                  tol_abs: float = 0.2, settle_hold: float = 1.0) -> list[dict]:
    """Per command step of ``schedule`` ((t_start, v) from the run start, a
    standing start before the first): rise time to within
    ``max(tol_frac |v|, tol_abs)`` of the new command, mean acceleration over
    it, overshoot past the command, settling time (inside the band for
    ``settle_hold`` s without leaving), steady error (last 1 s of the step)."""
    t = log["t"] - log["t"][0]
    vx = log["vx"]
    rows, v_prev = [], 0.0
    for k, (t0, v1) in enumerate(schedule):
        t1 = schedule[k + 1][0] if k + 1 < len(schedule) else float(t[-1]) if len(t) else t0
        m = (t >= t0) & (t < t1)
        row = {"step": k, "from": v_prev, "to": v1, "t_start": t0}
        if m.sum() > 2:
            tt, vv = t[m] - t0, vx[m]
            tol = max(tol_frac * abs(v1), tol_abs)
            inside = np.abs(vv - v1) <= tol
            rise = float(tt[np.argmax(inside)]) if inside.any() else float("nan")
            # Settling: from here to the end of the step the speed stays in the
            # band, and that stretch is at least settle_hold long.
            outside = np.nonzero(~inside)[0]
            i = int(outside[-1]) + 1 if outside.size else 0
            settle = float(tt[i]) if i < len(tt) and tt[-1] - tt[i] >= settle_hold else float("nan")
            last = tt >= tt[-1] - 1.0
            sgn = np.sign(v1 - v_prev) or 1.0
            row.update({
                "rise_s": rise,
                "accel_mps2": abs(v1 - v_prev) / rise if rise and np.isfinite(rise) and rise > 0 else float("nan"),
                "overshoot_mps": float(max(0.0, np.max(sgn * (vv - v1)))),
                "settle_s": settle,
                "steady_err_mps": float(np.mean(np.abs(vv[last] - v1))),
                "reached": bool(inside.any()),
            })
        rows.append(row)
        v_prev = v1
    return rows


def summarize_course(log: dict, course, speed: float, mass: float, push_dur: float):
    t, s = log["t"], log["s"]
    names = [n for n, _, _ in course.sections]
    reached = float(s.max()) if len(s) else 0.0
    run = {
        "speed_cmd": speed,
        "result": log["end_reason"],
        "finished": log["end_reason"] == "finished",
        "course_time_s": float(t[-1] - t[0]) if len(t) else float("nan"),
        "distance_m": reached,
        "course_len_m": course.length if hasattr(course, "length") else float("nan"),
        "wall_contact_s": float(np.sum(log["wall_contact"]) * (t[1] - t[0])) if len(t) > 1 else 0.0,
        "lat_dev_rms_m": float(np.sqrt(np.mean(log["lat"] ** 2))) if len(t) else float("nan"),
        "cot": float(np.mean(log["power"]) / (mass * 9.81 * max(np.mean(np.abs(log["vx"])), 1e-3)))
        if len(t) else float("nan"),
        "top_speed_1s": _top_speed(t, log["vx"]),
        "yaw_err_rms": _yaw_rms(log) if len(t) else float("nan"),
        "roll_max_deg": float(np.degrees(np.max(np.abs(log["roll"])))) if len(t) else float("nan"),
        "pitch_max_deg": float(np.degrees(np.max(np.abs(log["pitch"])))) if len(t) else float("nan"),
    }
    # Second half of the course: speed and CoT once the start-up acceleration is over.
    half = s >= 0.5 * run["course_len_m"]
    if half.any():
        run["steady_vx_2nd_half"] = float(np.mean(log["vx"][half]))
        run["cot_2nd_half"] = float(np.mean(log["power"][half])
                                    / (mass * 9.81 * max(np.mean(np.abs(log["vx"][half])), 1e-3)))
    segs = []
    for k, (name, a, b) in enumerate(course.sections):
        m = log["section"] == k
        row = {"speed_cmd": speed, "section": name, "s_start": a, "s_end": b,
               "entered": bool(m.any()), "completed": bool(reached >= b - 0.3)}
        if m.any():
            tt = t[m]
            row.update({
                "t_in": float(tt[0]), "t_out": float(tt[-1]), "time_s": float(tt[-1] - tt[0]),
                "progress_speed": float((s[m][-1] - s[m][0]) / max(tt[-1] - tt[0], 1e-6)),
                "vx_mean": float(np.mean(log["vx"][m])),
                "vx_err_rms": float(np.sqrt(np.mean((log["vx"][m] - log["cmd_vx"][m]) ** 2))),
                "top_speed_1s": _top_speed(tt, log["vx"][m]),
                "yaw_err_rms": _yaw_rms(log, m),
                "roll_max_deg": float(np.degrees(np.max(np.abs(log["roll"][m])))),
                "pitch_max_deg": float(np.degrees(np.max(np.abs(log["pitch"][m])))),
                "lat_dev_max_m": float(np.max(np.abs(log["lat"][m]))),
                "wheel_slip_mean": float(np.mean(log["wheel_slip"][m])),
                "wall_contact_ticks": int(np.sum(log["wall_contact"][m])),
                # Base outside the obstacle strip: the section was (partly) driven
                # AROUND, not over. The corridor's walls make this 0 there.
                "off_track_frac": float(np.mean(np.abs(log["lat"][m]) > course.track_half_width)),
                "fell_here": log["end_reason"] in (f"fell@{name}",),
                "stuck_here": log["end_reason"] in (f"stuck@{name}",),
            })
        segs.append(row)
    # Push recovery: peak lateral excursion after the push, time back within 0.1 m/s lateral speed.
    if log.get("push_t0") is not None:
        t0 = log["push_t0"]
        after = t >= t0
        if after.any():
            lat0 = float(log["lat"][after][0])
            run["push_peak_lat_m"] = float(np.max(np.abs(log["lat"][after] - lat0)))
            settled = after & (t > t0 + push_dur) & (np.abs(log["vy"]) < 0.1)
            run["push_recover_s"] = float(t[settled][0] - t0) if settled.any() else float("nan")
    for n in names:
        run[f"reached_{n}"] = any(r["section"] == n and r["entered"] for r in segs)
    run["bypassed"] = " ".join(r["section"] for r in segs if r.get("off_track_frac", 0.0) > 0.2)
    return run, segs


# --------------------------------------------------------------------------- #
# Output.
# --------------------------------------------------------------------------- #
def _write_csv(rows, path):
    if not rows:
        return
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def make_figures(logs, course, title, outdir: Path):
    import matplotlib.pyplot as plt

    cmap = plt.get_cmap("viridis")
    colors = {v: cmap(i / max(len(logs) - 1, 1)) for i, v in enumerate(sorted(logs))}

    # 1) Top-down map with every speed's path.
    fig, ax = plt.subplots(figsize=(10, 7))
    cl = course.centerline
    ax.plot(cl[:, 0], cl[:, 1], "k--", lw=0.8, label="centre line")
    for name, a, b in course.sections:
        p = Path2D(cl).point((a + b) / 2)
        ax.annotate(name, p, fontsize=8, ha="center", va="bottom", color="0.3")
    for v, lg in sorted(logs.items()):
        ax.plot(lg["px"], lg["py"], color=colors[v], lw=1.5, label=f"{v:g} m/s ({lg['end_reason']})")
        ax.plot(lg["px"][-1:], lg["py"][-1:], "x", color=colors[v], ms=9)
    ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_title(f"{title}: course paths")
    fig.tight_layout(); fig.savefig(outdir / "course_map.png", dpi=120); plt.close(fig)

    # 2) Speed, lateral deviation, roll/pitch vs distance along the course.
    fig, axs = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    for i, (name, a, b) in enumerate(course.sections):
        for ax in axs:
            ax.axvspan(a, b, color="0.92" if i % 2 else "0.97", lw=0)
        axs[0].text((a + b) / 2, 1.0, name, transform=axs[0].get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=8)
    for v, lg in sorted(logs.items()):
        axs[0].plot(lg["s"], lg["vx"], color=colors[v], lw=1, label=f"{v:g} m/s")
        axs[0].axhline(v, color=colors[v], ls=":", lw=0.8)
        axs[1].plot(lg["s"], lg["lat"], color=colors[v], lw=1)
        axs[2].plot(lg["s"], np.degrees(lg["roll"]), color=colors[v], lw=1)
        axs[2].plot(lg["s"], np.degrees(lg["pitch"]), color=colors[v], lw=1, ls="--")
    axs[0].set_ylabel("vx [m/s]"); axs[0].legend(fontsize=8, ncol=4)
    axs[1].set_ylabel("lateral dev [m]")
    axs[2].set_ylabel("roll (—) / pitch (--) [deg]"); axs[2].set_xlabel("distance along course [m]")
    for ax in axs:
        ax.grid(alpha=0.3)
    fig.suptitle(title); fig.tight_layout()
    fig.savefig(outdir / "course_profile.png", dpi=120); plt.close(fig)


def _make_recorder(model, base_id, width, height, writer):
    """Render one frame per policy tick straight into ``writer`` (no frame buffer:
    a 2-minute run is ~6000 frames, gigabytes if held in memory)."""
    renderer = mujoco.Renderer(model, height=height, width=width)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = base_id
    cam.distance, cam.elevation, cam.azimuth = 3.0, -20.0, 135.0

    def rec(data):
        renderer.update_scene(data, camera=cam)
        writer.append_data(renderer.render())

    return rec


# --------------------------------------------------------------------------- #
# Main.
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", "-p", required=True, help="One .pt checkpoint.")
    ap.add_argument("--label", default=None, help="Display label (default: policy filename stem).")
    ap.add_argument("--speeds", type=float, nargs="+", default=[0.5, 1.0, 1.5, 2.0],
                    help="Forward test speeds [m/s]; one full course run each.")
    ap.add_argument("--hard", action="store_true",
                    help="Harder course: taller bumps, blocks, steps, hurdles; narrower corridor.")
    ap.add_argument("--sections", nargs="+", default=list(course_builder.SECTIONS),
                    choices=list(course_builder.SECTIONS), help="Sections to include, in course order.")
    ap.add_argument("--turn", choices=["l", "curve"], default="l", help="Corridor turn: sharp 90 deg or a quarter circle.")
    ap.add_argument("--seed", type=int, default=0, help="Seed for the random bumps and blocks.")
    ap.add_argument("--step-test", type=str, default=None, metavar="V1,V2,...",
                    help="Step response on a flat straight instead of the course: command V1, V2, ... "
                         "for --step-hold s each from a standing start; writes step_response.csv.")
    ap.add_argument("--step-hold", type=float, default=6.0, help="Seconds per --step-test command.")
    ap.add_argument("--dash", type=float, default=None, metavar="LEN",
                    help="Flat dash of LEN m instead of the course: start section only, no push "
                         "(same as --sections start --start-len LEN --push-force 0).")
    for f in fields(course_builder.CourseCfg):
        if f.name in ("sections", "turn", "seed"):
            continue
        flag = "--" + f.name.replace("_", "-")
        if isinstance(f.default, tuple):
            ap.add_argument(flag, type=float, nargs=2, default=None, metavar=("LO", "HI"))
        else:
            ap.add_argument(flag, type=type(f.default), default=None)
    ap.add_argument("--push-force", type=float, default=150.0, help="Lateral push [N] in the push section (0 disables).")
    ap.add_argument("--push-dur", type=float, default=0.2, help="Push duration [s].")
    ap.add_argument("--steer-gain", type=float, default=2.0, help="Operator yaw-rate gain on heading error.")
    ap.add_argument("--wz-max", type=float, default=1.0, help="Operator yaw-rate cap [rad/s] (trained range is +-1).")
    ap.add_argument("--lookahead", type=float, default=1.0, help="Operator pure-pursuit look-ahead [m].")
    ap.add_argument("--corridor-speed", type=float, default=None,
                    help="Command this speed inside the corridor (default: the test speed).")
    ap.add_argument("--max-duration", type=float, default=None,
                    help="Cap per run [s] (default: 2x the course time at that speed + 10 s).")
    ap.add_argument("--payload-kg", type=float, default=0.0)
    ap.add_argument("--payload-com-z", type=float, default=0.10)
    ap.add_argument("--deploy-cfg", type=str, default=None)
    ap.add_argument("--legacy", action="store_true")
    ap.add_argument("--cmd-pose", "--cmd_pose", type=float, nargs=3, default=None)
    ap.add_argument("--height-min", type=float, default=HEIGHT_MIN)
    ap.add_argument("--viewer", action="store_true", help="Watch live (needs a display).")
    ap.add_argument("--video-out", type=str, default=None,
                    help="Record mp4s here (one per speed, <dir>/course_<speed>.mp4). Works headless (EGL).")
    ap.add_argument("--video-width", type=int, default=960)
    ap.add_argument("--video-height", type=int, default=544)
    ap.add_argument("--out", type=str, default=None,
                    help="Output dir (default analysis/dhav1w_course/<run-dir-name>/<checkpoint>).")
    add_actuator_args(ap)
    args = ap.parse_args()

    label = args.label or Path(args.policy).stem
    if args.dash is not None:
        args.sections, args.start_len, args.push_force = ["start"], args.dash, 0.0
    schedule = None
    if args.step_test:
        steps = [float(v) for v in args.step_test.split(",") if v.strip()]
        schedule = [(k * args.step_hold, v) for k, v in enumerate(steps)]
        run_len = sum(abs(v) for v in steps) * args.step_hold + 30.0  # never finishes early
        args.sections, args.start_len, args.push_force = ["start"], run_len, 0.0
        args.speeds = [max(steps)]
        args.max_duration = len(steps) * args.step_hold
    cfg_kw = dict(course_builder.HARD) if args.hard else {}
    for f in fields(course_builder.CourseCfg):
        v = getattr(args, f.name, None)
        if v is not None and f.name not in ("sections",):
            cfg_kw[f.name] = tuple(v) if isinstance(f.default, tuple) else v
    cfg_kw["sections"] = tuple(args.sections)
    cfg = course_builder.CourseCfg(**cfg_kw)
    course = course_builder.build_course(cfg)
    if args.push_force <= 0:
        course.push_s = None  # no push event, no push metrics
    scene = course_builder.write_course(course)
    path = Path2D(course.centerline)
    print(f"[course] {scene}  length {path.length:.1f} m")
    for name, a, b in course.sections:
        print(f"[course]   {name:<9} s = {a:6.2f} .. {b:6.2f} m")

    if args.out:
        out = Path(args.out)
    else:
        run_name = _safe(Path(args.policy).resolve().parent.name) or _safe(Path(args.policy).stem)
        out = _SCRIPT_DIR.parent / "analysis" / "dhav1w_course" / run_name / (
            _safe(Path(args.policy).stem) + ("_hard" if args.hard else "")
            + (f"_dash{args.dash:g}" if args.dash is not None else "")
            + ("_step" if schedule is not None else ""))
    out.mkdir(parents=True, exist_ok=True)

    print(f"\n[course] loading policy from {args.policy}")
    rt = build_runtime(label, args.policy, args.deploy_cfg, args.legacy, args.cmd_pose,
                       height_min=args.height_min, actuator_args=args)
    if args.actuator_report:
        return
    model = load_model(str(scene), args.payload_kg, args.payload_com_z)
    data = mujoco.MjData(model)
    idx = index_model(model)
    probe = ContactProbe(model, drv.FOOT_GEOM_NAMES, None)

    viewer = None
    if args.viewer:
        from mujoco import viewer as _mjviewer
        viewer = _mjviewer.launch_passive(model, data)
        _setup_viewer_cam(viewer, model, idx.base_id)

    runs, segs, logs = [], [], {}
    try:
        for v in args.speeds:
            dur = args.max_duration or (2.0 * path.length / max(v, 0.1) + 10.0)
            writer = rec = None
            if args.video_out:
                import imageio.v2 as imageio
                vdir = Path(args.video_out); vdir.mkdir(parents=True, exist_ok=True)
                vpath = vdir / f"course_{v:g}.mp4"
                writer = imageio.get_writer(vpath, fps=int(round(1.0 / rt.policy_dt)))
                rec = _make_recorder(model, idx.base_id, args.video_width, args.video_height, writer)
            print(f"[course] speed {v:g} m/s (cap {dur:.0f} s) ...", flush=True)
            try:
                lg = rollout_course(model, data, rt, idx, course, path, v, dur, args.steer_gain,
                                    args.wz_max, args.lookahead, args.push_force, args.push_dur,
                                    corridor_speed=args.corridor_speed, viewer=viewer, probe=probe,
                                    recorder=rec, speed_schedule=schedule)
            finally:
                if writer is not None:
                    writer.close()
                    print(f"[course]   video {vpath}")
            run, seg = summarize_course(lg, course, v, idx.mass, args.push_dur)
            runs.append(run); segs += seg; logs[v] = lg
            print(f"[course]   -> {run['result']}: {run['distance_m']:.1f}/{path.length:.1f} m in "
                  f"{run['course_time_s']:.1f} s, wall contact {run['wall_contact_s']:.2f} s")
            if lg["end_reason"] == "viewer_closed":
                break
    finally:
        if viewer is not None:
            viewer.close()

    if schedule is not None and logs:
        rows = step_response(next(iter(logs.values())), schedule)
        _write_csv(rows, out / "step_response.csv")
        print("\n[course] step response")
        print(f"  {'from':>5} {'to':>5} {'rise s':>7} {'accel':>7} {'overshoot':>9} {'settle s':>9} {'steady err':>10}")
        for r in rows:
            print(f"  {r['from']:5.1f} {r['to']:5.1f} {r.get('rise_s', float('nan')):7.2f} "
                  f"{r.get('accel_mps2', float('nan')):7.2f} {r.get('overshoot_mps', float('nan')):9.2f} "
                  f"{r.get('settle_s', float('nan')):9.2f} {r.get('steady_err_mps', float('nan')):10.3f}")
        print(f"[course] wrote {out/'step_response.csv'}")
    _write_csv(runs, out / "course_runs.csv")
    _write_csv(segs, out / "course_segments.csv")
    print(f"\n[course] wrote {out/'course_runs.csv'} and {out/'course_segments.csv'}")
    try:
        make_figures(logs, course, f"{label}{' [hard]' if args.hard else ''}", out)
        print(f"[course] figures: {out/'course_map.png'}, {out/'course_profile.png'}")
    except Exception as e:  # noqa: BLE001
        import traceback
        print(f"[WARN] figure generation failed: {e}\n{traceback.format_exc()}")

    print("\n[course] summary")
    print(f"  {'speed':>5}  {'result':<18}{'dist':>7}{'time':>7}{'top1s':>7}{'steady':>7}"
          f"{'CoT':>7}{'yawRMS':>7}  sections reached")
    for r in runs:
        reached = [n for n in course_builder.SECTIONS if r.get(f"reached_{n}")]
        print(f"  {r['speed_cmd']:5.1f}  {r['result']:<18}{r['distance_m']:7.1f}{r['course_time_s']:7.1f}"
              f"{r['top_speed_1s']:7.2f}{r.get('steady_vx_2nd_half', float('nan')):7.2f}"
              f"{r['cot']:7.3f}{r['yaw_err_rms']:7.3f}  "
              f"{' > '.join(reached)}" + (f"   [bypassed: {r['bypassed']}]" if r["bypassed"] else ""))


if __name__ == "__main__":
    main()
