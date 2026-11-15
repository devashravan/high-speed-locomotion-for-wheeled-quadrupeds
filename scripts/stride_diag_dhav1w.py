"""Gait diagnostics for a running (stride) policy, in MuJoCo through the leaderboard harness.

    python scripts/stride_diag_dhav1w.py --policy logs/.../model_3500_jit.pt --label stride2_3500
    python scripts/stride_diag_dhav1w.py --policy ... --only dash yaw_v5 uneven

Rollouts run through ``leaderboard_eval_dhav1w.run`` unchanged (same loader,
observation builder, DC-motor clip, fall rule and RC driver). A physics-rate
hook on ``mujoco.mj_step`` records, per wheel, ground contact, normal force,
axle velocity in the base frame and wheel speed, so the gait can be taken
apart:

* slip, split into: stance longitudinal ``v_axle,fwd - omega_abs R`` (after the
  first ``--td-ms`` of a contact), the touchdown transient (the first
  ``--td-ms``), and sideways scrub ``|v_axle,lat|``. ``omega_abs`` is the
  wheel body's spin about its axle in the world: wheel joint speed + thigh
  rate + calf rate + base rotation (the wheel motor sits on the calf, so a leg
  sweeping back carries the wheel round with it). Up to 16 Nov this used the
  wheel JOINT speed, which reads a clean, skid-free leg sweep of ``w`` rad/s as
  ``0.086 w`` m/s of "skid"; that old number is kept as
  ``stance_long_slip_joint_signed``;
* stroke ``s = v_base,fwd - v_axle,fwd`` while in contact (the speed the legs
  add on top of the wheel);
* the stance speed budget (``stance_budget``, exact per sample):
  ``v_base = omega_joint R + (omega_abs - omega_joint) R + stroke + slip``
  (wheel motor, wheel carried by the leg, hub swept back, real slip), with the
  stance thigh / calf rates, the hip-to-axle and knee-to-axle heights, the
  wheel joint speed at touchdown and lift-off, and the axle's fore-aft offset
  from the hip at touchdown and lift-off;
* gait: per-wheel duty, flight share (no wheel down), stride frequency,
  diagonal-pair contact correlations;
* posture: mean roll / pitch, mean hip / thigh / calf offsets from the default
  pose per leg;
* launch: time and distance to reach 3, 4 and 5 m/s from standing;
* yaw steps at speed (``yaw_v<v>_w<w>``): tracked share left / right, speed
  kept in the turn, peak roll, falls;
* swing lift per wheel (peak wheel height in each airborne run over the higher
  of its lift-off and touchdown heights, so it reads the step, not the
  terrain) and sideways drift;
* contact gait from the physics-rate contacts (``_stability.contact_gait``):
  strides and bounces counted from the air runs themselves (a bounce = the
  wheel re-touching < 40 ms after lift-off), flight share, contact / air
  times, footfall order and a gait label. NOTE: the old FFT "stride_hz" picks
  the 2nd harmonic of a narrow, regular contact pulse train (32 ms contacts at
  4.5 Hz -> a 9 Hz peak), which read as a "bounce" that is not there; it is
  kept only as ``contact_fft_peak_hz`` next to the counted rates;
* joint stops: share of the window with a calf past its extension stop (rear
  and front), and how deep;
* a gait gate (``gait_gate`` in diag.json and diag.md, also printed) on the
  Sprint5 acceptance targets (``GATE``, override with ``--gate JSON``): no
  falls / self-contacts, diagonal contact correlation, no bounce, roll std and
  max tilt, no calf past its stop, rear stance skid, swing lift, |vy|. Pick
  checkpoints on it together with the leaderboard proxy, not on speed alone.
* every fall gets the proxy's forensic narrative (``_stability.fall_forensics``).

The uneven runs use the proxy's long rough strips (``rough:<h>:<len>``): the
old ``uneven:0.10`` field is only +-8 m, so a 5 m/s run left it after 1.6 s.
``--vmax`` defaults to the policy's ``deploy.yaml`` forward limit.

Writes ``analysis/stride_diag/<label>/diag.json`` and ``diag.md``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))

import mujoco  # noqa: E402

import leaderboard_eval_dhav1w as lb  # noqa: E402
import sim2sim_mujoco_dhav1w as drv  # noqa: E402
import _stability as stab  # noqa: E402

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

WHEELS = ("FL", "FR", "RL", "RR")
WHEEL_R = 0.086


# --------------------------------------------------------------------------- #
# Physics-rate recorder (wraps mujoco.mj_step inside the leaderboard module)  #
# --------------------------------------------------------------------------- #
class _Recorder:
    def __init__(self, every: int = 2):
        self.every = every
        self.model = None
        self.rows: list[np.ndarray] = []
        self.k = 0

    def _bind(self, model):
        self.model = model
        n = lambda t, s: mujoco.mj_name2id(model, t, s)  # noqa: E731
        self.base = n(mujoco.mjtObj.mjOBJ_BODY, "base")
        self.wheel_body = [n(mujoco.mjtObj.mjOBJ_BODY, f"{w}_wheel") for w in WHEELS]
        self.thigh_body = [n(mujoco.mjtObj.mjOBJ_BODY, f"{w}_thigh_link") for w in WHEELS]
        self.calf_body = [n(mujoco.mjtObj.mjOBJ_BODY, f"{w}_calf_link") for w in WHEELS]
        self.wheel_geom = [n(mujoco.mjtObj.mjOBJ_GEOM, g) for g in drv.FOOT_GEOM_NAMES]
        self.geom_to_wheel = {g: i for i, g in enumerate(self.wheel_geom)}
        self.wheel_dof = [int(model.jnt_dofadr[n(mujoco.mjtObj.mjOBJ_JOINT, f"{w}_wheel_joint")])
                          for w in WHEELS]
        self.leg_qadr = [int(model.jnt_qposadr[n(mujoco.mjtObj.mjOBJ_JOINT, j)])
                         for j in drv.POLICY_JOINT_NAMES if not j.endswith("_wheel_joint")]
        self.leg_dof = [int(model.jnt_dofadr[n(mujoco.mjtObj.mjOBJ_JOINT, j)])
                        for j in drv.POLICY_JOINT_NAMES if not j.endswith("_wheel_joint")]
        self.rows = []
        self.k = 0

    def __call__(self, model, data):
        if model is not self.model:
            self._bind(model)
        self.k += 1
        if self.k % self.every:
            return
        rot = drv._rot_from_quat(data.xquat[self.base])
        vb = drv.root_link_lin_vel_b(data, self.base, rot).astype(np.float64)
        con = np.zeros(4); fn = np.zeros(4)
        f6 = np.zeros(6)
        for c in range(data.ncon):
            ct = data.contact[c]
            for g, other in ((ct.geom1, ct.geom2), (ct.geom2, ct.geom1)):
                i = self.geom_to_wheel.get(int(g))
                if i is not None and model.geom_bodyid[other] == 0:
                    mujoco.mj_contactForce(model, data, c, f6)
                    con[i] = 1.0
                    fn[i] += abs(f6[0])
        vax = np.zeros((4, 3))
        om_abs = np.zeros(4)
        v6 = np.zeros(6)
        for i, b in enumerate(self.wheel_body):
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, b, v6, 0)
            vax[i] = rot.T @ v6[3:6]
            # spin of the wheel body about its own axle (body y), in the world
            om_abs[i] = float(v6[0:3] @ data.xmat[b].reshape(3, 3)[:, 1])
        om = data.qvel[self.wheel_dof]
        # axle relative to its thigh joint (hip pitch axis) and its knee: fore-aft
        # along the heading, and height (world z)
        fwd = np.array([rot[0, 0], rot[1, 0], 0.0])
        fwd /= max(float(np.linalg.norm(fwd)), 1e-9)
        d_hip = data.xpos[self.wheel_body] - data.xpos[self.thigh_body]
        d_knee = data.xpos[self.wheel_body] - data.xpos[self.calf_body]
        roll = math.atan2(rot[2, 1], rot[2, 2]); pitch = math.asin(-max(-1.0, min(1.0, rot[2, 0])))
        self.rows.append(np.concatenate((
            [data.time, vb[0], vb[1], roll, pitch, data.xpos[self.base][2]],
            con, fn, vax[:, 0], vax[:, 1], om,
            data.qpos[self.leg_qadr], np.abs(data.qvel[self.leg_dof]),
            data.xpos[self.wheel_body, 2],
            om_abs, data.qvel[self.leg_dof], d_hip @ fwd, -d_hip[:, 2], -d_knee[:, 2],
        )))

    def frame(self) -> dict:
        a = np.asarray(self.rows)
        k = 6
        out = {"t": a[:, 0], "vx": a[:, 1], "vy": a[:, 2], "roll": a[:, 3], "pitch": a[:, 4], "z": a[:, 5]}
        for name, w in (("con", 4), ("fn", 4), ("vfwd", 4), ("vlat", 4), ("omega", 4), ("q", 12), ("qd", 12),
                        ("wz", 4), ("omega_abs", 4), ("qds", 12), ("hip_x", 4), ("hip_h", 4), ("knee_h", 4)):
            out[name] = a[:, k:k + w]; k += w
        out["dt"] = float(np.median(np.diff(out["t"]))) if len(out["t"]) > 2 else 0.001
        return out


class _MujocoProxy:
    """``mujoco`` module stand-in whose ``mj_step`` also calls the recorder."""

    def __init__(self, rec: _Recorder):
        self._rec = rec

    def __getattr__(self, name):
        return getattr(mujoco, name)

    def mj_step(self, model, data, *a, **k):
        mujoco.mj_step(model, data, *a, **k)
        self._rec(model, data)


# --------------------------------------------------------------------------- #
# Analysis                                                                    #
# --------------------------------------------------------------------------- #
def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.concatenate(([0], mask.astype(int), [0])))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def gait_stats(F: dict, win: np.ndarray, default_q: np.ndarray, td_ms: float,
               jr_leg: np.ndarray | None = None) -> dict:
    dt = F["dt"]; n_td = max(1, int(round(td_ms * 1e-3 / dt)))
    con = F["con"] > 0.5
    S: dict = {"window_s": float(win.sum() * dt)}
    if win.sum() < 10:
        return S
    S["vx_mean"] = float(F["vx"][win].mean())
    S["vx_p05_p95"] = [float(np.percentile(F["vx"][win], 5)), float(np.percentile(F["vx"][win], 95))]
    S["roll_mean_deg"] = float(np.degrees(F["roll"][win].mean()))
    S["roll_std_deg"] = float(np.degrees(F["roll"][win].std()))
    S["pitch_mean_deg"] = float(np.degrees(F["pitch"][win].mean()))
    S["height_mean_m"] = float(F["z"][win].mean())
    nd = con[win].sum(1)
    S["wheels_down_share"] = {str(k): float((nd == k).mean()) for k in range(5)}
    S["duty"] = {w: float(con[win, i].mean()) for i, w in enumerate(WHEELS)}
    c = con[win].astype(float)
    def corr(i, j):
        if c[:, i].std() < 1e-6 or c[:, j].std() < 1e-6:
            return float("nan")
        return float(np.corrcoef(c[:, i], c[:, j])[0, 1])
    S["contact_corr"] = {"FL-RR": corr(0, 3), "FR-RL": corr(1, 2), "FL-FR": corr(0, 1), "RL-RR": corr(2, 3),
                         "FL-RL": corr(0, 2), "FR-RR": corr(1, 3)}
    x = c[:, 0] - c[:, 0].mean()
    if len(x) > 64:
        # FFT peak of the FL contact signal: for narrow regular contacts the 2nd
        # harmonic can win (9 Hz for 4.5 Hz strides). Kept for reference only;
        # the stride / bounce rates below are counted from the air runs.
        f = np.fft.rfftfreq(len(x), dt); P = np.abs(np.fft.rfft(x)) ** 2
        band = (f > 0.5) & (f < 10)
        S["contact_fft_peak_hz"] = float(f[band][np.argmax(P[band])]) if band.any() else float("nan")
    cg = stab.contact_gait(con[win], dt)
    S["contact_gait"] = cg
    S["stride_hz"] = cg.get("strides_per_s")
    S["bounce_share"] = cg.get("bounce_share")
    S["diag_corr"] = cg.get("diag_corr")
    S["flight_share"] = cg.get("flight_share")
    S["gait"] = cg.get("gait")
    # slip decomposition, per wheel
    vb = F["vx"]
    per = {}
    for i, w in enumerate(WHEELS):
        rim_joint = F["omega"][:, i] * WHEEL_R                       # the wheel motor's part
        carry = (F["omega_abs"][:, i] - F["omega"][:, i]) * WHEEL_R  # the wheel carried round by the leg
        long_slip = F["vfwd"][:, i] - F["omega_abs"][:, i] * WHEEL_R  # real slip (absolute wheel spin)
        joint_slip = F["vfwd"][:, i] - rim_joint                     # the pre-16-Nov "slip"
        thigh_rate = F["qds"][:, 3 * i + 1]; knee_rate = F["qds"][:, 3 * i + 2]
        td_mask = np.zeros(len(vb), dtype=bool); td_first = []
        td_idx = []; lo_idx = []
        for a, b in _runs(con[:, i]):
            if not win[a]:
                continue
            td_mask[a:min(b, a + n_td)] = True
            td_first.append(abs(long_slip[a]))
            td_idx.append(a); lo_idx.append(b - 1)
        stance = con[:, i] & win & ~td_mask
        td = con[:, i] & win & td_mask
        stroke = vb - F["vfwd"][:, i]
        per[w] = {
            "stance_long_slip_mean": float(np.abs(long_slip[stance]).mean()) if stance.any() else float("nan"),
            "stance_long_slip_signed": float(long_slip[stance].mean()) if stance.any() else float("nan"),
            "touchdown_slip_mean": float(np.abs(long_slip[td]).mean()) if td.any() else float("nan"),
            "touchdown_slip_first": float(np.mean(td_first)) if td_first else float("nan"),
            "touchdown_slip_first_p90": float(np.percentile(td_first, 90)) if td_first else float("nan"),
            "lateral_scrub_mean": float(np.abs(F["vlat"][con[:, i] & win, i]).mean()) if (con[:, i] & win).any() else float("nan"),
            "stroke_stance_mean": float(stroke[stance].mean()) if stance.any() else float("nan"),
            "rim_speed_stance": float(rim_joint[stance].mean()) if stance.any() else float("nan"),
            "carry_stance": float(carry[stance].mean()) if stance.any() else float("nan"),
            "stance_long_slip_joint_signed": float(joint_slip[stance].mean()) if stance.any() else float("nan"),
            "thigh_rate_stance": float(thigh_rate[stance].mean()) if stance.any() else float("nan"),
            "knee_rate_stance": float(knee_rate[stance].mean()) if stance.any() else float("nan"),
            "hip_axle_h_stance": float(F["hip_h"][stance, i].mean()) if stance.any() else float("nan"),
            "knee_axle_h_stance": float(F["knee_h"][stance, i].mean()) if stance.any() else float("nan"),
            "thigh_term_stance": float(((F["hip_h"][stance, i] + WHEEL_R) * thigh_rate[stance]).mean())
            if stance.any() else float("nan"),
            "knee_term_stance": float(((F["knee_h"][stance, i] + WHEEL_R) * knee_rate[stance]).mean())
            if stance.any() else float("nan"),
            "vx_stance": float(vb[stance].mean()) if stance.any() else float("nan"),
            "wheel_joint_speed_td": float(F["omega"][td_idx, i].mean()) if td_idx else float("nan"),
            "wheel_joint_speed_lo": float(F["omega"][lo_idx, i].mean()) if lo_idx else float("nan"),
            "hip_x_td": float(F["hip_x"][td_idx, i].mean()) if td_idx else float("nan"),
            "hip_x_lo": float(F["hip_x"][lo_idx, i].mean()) if lo_idx else float("nan"),
            "fn_stance_mean": float(F["fn"][stance, i].mean()) if stance.any() else float("nan"),
            "touchdowns": len(td_first),
            # what the course eval calls wheel_slip: |v_fwd - wR| + |v_lat| over contact samples
            "slip_full_mean": float(np.hypot(long_slip, F["vlat"][:, i])[con[:, i] & win].mean())
            if (con[:, i] & win).any() else float("nan"),
        }
    S["wheels"] = per
    # stance speed budget, mean over the four wheels (exact per sample):
    # vx = rim_joint + carry + stroke + slip
    avg = lambda k: float(np.nanmean([per[w][k] for w in WHEELS]))  # noqa: E731
    S["stance_budget"] = {
        "vx": avg("vx_stance"), "rim_joint": avg("rim_speed_stance"), "carry": avg("carry_stance"),
        "stroke": avg("stroke_stance_mean"), "slip": avg("stance_long_slip_signed"),
        "old_joint_slip": avg("stance_long_slip_joint_signed"),
        "thigh_rate": avg("thigh_rate_stance"), "knee_rate": avg("knee_rate_stance"),
        "hip_axle_h": avg("hip_axle_h_stance"), "knee_axle_h": avg("knee_axle_h_stance"),
        "thigh_term": avg("thigh_term_stance"), "knee_term": avg("knee_term_stance"),
        "wheel_joint_speed_td": avg("wheel_joint_speed_td"), "wheel_joint_speed_lo": avg("wheel_joint_speed_lo"),
        "hip_x_td": avg("hip_x_td"), "hip_x_lo": avg("hip_x_lo"), "fn": avg("fn_stance_mean"),
    }
    S["slip_full_sum"] = float(np.nansum([per[w]["slip_full_mean"] * S["duty"][w] for w in WHEELS]))
    # posture: mean leg offsets (hip, thigh, calf) per leg
    dq = F["q"][win].mean(0) - default_q
    S["leg_offset_rad"] = {w: [round(float(v), 3) for v in dq[3 * i:3 * i + 3]] for i, w in enumerate(WHEELS)}
    vnl = np.array([19.03, 19.03, 9.52] * 4)
    u = F["qd"][win] / vnl
    S["calf_speed_p95_frac"] = float(np.percentile(u[:, [2, 5, 8, 11]], 95))
    S["calf_above_0p8_share"] = float((u[:, [2, 5, 8, 11]] > 0.8).mean())
    S["thigh_speed_p95_frac"] = float(np.percentile(u[:, [1, 4, 7, 10]], 95))
    S["vy_mean"] = float(F["vy"][win].mean())
    S["swing_lift"] = swing_lift_stats(F, win)
    S["roll_max_deg_window"] = float(np.degrees(np.abs(F["roll"][win]).max()))
    S["pitch_max_deg_window"] = float(np.degrees(np.abs(F["pitch"][win]).max()))
    if jr_leg is not None:
        q = F["q"][win]
        for nm, cols in (("rear", [8, 11]), ("front", [2, 5])):
            over = q[:, cols] - jr_leg[cols, 1]          # > 0: calf past its extension (upper) stop
            S[f"{nm}_calf_past_stop_share"] = float((over > 0).any(1).mean())
            S[f"{nm}_calf_past_stop_depth_rad"] = float(max(0.0, over.max()))
    rear = [S["wheels"][w]["stance_long_slip_mean"] for w in ("RL", "RR")]
    S["rear_stance_skid"] = float(np.nanmean(rear)) if np.isfinite(rear).any() else float("nan")
    return S


def swing_lift_stats(F: dict, win: np.ndarray, min_air_s: float = 0.04) -> dict:
    """Per wheel: peak wheel-centre height in each airborne run inside ``win``,
    over the higher of its lift-off and touchdown heights [m] (terrain-agnostic
    step height). Runs shorter than ``min_air_s`` are contact flicker, not
    swings (same rule as ``rewards.swing_peak_state``)."""
    n_min = max(1, int(round(min_air_s / F["dt"])))
    con = F["con"] > 0.5
    out: dict = {}
    allv: list[float] = []
    for i, w in enumerate(WHEELS):
        lifts = []
        for a, b in _runs(~con[:, i]):
            if a == 0 or b >= len(win) or not win[a] or not win[b - 1] or b - a < n_min:
                continue
            ref = max(F["wz"][a - 1, i], F["wz"][b, i])
            lifts.append(float(F["wz"][a:b, i].max() - ref))
        allv += lifts
        out[w] = {"n": len(lifts), "per_s": len(lifts) / max(float(win.sum() * F["dt"]), 1e-6),
                  "p50": float(np.median(lifts)) if lifts else float("nan"),
                  "p10": float(np.percentile(lifts, 10)) if lifts else float("nan")}
    out["all_p50"] = float(np.median(allv)) if allv else float("nan")
    return out


# Sprint5 acceptance targets (docs: sprint5-plan.md section 5). --gate JSON overrides.
GATE = {"swing_lift_p50_min": 0.05, "vy_abs_max": 0.10, "roll_abs_max_deg": 2.0, "diag_corr_min": 0.20,
        "bounce_share_max": 0.30, "roll_std_max_deg": 1.2, "tilt_max_deg": 10.0, "rear_calf_past_max": 0.0,
        "rear_skid_max": 0.5}


def gait_gate(res: dict, gate: dict | None = None) -> dict:
    """Pass/fail on gait quality from the dash (and the rough-ground run at 5
    m/s and the 10 kg dash when they ran)."""
    G = dict(GATE, **(gate or {}))
    checks: dict = {}
    values: dict = {}

    def put(key, ok, val):
        checks[key] = bool(ok); values[key] = val
    for name in ("dash", "uneven_v5", "dash_pl10"):
        r = res.get(name)
        if not r:
            continue
        put(f"{name}_no_fall", not r["fell"], r.get("fall_reason"))
        put(f"{name}_no_self_contact", r["self_contacts"] == 0, r["self_contacts"])
        g = r.get("gait", {})
        if name in ("dash", "uneven_v5") and "swing_lift" in g:
            lift = g["swing_lift"]["all_p50"]
            put(f"{name}_swing_lift_p50>={G['swing_lift_p50_min']}", np.isfinite(lift)
                and lift >= G["swing_lift_p50_min"], lift)
        if name == "dash" and "vy_mean" in g:
            put(f"dash_|vy|<={G['vy_abs_max']}", abs(g["vy_mean"]) <= G["vy_abs_max"], g["vy_mean"])
            put(f"dash_|roll mean|<={G['roll_abs_max_deg']}deg", abs(g["roll_mean_deg"]) <= G["roll_abs_max_deg"],
                g["roll_mean_deg"])
            dc = g.get("diag_corr")
            put(f"dash_diag_corr>={G['diag_corr_min']}", dc is not None and np.isfinite(dc)
                and dc >= G["diag_corr_min"], dc)
            put(f"dash_bounce_share<={G['bounce_share_max']}", (g.get("bounce_share") or 0) <= G["bounce_share_max"],
                g.get("bounce_share"))
            put(f"dash_roll_std<={G['roll_std_max_deg']}deg", g["roll_std_deg"] <= G["roll_std_max_deg"],
                g["roll_std_deg"])
            put(f"dash_max_tilt<={G['tilt_max_deg']}deg", r["max_tilt_deg"] <= G["tilt_max_deg"], r["max_tilt_deg"])
            if "rear_calf_past_stop_share" in g:
                put(f"dash_rear_calf_past_stop<={G['rear_calf_past_max']}",
                    g["rear_calf_past_stop_share"] <= G["rear_calf_past_max"], g["rear_calf_past_stop_share"])
            sk = g.get("rear_stance_skid")
            put(f"dash_rear_skid<={G['rear_skid_max']}", sk is not None and np.isfinite(sk) and sk <= G["rear_skid_max"],
                sk)
    return {"pass": bool(checks) and all(checks.values()), "checks": checks, "values": values, "targets": G}


def launch_stats(F: dict) -> dict:
    t = F["t"]; vx = F["vx"]; dt = F["dt"]
    x = np.cumsum(np.clip(vx, 0, None)) * dt
    out = {}
    t0 = t[0]
    for v in (2.0, 3.0, 4.0, 4.5, 5.0):
        k = np.flatnonzero(vx >= v)
        out[f"t_to_{v:g}"] = float(t[k[0]] - t0) if k.size else float("nan")
        out[f"x_at_{v:g}"] = float(x[k[0]]) if k.size else float("nan")
    return out


# --------------------------------------------------------------------------- #
# Scenarios                                                                   #
# --------------------------------------------------------------------------- #
def scenarios(vmax: float) -> list[tuple[str, "lb.Scenario", dict]]:
    S = []
    S.append(("dash", lb.Scenario("dash", "diag", program="dash", program_args={"v": vmax},
                                  duration=40.0, stop_at_distance=100.0), {"steady_from_vx": 0.95}))
    yaw_vs = sorted({v for v in (3.0, 4.0, 5.0, round(0.9 * vmax, 1)) if v <= vmax + 1e-6})
    for v in yaw_vs:
        for w in (0.3, 0.5, 1.0):
            S.append((f"yaw_v{v:g}_w{w:g}", lb.Scenario(
                f"yaw_v{v:g}_w{w:g}", "diag", program="yaw_steps",
                program_args={"v": v, "w": w, "lead": lb.default_lead(v), "win": 3.0},
                duration=lb.default_lead(v) + 12.0), {}))
    S.append(("uneven_v4", lb.Scenario("uneven_v4", "diag", scene="rough:0.1:80:2.5:3", program="dash",
                                       program_args={"v": 4.0}, duration=25.0, stop_at_distance=60.0),
              {"steady_from_t": 4.0}))
    S.append(("uneven_v5", lb.Scenario("uneven_v5", "diag", scene="rough:0.1:80:2.5:4", program="dash",
                                       program_args={"v": 5.0}, duration=25.0, stop_at_distance=60.0),
              {"steady_from_t": 4.0}))
    S.append(("dash_pl10", lb.Scenario("dash_pl10", "diag", program="dash", program_args={"v": vmax},
                                       duration=40.0, payload_kg=10.0, payload_com=(0.0, 0.0, 0.14),
                                       stop_at_distance=100.0), {"steady_from_vx": 0.95}))
    return S


def yaw_stats(log: dict, args_: dict) -> dict:
    t0, win, w = args_["lead"], args_["win"], args_["w"]
    def wmean(k, key="wz_b"):
        m = (log["t"] >= t0 + k * win + 1.0) & (log["t"] < t0 + (k + 1) * win)
        return float(log[key][m].mean()) if m.any() else float("nan")
    left, z1, right, z2 = (wmean(k) for k in range(4))
    base = np.nanmean([z1, z2])
    pre = (log["t"] >= t0 - 1.5) & (log["t"] < t0)
    turn = (log["t"] >= t0 + 1.0) & (log["t"] < t0 + 2 * win + win)
    return {"left_ratio": (left - base) / w, "right_ratio": (base - right) / w, "drift": base,
            "vx_before": float(log["vx_b"][pre].mean()) if pre.any() else float("nan"),
            "vx_in_turns": [wmean(0, "vx_b"), wmean(2, "vx_b")],
            "max_tilt_deg": float(log["tilt_deg"][log["t"] >= 0].max()) if (log["t"] >= 0).any() else float("nan")}


def _clean(o):
    """JSON-safe copy: NaN / inf -> None, numpy -> Python."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    return o


def _f(v, nd=2):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "-"
    return f"{v:.{nd}f}" if np.isfinite(v) else "-"


def write_md(path: Path, res: dict) -> None:
    lines = [f"# Gait diagnostics: {res['label']}", "", f"Policy `{res['policy']}`, dash throttle {res['vmax']:g} m/s.", ""]
    g = res.get("gait_gate", {})
    lines += [f"## Gait gate: {'PASS' if g.get('pass') else 'FAIL'}", "", "| check | value | result |", "| --- | --- | --- |"]
    for k, ok in g.get("checks", {}).items():
        v = g.get("values", {}).get(k)
        lines.append(f"| {k} | {_f(v, 3) if isinstance(v, (int, float)) else v} | {'ok' if ok else 'FAIL'} |")
    lines += ["", "## Runs", "", "| run | result | 100 m / finish | max tilt | gait | contact/air ms | strides/s | "
              "bounce | flight | diag corr | roll sd | rear calf past stop | rear skid | swing lift p50 |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name, r in res.items():
        if not isinstance(r, dict) or "fell" not in r:
            continue
        gs = r.get("gait") or {}
        cg = gs.get("contact_gait") or {}
        lines.append(f"| {name} | {'FALL' if r['fell'] else 'ok'} | {_f(r.get('finish_s'), 1)} | "
                     f"{_f(r.get('max_tilt_deg'), 1)} | {gs.get('gait', '-')} | {_f(cg.get('contact_ms_p50'), 0)}/"
                     f"{_f(cg.get('air_ms_p50'), 0)} | {_f(gs.get('stride_hz'))} | {_f(gs.get('bounce_share'))} | "
                     f"{_f(gs.get('flight_share'))} | {_f(gs.get('diag_corr'))} | {_f(gs.get('roll_std_deg'))} | "
                     f"{_f(gs.get('rear_calf_past_stop_share'), 3)} | {_f(gs.get('rear_stance_skid'))} | "
                     f"{_f((gs.get('swing_lift') or {}).get('all_p50'), 3)} |")
    bud = [(n, (r.get("gait") or {}).get("stance_budget")) for n, r in res.items()
           if isinstance(r, dict) and "fell" in r]
    bud = [(n, b) for n, b in bud if b]
    if bud:
        lines += ["", "## Stance speed budget (mean over the 4 wheels, after the touchdown window)", "",
                  "`vx = wheel motor (joint speed x R) + carry (leg rotation x R) + stroke (hub swept back) + slip`. "
                  "`thigh term` = (hip-to-axle height + R) x thigh rate, `knee term` = (knee-to-axle height + R) x "
                  "calf rate: the leg's share (stroke + carry) split by joint; the rest is base pitch rate. "
                  "`old skid` is the pre-16-Nov number (joint speed only).", "",
                  "| run | vx | wheel motor | carry | stroke | slip | old skid | thigh rad/s | calf rad/s | "
                  "hip-axle m | thigh term | knee term | wheel rad/s TD / LO | axle x from hip TD / LO | Fn N |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for n, b in bud:
            lines.append(f"| {n} | {_f(b['vx'])} | {_f(b['rim_joint'])} | {_f(b['carry'])} | {_f(b['stroke'])} | "
                         f"{_f(b['slip'])} | {_f(b['old_joint_slip'])} | {_f(b['thigh_rate'], 1)} | "
                         f"{_f(b['knee_rate'], 1)} | {_f(b['hip_axle_h'], 3)} | {_f(b['thigh_term'])} | "
                         f"{_f(b['knee_term'])} | {_f(b['wheel_joint_speed_td'], 1)} / "
                         f"{_f(b['wheel_joint_speed_lo'], 1)} | {_f(b['hip_x_td'], 3)} / {_f(b['hip_x_lo'], 3)} | "
                         f"{_f(b['fn'], 0)} |")
    yaws = [(n, r) for n, r in res.items() if isinstance(r, dict) and "yaw" in r]
    if yaws:
        lines += ["", "## Yaw at speed", "", "| run | result | left | right | drift | vx in turns | max tilt |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
        for n, r in yaws:
            y = r["yaw"]
            lines.append(f"| {n} | {'FALL' if r['fell'] else 'ok'} | {_f(y.get('left_ratio'))} | "
                         f"{_f(y.get('right_ratio'))} | {_f(y.get('drift'), 3)} | "
                         f"{', '.join(_f(v) for v in y.get('vx_in_turns') or [])} | {_f(y.get('max_tilt_deg'), 1)} |")
    falls = [(n, r) for n, r in res.items() if isinstance(r, dict) and r.get("forensics")]
    if falls:
        lines += ["", "## Falls", ""] + [f"- **{n}**: {r['forensics']['narrative']}" for n, r in falls]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--vmax", type=float, default=None, help="dash throttle [m/s] (default: deploy.yaml lin_vel_x max)")
    ap.add_argument("--only", nargs="*", default=None, help="scenario name prefixes")
    ap.add_argument("--td-ms", type=float, default=20.0, help="touchdown window [ms]")
    ap.add_argument("--gate", type=str, default=None, help="JSON dict overriding the gait-gate targets (GATE)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rec = _Recorder()
    lb.mujoco = _MujocoProxy(rec)
    lb._worker_init(args.policy, "auto")
    rt = lb._RT
    lim = lb.deploy_limits(args.policy, argparse.Namespace(vmax=args.vmax))
    args.vmax = lim["vx_max"]
    limits = {"vx_max": args.vmax, "vy_max": lim["vy_max"], "wz_max": lim["wz_max"], "source": "stride_diag"}
    leg_cols = [i for i in range(16) if i not in drv.WHEEL_COLUMN_IDX]
    default_q = np.asarray(rt.default_joint_pos, dtype=np.float64)[leg_cols]
    leg_names = [n for i, n in enumerate(drv.POLICY_JOINT_NAMES) if i in leg_cols]
    out_dir = Path(args.out) if args.out else _SCRIPT_DIR.parent / "analysis" / "stride_diag" / args.label
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[diag] {args.label}: dash throttle {args.vmax:g} m/s ({lim['source']})")

    res = {"label": args.label, "policy": args.policy, "vmax": args.vmax}
    jr_leg = None
    for name, sc, opt in scenarios(args.vmax):
        if args.only and not any(name.startswith(p) for p in args.only):
            continue
        t_wall = time.time()
        rec.model = None
        log = lb.run(sc, rt, limits)
        if jr_leg is None and rec.model is not None:
            jr_leg = np.array([rec.model.jnt_range[mujoco.mj_name2id(rec.model, mujoco.mjtObj.mjOBJ_JOINT, n)]
                               for n in leg_names])
        F = rec.frame()
        F["t"] = F["t"] - sc.settle
        r = {"fell": bool(log["fell"]), "fell_at": log["fell_at"], "fall_reason": log["fall_reason"],
             "finish_s": log["finish_t"], "max_tilt_deg": float(log["tilt_deg"][log["t"] >= 0].max()),
             "lateral_dev_max_m": float(np.abs(log["y"][log["t"] >= 0]).max()),
             "self_contacts": int(log["self_contacts"])}
        if log["fell"]:
            r["forensics"] = stab.fall_forensics(
                log, joint_names=lb.JOINT_NAMES, jrange=log["jrange"], jlimited=log["jlimited"],
                weight_n=log["weight_n"], reason=log["fall_reason"], push_t=log.get("push_t"), scenario=name)
        if sc.program == "dash":
            run_m = F["t"] >= 0
            if "steady_from_vx" in opt:
                cruise = np.percentile(F["vx"][run_m], 98)
                k = np.flatnonzero(run_m & (F["vx"] >= opt["steady_from_vx"] * cruise))
                t_ss = F["t"][k[0]] + 1.0 if k.size else 1e9
            else:
                t_ss = opt.get("steady_from_t", 4.0)
            win = run_m & (F["t"] >= t_ss)
            r["steady_from_s"] = float(t_ss)
            r["gait"] = gait_stats(F, win, default_q, args.td_ms, jr_leg)
            r["launch"] = launch_stats({k: (v[run_m] if isinstance(v, np.ndarray) else v) for k, v in F.items()})
            r["roll_max_deg"] = float(np.degrees(np.abs(F["roll"][run_m]).max()))
            r["pitch_max_deg"] = float(np.degrees(np.abs(F["pitch"][run_m]).max()))
        else:
            r["yaw"] = yaw_stats(log, sc.program_args)
            run_m = F["t"] >= 0
            r["roll_max_deg"] = float(np.degrees(np.abs(F["roll"][run_m]).max()))
        r["wall_s"] = round(time.time() - t_wall, 1)
        res[name] = r
        gs = r.get("gait") or {}
        info = (f"{gs.get('gait')}, strides {_f(gs.get('stride_hz'))}/s, bounce {_f(gs.get('bounce_share'))}, "
                f"flight {_f(gs.get('flight_share'))}, roll sd {_f(gs.get('roll_std_deg'))}" if gs else "")
        print(f"  {name:16s} {'FALL ' + str(r['fall_reason']) if r['fell'] else 'ok'}  ({r['wall_s']} s)  {info}",
              flush=True)
        if r.get("forensics"):
            print("      " + r["forensics"]["narrative"], flush=True)
        (out_dir / "diag.json").write_text(json.dumps(_clean(res), indent=2), encoding="utf-8")
    res["gait_gate"] = gait_gate(res, json.loads(args.gate) if args.gate else None)
    (out_dir / "diag.json").write_text(json.dumps(_clean(res), indent=2), encoding="utf-8")
    write_md(out_dir / "diag.md", _clean(res))
    g = res["gait_gate"]
    print(f"[diag] gait gate: {'PASS' if g['pass'] else 'FAIL'}")
    for k, v in g["checks"].items():
        val = g["values"].get(k)
        print(f"    {'ok  ' if v else 'FAIL'} {k}  ({_f(val, 3) if isinstance(val, (int, float)) else val})")
    print(f"[diag] wrote {out_dir / 'diag.json'} and diag.md")


if __name__ == "__main__":
    main()
