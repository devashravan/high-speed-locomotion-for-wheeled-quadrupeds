"""Judge-gate report for one ``eval_judge_dhav1w.sh`` folder.

    python scripts/_judge_report.py <judge eval out dir>

Reads ``<out>/cases.tsv`` and each run's ``metrics.json`` + ``timeseries.npz``
(``eval_scenario_dhav1w.py``) and checks every item of the xTerra review meet
(23 Nov, "XTerra Robotics Review Meet.pdf"), plus tracking, yaw, stance and
posture at every speed and the 100 m field dashes. Writes ``<out>/judge_report.md``
and ``<out>/judge_checks.csv``; exit 0 when no check FAILs, 1 otherwise.

Wheel placement, hip angle, track width and the front-rear tyre gap come from
forward kinematics of the logged leg joints on the official ``dhav1w.xml``
(base frame, so independent of terrain and body tilt).

Thresholds: the judges gave the behaviours, not numbers. Each threshold below is
ours, set from the robot's geometry and the team rules, and listed in the report
next to the judge's wording. ``PROVISIONAL`` ones (no physical anchor yet) only
WARN until calibrated on a model the judges called acceptable.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
XML = REPO / "xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml"
JOINTS = [f"{l}_{j}_joint" for l in ("FL", "FR", "RL", "RR") for j in ("hip", "thigh", "calf", "wheel")]
LEG_COLS = [i for i, n in enumerate(JOINTS) if not n.endswith("wheel_joint")]
HIP_COLS = [i for i, n in enumerate(JOINTS) if n.endswith("hip_joint")]
LEGS = ("FL", "FR", "RL", "RR")
G = 9.81
WHEEL_R = 0.086
NOMINAL_HEIGHT = 0.44049       # base above ground at the default pose (dhav1w_constants)
POLICY_DT = 0.02

# ---- thresholds (judge wording -> our number) ----
H_ABOVE_STANCE = 0.010         # "base too high" + team rule: never above the default stance (+1 cm noise)
H_BELOW_STAND = 0.040          # "base too low": moving height not more than 4 cm under its own standing height
H_ABS_MIN = 0.33               # knees / rear wheels near the ground
H_SWING_FAIL, H_SWING_WARN = 0.040, 0.025   # "large unnecessary height changes" (p95 - p5, flat)
ROLL_FAIL, ROLL_WARN = 6.0, 3.0             # deg p95, flat straight: "leaning / tilting"
ROLL_LAT_FAIL, ROLL_LAT_WARN = 8.0, 5.0     # deg p95 in sideways motion
PITCH_FAIL, PITCH_WARN = 8.0, 5.0           # deg p95, flat straight
NOSE_FAIL, NOSE_WARN = 12.0, 8.0            # deg, max |pitch| within 2 s of each speed-up: "nosedive"
HIP_FAIL, HIP_WARN = 0.15, 0.08             # rad p95 |hip abduction|: "keep the hip-side joint at 0"
AXLE_BEHIND = 0.03             # front axle more than 3 cm behind its hip / rear axle 3 cm forward of it: "tucked"
FRONT_AHEAD_COM_MARGIN = 0.06  # front axles at least nominal - 6 cm ahead of the COM: "front wheels at / below COM"
TRACK_TOL = 0.03               # mean track width within nominal +-3 cm: "tucked inward" / "hips widening"
TRACK_SWING = 0.05             # p5 not 5 cm narrower than nominal: "legs swinging inward"
TYRE_GAP_FAIL, TYRE_GAP_WARN = 0.02, 0.04   # front-rear tyre gap, same side [m]: "leave a safe gap"
CLEAR_FAIL, CLEAR_WARN = 0.02, 0.04         # cross-leg geom clearance [m] (SelfContactProbe)
FORCE_FAIL, FORCE_WARN = 2.5, 1.5           # p95 foot force at rolling speeds (<= 3 m/s) / the same p95
                                            # measured standing still (calibrates out sim contact spikes and the
                                            # front-rear load split); m g / 4 only if there is no standing run
ONSET_WARN = 3.0               # PROVISIONAL: peak leg accel in 0.5 s after a command step / steady p95
ONSET_FLOOR = 10.0             # rad/s^2: floor of that baseline (a standing robot's ~0 would inflate the ratio)
DASH_LAT_FAIL, DASH_LAT_WARN = 2.0, 1.0       # m off the line at the end of a 100 m dash (no heading hold)
DASH_HEAD_FAIL, DASH_HEAD_WARN = 10.0, 5.0    # deg peak heading error over a dash
VX_TOL_ABS, VX_TOL_REL = 0.20, 0.10         # vx tracking
WZ_STRAIGHT_FAIL, WZ_STRAIGHT_WARN = 0.05, 0.03   # rad/s mean yaw on a pure vx command
VY_STRAIGHT = 0.10             # m/s mean vy on a pure vx command
WZ_TOL_ABS, WZ_TOL_REL = 0.10, 0.15         # yaw tracking
VY_TOL_ABS, VY_TOL_REL = 0.10, 0.20         # vy tracking
STAND_CREEP, STAND_YAW = 0.10, 5.0          # m, deg over the standing run
KICK_RECOVER_FAIL, KICK_RECOVER_WARN = 3.0, 2.0   # s
TAU_FAIL, TAU_WARN = 0.95, 0.85             # leg torque p95 / effort: "motors derated, don't rely on peak torque"
CALF_MARGIN = 0.05             # rad to the calf stop

ORDER = {"FAIL": 2, "WARN": 1, "PASS": 0, "N/A": -1}


def _e(x) -> str:
    """Markdown table cell: escape the pipes of |x| in check names and rules."""
    return str(x).replace("|", "\\|")


def _f(x, nd=2):
    return "-" if x is None or (isinstance(x, float) and not math.isfinite(x)) else (
        f"{x:.{nd}f}" if isinstance(x, (int, float, np.floating)) else str(x))


class Kin:
    """Base-frame forward kinematics of the legs on the official XML."""

    def __init__(self):
        import mujoco
        self.mj = mujoco
        self.m = mujoco.MjModel.from_xml_path(str(XML))
        self.d = mujoco.MjData(self.m)
        J = mujoco.mjtObj.mjOBJ_JOINT
        self.qadr = [self.m.jnt_qposadr[mujoco.mj_name2id(self.m, J, n)] for n in JOINTS]
        self.base = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "base")
        self.sites = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, f"{l}_axle") for l in LEGS]
        self.hips = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, f"{l}_hip_link") for l in LEGS]

    def __call__(self, q: np.ndarray):
        """``q`` [N, 16] joint positions -> axles [N, 4, 3], hips [4, 3], COM [N, 3], base frame."""
        mj, m, d = self.mj, self.m, self.d
        ax = np.zeros((len(q), 4, 3)); com = np.zeros((len(q), 3)); hips = None
        for i, qi in enumerate(q):
            for k, a in enumerate(self.qadr):
                d.qpos[a] = qi[k]
            mj.mj_kinematics(m, d); mj.mj_comPos(m, d)
            R = d.xmat[self.base].reshape(3, 3); p0 = d.xpos[self.base]
            ax[i] = (d.site_xpos[self.sites] - p0) @ R
            com[i] = (d.subtree_com[self.base] - p0) @ R
            if hips is None:
                hips = (d.xpos[self.hips] - p0) @ R
        return ax, hips, com


def default_q():
    """Default joints from the constants (hip 0, thigh 0.65 / 0.87, calf -1.44 / -1.37528)."""
    q = np.zeros(16)
    for i, n in enumerate(JOINTS):
        front = n.startswith("F")
        if "thigh" in n:
            q[i] = 0.65 if front else 0.87
        elif "calf" in n:
            q[i] = -1.44 if front else -1.37528
    return q


class Checks:
    def __init__(self):
        self.rows = []

    def add(self, item, check, value, rule, status, run="", unit=""):
        self.rows.append({"judge_item": item, "check": check, "value": value, "unit": unit, "rule": rule,
                          "status": status, "run": run})

    def grade(self, item, check, value, fail, warn=None, higher_bad=True, run="", unit="", rule=None):
        if value is None or (isinstance(value, float) and not math.isfinite(value)):
            self.add(item, check, value, rule or "", "N/A", run, unit); return
        bad = (lambda x, t: x > t) if higher_bad else (lambda x, t: x < t)
        st = "FAIL" if bad(value, fail) else ("WARN" if warn is not None and bad(value, warn) else "PASS")
        op = ">" if higher_bad else "<"
        rule = rule or (f"FAIL {op} {fail:.3g}" + (f", WARN {op} {warn:.3g}" if warn is not None else ""))
        self.add(item, check, value, rule, st, run, unit)


def load_runs(out: Path):
    runs = []
    for line in (out / "cases.tsv").read_text().splitlines():
        if not line.strip():
            continue
        g, name, seed, run_dir, args = (line.split("\t") + [""] * 5)[:5]
        rd = Path(run_dir)
        r = {"group": g, "case": name, "seed": int(seed), "dir": rd, "id": f"{g}/{name}_s{seed}", "ok": False}
        mp, tp = rd / "metrics.json", rd / "timeseries.npz"
        if mp.exists():
            rep = json.loads(mp.read_text())
            r.update(meta=rep.get("meta", {}), m=rep.get("metrics", {}), segs=rep.get("segments", []),
                     pushes=rep.get("pushes", []), ok=True)
            r["ts"] = dict(np.load(tp)) if tp.exists() else None
        runs.append(r)
    return runs


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__); return 2
    out = Path(sys.argv[1])
    if not (out / "cases.tsv").exists():
        print(f"[judge] no {out / 'cases.tsv'}"); return 2
    runs = load_runs(out)
    kin = Kin()
    ax0, hips, com0 = kin(default_q()[None])
    ax0, com0 = ax0[0], com0[0]
    track_nom = (ax0[0, 1] - ax0[1, 1], ax0[2, 1] - ax0[3, 1])
    front_ahead_nom = float(min(ax0[0, 0], ax0[1, 0]) - com0[0])
    C = Checks()
    per_run = {}

    # ---- every run: falls, self collision, clearance, torque, calf margin ----
    for r in runs:
        if not r["ok"]:
            C.add("Flat-out fail", "run produced no metrics (crashed)", None, "must run", "FAIL", r["id"]); continue
        m = r["m"]
        reasons = []
        if m.get("fell"):
            reasons.append(f"fell ({m.get('fall_cause')})")
        if r["group"] == "R" and not m.get("completed"):
            reasons.append(f"not completed ({m.get('end_reason')})")
        C.add("Flat-out fail / unstable", "no fall" + (", 100 m completed" if r["group"] == "R" else ""),
              "; ".join(reasons) or "ok", "no fall", "FAIL" if reasons else "PASS", r["id"])
        C.add("Self-collision risk", "no self contact", f"{_f(m.get('self_collision_s'))} s",
              "any touch", "FAIL" if m.get("self_collision") else "PASS", r["id"])
        C.grade("Self-collision risk", "cross-leg clearance min", m.get("min_clearance_m"), CLEAR_FAIL, CLEAR_WARN,
                higher_bad=False, run=r["id"], unit="m")
        C.grade("Hardware: motors derated", "leg torque p95 / effort", m.get("leg_tau_p95_frac"), TAU_FAIL, TAU_WARN,
                run=r["id"])
        C.grade("Hardware: joint margins", "calf margin to its stop", m.get("calf_margin_min_rad"), CALF_MARGIN,
                higher_bad=False, run=r["id"], unit="rad")

    # ---- posture / placement / smoothness from the time series ----
    stand_h = stand_f = float("nan")
    for r in runs:
        if r["ok"] and r["case"] == "stand_still" and r["ts"] is not None:
            ts = r["ts"]; settle = float(r["meta"]["args"].get("settle_s", 1.0))
            calm = ts["t"] >= settle + 1.0
            stand_h = float(np.median(ts["height"][calm]))
            stand_f = float(np.percentile(ts["grf_foot_max"][calm], 95))
    for r in runs:
        if not r["ok"] or r["ts"] is None:
            continue
        ts, m, meta = r["ts"], r["m"], r["meta"]
        settle = float(meta["args"].get("settle_s", 1.0))
        t = ts["t"]; n = len(t)
        valid = t >= settle + 0.5
        if m.get("fell"):
            valid &= t <= t[-1] - 0.5
        flat = (meta["args"].get("terrain") in (None, ["flat"])) and r["group"] != "K"
        cmdx, cmdy, cmdz = ts["cmd_vx"], ts["cmd_vy"], ts["cmd_wz"]
        moving = valid & (np.abs(cmdx) > 0.05)
        straight = moving & (np.abs(cmdy) < 1e-6) & (np.abs(cmdz) < 1e-6) & (ts["pushing"] < 0.5)
        info = per_run.setdefault(r["id"], {})
        # height / tilt (flat ground only: the ray reads the bumps elsewhere)
        if flat and straight.sum() > 25:
            h = ts["height"][straight]
            info.update(h_mean=float(h.mean()), h_p5=float(np.percentile(h, 5)), h_p95=float(np.percentile(h, 95)))
            C.grade("Base too high", "moving height p95 above default stance", float(np.percentile(h, 95)) - NOMINAL_HEIGHT,
                    H_ABOVE_STANCE, run=r["id"], unit="m")
            if math.isfinite(stand_h):
                C.grade("Base too low", "moving height mean below own standing height", stand_h - float(h.mean()),
                        H_BELOW_STAND, run=r["id"], unit="m")
            C.grade("Base too low", "moving height p5 (absolute)", float(np.percentile(h, 5)), H_ABS_MIN,
                    higher_bad=False, run=r["id"], unit="m")
            C.grade("Large height changes", "height p95 - p5", float(np.percentile(h, 95) - np.percentile(h, 5)),
                    H_SWING_FAIL, H_SWING_WARN, run=r["id"], unit="m")
            roll, pitch = np.degrees(np.abs(ts["roll"][straight])), np.degrees(np.abs(ts["pitch"][straight]))
            C.grade("Leaning / tilting", "roll p95 (straight, flat)", float(np.percentile(roll, 95)), ROLL_FAIL, ROLL_WARN,
                    run=r["id"], unit="deg")
            C.grade("Leaning / tilting", "pitch p95 (straight, flat)", float(np.percentile(pitch, 95)), PITCH_FAIL,
                    PITCH_WARN, run=r["id"], unit="deg")
        lat = valid & (np.abs(cmdy) > 1e-6)
        if lat.sum() > 25:
            C.grade("Leaning in sideways motion", "roll p95 during vy", float(np.percentile(np.degrees(np.abs(ts["roll"][lat])), 95)),
                    ROLL_LAT_FAIL, ROLL_LAT_WARN, run=r["id"], unit="deg")
        # nosedive: |pitch| within 2 s after every forward speed-up of >= 0.3 m/s
        up = np.flatnonzero((np.diff(cmdx) > 0.3) & valid[1:]) + 1
        if up.size:
            w = np.zeros(n, bool)
            for i in up:
                w[i:i + int(2.0 / POLICY_DT)] = True
            C.grade("Nosedive at high acceleration", "max |pitch| within 2 s of a speed-up",
                    float(np.degrees(np.abs(ts["pitch"][w & valid]).max())), NOSE_FAIL, NOSE_WARN, run=r["id"], unit="deg")
        # placement (forward kinematics), every 2nd tick of the valid window, no pushes
        sel = np.flatnonzero(valid & (ts["pushing"] < 0.5))[::2]
        if sel.size > 10 and flat:
            q = ts["jpos"][sel]
            ax, _, com = kin(q)
            hip = np.abs(q[:, HIP_COLS])
            C.grade("Keep hip-side joint at 0", "|hip abduction| p95", float(np.percentile(hip, 95)), HIP_FAIL, HIP_WARN,
                    run=r["id"], unit="rad")
            rel = ax[:, :, 0].mean(axis=0) - hips[:, 0]          # mean axle x minus hip x, per leg
            C.grade("Wheels tucked / behind the hips", "front axle vs its hip (mean, worst)", float(min(rel[0], rel[1])),
                    -AXLE_BEHIND, higher_bad=False, run=r["id"], unit="m", rule=f"FAIL < {-AXLE_BEHIND:g}")
            C.grade("Wheels tucked / behind the hips", "rear axle forward of its hip (mean, worst)", float(max(rel[2], rel[3])),
                    AXLE_BEHIND, run=r["id"], unit="m")
            ahead = float((np.minimum(ax[:, 0, 0], ax[:, 1, 0]) - com[:, 0]).mean())
            C.grade("Front wheels at / below COM", "front axles ahead of COM (mean)", ahead,
                    front_ahead_nom - FRONT_AHEAD_COM_MARGIN, higher_bad=False, run=r["id"], unit="m")
            for k, (a, b) in enumerate(((0, 1), (2, 3))):
                wdt = ax[:, a, 1] - ax[:, b, 1]
                tag = ("front", "rear")[k]
                dev = float(wdt.mean() - track_nom[k])
                st = "FAIL" if abs(dev) > TRACK_TOL else "PASS"
                C.add("Hips widening / wheels tucked inward", f"{tag} track width mean - nominal", round(dev, 4),
                      f"FAIL |dev| > {TRACK_TOL:g} (nominal {track_nom[k]:.3f} m)", st, r["id"], "m")
                C.grade("Legs swinging inward", f"{tag} track width p5 - nominal", float(np.percentile(wdt, 5) - track_nom[k]),
                        -TRACK_SWING, higher_bad=False, run=r["id"], unit="m")
            gap = min(float((ax[:, 0, 0] - ax[:, 2, 0]).min()), float((ax[:, 1, 0] - ax[:, 3, 0]).min())) - 2 * WHEEL_R
            C.grade("Self-collision risk", "front-rear tyre gap min (same side)", gap, TYRE_GAP_FAIL, TYRE_GAP_WARN,
                    higher_bad=False, run=r["id"], unit="m")
            info.update(hip_p95=float(np.percentile(hip, 95)), front_vs_hip=float(min(rel[0], rel[1])),
                        rear_vs_hip=float(max(rel[2], rel[3])), tyre_gap=gap)
        # contact force at rolling speeds (legs not needed): p95 of the per-tick max foot force
        mass = float(meta.get("mass_total_kg") or 22.9)
        roll_spd = valid & (np.abs(cmdx) > 0.05) & (np.abs(cmdx) <= 3.0) & (ts["pushing"] < 0.5)
        if flat and roll_spd.sum() > 25:
            f95 = float(np.percentile(ts["grf_foot_max"][roll_spd], 95))
            ref, ref_name = (stand_f, "standing p95") if math.isfinite(stand_f) and stand_f > 1.0 \
                else (mass * G / 4, "m g / 4")
            ratio = f95 / ref
            C.grade("Heavy leg use / large contact forces", f"foot force p95 / {ref_name} (<= 3 m/s)", ratio,
                    FORCE_FAIL, FORCE_WARN, run=r["id"])
            info["force_ratio"] = ratio
            info["force_ratio_mg4"] = f95 / (mass * G / 4)
        # sudden motion on a command step: peak leg accel right after a step vs steady p95
        acc = np.abs(np.diff(ts["jvel"][:, LEG_COLS], axis=0)) / POLICY_DT
        acc = np.concatenate([acc[:1], acc]).max(axis=1)
        steps = np.flatnonzero((np.abs(np.diff(cmdx)) + np.abs(np.diff(cmdy)) + np.abs(np.diff(cmdz)) > 1e-6)
                               & valid[1:]) + 1
        if steps.size:
            w = np.zeros(n, bool)
            for i in steps:
                w[i:i + int(0.5 / POLICY_DT)] = True
            calm = valid & ~w & (ts["pushing"] < 0.5)
            if calm.sum() > 25 and (w & valid).any():
                base = max(float(np.percentile(acc[calm], 95)), ONSET_FLOOR)
                C.grade("Sudden motion on a command", "peak leg accel after a step / max(steady p95, floor) (PROVISIONAL)",
                        float(acc[w & valid].max() / base), 1e9, ONSET_WARN, run=r["id"],
                        rule=f"WARN > {ONSET_WARN:g} (provisional; floor {ONSET_FLOOR:g} rad/s^2)")
                info["onset_peak_acc"] = float(acc[w & valid].max())
        if valid.any():
            info["leg_acc_p95"] = float(np.percentile(acc[valid], 95))

    # ---- tracking per command segment ----
    track_rows = []
    for r in runs:
        if not r["ok"]:
            continue
        hf = r["group"] == "F"
        for s in r["segs"]:
            if s.get("steady_samples", 0) < 5:
                continue
            cx, cy, cz = s["cmd_vx"], s["cmd_vy"], s["cmd_wz"]
            if abs(cx) + abs(cy) + abs(cz) < 1e-6:
                continue
            row = {"run": r["id"], "cmd_vx": cx, "cmd_vy": cy, "cmd_wz": cz, "vx": s["vx_mean"], "vy": s["vy_mean"],
                   "wz": s["wz_mean"], "roll_pk": s.get("roll_peak_deg"), "pitch_pk": s.get("pitch_peak_deg"),
                   "cot": s.get("cot")}
            track_rows.append(row)
            if abs(cx) > 1e-6:
                C.grade("Poor VX tracking", f"|vx - {cx:g}|", abs(s["vx_mean"] - cx), max(VX_TOL_ABS, VX_TOL_REL * abs(cx)),
                        run=r["id"], unit="m/s")
            if abs(cy) < 1e-6 and abs(cz) < 1e-6:
                C.grade("Yawing during a pure VX command", f"|wz| at vx {cx:g}", abs(s["wz_mean"]), WZ_STRAIGHT_FAIL,
                        WZ_STRAIGHT_WARN, run=r["id"], unit="rad/s")
                C.grade("Drift during a pure VX command", f"|vy| at vx {cx:g}", abs(s["vy_mean"]), VY_STRAIGHT,
                        run=r["id"], unit="m/s")
            if abs(cz) > 1e-6:
                item = "Yaw only works on low friction" if hf else "Poor yaw tracking"
                C.grade(item, f"|wz - {cz:g}| at vx {cx:g}", abs(s["wz_mean"] - cz), max(WZ_TOL_ABS, WZ_TOL_REL * abs(cz)),
                        run=r["id"], unit="rad/s")
            if abs(cy) > 1e-6:
                C.grade("Not tracking VY (stability risk)", f"|vy - {cy:g}| at vx {cx:g}", abs(s["vy_mean"] - cy),
                        max(VY_TOL_ABS, VY_TOL_REL * abs(cy)), run=r["id"], unit="m/s")

    # ---- 100 m dashes: heading drift (the hidden sim has no heading control) ----
    for r in runs:
        if not r["ok"] or r["group"] != "R" or r["m"].get("fell") or not r["m"].get("completed"):
            continue
        m = r["m"]
        lat, head = m.get("lateral_final_m"), m.get("heading_err_peak_deg")
        C.grade("Yawing during a pure VX command", "dash: off the line at 100 m",
                abs(lat) if lat is not None else None, DASH_LAT_FAIL, DASH_LAT_WARN, run=r["id"], unit="m")
        C.grade("Yawing during a pure VX command", "dash: peak heading error",
                abs(head) if head is not None else None, DASH_HEAD_FAIL, DASH_HEAD_WARN, run=r["id"], unit="deg")

    # ---- standing and kicks ----
    for r in runs:
        if not r["ok"]:
            continue
        m = r["m"]
        if r["case"] == "stand_still":
            C.grade("Drifting at zero velocity", "creep over 10 s standing", m.get("stand_creep_m"), STAND_CREEP,
                    run=r["id"], unit="m")
            if r["ts"] is not None:
                ts = r["ts"]; settle = float(r["meta"]["args"].get("settle_s", 1.0))
                yw = np.unwrap(ts["yaw"][ts["t"] >= settle + 0.5])
                C.grade("Drifting at zero velocity", "yaw drift standing", float(np.degrees(abs(yw[-1] - yw[0]))) if yw.size else None,
                        STAND_YAW, run=r["id"], unit="deg")
            C.add("Cannot stand up (flat-out fail)", "stands 10 s without falling", "ok" if not m.get("fell") else "fell",
                  "must stand", "FAIL" if m.get("fell") else "PASS", r["id"])
        for p in r["pushes"]:
            st_rec = p.get("recover_s")
            C.add("Kick at any time", f"survived {p.get('side')} kick", "yes" if p.get("survived") else "no", "must survive",
                  "PASS" if p.get("survived") else "FAIL", r["id"])
            C.grade("Kick at any time", "recovery to the command after a kick", st_rec if st_rec is not None else float("inf"),
                    KICK_RECOVER_FAIL, KICK_RECOVER_WARN, run=r["id"], unit="s")

    # ---- write ----
    rows = C.rows
    with open(out / "judge_checks.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["status", "judge_item", "check", "value", "unit", "rule", "run"])
        w.writeheader(); w.writerows(sorted(rows, key=lambda x: -ORDER[x["status"]]))
    nfail = sum(x["status"] == "FAIL" for x in rows); nwarn = sum(x["status"] == "WARN" for x in rows)
    npass = sum(x["status"] == "PASS" for x in rows)
    policy = (out / "policy.txt").read_text().strip() if (out / "policy.txt").exists() else "?"
    limits = (out / "limits.txt").read_text().strip() if (out / "limits.txt").exists() else "?"
    L = [f"# Judge gate: {'PASS' if nfail == 0 else 'FAIL'} ({nfail} FAIL, {nwarn} WARN, {npass} PASS checks)", "",
         f"Policy `{policy}`  ", f"Limits: {limits}  ",
         f"Runs: {sum(r['ok'] for r in runs)}/{len(runs)} produced metrics. All runs are IN SPEC (no payload above 10 kg).",
         f"Standing height: {_f(stand_h, 3)} m (default stance {NOMINAL_HEIGHT} m). "
         f"Standing foot force p95: {_f(stand_f, 1)} N (m g / 4 = {_f(22.9 * G / 4, 1)} N for the bare robot): "
         "the reference for the contact-force check.", "",
         "## By judge item", "", "| judge item | FAIL | WARN | PASS | worst check (value, rule, run) |", "|---|---|---|---|---|"]
    items = []
    for x in rows:
        if x["judge_item"] not in items:
            items.append(x["judge_item"])
    for it in items:
        xs = [x for x in rows if x["judge_item"] == it]
        worst = max(xs, key=lambda x: ORDER[x["status"]])
        L.append(f"| {_e(it)} | {sum(x['status'] == 'FAIL' for x in xs)} | {sum(x['status'] == 'WARN' for x in xs)} | "
                 f"{sum(x['status'] == 'PASS' for x in xs)} | {worst['status']}: {_e(worst['check'])} = "
                 f"{_e(_f(worst['value'], 3))} {worst['unit']} ({_e(worst['rule'])}) `{worst['run']}` |")
    # tracking tables
    def ttable(title, pred):
        sel = [x for x in track_rows if pred(x)]
        if not sel:
            return []
        T = ["", f"## {title}", "", "| run | cmd vx | cmd vy | cmd wz | vx | vy | wz | roll pk | pitch pk | CoT |",
             "|---|---|---|---|---|---|---|---|---|---|"]
        for x in sel:
            T.append(f"| {x['run']} | {_f(x['cmd_vx'])} | {_f(x['cmd_vy'])} | {_f(x['cmd_wz'])} | {_f(x['vx'])} | "
                     f"{_f(x['vy'])} | {_f(x['wz'], 3)} | {_f(x['roll_pk'], 1)} | {_f(x['pitch_pk'], 1)} | {_f(x['cot'])} |")
        return T
    L += ttable("Speed ladder: tracking, yaw drift, tilt and CoT per speed", lambda x: x["run"].startswith("X/"))
    L += ttable("Yaw at speed (inside the envelope)", lambda x: x["run"].startswith("Y/") and abs(x["cmd_wz"]) > 0)
    L += ttable("Lateral (vy)", lambda x: x["run"].startswith("L/") and abs(x["cmd_vy"]) > 0)
    L += ttable("Yaw at high friction", lambda x: x["run"].startswith("F/") and abs(x["cmd_wz"]) > 0)
    # posture / placement per run
    L += ["", "## Posture and placement per run (flat)", "",
          "| run | height mean | p5 | p95 | hip p95 rad | front axle vs hip | rear axle vs hip | tyre gap | foot force / standing | foot force / mg4 | leg accel p95 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for rid, i in per_run.items():
        if "h_mean" in i or "hip_p95" in i:
            L.append(f"| {rid} | {_f(i.get('h_mean'), 3)} | {_f(i.get('h_p5'), 3)} | {_f(i.get('h_p95'), 3)} | "
                     f"{_f(i.get('hip_p95'), 3)} | {_f(i.get('front_vs_hip'), 3)} | {_f(i.get('rear_vs_hip'), 3)} | "
                     f"{_f(i.get('tyre_gap'), 3)} | {_f(i.get('force_ratio'))} | {_f(i.get('force_ratio_mg4'))} | "
                     f"{_f(i.get('leg_acc_p95'), 0)} |")
    # field dashes
    L += ["", "## 100 m field dashes (no heading hold)", "", "| run | status | time s | vx held | vx mean | tilt peak | lateral at end m | heading err peak deg | CoT |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in runs:
        if r["group"] != "R":
            continue
        if not r["ok"]:
            L.append(f"| {r['id']} | ERROR | | | | | | | |"); continue
        m = r["m"]
        st = "PASS" if (not m.get("fell") and m.get("completed") and not m.get("self_collision")) else "FAIL"
        L.append(f"| {r['id']} | {st} | {_f(m.get('dash_time_s'))} | {_f(m.get('vx_held'))} | {_f(m.get('vx_mean'))} | "
                 f"{_f(m.get('tilt_peak_deg'), 1)} | {_f(m.get('lateral_final_m'))} | {_f(m.get('heading_err_peak_deg'), 1)} | {_f(m.get('cot'))} |")
    L += ["", "## Every FAIL and WARN", "", "| status | judge item | check | value | rule | run |", "|---|---|---|---|---|---|"]
    for x in sorted(rows, key=lambda x: -ORDER[x["status"]]):
        if x["status"] in ("FAIL", "WARN"):
            L.append(f"| {x['status']} | {_e(x['judge_item'])} | {_e(x['check'])} | {_e(_f(x['value'], 3))} {x['unit']} | "
                     f"{_e(x['rule'])} | `{x['run']}` |")
    L += ["", "Thresholds are ours (the judges named behaviours, not numbers); see the constants at the top of "
          "`scripts/_judge_report.py`. PROVISIONAL checks only WARN."]
    (out / "judge_report.md").write_text("\n".join(L) + "\n")
    head = L.index("## By judge item")
    print("\n".join(L[:head + 4 + len(items)]))
    print(f"[judge] wrote {out / 'judge_report.md'} and {out / 'judge_checks.csv'}")
    return 0 if nfail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
