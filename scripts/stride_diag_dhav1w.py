"""Gait diagnostics for a running (stride) policy, in MuJoCo through the leaderboard harness.

    python scripts/stride_diag_dhav1w.py --policy logs/.../model_3500_jit.pt --label stride2_3500
    python scripts/stride_diag_dhav1w.py --policy ... --only dash yaw_v5 uneven

Rollouts run through ``leaderboard_eval_dhav1w.run`` unchanged (same loader,
observation builder, DC-motor clip, fall rule and RC driver). A physics-rate
hook on ``mujoco.mj_step`` records, per wheel, ground contact, normal force,
axle velocity in the base frame and wheel speed, so the gait can be taken
apart:

* slip, split into: stance longitudinal ``v_axle,fwd - omega R`` (after the
  first ``--td-ms`` of a contact), the touchdown transient (the first
  ``--td-ms``), and sideways scrub ``|v_axle,lat|``;
* stroke ``s = v_base,fwd - v_axle,fwd`` while in contact (the speed the legs
  add on top of the wheel);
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
* a gait gate (``gait_gate`` in diag.json, also printed): swing lift p50
  >= 5 cm on the dash and on 10 cm uneven ground at 5 m/s, |mean vy| <= 0.1
  m/s, |mean roll| <= 2 deg, no falls and no self-contacts. Pick checkpoints
  on it together with the leaderboard proxy, not on speed alone.

Writes ``analysis/stride_diag/<label>/diag.json`` and ``diag.md``.
Requires ``scripts/leaderboard_eval_dhav1w.py`` (``logs/leaderboard_eval.tar.gz``).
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
        v6 = np.zeros(6)
        for i, b in enumerate(self.wheel_body):
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, b, v6, 0)
            vax[i] = rot.T @ v6[3:6]
        om = data.qvel[self.wheel_dof]
        roll = math.atan2(rot[2, 1], rot[2, 2]); pitch = math.asin(-max(-1.0, min(1.0, rot[2, 0])))
        self.rows.append(np.concatenate((
            [data.time, vb[0], vb[1], roll, pitch, data.xpos[self.base][2]],
            con, fn, vax[:, 0], vax[:, 1], om,
            data.qpos[self.leg_qadr], np.abs(data.qvel[self.leg_dof]),
            data.xpos[self.wheel_body, 2],
        )))

    def frame(self) -> dict:
        a = np.asarray(self.rows)
        k = 6
        out = {"t": a[:, 0], "vx": a[:, 1], "vy": a[:, 2], "roll": a[:, 3], "pitch": a[:, 4], "z": a[:, 5]}
        for name, w in (("con", 4), ("fn", 4), ("vfwd", 4), ("vlat", 4), ("omega", 4), ("q", 12), ("qd", 12),
                        ("wz", 4)):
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


def gait_stats(F: dict, win: np.ndarray, default_q: np.ndarray, td_ms: float) -> dict:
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
        f = np.fft.rfftfreq(len(x), dt); P = np.abs(np.fft.rfft(x)) ** 2
        band = (f > 0.5) & (f < 10)
        S["stride_hz"] = float(f[band][np.argmax(P[band])]) if band.any() else float("nan")
    # slip decomposition, per wheel
    vb = F["vx"]
    per = {}
    for i, w in enumerate(WHEELS):
        long_slip = F["vfwd"][:, i] - F["omega"][:, i] * WHEEL_R
        td_mask = np.zeros(len(vb), dtype=bool); td_first = []
        for a, b in _runs(con[:, i]):
            if not win[a]:
                continue
            td_mask[a:min(b, a + n_td)] = True
            td_first.append(abs(long_slip[a]))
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
            "rim_speed_stance": float((F["omega"][stance, i] * WHEEL_R).mean()) if stance.any() else float("nan"),
            "fn_stance_mean": float(F["fn"][stance, i].mean()) if stance.any() else float("nan"),
            "touchdowns": len(td_first),
            # what the course eval calls wheel_slip: |v_fwd - wR| + |v_lat| over contact samples
            "slip_full_mean": float(np.hypot(long_slip, F["vlat"][:, i])[con[:, i] & win].mean())
            if (con[:, i] & win).any() else float("nan"),
        }
    S["wheels"] = per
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


GATE = {"swing_lift_p50_min": 0.05, "vy_abs_max": 0.10, "roll_abs_max_deg": 2.0}


def gait_gate(res: dict) -> dict:
    """Pass/fail on gait quality from the dash (and uneven_v5 when it ran)."""
    checks: dict = {}
    for name in ("dash", "uneven_v5", "dash_pl10"):
        r = res.get(name)
        if not r:
            continue
        checks[f"{name}_no_fall"] = not r["fell"]
        checks[f"{name}_no_self_contact"] = r["self_contacts"] == 0
        g = r.get("gait", {})
        if name in ("dash", "uneven_v5") and "swing_lift" in g:
            lift = g["swing_lift"]["all_p50"]
            checks[f"{name}_swing_lift_p50>={GATE['swing_lift_p50_min']}"] = bool(
                np.isfinite(lift) and lift >= GATE["swing_lift_p50_min"])
        if name == "dash" and "vy_mean" in g:
            checks["dash_|vy|<=0.1"] = abs(g["vy_mean"]) <= GATE["vy_abs_max"]
            checks["dash_|roll|<=2deg"] = abs(g["roll_mean_deg"]) <= GATE["roll_abs_max_deg"]
    return {"pass": bool(checks) and all(checks.values()), "checks": checks}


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
    for v in (3.0, 4.0, 5.0):
        for w in (0.3, 0.5, 1.0):
            S.append((f"yaw_v{v:g}_w{w:g}", lb.Scenario(
                f"yaw_v{v:g}_w{w:g}", "diag", program="yaw_steps",
                program_args={"v": v, "w": w, "lead": 7.0, "win": 3.0}, duration=19.0), {}))
    S.append(("uneven_v4", lb.Scenario("uneven_v4", "diag", scene="uneven:0.10", program="dash",
                                       program_args={"v": 4.0}, duration=25.0, stop_at_distance=60.0),
              {"steady_from_t": 4.0}))
    S.append(("uneven_v5", lb.Scenario("uneven_v5", "diag", scene="uneven:0.10", program="dash",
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--vmax", type=float, default=5.5, help="dash throttle [m/s]")
    ap.add_argument("--only", nargs="*", default=None, help="scenario name prefixes")
    ap.add_argument("--td-ms", type=float, default=20.0, help="touchdown window [ms]")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rec = _Recorder()
    lb.mujoco = _MujocoProxy(rec)
    lb._worker_init(args.policy, "auto")
    rt = lb._RT
    limits = {"vx_max": args.vmax, "vy_max": 0.5, "wz_max": 1.0, "source": "stride_diag"}
    leg_cols = [i for i in range(16) if i not in drv.WHEEL_COLUMN_IDX]
    default_q = np.asarray(rt.default_joint_pos, dtype=np.float64)[leg_cols]
    out_dir = Path(args.out) if args.out else _SCRIPT_DIR.parent / "analysis" / "stride_diag" / args.label
    out_dir.mkdir(parents=True, exist_ok=True)

    res = {"label": args.label, "policy": args.policy, "vmax": args.vmax}
    for name, sc, opt in scenarios(args.vmax):
        if args.only and not any(name.startswith(p) for p in args.only):
            continue
        t_wall = time.time()
        rec.model = None
        log = lb.run(sc, rt, limits)
        F = rec.frame()
        F["t"] = F["t"] - sc.settle
        r = {"fell": bool(log["fell"]), "fell_at": log["fell_at"], "fall_reason": log["fall_reason"],
             "finish_s": log["finish_t"], "max_tilt_deg": float(log["tilt_deg"][log["t"] >= 0].max()),
             "lateral_dev_max_m": float(np.abs(log["y"][log["t"] >= 0]).max()),
             "self_contacts": int(log["self_contacts"])}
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
            r["gait"] = gait_stats(F, win, default_q, args.td_ms)
            r["launch"] = launch_stats({k: (v[run_m] if isinstance(v, np.ndarray) else v) for k, v in F.items()})
            r["roll_max_deg"] = float(np.degrees(np.abs(F["roll"][run_m]).max()))
            r["pitch_max_deg"] = float(np.degrees(np.abs(F["pitch"][run_m]).max()))
        else:
            r["yaw"] = yaw_stats(log, sc.program_args)
            run_m = F["t"] >= 0
            r["roll_max_deg"] = float(np.degrees(np.abs(F["roll"][run_m]).max()))
        r["wall_s"] = round(time.time() - t_wall, 1)
        res[name] = r
        print(f"  {name:16s} {'FALL ' + str(r['fall_reason']) if r['fell'] else 'ok'}  ({r['wall_s']} s)", flush=True)
        (out_dir / "diag.json").write_text(json.dumps(res, indent=2, default=lambda o: None
                                                      if isinstance(o, float) and not np.isfinite(o) else o))
    res["gait_gate"] = gait_gate(res)
    (out_dir / "diag.json").write_text(json.dumps(res, indent=2, default=lambda o: None
                                                  if isinstance(o, float) and not np.isfinite(o) else o))
    g = res["gait_gate"]
    print(f"[diag] gait gate: {'PASS' if g['pass'] else 'FAIL'}")
    for k, v in g["checks"].items():
        print(f"    {'ok  ' if v else 'FAIL'} {k}")
    print(f"[diag] wrote {out_dir / 'diag.json'}")


if __name__ == "__main__":
    main()
