"""Reduce deploy_audit.sh outputs to the xTerra review-meet rubric (collab/XTERRA_REVIEW_MEET.md), one column per
audit dir, with Codex's provisional PASS thresholds (rounds 36-37; the numeric margins are guesses, only "zero
falls / self-contacts" is the judge's own rule).

    python deploy_audit.py <dir> [<dir> ...]

Performance rows are the median over seeds 0-2 of each case; safety rows look at EVERY run. Joint order FL, FR,
RL, RR x (hip, thigh, calf, wheel); nominal height 0.44049 m; positive pitch = nose down. Windows are anchored
on the logged command: onset = first tick with a non-zero command (the start of a ramp when --ramp-s is used).
Not measured here: wheel / hip / COM geometry by forward kinematics, knee clearance, front contact duty.
A cell marked ``F-uK`` fails because K of its seeds are undefined (run missing or cut short by a fall).
"""
import json
import os
import sys

import numpy as np

NOMINAL_H = 0.44049
HIP, THIGH, CALF = [0, 4, 8, 12], [1, 5, 9, 13], [2, 6, 10, 14]
LEGS = HIP + THIGH + CALF
SEEDS = (0, 1, 2)
BASE_CASES = ["stand", "vx2", "vx4", "vx6", "vyp", "vym", "wz0", "wz3", "stop", "load4", "loadF6"]
ROLL_CASES = ["roll6", "rollF6"]          # only in the step (ramp 0) audit, where all six runs are REQUIRED
TRACE_KEYS = ("t", "px", "py", "height", "yaw", "roll", "pitch", "vx", "vy", "wz", "cmd_vx", "cmd_vy", "cmd_wz",
              "jpos", "jvel", "grf_foot_max")
# seconds each case must cover (its --duration; the log also holds the settle time before it)
DUR = {"stand": 10, "vx2": 14, "vx4": 14, "vx6": 14, "vyp": 8, "vym": 8, "wz0": 8, "wz3": 10, "stop": 11,
       "load4": 12, "loadF6": 12, "roll6": 13, "rollF6": 13}
_CACHE = {}


def rec(root, case, s):
    key = (root, case, s)
    if key not in _CACHE:
        d = os.path.join(root, f"{case}_s{s}")
        try:
            m = json.load(open(os.path.join(d, "metrics.json")))["metrics"]
            z = dict(np.load(os.path.join(d, "timeseries.npz"), allow_pickle=True))
            t = np.asarray(z["t"], dtype=float)
            n = len(t)
            ok = (n > 10 and np.all(np.diff(t) > 0)
                  and all(len(z[k]) >= n - 1 and np.all(np.isfinite(np.asarray(z[k], dtype=float)))
                          for k in TRACE_KEYS))
            # r39: a rollout that stopped early (a fall) is a valid SAFETY record, but every gated metric of
            # that seed is undefined - the third field says whether the full duration is covered.
            complete = bool(ok and t[-1] >= DUR[case] - 0.1)
            _CACHE[key] = (m, z, complete) if ok else None   # a broken or non-finite trace is a missing record
        except Exception:
            _CACHE[key] = None
    return _CACHE[key]


def onset_i(z):
    c = np.abs(z["cmd_vx"]) + np.abs(z["cmd_vy"]) + np.abs(z["cmd_wz"])
    on = np.nonzero(c > 0.05)[0]
    return int(on[0]) if on.size else 0


def win(z, a, b):
    t = z["t"]
    t0 = t[onset_i(z)]
    return (t >= t0 + a) & (t < t0 + b)


def jwin(z, a, b):
    return win(z, a, b)[: len(z["jvel"])]


def jacc(z):
    jv, t = np.asarray(z["jvel"]), np.asarray(z["t"])
    n = min(len(jv), len(t))
    return np.gradient(jv[:n], t[:n], axis=0) if n > 2 else np.zeros_like(jv)


def heading_exc(z):
    y = np.unwrap(np.asarray(z["yaw"]))
    i = onset_i(z)
    return float(np.degrees(np.max(np.abs(y[i:] - y[i])))) if len(y) > i else float("nan")


def stand_exc(z):
    return float(100 * np.max(np.hypot(z["px"] - z["px"][0], z["py"] - z["py"][0])))


def brake_time(z, hold=0.25, thr=0.2):
    """Seconds from the stop keyframe (the first tick on which the logged forward command drops, i.e. the
    start of the stop ramp when --ramp-s is used) until planar speed stays below ``thr`` for ``hold`` s."""
    t = np.asarray(z["t"])
    c = np.asarray(z["cmd_vx"])
    drop = np.nonzero((np.diff(c) < -1e-9) & (c[:-1] > 0.5))[0]
    if not drop.size:
        return float("nan")
    t_key = t[drop[0] + 1]
    sp = np.hypot(z["vx"], z["vy"])
    for i in np.nonzero(t >= t_key)[0]:
        j = np.searchsorted(t, t[i] + hold - 1e-9)        # first tick a full ``hold`` seconds later
        if j >= len(t):
            break                                           # the trace does not cover the hold any more
        if np.all(sp[i:j + 1] < thr):
            return float(t[i] - t_key)
    return float("nan")


def foot_bw(m, z, a, b, q):
    """Per-tick peak wheel normal force in the window, in body weights (q = percentile, 100 = peak)."""
    n_bw = m.get("grf_foot_peak_N", np.nan) / max(m.get("grf_foot_peak_bw", np.nan), 1e-9)
    g = np.asarray(z["grf_foot_max"])
    w = win(z, a, b)[: len(g)]
    return float(np.percentile(g[w], q) / n_bw) if w.any() and np.isfinite(n_bw) else float("nan")


def hip_p95(z):
    jp = np.asarray(z["jpos"])[:, HIP]
    w = jwin(z, 4, 99)
    return float(np.max(np.percentile(np.abs(jp[w]), 95, axis=0))) if w.any() else float("nan")


# (label, cases, fn(m, z), (op, limit) or None, aggregation over runs)
def rows():
    R = []
    add = lambda *a: R.append(a)   # noqa: E731
    add("stand: peak excursion in 10 s [cm]", ["stand"], lambda m, z: stand_exc(z), ("<=", 2.0), "median")
    add("stand: height - nominal [cm]", ["stand"], lambda m, z: 100 * (np.mean(z["height"][50:]) - NOMINAL_H), ("abs<=", 5.0), "median")
    for V, acc_lim in ((2, 80.0), (4, 100.0), (6, 240.0)):
        c = [f"vx{V}"]
        add(f"vx{V}: steady speed error (MAE) [m/s]", c, lambda m, z, V=V: np.mean(np.abs(z["vx"][win(z, 4, 99)] - V)), ("<=", 0.35), "median")
        add(f"vx{V}: heading excursion [deg]", c, lambda m, z: heading_exc(z), ("<=", 5.0), "median")
        add(f"vx{V}: steady height - nominal [cm]", c, lambda m, z: 100 * (np.mean(z["height"][win(z, 4, 99)]) - NOMINAL_H), ("abs<=", 5.0), "median")
        add(f"vx{V}: steady height SD [cm]", c, lambda m, z: 100 * np.std(z["height"][win(z, 4, 99)]), ("<=", 2.5), "median")
        add(f"vx{V}: launch nose-down peak [deg]", c, lambda m, z: np.degrees(np.max(z["pitch"][win(z, 0, 5)])), ("<=", 10.0), "median")
        add(f"vx{V}: onset leg accel peak, first 0.5 s [rad/s2]", c, lambda m, z: np.max(np.abs(jacc(z)[:, LEGS][jwin(z, 0, 0.5)])), ("<=", acc_lim), "median")
        add(f"vx{V}: hip |angle| p95, worst leg [rad]", c, lambda m, z: hip_p95(z), ("<=", 0.20), "median")
        add(f"vx{V}: COT steady", c, lambda m, z: m.get("cot_steady", np.nan), None, "median")
    c = ["vx4"]
    add("vx4: leg joint speed RMS [rad/s]", c, lambda m, z: np.sqrt(np.mean(np.asarray(z["jvel"])[:, LEGS][jwin(z, 4, 99)] ** 2)), ("<=", 3.0), "median")
    add("vx4: leg joint accel RMS [rad/s2]", c, lambda m, z: np.sqrt(np.mean(jacc(z)[:, LEGS][jwin(z, 4, 99)] ** 2)), ("<=", 90.0), "median")
    add("vx4: steady wheel force peak [x body weight]", c, lambda m, z: foot_bw(m, z, 4, 99, 100), ("<=", 2.0), "median")
    add("vx4: steady wheel force p95 [x body weight]", c, lambda m, z: foot_bw(m, z, 4, 99, 95), None, "median")
    add("vx6: leg joint accel RMS [rad/s2]", ["vx6"], lambda m, z: np.sqrt(np.mean(jacc(z)[:, LEGS][jwin(z, 4, 99)] ** 2)), None, "median")
    add("vx6: steady wheel force peak [x body weight]", ["vx6"], lambda m, z: foot_bw(m, z, 4, 99, 100), None, "median")
    for c, sgn in (("vyp", "+"), ("vym", "-")):
        add(f"vy {sgn}0.5: speed error (MAE) [m/s]", [c], lambda m, z: np.mean(np.abs(z["vy"][win(z, 2, 99)] - z["cmd_vy"][win(z, 2, 99)])), ("<=", 0.20), "median")
        add(f"vy {sgn}0.5: heading excursion [deg]", [c], lambda m, z: heading_exc(z), ("<=", 5.0), "median")
        add(f"vy {sgn}0.5: |roll| peak [deg]", [c], lambda m, z: np.degrees(np.max(np.abs(z["roll"][win(z, 0, 99)]))), ("<=", 6.0), "median")
    add("yaw 1.0 in place: error (MAE) [rad/s]", ["wz0"], lambda m, z: np.mean(np.abs(z["wz"][win(z, 2, 99)] - 1.0)), ("<=", 0.15), "median")
    add("yaw 1.0 at 3 m/s: error (MAE) [rad/s]", ["wz3"], lambda m, z: np.mean(np.abs(z["wz"][win(z, 5, 99)] - 1.0)), ("<=", 0.35), "median")
    add("stop from 4: time to < 0.2 m/s held 0.25 s [s]", ["stop"], lambda m, z: brake_time(z), ("<=", 1.0), "median")
    add("stop from 4: nose-down peak [deg]", ["stop"], lambda m, z: np.degrees(np.max(z["pitch"][win(z, 5.9, 99)])), None, "median")
    add("10 kg 4 m/s: launch nose-down peak [deg]", ["load4"], lambda m, z: np.degrees(np.max(z["pitch"][win(z, 0, 5)])), ("<=", 12.0), "median")
    add("10 kg x+7 to 6 m/s: launch nose-down peak [deg]", ["loadF6"], lambda m, z: np.degrees(np.max(z["pitch"][win(z, 0, 5)])), ("<=", 12.0), "median")
    add("rolling launch to 6: nose-down peak [deg]", ["roll6"], lambda m, z: np.degrees(np.max(z["pitch"][win(z, 0, 6)])), ("<=", 10.0), "median")
    add("rolling launch to 6, 10 kg x+7: nose-down peak [deg]", ["rollF6"], lambda m, z: np.degrees(np.max(z["pitch"][win(z, 0, 6)])), ("<=", 12.0), "median")
    return R


def passes(v, thr):
    if thr is None:
        return None
    if not np.isfinite(v):
        return False
    op, lim = thr
    return abs(v) <= lim if op == "abs<=" else v <= lim


def audit(root):
    out = []
    has_roll = "_ramp" not in os.path.basename(os.path.normpath(root))     # step audit: rolling runs required
    cases = BASE_CASES + (ROLL_CASES if has_roll else [])
    n_clear = 0
    # ---- safety: every run
    n_missing = n_unsafe = 0
    names = []
    clear = []
    for c in cases:
        for s in SEEDS:
            r = rec(root, c, s)
            if r is None:
                n_missing += 1
                continue
            m = r[0]
            if m.get("fell") or m.get("self_collision") or m.get("body_contact") or not r[2]:
                n_unsafe += 1
                names.append(f"{c}_s{s}")
            mc = m.get("min_clearance_m")
            if mc is not None and np.isfinite(mc):
                clear.append(100 * mc)
                n_clear += 1
    out.append((f"runs of {3 * len(cases)}: missing", float(n_missing), ("<=", 0.0), 0))
    out.append(("runs with a fall, self-contact, trunk / leg strike or cut short"
                + (f" ({', '.join(names[:4])})" if names else ""), float(n_unsafe), ("<=", 0.0), 0))
    out.append(("closest self clearance, worst run [cm]", float(min(clear)) if clear else float("nan"), (">=", 2.0), 0))
    # the evaluator reports no clearance when no leg pair comes inside its probe range (e.g. standing still)
    out.append(("runs with a clearance reading", float(n_clear), None, 0))
    for label, cs, fn, thr, _agg in rows():
        if cs[0] in ROLL_CASES and not has_roll:
            out.append((label, None, None, 0))
            continue
        vals = []
        for c in cs:
            for s in SEEDS:
                r = rec(root, c, s)
                if r is None or not r[2]:
                    continue                       # missing or cut short: this seed is undefined
                try:
                    v = float(fn(r[0], r[1]))
                except Exception:
                    v = float("nan")
                if np.isfinite(v):
                    vals.append(v)
        # r39: a gated line with an undefined seed fails; the median never hides one
        out.append((label, float(np.median(vals)) if vals else float("nan"), thr, len(cs) * len(SEEDS) - len(vals)))
    return out


def verdict(v, thr, n_undef=0):
    if v is None or thr is None:
        return None
    if n_undef:
        return False
    if thr[0] == ">=":
        return bool(np.isfinite(v) and v >= thr[1])
    return passes(v, thr)


def main(dirs):
    cols = [audit(d) for d in dirs]
    names = [os.path.basename(os.path.normpath(d)).replace("audit_", "") for d in dirs]
    w = max(len(r[0]) for c in cols for r in c)
    cw = max(18, max(len(n) for n in names) + 1)
    print(f"{'rubric metric':{w}s} | {'limit':>9s} | " + " | ".join(f"{n:>{cw}s}" for n in names))
    fails = [0] * len(cols)
    checked = [0] * len(cols)
    for i in range(len(cols[0])):
        label = max((c[i][0] for c in cols), key=len)
        thr = next((c[i][2] for c in cols if c[i][2] is not None), None)
        lim = "" if thr is None else f"{thr[0].replace('abs', '|x|')}{thr[1]:g}"
        cells = []
        for j, c in enumerate(cols):
            v = c[i][1]
            if v is None:
                cells.append(f"{'-':>{cw}s}")
                continue
            ok = verdict(v, c[i][2], c[i][3])
            if ok is not None:
                checked[j] += 1
                fails[j] += 0 if ok else 1
            tag = "" if ok is None else ("  ok" if ok else (f" F-u{c[i][3]}" if c[i][3] else " FAIL"))
            cells.append(f"{v:{cw - 5}.3f}{tag:5s}")
        print(f"{label:{w}s} | {lim:>9s} | " + " | ".join(cells))
    print(f"{'threshold lines failed / checked':{w}s} | {'':>9s} | " +
          " | ".join(f"{f'{fails[j]} / {checked[j]}':>{cw}s}" for j in range(len(cols))))
    for j, n in enumerate(names):
        print(f"AUDIT {n}: {'PASS' if fails[j] == 0 else 'FAIL'} ({fails[j]} of {checked[j]} lines)")


if __name__ == "__main__":
    main(sys.argv[1:])
