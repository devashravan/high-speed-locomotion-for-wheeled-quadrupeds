"""Shared stability rules, gait analysis and fall forensics for the DHAV-1W evals.

Used by ``leaderboard_eval_dhav1w.py`` (the leaderboard proxy),
``eval_course_dhav1w.py`` (continuous courses) and ``stride_diag_dhav1w.py``
(gait diagnostics), so every script calls a fall, a near-fall, a bounce or a
"clean gait" the same way.

Rules (problem statement + README sec. 5)::

    fall       |roll| >= 70 deg or |pitch| >= 70 deg (the hardware cutoff), or
               the trunk touching the ground / an obstacle
    near-fall  |roll| or |pitch| >= NEAR_FALL_DEG (45): came within 25 deg of
               the cutoff. On hardware one bad step turns that into a fall.
    episode    every stretch with max(|roll|, |pitch|) >= WARN_TILT_DEG (30) is
               logged with its time, place and phase, falls or not

Angles are body Euler angles from the base rotation matrix (ZYX):
``roll = atan2(R21, R22)`` (positive = right side down) and
``pitch = asin(-R20)`` (positive = nose down).

Gait from wheel-ground contacts sampled at the physics rate (~1 kHz):

    stride     an air run >= BOUNCE_AIR_S (40 ms) between two contacts
    bounce     an air run CHATTER_AIR_S..BOUNCE_AIR_S (10-40 ms): the wheel
               re-touches right after leaving, i.e. it bounced on landing
    chatter    air runs < 10 ms: contact buzz faster than the 50 Hz policy
               (reported, not a gait feature)
    flight     all four wheels off the ground
    trot       diagonal pairs (FL-RR, FR-RL) land together: contact
               correlation >= TROT_CORR

``fall_forensics`` turns the last seconds before a fall into a structured
record and a one-paragraph narrative (where, at what speed and command, which
axis diverged and how fast, and what happened just before: a push, a turn
command, a wheel in the air, a joint at its stop, a leg hitting an obstacle).
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------- #
# Rules
# --------------------------------------------------------------------------- #
FALL_DEG = 70.0          # hardware safety cutoff, |roll| or |pitch|
NEAR_FALL_DEG = 45.0     # gate: within 25 deg of the cutoff
WARN_TILT_DEG = 30.0     # near-fall episodes are logged from here
STABLE_DEG = 15.0        # "still in control": the onset of a fall is the last time below this
BOUNCE_AIR_S = 0.040     # air run shorter than this between two contacts = a bounce, not a stride
CHATTER_AIR_S = 0.010    # shorter than this (< half a 20 ms policy tick) = contact chatter, a
                         # vibration faster than the controller (wheel hop / contact buzz)
LONG_FLIGHT_S = 0.080    # all wheels off this long = a real flight phase
TROT_CORR = 0.20         # diagonal contact correlation that counts as a trot
WHEELS = ("FL", "FR", "RL", "RR")


def roll_pitch(rot: np.ndarray) -> tuple[float, float]:
    """Body roll and pitch [rad] from a base rotation matrix (body -> world)."""
    roll = math.atan2(float(rot[2, 1]), float(rot[2, 2]))
    pitch = math.asin(-max(-1.0, min(1.0, float(rot[2, 0]))))
    return roll, pitch


def attitude_fall(roll: float, pitch: float, fall_deg: float = FALL_DEG) -> str | None:
    """Fall reason from attitude alone (radians in), None if upright enough."""
    r, p = math.degrees(roll), math.degrees(pitch)
    if abs(r) >= fall_deg and abs(r) >= abs(p):
        return f"roll {r:+.0f} deg >= {fall_deg:.0f} ({'right' if r > 0 else 'left'} side down)"
    if abs(p) >= fall_deg:
        return f"pitch {p:+.0f} deg >= {fall_deg:.0f} ({'nose down' if p > 0 else 'nose up'})"
    if abs(r) >= fall_deg:
        return f"roll {r:+.0f} deg >= {fall_deg:.0f}"
    return None


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Success rate k/n with its Wilson 95 % interval (p, lo, hi)."""
    if n <= 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    den = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, c - h), min(1.0, c + h)


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) index pairs of the True runs in a boolean array."""
    m = np.asarray(mask, dtype=bool)
    if m.size == 0:
        return []
    d = np.diff(np.concatenate(([0], m.astype(np.int8), [0])))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def _fin(v, nd=3):
    """JSON-safe rounding (NaN/inf -> None)."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return v
    return round(v, nd) if math.isfinite(v) else None


# --------------------------------------------------------------------------- #
# Attitude: episodes and per-rollout summary
# --------------------------------------------------------------------------- #
def near_fall_episodes(t, roll_deg, pitch_deg, thr: float = WARN_TILT_DEG, x=None, y=None,
                       phase=None, vx=None) -> list[dict]:
    """Every stretch with max(|roll|, |pitch|) >= ``thr``: when, where, how far."""
    t = np.asarray(t); r = np.asarray(roll_deg); p = np.asarray(pitch_deg)
    if t.size == 0:
        return []
    tilt = np.maximum(np.abs(r), np.abs(p))
    out = []
    for a, b in runs(tilt >= thr):
        k = a + int(np.argmax(tilt[a:b]))
        axis = "roll" if abs(r[k]) >= abs(p[k]) else "pitch"
        val = r[k] if axis == "roll" else p[k]
        side = (("right side down" if val > 0 else "left side down") if axis == "roll"
                else ("nose down" if val > 0 else "nose up"))
        ep = {"t0": _fin(t[a], 2), "t1": _fin(t[b - 1], 2), "duration_s": _fin(t[b - 1] - t[a], 2),
              "peak_deg": _fin(tilt[k], 1), "axis": axis, "direction": side, "t_peak": _fin(t[k], 2)}
        if x is not None:
            ep["x_m"] = _fin(np.asarray(x)[k], 2)
        if y is not None:
            ep["y_m"] = _fin(np.asarray(y)[k], 2)
        if vx is not None:
            ep["vx"] = _fin(np.asarray(vx)[k], 2)
        if phase is not None:
            ep["phase"] = str(phase[k])
        out.append(ep)
    return out


def attitude_summary(t, roll_deg, pitch_deg, x=None, fall_deg: float = FALL_DEG) -> dict:
    """Worst roll and pitch of a rollout, where they happened and the margin left."""
    t = np.asarray(t); r = np.asarray(roll_deg); p = np.asarray(pitch_deg)
    if t.size == 0:
        return {}
    kr, kp = int(np.argmax(np.abs(r))), int(np.argmax(np.abs(p)))
    worst = max(abs(r[kr]), abs(p[kp]))
    out = {"roll_max_deg": _fin(abs(r[kr]), 2), "roll_max_t": _fin(t[kr], 2),
           "pitch_max_deg": _fin(abs(p[kp]), 2), "pitch_max_t": _fin(t[kp], 2),
           "tilt_worst_deg": _fin(worst, 2), "margin_to_fall_deg": _fin(fall_deg - worst, 2)}
    if x is not None:
        xx = np.asarray(x)
        out["roll_max_x"] = _fin(xx[kr], 2)
        out["pitch_max_x"] = _fin(xx[kp], 2)
    return out


# --------------------------------------------------------------------------- #
# Gait from physics-rate wheel contacts
# --------------------------------------------------------------------------- #
def _corr(a, b):
    if a.std() < 1e-6 or b.std() < 1e-6:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def contact_gait(con: np.ndarray, dt: float) -> dict:
    """Gait statistics from a (N, 4) wheel-contact array sampled every ``dt`` s.

    Returns duty per wheel, the share of time with 0..4 wheels down, flight
    share and the longest flight, contact correlations between pairs (NaN when
    a wheel never leaves the ground, i.e. rolling), strides / bounces per
    second, the bounce share (bounces / all touchdowns) and a gait label.
    """
    c = np.asarray(con) > 0.5
    n = len(c)
    T = n * dt
    out: dict = {"window_s": _fin(T, 2)}
    if n < 20 or T <= 0:
        return out
    duty = c.mean(0)
    out["duty"] = {w: _fin(duty[i]) for i, w in enumerate(WHEELS)}
    nd = c.sum(1)
    out["wheels_down_share"] = {str(k): _fin((nd == k).mean()) for k in range(5)}
    flights = [b - a for a, b in runs(nd == 0)]
    out["flight_share"] = _fin((nd == 0).mean())
    out["longest_flight_s"] = _fin(max(flights) * dt if flights else 0.0)
    out["flights_per_s"] = _fin(sum(1 for f in flights if f * dt >= LONG_FLIGHT_S) / T)
    cf = c.astype(np.float64)
    out["contact_corr"] = {
        "FL-RR": _fin(_corr(cf[:, 0], cf[:, 3])), "FR-RL": _fin(_corr(cf[:, 1], cf[:, 2])),
        "FL-FR": _fin(_corr(cf[:, 0], cf[:, 1])), "RL-RR": _fin(_corr(cf[:, 2], cf[:, 3])),
        "FL-RL": _fin(_corr(cf[:, 0], cf[:, 2])), "FR-RR": _fin(_corr(cf[:, 1], cf[:, 3])),
    }
    n_chat = max(1, int(round(CHATTER_AIR_S / dt)))
    n_bounce = max(1, int(round(BOUNCE_AIR_S / dt)))
    strides = bounces = chatter = 0
    per = {}
    for i, w in enumerate(WHEELS):
        s_i = b_i = c_i = 0
        for a, b in runs(~c[:, i]):
            if a == 0 or b >= n:          # cut by the window: not a full air run
                continue
            L = b - a
            if L < n_chat:
                c_i += 1
            elif L < n_bounce:
                b_i += 1
            else:
                s_i += 1
        per[w] = {"strides_per_s": _fin(s_i / T, 2), "bounces_per_s": _fin(b_i / T, 2),
                  "chatter_per_s": _fin(c_i / T, 1)}
        strides += s_i; bounces += b_i; chatter += c_i
    out["per_wheel"] = per
    out["strides_per_s"] = _fin(strides / (4 * T), 2)          # per wheel
    out["bounces_per_s"] = _fin(bounces / (4 * T), 2)
    out["chatter_per_s"] = _fin(chatter / (4 * T), 1)
    # bounce share is about a stepping gait: only defined with >= 1 stride/s per wheel
    out["bounce_share"] = (_fin(bounces / (strides + bounces)) if (strides + bounces) else 0.0) \
        if strides / (4 * T) >= 1.0 else None
    diag = np.nanmean([_corr(cf[:, 0], cf[:, 3]), _corr(cf[:, 1], cf[:, 2])]) \
        if not (np.all(duty > 0.97)) else float("nan")
    out["diag_corr"] = _fin(diag)
    # contact / air run lengths (median over full runs), and the footfall order
    cr, ar, tds = [], [], []
    for i in range(4):
        for a, b in runs(c[:, i]):
            if a > 0 and b < n:
                cr.append((b - a) * dt)
            if a > 0:
                tds.append((a, i))
        ar += [(b - a) * dt for a, b in runs(~c[:, i]) if a > 0 and b < n]
    out["contact_ms_p50"] = _fin(np.median(cr) * 1e3, 1) if cr else None
    out["air_ms_p50"] = _fin(np.median(ar) * 1e3, 1) if ar else None
    out["air_ms_p05"] = _fin(np.percentile(ar, 5) * 1e3, 1) if ar else None
    out["footfall_order"] = footfall_order(tds)
    out["gait"] = gait_label(duty, out["contact_corr"], out["wheels_down_share"], out["flight_share"],
                             strides / (4 * T), chatter / (4 * T))
    return out


def footfall_order(touchdowns: list[tuple[int, int]]) -> str | None:
    """Most common cyclic order of four consecutive touchdowns of four
    different wheels, e.g. 'FL>RR>FR>RL' (None when the wheels never lift)."""
    if len(touchdowns) < 8:
        return None
    seq = [w for _, w in sorted(touchdowns)]
    counts: dict = {}
    for k in range(len(seq) - 3):
        win = seq[k:k + 4]
        if len(set(win)) < 4:
            continue
        r = win.index(0)                      # rotate so FL comes first
        key = ">".join(WHEELS[w] for w in win[r:] + win[:r])
        counts[key] = counts.get(key, 0) + 1
    return max(counts.items(), key=lambda kv: kv[1])[0] if counts else None


def gait_label(duty, corr: dict, down_share: dict | None = None, flight_share: float | None = None,
               strides_per_s: float | None = None, chatter_per_s: float | None = None) -> str:
    duty = np.asarray(duty, dtype=float)
    if np.all(duty > 0.97):
        return "rolling"
    if strides_per_s is not None and strides_per_s < 1.0:
        return "rolling, contact chatter" if (chatter_per_s or 0) > 5 else "rolling+steps"
    if down_share is not None and flight_share is not None:
        two_plus = sum(v or 0.0 for k, v in down_share.items() if int(k) >= 2)
        if flight_share >= 0.15 and two_plus < 0.15:
            return "gallop (1 wheel at a time)"
    def g(k):
        v = corr.get(k)
        return v if v is not None and np.isfinite(v) else -1.0
    diag = min(g("FL-RR"), g("FR-RL"))
    fr = min(g("FL-FR"), g("RL-RR"))
    side = min(g("FL-RL"), g("FR-RR"))
    if diag >= TROT_CORR and diag >= fr and diag >= side:
        return "trot"
    if fr >= TROT_CORR and fr >= side:
        return "bound"
    if side >= TROT_CORR:
        return "pace"
    if np.mean(duty) > 0.85:
        return "rolling+steps"
    return "irregular"


# --------------------------------------------------------------------------- #
# Fall forensics
# --------------------------------------------------------------------------- #
def _air_runs(con_frac_w: np.ndarray, t: np.ndarray) -> list[tuple[float, float]]:
    """(t_start, duration) of each airborne stretch of one wheel (policy-rate fraction < 0.5)."""
    out = []
    for a, b in runs(np.asarray(con_frac_w) < 0.5):
        out.append((float(t[a]), float(t[min(b, len(t) - 1)] - t[a])))
    return out


def fall_forensics(log: dict, *, joint_names: list[str], jrange: np.ndarray, jlimited: np.ndarray,
                   weight_n: float, reason: str, push_t: float | None = None, push_dir: float | None = None,
                   push_force: float = 250.0, scenario: str = "", extra: dict | None = None) -> dict:
    """Why and where a rollout fell, from its policy-rate log.

    ``log`` needs ``t, x, y, z, roll_deg, pitch_deg, vx_b, vy_b, wz_b, cmd_vx, cmd_vy, cmd_wz, phase``
    and, when available, ``con_frac`` (N, 4) wheel-ground contact fraction per
    tick, ``fn_peak`` (N, 4) peak normal force per wheel, ``q`` (N, 16), ``sat``
    (N, 16) torque-saturation fraction, ``body_hits`` (list of str per tick)
    and ``self_hits`` (N,).

    The record has the state at the fall, the onset (last tick below
    STABLE_DEG), the divergence time and the precursors found from one second
    before the onset. A precursor is reported only when it is UNUSUAL for this
    rollout: wheel air time, flight, touchdown force and joint-stop overrun are
    compared with the same rollout before that window (its baseline), so a
    galloping gait's normal 0.18 s swing is not blamed; chronic issues are
    tagged "(chronic)".
    """
    t = np.asarray(log["t"], dtype=float)
    if t.size == 0:
        return {"scenario": scenario, "reason": reason, "narrative": f"{scenario}: fell before the first tick"}
    k = len(t) - 1
    r = np.asarray(log["roll_deg"]); p = np.asarray(log["pitch_deg"])
    tilt = np.maximum(np.abs(r), np.abs(p))
    stable = np.flatnonzero(tilt < STABLE_DEG)
    k_on = int(stable[-1]) if stable.size else 0
    t_on = float(t[k_on])
    axis = "roll" if abs(r[k]) >= abs(p[k]) else "pitch"
    val = float(r[k] if axis == "roll" else p[k])
    if axis == "roll":
        how = "rolled " + ("right (right side down)" if val > 0 else "left (left side down)")
    else:
        how = "pitched " + ("nose down" if val > 0 else "nose up (reared)")
    phase = list(log.get("phase") or [""] * len(t))
    lo = max(0, int(np.searchsorted(t, t_on - 1.0)))
    win = slice(lo, k + 1)
    base = (t < t[lo]) & (t >= 0.0)               # this rollout before the window (after the settle)
    has_base = int(base.sum()) * (t[1] - t[0] if len(t) > 1 else 0.02) >= 1.0
    dtk = float(np.median(np.diff(t))) if len(t) > 2 else 0.02
    vx = np.asarray(log["vx_b"])
    k_1s = max(0, int(np.searchsorted(t, t[k] - 1.0)))
    rec = {
        "scenario": scenario, "reason": reason,
        "t_fall_s": _fin(t[k], 2), "x_m": _fin(log["x"][k], 2), "y_m": _fin(log["y"][k], 2),
        "z_m": _fin(log["z"][k], 3) if "z" in log else None,
        "vx_at_fall": _fin(vx[k], 2), "vx_1s_before": _fin(vx[k_1s], 2),
        "vy_at_fall": _fin(log["vy_b"][k], 2), "wz_at_fall": _fin(log["wz_b"][k], 2),
        "cmd_at_fall": [_fin(log["cmd_vx"][k], 2), _fin(log["cmd_vy"][k], 2), _fin(log["cmd_wz"][k], 2)],
        "phase_at_fall": phase[k], "phase_at_onset": phase[k_on],
        "roll_at_fall_deg": _fin(r[k], 1), "pitch_at_fall_deg": _fin(p[k], 1),
        "axis": axis, "how": how,
        "t_onset_s": _fin(t_on, 2), "divergence_s": _fin(t[k] - t_on, 2),
    }
    if k - lo > 2:
        rr = np.gradient(r[win], dtk); pr = np.gradient(p[win], dtk)
        rec["peak_roll_rate_dps"] = _fin(np.abs(rr).max(), 0)
        rec["peak_pitch_rate_dps"] = _fin(np.abs(pr).max(), 0)
    pre: list[str] = []
    # ---- disturbances and commands ----
    if push_t is not None and push_t <= t[k] and t[k] - push_t <= 3.0:
        pre.append(f"lateral push {push_force:.0f} N toward {'left' if (push_dir or 1) > 0 else 'right'} at "
                   f"t={push_t:.2f} s ({t[k] - push_t:.2f} s before the fall)")
    cwz = np.asarray(log["cmd_wz"])[win]
    if cwz.size and np.abs(cwz).max() > 0.15:
        pre.append(f"yaw command up to {cwz[np.argmax(np.abs(cwz))]:+.2f} rad/s "
                   f"(needs ~{abs(vx[k]) * np.abs(cwz).max():.1f} m/s^2 lateral)")
    cvx = np.asarray(log["cmd_vx"])[win]
    if cvx.size and (cvx.max() - cvx.min()) > 0.5:
        pre.append(f"throttle change {cvx[0]:.1f} -> {cvx[-1]:.1f} m/s")
    # ---- wheels: air time / flight longer than this rollout's normal ----
    con = log.get("con_frac")
    if con is not None and len(con) > k:
        con = np.asarray(con)
        air_base = []
        if has_base:
            for i in range(4):
                air_base += [(b - a) * dtk for a, b in runs(con[base, i] < 0.5)]
        typ_air = float(np.median(air_base)) if air_base else 0.0
        air_thr = max(0.12, 1.6 * typ_air)
        rec["typical_air_s"] = _fin(typ_air, 3)
        tw = t[win]
        for i, w in enumerate(WHEELS):
            air = _air_runs(con[win, i], tw)
            if air:
                ts, dur = max(air, key=lambda a: a[1])
                if dur >= air_thr:
                    pre.append(f"{w} wheel airborne {dur:.2f} s from t={ts:.2f}"
                               + (f" (normal swing {typ_air:.2f} s)" if typ_air > 0 else ""))
        rec["wheels_air_at_onset"] = [w for i, w in enumerate(WHEELS) if con[k_on, i] < 0.5]
        rec["wheels_air_at_fall"] = [w for i, w in enumerate(WHEELS) if con[k, i] < 0.5]
        nd_b = (con[base] >= 0.5).sum(1) if has_base else np.array([])
        fl_b = [(b - a) * dtk for a, b in runs(nd_b == 0)] if nd_b.size else []
        fl_thr = max(LONG_FLIGHT_S, 1.6 * (np.percentile(fl_b, 90) if fl_b else 0.0))
        nd = (con[win] >= 0.5).sum(1)
        fl = [(b - a) * dtk for a, b in runs(nd == 0)]
        if fl and max(fl) >= fl_thr:
            pre.append(f"all four wheels off the ground for {max(fl):.2f} s")
    fn = log.get("fn_peak")
    if fn is not None and len(fn) > k and weight_n > 0:
        fn = np.asarray(fn)
        fnw = fn[win]
        ref = float(np.percentile(fn[base], 99)) if has_base and fn[base].size else 0.0
        if fnw.size:
            i, j = np.unravel_index(int(np.argmax(fnw)), fnw.shape)
            if fnw[i, j] > max(2.0 * weight_n, 1.3 * ref):
                pre.append(f"hard touchdown {WHEELS[j]} {fnw[i, j]:.0f} N ({fnw[i, j] / weight_n:.1f}x body weight"
                           + (f", normal peak {ref / weight_n:.1f}x" if ref > 0 else "") + f") at t={t[lo + i]:.2f}")
    # ---- joints ----
    q = log.get("q")
    if q is not None and len(q) > k:
        q = np.asarray(q)
        lim = np.asarray(jlimited, dtype=bool)
        jr = np.asarray(jrange)
        names = [n for n, l in zip(joint_names, lim) if l]
        marg = np.minimum(q[win][:, lim] - jr[lim, 0], jr[lim, 1] - q[win][:, lim])
        marg_b = (np.minimum(q[base][:, lim] - jr[lim, 0], jr[lim, 1] - q[base][:, lim])
                  if has_base else np.zeros((0, marg.shape[1])))
        past = []
        for c in range(marg.shape[1]):
            if marg[:, c].min() < 0:
                chronic = marg_b.size > 0 and (marg_b[:, c] < 0).mean() > 0.02
                past.append((names[c], float(marg[:, c].min()), chronic))
        if past:
            past.sort(key=lambda a: a[1])
            pre.append("past joint stop: " + ", ".join(f"{n} {m * 1e3:+.0f} mrad{' (chronic)' if ch else ''}"
                                                       for n, m, ch in past[:4]))
        rec["joints_past_stop"] = [{"joint": n, "margin_rad": _fin(m), "chronic": ch} for n, m, ch in past]
    sat = log.get("sat")
    if sat is not None and len(sat) > k:
        sat = np.asarray(sat)
        s = sat[win].mean(0)
        sb = sat[base].mean(0) if has_base else np.zeros_like(s)
        hot = [(joint_names[i], float(s[i]), bool(sb[i] > 0.3)) for i in np.argsort(-s)
               if s[i] > 0.3 and "wheel" not in joint_names[i]]
        if hot:
            pre.append("torque-saturated: " + ", ".join(f"{n} {f:.0%}{' (chronic)' if ch else ''}"
                                                        for n, f, ch in hot[:4]))
        rec["saturated_joints"] = [{"joint": n, "frac": _fin(f), "chronic": ch} for n, f, ch in hot]
    hits = log.get("body_hits")
    if hits is not None and len(hits) > k:
        seen = {}
        for i in range(lo, k + 1):
            for h in (hits[i] or "").split(";"):
                if h and h not in seen:
                    seen[h] = float(t[i])
        if seen:
            first = sorted(seen.items(), key=lambda a: a[1])
            pre.append("non-wheel contact with terrain: " + ", ".join(f"{n} at t={ti:.2f}" for n, ti in first[:4]))
        rec["body_hits"] = [{"geom": n, "t": _fin(ti, 2)} for n, ti in sorted(seen.items(), key=lambda a: a[1])]
    sh = log.get("self_hits")
    if sh is not None and len(sh) > k and np.asarray(sh)[win].sum() > 0:
        pre.append(f"self-collision ({int(np.asarray(sh)[win].sum())} contact samples)")
    if extra:
        rec.update(extra)
    rec["precursors"] = pre
    where = f"x={rec['x_m']} m, y={rec['y_m']:+.2f} m" if rec.get("y_m") is not None else f"x={rec['x_m']} m"
    head = (f"{scenario}: FELL at t={rec['t_fall_s']} s ({rec['phase_at_fall']}), {where}, "
            f"vx {rec['vx_at_fall']} m/s (cmd {rec['cmd_at_fall'][0]} / {rec['cmd_at_fall'][1]} / "
            f"{rec['cmd_at_fall'][2]}). {how.capitalize()}: {reason}. Last upright (<{STABLE_DEG:.0f} deg) "
            f"at t={rec['t_onset_s']} s ({rec['phase_at_onset']}), {rec['divergence_s']} s before the fall.")
    rec["narrative"] = head + (" Before it: " + "; ".join(pre) + "." if pre else " No precursor found (no push, "
                               "turn, unusual airborne wheel, joint stop or obstacle contact): a gait instability.")
    return rec


TRACE_KEYS = ("t", "phase", "x", "y", "z", "vx_b", "vy_b", "wz_b", "cmd_vx", "cmd_vy", "cmd_wz",
              "roll_deg", "pitch_deg", "tilt_deg", "power")


def write_trace(path: Path, log: dict, k0: int = 0, k1: int | None = None, joint_names=None) -> None:
    """Policy-rate CSV of a rollout window: base state, command, attitude, wheel
    contacts (fraction of the tick), peak normal force, joint positions, the
    largest torque-saturation fraction and any non-wheel terrain contact."""
    n = len(log["t"])
    k1 = n if k1 is None else min(n, k1)
    k0 = max(0, k0)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = [k for k in TRACE_KEYS if k in log]
    con = log.get("con_frac"); fn = log.get("fn_peak"); q = log.get("q"); sat = log.get("sat")
    hits = log.get("body_hits")
    hdr = list(keys)
    if con is not None:
        hdr += [f"con_{w}" for w in WHEELS]
    if fn is not None:
        hdr += [f"fn_{w}" for w in WHEELS]
    if q is not None and joint_names is not None:
        hdr += [f"q_{j}" for j in joint_names]
    if sat is not None:
        hdr += ["sat_max"]
    if hits is not None:
        hdr += ["body_hits"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(hdr)
        for i in range(k0, k1):
            row = []
            for kk in keys:
                v = log[kk][i]
                row.append(v if isinstance(v, str) else f"{float(v):.4f}")
            if con is not None:
                row += [f"{float(v):.2f}" for v in con[i]]
            if fn is not None:
                row += [f"{float(v):.0f}" for v in fn[i]]
            if q is not None and joint_names is not None:
                row += [f"{float(v):.4f}" for v in q[i]]
            if sat is not None:
                row.append(f"{float(np.max(sat[i])):.2f}")
            if hits is not None:
                row.append(hits[i] or "")
            w.writerow(row)
