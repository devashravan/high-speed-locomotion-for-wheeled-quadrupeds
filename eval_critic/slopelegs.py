"""Slope battery analysis (agreed plan, plans/rl_ownfast/28_slope_legs_discussion.md).

    python eval_critic/slopelegs.py table r7t2_70 r8l_leg_60 [--law flip]
    python eval_critic/slopelegs.py paired r7t2_70 r8l_leg_60 [--law flip]      # B vs A (A = reference)

Segmentation: climb / descent by the surveyed ramp x ranges of the track (meta: track_segments, args.slope_ramp;
plateau 1 m), with 0.5 m excluded at each end of every ramp (transitions); stalled samples count. Speed v_h is the
horizontal speed along the track (d px / dt). Slip per contacting wheel ~ rim speed minus the along-slope body speed,
over wheels in contact most of the sample window (wheel_air < 0.5; the contact flag chatters). Leg / wheel power = tau x joint speed.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent / "analysis" / "slopebat"
LEGS = [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14]
WHEELS = [3, 7, 11, 15]
TRIM = 0.5
PLATEAU = 1.0
NAME = re.compile(r"^g(?P<deg>\d+)_r(?P<ramp>[\d.]+)_v(?P<v>\d+)_lat(?P<ms>\d+)_s(?P<seed>\d+)$")


def ramps(meta):
    R = float(meta["args"].get("slope_ramp", 2.0))
    up, dn = [], []
    for kind, x0, x1 in meta["track_segments"]:
        if kind != "slope":
            continue
        hill = 2 * R + PLATEAU
        xp = x0 + 1.0
        while xp + hill <= x1 - 0.5:
            up.append((xp + TRIM, xp + R - TRIM))
            dn.append((xp + R + PLATEAU + TRIM, xp + 2 * R + PLATEAU - TRIM))
            xp += hill + PLATEAU
    return up, dn


def _in(px, iv):
    m = np.zeros_like(px, dtype=bool)
    for a, b in iv:
        m |= (px >= a) & (px <= b)
    return m


def run_metrics(d: Path):
    if not (d / "timeseries.npz").exists():
        return None
    rep = json.loads((d / "metrics.json").read_text())
    meta, m = rep["meta"], rep["metrics"]
    t = np.load(d / "timeseries.npz")
    deg = float(meta["args"]["slope_deg"])
    th = math.radians(deg)
    cmd = float(np.max(t["cmd_vx"]))
    up, dn = ramps(meta)
    px = t["px"]
    vh = np.gradient(px, t["t"])
    P = t["tau"] * t["jvel"]
    out = {"completed": bool(m.get("completed")) and not m.get("fell") and not m.get("self_collision"),
           "fell": bool(m.get("fell")), "limb": float(np.sum(t["body_contacts"])), "cmd": cmd}
    for name, iv, sgn in (("asc", up, 1.0), ("desc", dn, -1.0)):
        k = _in(px, iv)
        if k.sum() < 3:
            continue
        v = vh[k]
        out[f"{name}_v"] = float(v.mean())
        out[f"{name}_mae"] = float(np.abs(v - cmd).mean())
        out[f"{name}_over_p95"] = float(np.percentile(v - cmd, 95))
        out[f"{name}_leg_net"] = float(P[k][:, LEGS].sum(1).mean())
        out[f"{name}_leg_pos"] = float(np.clip(P[k][:, LEGS], 0, None).sum(1).mean())
        out[f"{name}_wheel_net"] = float(P[k][:, WHEELS].sum(1).mean())
        along = v / math.cos(th)
        rim = t["jvel"][k][:, WHEELS] * 0.086
        cont = t["wheel_air"][k] < 0.5          # in contact for most of the sample window (contact chatters)
        s = (rim - along[:, None])[cont]
        out[f"{name}_slip"] = float(s.mean()) if s.size else float("nan")
        # terrain-relative attitude error: aligned body has pitch = -sgn * theta (nose up on the climb)
        out[f"{name}_pitch_err_p95_deg"] = float(np.percentile(np.abs(np.degrees(t["pitch"][k] + sgn * th)), 95))
        out[f"{name}_roll_p95_deg"] = float(np.percentile(np.abs(np.degrees(t["roll"][k])), 95))
    return out


def load(label, law):
    res = {}
    base = ROOT / label / law
    if not base.exists():
        return res
    for d in sorted(base.iterdir()):
        r = run_metrics(d)
        if r is not None:
            res[d.name] = r
    return res


def _key(name):
    mt = NAME.match(name)
    return None if mt is None else (int(mt["deg"]), float(mt["ramp"]), int(mt["v"]), int(mt["ms"]), int(mt["seed"]))


def table(labels, law):
    cols = ("asc_v", "desc_v", "desc_mae", "desc_over_p95", "asc_leg_net", "asc_leg_pos", "asc_wheel_net", "asc_slip",
            "desc_leg_net", "asc_pitch_err_p95_deg", "desc_pitch_err_p95_deg")
    print("| label | grade | ramp | cmd | ms | n | ok | " + " | ".join(cols) + " |")
    print("|" + "---|" * (7 + len(cols)))
    for lab in labels:
        R = load(lab, law)
        g = defaultdict(list)
        for n, r in R.items():
            k = _key(n)
            if k:
                g[k[:4]].append(r)
        for k in sorted(g):
            rs = g[k]
            vals = []
            for c in cols:
                x = [r[c] for r in rs if c in r and np.isfinite(r[c])]
                vals.append(f"{np.mean(x):.2f}" if x else "")
            print(f"| {lab} | {k[0]} | {k[1]:g} | {k[2]} | {k[3]} | {len(rs)} | {sum(r['completed'] for r in rs)} | "
                  + " | ".join(vals) + " |")
        st = {n: r for n, r in R.items() if n.startswith("stress_")}
        if st:
            print(f"| {lab} stress | | | | | {len(st)} | {sum(r['completed'] for r in st.values())} | "
                  + " ".join(n for n, r in st.items() if not r["completed"]) + " |")


def _boot(a, b, n=4000, seed=0):
    """Paired bootstrap of mean(b) / mean(a) - 1 over pairs; returns (gain, lo95, hi95)."""
    a, b = np.asarray(a), np.asarray(b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    g = b[idx].mean(1) / a[idx].mean(1) - 1.0
    return float(b.mean() / a.mean() - 1.0), float(np.percentile(g, 2.5)), float(np.percentile(g, 97.5))


def paired(A, B, law):
    """B vs A per (grade, ramp, cmd, delay); each pair is one seed of the same case (bootstrap over seeds)."""
    RA, RB = load(A, law), load(B, law)
    common = sorted(set(RA) & set(RB))
    print(f"{B} vs {A} ({law}): {len(common)} paired runs")
    g = defaultdict(list)
    for n in common:
        k = _key(n)
        if k:
            g[k[:4]].append(n)
    print("| grade | ramp | cmd | ms | seeds | climb A | climb B | gain | 95% CI | desc MAE A | desc MAE B | MAE diff | 95% CI | p95 over B |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k in sorted(g):
        ns = g[k]
        row = f"| {k[0]} | {k[1]:g} | {k[2]} | {k[3]} | {len(ns)} |"
        c = [n for n in ns if "asc_v" in RA[n] and "asc_v" in RB[n]]
        if c:
            a, b = [RA[n]["asc_v"] for n in c], [RB[n]["asc_v"] for n in c]
            gain, lo, hi = _boot(a, b)
            row += f" {np.mean(a):.2f} | {np.mean(b):.2f} | {100 * gain:+.1f} % | [{100 * lo:+.1f}, {100 * hi:+.1f}] |"
        else:
            row += " | | | |"
        d = [n for n in ns if "desc_mae" in RA[n] and "desc_mae" in RB[n]]
        if d:
            a, b = np.array([RA[n]["desc_mae"] for n in d]), np.array([RB[n]["desc_mae"] for n in d])
            rng = np.random.default_rng(1)
            idx = rng.integers(0, len(d), size=(4000, len(d)))
            bd = (b - a)[idx].mean(1)
            row += (f" {a.mean():.2f} | {b.mean():.2f} | {float((b - a).mean()):+.2f} | "
                    f"[{np.percentile(bd, 2.5):+.2f}, {np.percentile(bd, 97.5):+.2f}] | "
                    f"{np.mean([RB[n]['desc_over_p95'] for n in d]):.2f} |")
        else:
            row += " | | | | |"
        print(row)
    falls = [n for n in common if RA[n]["completed"] and RB[n]["fell"]]
    other = [n for n in common if RA[n]["completed"] and not RB[n]["completed"] and not RB[n]["fell"]]
    print(f"new FALLS (A completed, B fell): {len(falls)} {' '.join(falls[:30])}")
    print(f"new other failures (A completed, B not completed, no fall): {len(other)} {' '.join(other[:30])}")
    print(f"falls total A / B: {sum(RA[n]['fell'] for n in common)} / {sum(RB[n]['fell'] for n in common)}")
    limb = [n for n in common if RB[n]["limb"] > RA[n]["limb"]]
    print(f"cases with more limb-contact samples in B: {len(limb)} {' '.join(limb[:20])}")
    for c in ("asc_pitch_err_p95_deg", "desc_pitch_err_p95_deg", "asc_roll_p95_deg", "desc_roll_p95_deg"):
        bad = [n for n in common if c in RA[n] and c in RB[n] and RB[n][c] > RA[n][c] + 3.0]
        x = [RB[n][c] - RA[n][c] for n in common if c in RA[n] and c in RB[n]]
        if x:
            print(f"{c}: B - A mean {np.mean(x):+.2f} deg; cases worse by > 3 deg: {len(bad)} {' '.join(bad[:15])}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("table", "paired"))
    ap.add_argument("labels", nargs="+")
    ap.add_argument("--law", default="flip")
    a = ap.parse_args()
    if a.mode == "table":
        table(a.labels, a.law)
    else:
        assert len(a.labels) == 2, "paired needs A B"
        paired(a.labels[0], a.labels[1], a.law)


if __name__ == "__main__":
    main()
