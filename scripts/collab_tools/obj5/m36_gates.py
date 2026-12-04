"""m36 gate report against m35 @6698 (paired seeds 0-11), with the team lead's rough-ground MEAN-speed targets (4 Dec):
10 cm blocks >= 3.0 (stretch 3.5) as 100 m / time over CLEAN runs (Codex 256 metric; failures counted against all starts),
mild rough clearly faster (teacher level: uneven 4 cm >= 3.8, blocks 5 cm >= 3.2), and nothing else worse:
flat 100 m within 1 % of m35 @6698, slopes, payload, push / brake gap, commands. Motor rules: laptop (rt_rules.py).
Usage: python m36_gates.py <iteration> [reference label, default m35_6698]"""
import json, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__))
IT = sys.argv[1]
REFL = sys.argv[2] if len(sys.argv) > 2 else "m35_6698"
def load(*labels):
    out = []
    for a in labels:
        p = os.path.join(H, f"zero5_{a}.json")
        if os.path.exists(p):
            out += [r for r in json.load(open(p)) if "err" not in r]
    return out
NEW, REF = load(os.environ.get("XT_LABEL", f"m36_{IT}")), load(REFL)
def sel(R, c, W):
    return [r for r in R if r["cell"] == c and r["W"] == W]
def fails(rr):
    return sum(r["selfc"] or r["fell"] or not r["ok"] for r in rr)
def clean_speed(rr, dist=100.0):
    ok = [r for r in rr if r["ok"] and np.isfinite(r.get("time", np.nan))]
    return (float(np.mean([dist / r["time"] for r in ok])) if ok else float("nan")), len(ok)
def m(rr, k):
    return float(np.nanmean([r.get(k, np.nan) for r in rr])) if rr else float("nan")
def gmin(rr):
    return min([r["gap"] for r in rr] or [np.nan])
rows, bad = [], []
def gate(name, ok, detail):
    rows.append((name, "PASS" if ok else "FAIL", detail))
    if not ok:
        bad.append(name)
for W in (35, 34, 33):
    rr, r0 = sel(NEW, "blocks10", W), sel(REF, "blocks10", W)
    v, n = clean_speed(rr); v0, n0 = clean_speed(r0)
    gate(f"blocks10 W{W} clean mean >= 3.0 m/s", v >= 3.0, f"{v:.2f} m/s on {n}/{len(rr)} clean (ref {v0:.2f}, {n0}/{len(r0)}); worst gap {gmin(rr):.0f}")
    gate(f"blocks10 W{W} failures <= ref + 1", bool(rr) and fails(rr) <= fails(r0) + 1, f"{fails(rr)} vs {fails(r0)}")
for c, thr, dist in (("un4c7", 3.8, 60.0), ("blk5c7", 3.2, 100.0), ("un2c7", 4.9, 60.0), ("un8c7", 2.4, 60.0)):
    rr, r0 = sel(NEW, c, 34), sel(REF, c, 34)
    v, n = clean_speed(rr, dist); v0, n0 = clean_speed(r0, dist)
    gate(f"{c} W34 clean mean >= {thr}", v >= thr and fails(rr) <= fails(r0), f"{v:.2f} ({n}/{len(rr)} clean) vs ref {v0:.2f} ({n0}/{len(r0)})")
for W in (35, 34, 33, 28):
    rr, r0 = sel(NEW, "dash0", W), sel(REF, "dash0", W)
    gate(f"dash0 W{W} within 1 % of ref, clean", bool(rr) and m(rr, "time") <= 1.01 * m(r0, "time") and fails(rr) == 0,
         f"{m(rr, 'time'):.2f} s vs {m(r0, 'time'):.2f}; gap {gmin(rr):.1f} vs {gmin(r0):.1f}")
for W in (35, 34, 33):
    for c in ("slope15", "slope25"):
        rr, r0 = sel(NEW, c, W), sel(REF, c, W)
        gate(f"{c} W{W} not below ref - 0.1, clean", bool(rr) and m(rr, "up") >= m(r0, "up") - 0.1 and fails(rr) == 0,
             f"{m(rr, 'up'):.2f} vs {m(r0, 'up'):.2f}")
for c in ("pl10", "pl10f", "pl10s", "pl10u4", "dash20", "turn", "uneven", "un6c7", "un4c4", "un4c5", "blk5c5", "blk10c4",
          "cmd2", "cmd3", "cmd4", "cmd5", "cmd6"):
    rr, r0 = sel(NEW, c, 34), sel(REF, c, 34)
    gate(f"{c} W34 no new failures", bool(rr) and fails(rr) <= fails(r0),
         f"fails {fails(rr)} vs {fails(r0)}; v {m(rr, 'v_mean'):.2f} vs {m(r0, 'v_mean'):.2f}; gap {gmin(rr):.0f} vs {gmin(r0):.0f}")
for c in ("push", "brake"):
    for W in (34, 33):
        rr, r0 = sel(NEW, c, W), sel(REF, c, W)
        gate(f"{c} W{W} no new failures, gap not below ref", bool(rr) and fails(rr) <= fails(r0) and gmin(rr) >= gmin(r0) - 1.0,
             f"fails {fails(rr)} vs {fails(r0)}; gap {gmin(rr):.1f} vs {gmin(r0):.1f}")
for c in ("cmd2", "cmd3", "cmd4", "cmd5", "cmd6"):           # Codex 257: tracking error may not grow by > 0.15 m/s
    rr, r0 = sel(NEW, c, 34), sel(REF, c, 34)
    cv = float(c[3:])
    e, e0 = float(np.mean([abs(r["v_mean"] - cv) for r in rr])) if rr else np.nan, float(np.mean([abs(r["v_mean"] - cv) for r in r0])) if r0 else np.nan
    gate(f"{c} W34 tracking error not + > 0.15", bool(rr) and e <= e0 + 0.15, f"|v - cmd| {e:.2f} vs ref {e0:.2f} (v {m(rr, 'v_mean'):.2f} vs {m(r0, 'v_mean'):.2f})")
# Codex 257 decision rules (+100): stop if blocks10 fails > 4 / 1 / 2 at W33 / 34 / 35; continue if W34 blocks10 clean
# mean >= 2.30 and un4c7 / blk5c7 hold 2.92 / 2.55 with 12 / 12 finishes
stop = any(fails(sel(NEW, "blocks10", W)) > lim for W, lim in ((33, 4), (34, 1), (35, 2)))
v34, n34 = clean_speed(sel(NEW, "blocks10", 34))
u4, nu4 = clean_speed(sel(NEW, "un4c7", 34), 60.0)
b5, nb5 = clean_speed(sel(NEW, "blk5c7", 34), 100.0)
cont = (v34 >= 2.30) and (u4 >= 2.92 and nu4 == 12) and (b5 >= 2.55 and nb5 == 12)
rows.append(("Codex 257 stop (blocks10 fails > 4/1/2 at W33/34/35)", "STOP" if stop else "ok",
             f"fails {[fails(sel(NEW, 'blocks10', W)) for W in (33, 34, 35)]}"))
rows.append(("Codex 257 continue (W34 blk10 >= 2.30, un4 / blk5 hold)", "GO" if cont else "no",
             f"blk10 {v34:.2f} ({n34}), un4 {u4:.2f} ({nu4}/12), blk5 {b5:.2f} ({nb5}/12)"))
for n, s, d in rows:
    print(f"  {s:4s}  {n:45s} {d}")
print(f"m36 @{IT} vs {REFL}: {len(bad)} gate(s) failed" + (": " + "; ".join(bad) if bad else ""))
