"""m35 gate report (Codex 254 continuation gates + the team lead's rules) for one checkpoint against m34 @6399 (paired seeds
0-11; m34 references from zero5_m34_6399 / sv_m34 / pl_m34 / mc_m34). Usage: python m35_gates.py <iteration>
Motor rules (9 / 9 dashes, worst joint < 35 % at >= 95 % torque) are checked on the laptop separately (rt_rules.py)."""
import json, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__))
IT = sys.argv[1]
def load(*labels):
    out = []
    for a in labels:
        p = os.path.join(H, f"zero5_{a}.json")
        if os.path.exists(p):
            out += [r for r in json.load(open(p)) if "err" not in r]
    return out
NEW = load(f"m35_{IT}")
REF = load("m34_6399", "sv_m34", "pl_m34", "mc_m34")
def sel(R, c, W):
    return [r for r in R if r["cell"] == c and r["W"] == W]
def fails(rr):
    return sum(r["selfc"] or r["fell"] or not r["ok"] for r in rr)
def m(rr, k):
    return float(np.nanmean([r.get(k, np.nan) for r in rr])) if rr else float("nan")
rows, bad = [], []
def gate(name, ok, detail):
    rows.append((name, "PASS" if ok else "FAIL", detail))
    if not ok:
        bad.append(name)
for W in (35, 34, 33):
    for c, thr in (("slope15", 3.0), ("slope25", 1.8)):
        rr = sel(NEW, c, W)
        gate(f"{c} W{W} up >= {thr}, clean", bool(rr) and m(rr, "up") >= thr and fails(rr) == 0,
             f"up {m(rr, 'up'):.2f} fails {fails(rr)} (m34 {m(sel(REF, c, W), 'up'):.2f})")
for c, thr in (("un4c7", 3.2), ("blk5c7", 2.7)):
    rr = sel(NEW, c, 34)
    gate(f"{c} W34 v >= {thr}", bool(rr) and m(rr, "v_mean") >= thr, f"v {m(rr, 'v_mean'):.2f} (m34 {m(sel(REF, c, 34), 'v_mean'):.2f})")
for c in ("un2c7", "un4c7", "un6c7", "blk5c7", "un4c4", "un4c5", "blk5c5", "pl10", "pl10f", "pl10s", "pl10u4", "dash20",
          "turn", "uneven"):
    rr, r0 = sel(NEW, c, 34), sel(REF, c, 34)
    gate(f"{c} W34 no new failures", bool(rr) and fails(rr) <= fails(r0),
         f"fails {fails(rr)} vs {fails(r0)}; v {m(rr, 'v_mean'):.2f} vs {m(r0, 'v_mean'):.2f}; gap {min([r['gap'] for r in rr] or [np.nan]):.0f} "
         f"vs {min([r['gap'] for r in r0] or [np.nan]):.0f}")
for W, lim in ((35, 2), (34, 4), (33, 3)):
    rr = sel(NEW, "blocks10", W)
    gate(f"blocks10 W{W} fails <= {lim}", bool(rr) and fails(rr) <= lim,
         f"fails {fails(rr)} (m34 {fails(sel(REF, 'blocks10', W))}); time {m(rr, 'time'):.1f}; worst gap {min([r['gap'] for r in rr] or [np.nan]):.0f}")
tot = sum(fails(sel(NEW, "blocks10", W)) for W in (35, 34, 33))
rows.append(("blocks10 total (target <= 5 / 36 to call blocks fixed)", "info", f"{tot} / 36"))
for W in (35, 34, 33, 28):
    rr, r0 = sel(NEW, "dash0", W), sel(REF, "dash0", W)
    gate(f"dash0 W{W} time within 3 % of m34, clean", bool(rr) and m(rr, "time") <= 1.03 * m(r0, "time") and fails(rr) == 0,
         f"{m(rr, 'time'):.2f} s vs {m(r0, 'time'):.2f}; peak {m(rr, 'peak'):.3f} vs {m(r0, 'peak'):.3f}; gap {min([r['gap'] for r in rr] or [np.nan]):.1f} "
         f"vs {min([r['gap'] for r in r0] or [np.nan]):.1f}")
for c in ("push", "brake"):
    for W in (34, 33):
        rr, r0 = sel(NEW, c, W), sel(REF, c, W)
        gate(f"{c} W{W} no new failures, gap not below m34", bool(rr) and fails(rr) <= fails(r0)
             and min(r["gap"] for r in rr) >= min(r["gap"] for r in r0) - 1.0,
             f"fails {fails(rr)} vs {fails(r0)}; gap {min([r['gap'] for r in rr] or [np.nan]):.1f} vs {min([r['gap'] for r in r0] or [np.nan]):.1f}")
for c in ("cmd2", "cmd3", "cmd4", "cmd5", "cmd6"):
    rr, r0 = sel(NEW, c, 34), sel(REF, c, 34)
    rows.append((f"{c} W34 tracking", "info", f"v {m(rr, 'v_mean'):.2f} vs m34 {m(r0, 'v_mean'):.2f}; fails {fails(rr)} vs {fails(r0)}"))
for n, s, d in rows:
    print(f"  {s:4s}  {n:55s} {d}")
print(f"m35 @{IT}: {len(bad)} gate(s) failed" + (": " + "; ".join(bad) if bad else ""))
