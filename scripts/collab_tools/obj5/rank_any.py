"""Rank zero5 result files: failures by type over W 33-35 (all cells), dash 100 m and peak at W 35/34/33, low-W dash
(W 30/28/26 if present), slope 15 at W 34, steady commands at W 34, min gap. Usage: python rank_any.py label [label ...]"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
print("  ckpt          fails selfc fell unfin | blocks | 100m W35/34/33     | peak W35/34/33        | low-W 100m 30/28/26  | slope15 | cmd2-5 W34          | gap")
for a in sys.argv[1:]:
    R = [r for r in json.load(open(os.path.join(HERE, f"zero5_{a}.json"))) if "err" not in r]
    band = [r for r in R if r["W"] in (33, 34, 35)]
    bad = [r for r in band if not r["ok"]]
    sc = sum(1 for r in bad if r["selfc"]); fe = sum(1 for r in bad if r["fell"] and not r["selfc"])
    blk = sum(1 for r in bad if r["cell"] == "blocks10")
    m = lambda W, c, k: np.nanmean([r[k] for r in R if r["W"] == W and r["cell"] == c and k in r]) if any(r["W"] == W and r["cell"] == c for r in R) else float("nan")
    t = "/".join(f"{m(W, 'dash0', 'time'):.2f}" for W in (35, 34, 33))
    p = "/".join(f"{m(W, 'dash0', 'peak'):.3f}" for W in (35, 34, 33))
    lw = "/".join(f"{m(W, 'dash0', 'time'):.1f}" for W in (30, 28, 26))
    cm = "/".join(f"{m(34, f'cmd{v}', 'vmean'):.2f}" for v in (2, 3, 4, 5))
    gap = min(r["gap"] for r in band if r["cell"] in ("dash0", "dash20"))
    print(f"  {a:12s} {len(bad):5d} {sc:5d} {fe:4d} {len(bad) - sc - fe:5d} | {blk:6d} | {t:18s} | {p:21s} | {lw:20s} | {m(34, 'slope15', 'up'):7.2f} | {cm:19s} | {gap:.0f}")
