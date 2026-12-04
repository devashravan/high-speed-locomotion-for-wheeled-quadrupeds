"""Rank m26 checkpoints: failures split by type (fall / self-contact / not finished) over W 33-35, 12 seeds."""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
print("  ckpt      fails  selfc  fell  unfinished | dash fails | blocks fails | 100m W35/34/33 | slope15 W34 | min gap")
for a in ("m26_5700", "m26_5800", "m26_5900", "m26_6000", "m26f"):
    R = [r for r in json.load(open(os.path.join(HERE, f"zero5_{a}.json"))) if "err" not in r and r["W"] in (33, 34, 35)]
    bad = [r for r in R if not r["ok"]]
    sc = sum(1 for r in bad if r["selfc"])
    fe = sum(1 for r in bad if r["fell"] and not r["selfc"])
    un = len(bad) - sc - fe
    dash = sum(1 for r in bad if r["cell"].startswith("dash"))
    blk = sum(1 for r in bad if r["cell"] == "blocks10")
    t = [np.mean([r["time"] for r in R if r["W"] == W and r["cell"] == "dash0"]) for W in (35, 34, 33)]
    sl = np.mean([r["up"] for r in R if r["W"] == 34 and r["cell"] == "slope15" and "up" in r])
    gap = min(r["gap"] for r in R if r["cell"] in ("dash0", "dash20"))
    print(f"  {a:9s} {len(bad):5d}  {sc:5d}  {fe:4d}  {un:10d} | {dash:10d} | {blk:12d} | "
          f"{t[0]:.2f}/{t[1]:.2f}/{t[2]:.2f} | {sl:11.2f} | {gap:.0f}")
