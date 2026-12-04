"""Steady-command tracking table: mean speed (vmean) per cmd2..cmd6 cell at each W, for zero5 files (several files may
be merged per label with '+'). Usage: python trk_table.py W[,W...] label[+label2] ..."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
Ws = [int(w) for w in sys.argv[1].split(",")]
print(f"{'label':28s} {'W':>3s} | " + " ".join(f"{'cmd' + str(c):>6s}" for c in (2, 3, 4, 5, 6)) + " | selfc/n")
for lab in sys.argv[2:]:
    R = []
    for a in lab.split("+"):
        p = os.path.join(HERE, f"zero5_{a}.json")
        if os.path.exists(p):
            R += [r for r in json.load(open(p)) if "err" not in r]
    for W in Ws:
        row, sc, n = [], 0, 0
        for c in (2, 3, 4, 5, 6):
            rr = [r for r in R if r["W"] == W and r["cell"] == f"cmd{c}"]
            row.append(np.nanmean([r["v_mean"] for r in rr]) if rr else float("nan"))
            sc += sum(r["selfc"] for r in rr); n += len(rr)
        if n:
            print(f"{lab:28s} {W:3d} | " + " ".join(f"{v:6.2f}" for v in row) + f" | {sc}/{n}")
