"""Case-level obstacle-fall check (plan 36, Codex): for every gate obstacle case where <label> falls and the reference
(r9tb @89) does not, re-run that obstacle on the multi-seed seeds 3-8 and fail if <label> falls there more often than
the reference does on the same seeds. Exit 0 = OK, 1 = a new fall reproduces.
    python eval_critic/obst_recheck.py <label> <policy jit> [ref label] [jobs]"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import run_gate
import run_multiseed

lab, pol = sys.argv[1], Path(sys.argv[2]).resolve()
ref = sys.argv[3] if len(sys.argv) > 3 else "r9tb_89"
jobs = int(sys.argv[4]) if len(sys.argv) > 4 else 12
GATE, MS = run_gate.OUT, run_multiseed.OUT


def fell(p):
    return p.exists() and bool(json.loads(p.read_text())["metrics"].get("fell"))


new = [n for g, n, _ in run_gate.cases(6) if g == "obst" and fell(GATE / lab / "flip" / n / "metrics.json")
       and not fell(GATE / ref / "flip" / n / "metrics.json")]
if not new:
    print(lab, "obstacle recheck: no new gate falls")
    sys.exit(0)
types = sorted({n.rsplit("_s", 1)[0] for n in new})
todo = [(pol, lab, "flip", g, n, a) for g, n, a in run_multiseed.cases() if g == "obst" and n.rsplit("_ms", 1)[0] in types]
run_gate.OUT = MS
with ThreadPoolExecutor(jobs) as ex:
    list(ex.map(run_gate.run_one, todo))
bad = []
for t in types:
    names = [x[4] for x in todo if x[4].startswith(t + "_ms")]
    a = sum(fell(MS / lab / "flip" / n / "metrics.json") for n in names)
    r = sum(fell(MS / ref / "flip" / n / "metrics.json") for n in names)
    print(f"{lab} obstacle recheck {t}: gate new fall, seeds 3-8 falls {a} vs {ref} {r}")
    if a > r:
        bad.append(t)
print(lab, "obstacle recheck:", "STOP " + ", ".join(bad) if bad else "OK (new gate falls do not reproduce)")
sys.exit(1 if bad else 0)
