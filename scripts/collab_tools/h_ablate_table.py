"""Table of tools/h_ablate.sh: variant x terrain, the verdict of each of the 3 seeds and the finish time or the
distance where it fell.

    python h_ablate_table.py <out dir of h_ablate.sh>"""
import glob
import json
import os
import sys

root = sys.argv[1]
cells = {}
for d in glob.glob(os.path.join(root, "*__*__s*")):
    if not os.path.isdir(d):
        continue
    v, tt, s = os.path.basename(d).split("__")
    try:
        m = json.load(open(os.path.join(d, "metrics.json")))["metrics"]
        if m.get("fell"):
            c = f"fell@{m.get('fall_distance_m') or 0:.0f}m"
        elif m.get("self_collision"):
            c = f"self({m.get('self_collision_s', 0):.2f}s)"
        elif not m.get("completed"):
            c = "dnf"
        else:
            c = f"ok {m['run_time_s']:.1f}"
    except Exception as e:
        c = f"ERR({type(e).__name__})"
    cells.setdefault(v, {}).setdefault(tt, {})[s] = c
order = ["base", "only_payload", "only_push", "only_friction", "only_latency", "only_noise", "full", "no_payload",
         "centred_payload_stack", "no_push", "no_friction", "no_latency", "no_noise"]
print(f"{'variant':24s} | {'flat (s0 s1 s2)':34s} | {'uneven 6 cm':34s} | {'bars 10 cm':34s} | clean")
for v in order + sorted(set(cells) - set(order)):
    if v not in cells:
        continue
    row, clean = [], 0
    for tt in ("flat", "uneven", "bars"):
        cs = [cells[v].get(tt, {}).get(f"s{i}", "-") for i in range(3)]
        clean += sum(c.startswith("ok") for c in cs)
        row.append(" ".join(f"{c:10s}" for c in cs))
    print(f"{v:24s} | " + " | ".join(f"{r:34s}" for r in row) + f" | {clean}/9")
