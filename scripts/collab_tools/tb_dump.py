"""Mars: dump every scalar of my recent runs (TensorBoard) to one JSON per run, for GPT to read from the laptop mirror.
Usage: tb_dump.py <out_dir> [run suffix ...]   (default: the newest 3 runs). Every 5th point + the last."""
import json
import os
import sys
from glob import glob

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
root = os.path.expanduser("~/claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed")
runs = sorted(glob(os.path.join(root, "*")))
want = sys.argv[2:]
runs = [r for r in runs if any(r.endswith("_" + w) for w in want)] if want else runs[-3:]
for r in runs:
    ea = EventAccumulator(r, size_guidance={"scalars": 0})
    ea.Reload()
    d = {}
    for t in ea.Tags()["scalars"]:
        v = ea.Scalars(t)
        d[t] = [[p.step, round(p.value, 5)] for p in v[::5]] + [[v[-1].step, round(v[-1].value, 5)]]
    name = os.path.basename(r)
    tmp = os.path.join(out, name + ".json.tmp")
    with open(tmp, "w") as f:
        json.dump(d, f, separators=(",", ":"))
    os.replace(tmp, os.path.join(out, name + ".json"))
    print(name, len(d), "tags")
