"""Raw TensorBoard scalars of a run at chosen updates, full precision.

    python tb_raw.py <run_dir> <tag suffix,tag suffix,...> <step,step,...>

A tag is matched by its ending. One row per step, one column per tag."""
import sys

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

run, tags, steps = sys.argv[1], sys.argv[2].split(","), [int(s) for s in sys.argv[3].split(",")]
ea = EventAccumulator(run, size_guidance={"scalars": 0})
ea.Reload()
have = ea.Tags()["scalars"]
cols = []
for want in tags:
    full = [t for t in have if t.endswith(want)]
    cols.append((want, {e.step: e.value for e in ea.Scalars(full[0])} if full else {}))
print("step  " + "  ".join(f"{w.split('/')[-1]:>14s}" for w, _ in cols))
for s in steps:
    print(f"{s:4d}  " + "  ".join(f"{c[s]:14.6g}" if s in c else f"{'-':>14s}" for _, c in cols))
