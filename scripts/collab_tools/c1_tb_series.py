"""Per-iteration values of chosen tags. Usage: c1_tb_series.py <run dir> <tag> [<tag> ...]"""
import glob
import sys

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

acc = EventAccumulator(sorted(glob.glob(f"{sys.argv[1]}/events.out.tfevents.*"))[-1], size_guidance={"scalars": 0})
acc.Reload()
tags = sys.argv[2:]
ser = {t: {s.step: s.value for s in acc.Scalars(t)} for t in tags}
steps = sorted(set().union(*[set(v) for v in ser.values()]))
print("step  " + "  ".join(t.split("/")[-1][:14].rjust(14) for t in tags))
for s in steps:
    print(f"{s:5d} " + "  ".join(f"{ser[t].get(s, float('nan')):14.4f}" for t in tags))
