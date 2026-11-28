"""Print the C1 tensorboard scalars of a run dir (last value, non-zero ones only, plus key run metrics).
Usage: c1_tb.py <run dir> [filter]"""
import glob
import sys

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

run = sys.argv[1]
flt = sys.argv[2] if len(sys.argv) > 2 else ""
ev = sorted(glob.glob(f"{run}/events.out.tfevents.*"))
acc = EventAccumulator(ev[-1], size_guidance={"scalars": 0})
acc.Reload()
tags = acc.Tags()["scalars"]
agg = {}
for t in tags:
    if flt and flt not in t:
        continue
    v = acc.Scalars(t)[-1]
    if "c1_time_share" in t or "c1_episodes" in t:
        # aggregate by terrain / row band / cmd band / load
        parts = t.split("/")
        kind = parts[1]
        name, row, cmd, load = parts[2], parts[3], parts[4], parts[5]
        for key in ((kind, name, row), (kind, name, cmd), (kind, name, load), (kind, "ALL", parts[6])):
            agg[key] = agg.get(key, 0.0) + v.value
        continue
    if "c1" in t or any(k in t for k in ("b1_", "b1b", "Mean reward", "mean_episode_length", "terrain_levels",
                                           "Curriculum/a15", "Loss/bc", "Perf/total_fps")):
        print(f"{t:70s} {v.step:5d} {v.value:.4g}")
for k in sorted(agg):
    if agg[k]:
        print(f"{'/'.join(k):70s} {agg[k]:.4g}")
