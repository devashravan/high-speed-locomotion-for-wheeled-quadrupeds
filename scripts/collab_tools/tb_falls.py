"""Fall metrics of training runs from TensorBoard: for every run dir given, each scalar whose tag contains "fall"
(and the fell_over / base_contact termination counts), as the mean over the best block of 25 updates (lowest)
and over the last 25 updates. Blocks before update 50 are skipped (start-up transient: all robots reset together).

    python tb_falls.py <run_dir> [<run_dir> ...]
"""
import math
import os
import sys

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

for run in sys.argv[1:]:
    try:
        ea = EventAccumulator(run, size_guidance={"scalars": 0})
        ea.Reload()
    except Exception as e:
        print(f"== {os.path.basename(run)}: unreadable ({type(e).__name__})")
        continue
    tags = [t for t in ea.Tags()["scalars"] if "fall" in t.lower() or t.endswith("Episode_Termination/fell_over")
            or t.endswith("Episode_Termination/base_contact") or t.endswith("Train/mean_episode_length")]
    if not tags:
        continue
    last = max(e.step for e in ea.Scalars(tags[0]))
    print(f"== {os.path.basename(run)}  (updates 0..{last})")
    for t in sorted(tags):
        ev = [e for e in ea.Scalars(t) if math.isfinite(e.value)]
        blocks = []
        for a in range(50, last + 1, 25):
            v = [e.value for e in ev if a <= e.step < a + 25]
            if len(v) >= 10:
                blocks.append((sum(v) / len(v), a))
        if not blocks:
            continue
        best = min(blocks)
        print(f"   {t[-58:]:58s} best block {best[0]:7.3f} (updates {best[1]}-{best[1] + 25})   last block {blocks[-1][0]:7.3f}")
