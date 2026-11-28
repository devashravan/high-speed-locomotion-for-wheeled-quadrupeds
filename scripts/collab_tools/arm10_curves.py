"""Mars: GPT round 69's training-curve gate for arm 10, per 50-label block, from TensorBoard.
Usage: arm10_curves.py <run dir> [upto_label]
Per block (deltas of the cumulative Curriculum/arm10_episodes counters): pooled fall fraction sum(dfalls)/sum(depisodes),
per-column fall and fast-fall fractions, failure and boundary fractions, native time at >= 5.5 m/s on the dash's own terrain;
block medians of terrain mean and row_mean/*; the exam rung (speed_cap_x) at the block end; anchor frac / dev pre / post."""
import statistics
import sys

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

run = sys.argv[1]
upto = int(sys.argv[2]) if len(sys.argv) > 2 else 10 ** 9
ea = EventAccumulator(run, size_guidance={"scalars": 0})
ea.Reload()
tags = set(ea.Tags()["scalars"])


def series(tag):
    return [(p.step, p.value) for p in ea.Scalars(tag)] if tag in tags else []


def at(tag, step):
    s = [v for t, v in series(tag) if t <= step]
    return s[-1] if s else float("nan")


def med(tag, a, b):
    s = [v for t, v in series(tag) if a < t <= b]
    return statistics.median(s) if s else float("nan")


pre = "Curriculum/arm10_episodes/"
cols = sorted({t[len(pre):].split("/", 1)[1] for t in tags if t.startswith(pre)})
last = max((t for t, _ in series("Curriculum/terrain_levels/mean")), default=0)
end = min(last, upto)
print(f"{'block':>9} | falls pooled | falls by column (fast falls) | fail / boundary | >=5.5 native share by column | "
      f"terrain mean (rows) | exam rung | anchor frac pre->post")
for b in range(50, end + 1, 50):
    a = b - 50

    def d(key, col):
        return at(f"{pre}{key}/{col}", b) - (at(f"{pre}{key}/{col}", a) if a > 0 else 0.0)

    ep = sum(d("episodes", c) for c in cols)
    fa = sum(d("falls", c) for c in cols)
    fl = sum(d("failures", c) for c in cols)
    bo = sum(d("boundary", c) for c in cols)
    per = " ".join(f"{c[:5]} {d('falls', c) / max(d('episodes', c), 1):.2f}({d('fast_falls', c) / max(d('fast_episodes', c), 1):.2f})"
                   for c in cols)
    fast = " ".join(f"{c[:5]} {d('fast_native_v55_steps', c) / max(d('fast_native_steps', c), 1):.2f}" for c in cols)
    rows = " ".join(f"{c[:5]} {med('Curriculum/terrain_levels/row_mean/' + c, a, b):.1f}" for c in cols)
    print(f"{a:>4}-{b:<4} | {fa / max(ep, 1):.3f} (n={ep:.0f}) | {per} | {fl / max(ep, 1):.3f} / {bo / max(ep, 1):.3f} | {fast} | "
          f"{med('Curriculum/terrain_levels/mean', a, b):.2f} ({rows}) | {at('Curriculum/speed_levels/speed_cap_x', b):.2f} | "
          f"{med('Loss/anchor_frac', a, b):.3f} {med('Loss/anchor_dev_pre', a, b):.5f}->{med('Loss/anchor_dev_post', a, b):.5f}")
