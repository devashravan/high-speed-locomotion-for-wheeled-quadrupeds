"""Which reward terms moved during a run (TensorBoard events): mean of every scalar under the given prefixes over
an early and a late block of updates, sorted by the change.

    python tb_terms.py <run_dir> [--a 0:25] [--b 150:175] [--prefix Episode_Reward/ ...] [--all]

Blocks are half-open update ranges. Default prefixes: Episode_Reward/, Episode_Termination/, Train/, Curriculum/.
Rows whose change is under 2 % of the larger magnitude are hidden unless --all.
"""
import math
import sys

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def main() -> None:
    run = sys.argv[1]
    a0, a1 = (int(x) for x in arg("--a", "0:25").split(":"))
    b0, b1 = (int(x) for x in arg("--b", "150:175").split(":"))
    prefixes = []
    for i, tok in enumerate(sys.argv):
        if tok == "--prefix":
            prefixes.append(sys.argv[i + 1])
    prefixes = prefixes or ["Episode_Reward/", "Episode_Termination/", "Train/", "Curriculum/"]
    ea = EventAccumulator(run, size_guidance={"scalars": 0})
    ea.Reload()
    rows = []
    for tag in ea.Tags()["scalars"]:
        if not any(tag.startswith(p) for p in prefixes):
            continue
        ev = ea.Scalars(tag)

        def block(lo, hi):
            v = [e.value for e in ev if lo <= e.step < hi and math.isfinite(e.value)]
            return sum(v) / len(v) if v else float("nan")
        a, b = block(a0, a1), block(b0, b1)
        rows.append((tag, a, b, b - a))
    rows.sort(key=lambda r: -abs(r[3]) if math.isfinite(r[3]) else 0.0)
    print(f"{run}\n{'tag':62s} {f'[{a0},{a1})':>10s} {f'[{b0},{b1})':>10s} {'change':>10s}")
    for tag, a, b, d in rows:
        big = max(abs(a), abs(b))
        if "--all" not in sys.argv and (not math.isfinite(d) or abs(d) < 0.02 * big or big < 1e-6):
            continue
        print(f"{tag:62s} {a:10.4f} {b:10.4f} {d:+10.4f}")


if __name__ == "__main__":
    main()
