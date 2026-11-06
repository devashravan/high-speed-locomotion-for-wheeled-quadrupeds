"""Dump every scalar of a TensorBoard events file to CSV and plot them in groups.

    python scripts/tb_scalars.py runs/p3_s5c/teacher_run1.tfevents --name p3_s5c_teacher_run1 \
        --reference analysis/tb/2026-11-06_03-52-09_p3_s5b.csv

Writes ``analysis/tb/<name>.csv`` (one row per logged step, one column per
tag) and ``analysis/tb/plots/<name>/<group>_<page>.png`` (3 x 4 panels per
page, grouped by the tag prefix: Episode_Reward, Episode_Termination,
Metrics, Curriculum, Loss, Policy, Train, ...). Each panel shows the raw
series (thin) and a 50-step rolling mean (thick). With ``--reference`` (a CSV
written by this script for another run, e.g. model_9799's) the reference
run's mean over its last 50 steps is drawn as a dashed line, so a run warm
started from it reads directly against where the donor ended.

Also prints a table per tag: mean of the first 50 steps, mean of the last 50,
min, max, and the reference's end value.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
GROUP_ORDER = ("Episode_Reward", "Episode_Termination", "Metrics", "Curriculum", "Loss", "Policy", "Train", "Perf")


def load_scalars(path: Path) -> dict[str, list[tuple[int, float]]]:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    ea = EventAccumulator(str(path), size_guidance={"scalars": 0})
    ea.Reload()
    out = {}
    for tag in ea.Tags()["scalars"]:
        out[tag] = [(int(e.step), float(e.value)) for e in ea.Scalars(tag)]
    return out


def to_table(scalars: dict[str, list[tuple[int, float]]]) -> tuple[list[int], dict[str, dict[int, float]]]:
    steps = sorted({s for series in scalars.values() for s, _ in series})
    cols = {tag: dict(series) for tag, series in scalars.items()}
    return steps, cols


def write_csv(path: Path, steps: list[int], cols: dict[str, dict[int, float]]) -> None:
    tags = sorted(cols)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", *tags])
        for s in steps:
            w.writerow([s, *["" if s not in cols[t] else f"{cols[t][s]:.6g}" for t in tags]])


def read_reference(path: Path | None) -> dict[str, float]:
    """Mean of the last 50 rows per tag of a CSV written by this script."""
    if path is None:
        return {}
    rows = list(csv.DictReader(open(path)))[-50:]
    ref = {}
    for tag in rows[0]:
        if tag == "step":
            continue
        vals = [float(r[tag]) for r in rows if r[tag] not in ("", "nan")]
        if vals:
            ref[tag] = sum(vals) / len(vals)
    return ref


def rolling(values: list[float], n: int) -> list[float]:
    out, acc = [], 0.0
    for i, v in enumerate(values):
        acc += v
        if i >= n:
            acc -= values[i - n]
        out.append(acc / min(i + 1, n))
    return out


def plot_groups(name: str, steps: list[int], cols: dict[str, dict[int, float]], ref: dict[str, float], out_dir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups: dict[str, list[str]] = defaultdict(list)
    for tag in sorted(cols):
        groups[tag.split("/", 1)[0]].append(tag)
    order = [g for g in GROUP_ORDER if g in groups] + sorted(g for g in groups if g not in GROUP_ORDER)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for g in order:
        tags = groups[g]
        pages = math.ceil(len(tags) / 12)
        for p in range(pages):
            chunk = tags[p * 12:(p + 1) * 12]
            fig, axes = plt.subplots(3, 4, figsize=(18, 10))
            for ax, tag in zip(axes.flat, chunk):
                xs = [s for s in steps if s in cols[tag]]
                ys = [cols[tag][s] for s in xs]
                ax.plot(xs, ys, lw=0.4, color="#1f77b4", alpha=0.5)
                if len(ys) > 50:
                    ax.plot(xs, rolling(ys, 50), lw=1.4, color="#1f77b4")
                if tag in ref:
                    ax.axhline(ref[tag], ls="--", lw=1.0, color="#d62728", label="9799 end")
                    ax.legend(loc="best", fontsize=7)
                ax.set_title(tag.split("/", 1)[-1], fontsize=9)
                ax.tick_params(labelsize=7)
                ax.grid(alpha=0.3)
            for ax in list(axes.flat)[len(chunk):]:
                ax.axis("off")
            fig.suptitle(f"{name}: {g} ({p + 1}/{pages})", fontsize=12)
            fig.tight_layout()
            path = out_dir / f"{g}_{p + 1}.png"
            fig.savefig(path, dpi=110)
            plt.close(fig)
            written.append(path)
    return written


def summary(steps: list[int], cols: dict[str, dict[int, float]], ref: dict[str, float]) -> str:
    lines = [f"{'tag':52s} {'first50':>10s} {'last50':>10s} {'min':>10s} {'max':>10s} {'ref_end':>10s}"]
    for tag in sorted(cols):
        ys = [cols[tag][s] for s in steps if s in cols[tag]]
        if not ys:
            continue
        a = sum(ys[:50]) / len(ys[:50])
        b = sum(ys[-50:]) / len(ys[-50:])
        r = f"{ref[tag]:10.4g}" if tag in ref else f"{'':>10s}"
        lines.append(f"{tag:52s} {a:10.4g} {b:10.4g} {min(ys):10.4g} {max(ys):10.4g} {r}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("events", type=Path)
    ap.add_argument("--name", required=True)
    ap.add_argument("--reference", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=REPO / "analysis" / "tb")
    a = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    scalars = load_scalars(a.events)
    steps, cols = to_table(scalars)
    csv_path = a.out / f"{a.name}.csv"
    write_csv(csv_path, steps, cols)
    ref = read_reference(a.reference)
    pngs = plot_groups(a.name, steps, cols, ref, a.out / "plots" / a.name)
    print(summary(steps, cols, ref))
    print(f"\n{len(cols)} tags, {len(steps)} steps -> {csv_path}; {len(pngs)} plot pages under {a.out / 'plots' / a.name}")


if __name__ == "__main__":
    main()
