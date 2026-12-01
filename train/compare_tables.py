"""Compare two tracking tables written by scripts/eval_policy_dhav1w.py (runs.csv): per command, the measured
vx / vy / yaw rate, height and CoT side by side, and the largest difference.
Usage: python train/compare_tables.py <reference runs.csv> <reproduced runs.csv>"""
import csv
import sys

key = lambda r: (r["axis"], float(r["cmd_vx"]), float(r["cmd_vy"]), float(r["cmd_wz"]))  # noqa: E731
a = {key(r): r for r in csv.DictReader(open(sys.argv[1]))}
b = {key(r): r for r in csv.DictReader(open(sys.argv[2]))}
assert set(a) == set(b), "the two tables ran different commands"
fields = (("vx_mean", "vx"), ("vy_mean", "vy"), ("yaw_mean", "wz"), ("height_mean", "height"), ("cot", "CoT"))
print(f"{'command (vx vy wz)':20s} | " + " | ".join(f"{n:>17s}" for _, n in fields))
worst = {n: 0.0 for _, n in fields}
for k in sorted(a, key=lambda k: (k[0], k[1], k[2], k[3])):
    cells = []
    for f, n in fields:
        try:
            x, y = float(a[k][f]), float(b[k][f])
        except ValueError:
            cells.append(f"{'-':>17s}")
            continue
        if x == x and y == y:
            worst[n] = max(worst[n], abs(x - y))
        cells.append(f"{x:8.3f} / {y:<7.3f}")
    print(f"{k[1]:+5.1f} {k[2]:+5.1f} {k[3]:+5.1f}{'':3s} | " + " | ".join(cells))
print("largest difference (reference / reproduced): " + ", ".join(f"{n} {v:.3f}" for n, v in worst.items()))
