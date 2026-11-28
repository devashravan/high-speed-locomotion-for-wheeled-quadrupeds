"""Tabulate the Round 99 selective-scaling sweep (a21_eval summaries) at commands 7.0 / 7.5."""
import glob
import json

files = sorted(glob.glob("speed/r3_scale/summary_*.json")) + ["speed/r3_sweep/summary_r2.json"]
for f in files:
    g = json.load(open(f))
    lab = f.split("summary_")[1][:-5]
    for k in ("fix7.0", "fix7.5"):
        rows = g.get(k, [])
        if not rows:
            continue

        def m(key):
            return sum(r[key] for r in rows) / len(rows)
        print(f"{lab:3s} {k}: v_last5 {m('v_last5'):.2f} flight {m('flight'):.3f} land95 {m('land_p95'):.2f} "
              f"land99 {m('land_p99'):.2f} gap {m('gap_min'):.0f} trackF/R {m('track_f'):.0f}/{m('track_r'):.0f} "
              f"legsat {m('leg_sat'):.2f} fell {sum(r['fell'] for r in rows)}")
