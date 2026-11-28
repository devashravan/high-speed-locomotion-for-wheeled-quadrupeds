"""One line per fixed command from an a21_eval summary json: v_last5, force flight, landing p95 / p99 (x mg), stance
median (ms), gap min, track F/R, leg saturation, falls / self-contacts. Usage: r3_fix_table.py <summary.json> <label>"""
import json
import sys

g = json.load(open(sys.argv[1]))
for k in sorted(g):
    rows = g[k]

    def m(key):
        v = [r[key] for r in rows if r.get(key) is not None]
        return sum(v) / len(v) if v else float("nan")
    print(f"{sys.argv[2]} {k}: v5 {m('v_last5'):.2f} flight {100 * m('flight'):.1f} % land95 {m('land_p95'):.2f} "
          f"land99 {m('land_p99'):.2f} stance {m('stance_med'):.0f} gap {m('gap_min'):.0f} "
          f"trackF/R {m('track_f'):.0f}/{m('track_r'):.0f} legsat {m('leg_sat'):.2f} "
          f"fell {sum(r['fell'] for r in rows)} self {sum(r['self'] for r in rows)}")
