"""Summary of one ``hw_ladder_dhav1w.sh`` folder: per stick limit, the
hardware-like pass rule (no fall, no self-contact, completed, calf margin > 0,
leg torque p95 < 0.9 of the motor's stall torque) and the worst values.

    python scripts/_hw_ladder_summary.py <ladder out dir>
"""

from __future__ import annotations

import glob
import json
import math
import os
import sys

TAU_P95_MAX = 0.90


def _w(vals, fn):
    vals = [v for v in vals if v is not None and isinstance(v, (int, float)) and math.isfinite(v)]
    return fn(vals) if vals else float("nan")


def main() -> int:
    out = sys.argv[1]
    L = [f"# Hardware-like ladder: `{open(os.path.join(out, 'policy.txt')).read().strip()}`", "",
         "Motors x0.85 / x0.90, latency 20-40 ms, kp x0.3 within 0.05 rad of a joint limit, friction 0.5, "
         "0 / 10 kg, flat / 6 cm uneven, 100 m from standing, heading hold off. Leg torque-speed curve: "
         + (open(os.path.join(out, "leg_curve.txt")).read().strip() if os.path.exists(os.path.join(out, "leg_curve.txt"))
            else "linear") + ".", "",
         f"Pass per limit: 0 falls, 0 self-contact, every run completed, calf margin > 0, leg torque p95 < {TAU_P95_MAX:.2f}.", "",
         "| limit | runs | falls | self-contact | not completed | calf margin min [rad] | leg tau p95 max | thigh p95 | calf p95 | derated time max | dash 10 kg flat [s] | lateral max [m] | PASS |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    best = None
    detail = []
    for vdir in sorted(glob.glob(os.path.join(out, "v*")), key=lambda p: float(os.path.basename(p)[1:])):
        v = os.path.basename(vdir)[1:]
        ms = []
        for f in sorted(glob.glob(os.path.join(vdir, "*", "metrics.json"))):
            if "video" in f:
                continue
            m = json.load(open(f)).get("metrics", {}); m["_run"] = os.path.basename(os.path.dirname(f)); ms.append(m)
        if not ms:
            continue
        falls = [m for m in ms if m.get("fell")]
        selfc = [m for m in ms if m.get("self_collision")]
        notc = [m for m in ms if not m.get("completed") and not m.get("fell")]
        cm = _w([m.get("calf_margin_min_rad") for m in ms], min)
        tp = _w([m.get("leg_tau_p95_frac") for m in ms], max)
        th = _w([m.get("thigh_tau_p95_frac") for m in ms], max)
        ca = _w([m.get("calf_tau_p95_frac") for m in ms], max)
        dr = _w([m.get("derate_frac") for m in ms], max)
        dash = _w([m.get("dash_time_s") for m in ms if "_p10_flat" in m["_run"]], lambda x: sum(x) / len(x))
        lat = _w([abs(m.get("lateral_final_m") or 0) for m in ms], max)
        ok = not falls and not selfc and not notc and cm > 0 and tp < TAU_P95_MAX
        if ok:
            best = v
        L.append(f"| {v} | {len(ms)} | {len(falls)} | {len(selfc)} | {len(notc)} | {cm:.3f} | {tp:.2f} | {th:.2f} | {ca:.2f} | "
                 f"{dr:.1%} | {dash:.2f} | {lat:.1f} | {'yes' if ok else 'no'} |")
        for m in falls + selfc + notc:
            detail.append(f"- v{v} {m['_run']}: fell={m.get('fell')} ({m.get('fall_cause')}), "
                          f"self={m.get('self_collision_s') or 0:.2f} s, end={m.get('end_reason')}, d={m.get('distance_m') or 0:.0f} m")
    L += ["", f"**Highest limit that passes: {best or 'none'}**", "", "## Failures", ""] + (detail or ["- none"])
    vids = sorted(glob.glob(os.path.join(out, "v*", "video_*", "*.mp4")))
    L += ["", "## Videos (10 kg, flat, motors x0.85)", ""] + ([f"- `{p}`" for p in vids] or ["- none (run with --video)"])
    open(os.path.join(out, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    return 0 if best else 1


if __name__ == "__main__":
    sys.exit(main())
