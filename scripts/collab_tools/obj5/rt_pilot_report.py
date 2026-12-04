"""Step 1 pilot report: per arm and delay, seeds 0-2 at W 34: peak, 100 m time, rear touchdown braking in the first
20 ms (median per run), contact-point forward speed at touchdown, executed retraction rate, stance push / brake,
min same-side wheel gap, and ok (finished, no fall, no self-contact). Paired medians B - A over seeds.
Usage: python rt_pilot_report.py arm [arm ...]"""
import glob, json, sys
import numpy as np

BASE = r"D:\inter iit\collab\obj5\rt_runs"


def cell(arm, L):
    rows = []
    for s in (0, 1, 2):
        d = glob.glob(BASE + rf"\{arm}\subon_w34_l{L}_s{s}")
        if not d:
            continue
        d = d[0]
        m = json.load(open(glob.glob(d + r"\**\metrics.json", recursive=True)[0]))["metrics"]
        e = json.load(open(d + r"\events_summary.json"))["sprint>5.5"]
        rows.append(dict(seed=s, peak=m["speed_peak"], time=m.get("dash_time_s") or float("nan"), gap=m.get("wheel_gap_min_mm"),
                         ok=bool(m.get("completed")) and not m.get("fell") and not m.get("self_collision"),
                         jb=e["J_brake_med"], vt=e["v_t_med"], vn=e["v_n_med"], ph=e["phidot_med"], jp=e["J_pos_stance_med"], jn=e["J_neg_stance_med"]))
    return rows


arms = sys.argv[1:]
for L in (20, 0):
    print(f"== W 34, {L} ms, seeds 0-2")
    base = {r["seed"]: r for r in cell("g1", L)}
    for arm in ["g1"] + arms:
        rs = cell(arm, L)
        f = lambda k: " ".join(f"{r[k]:+.3f}" if isinstance(r[k], float) else str(r[k]) for r in rs)
        print(f"  {arm:5s} peak {f('peak')} | 100m {f('time')} | Jbrake20 {f('jb')} | v_t {f('vt')} | v_n {f('vn')} | phidot {f('ph')} | "
              f"J+ {f('jp')} J- {f('jn')} | gap {f('gap')} | ok {[r['ok'] for r in rs]}")
        if arm != "g1":
            pr = [(r, base[r["seed"]]) for r in rs if r["seed"] in base]
            dp = np.median([a["peak"] - b["peak"] for a, b in pr]); dt = np.median([a["time"] - b["time"] for a, b in pr])
            rel = np.median([(a["jb"] - b["jb"]) / b["jb"] if b["jb"] != 0 else np.nan for a, b in pr])
            print(f"         paired median vs g1: peak {dp:+.3f} m/s, 100 m {dt:+.3f} s, braking change {100 * rel:+.0f} % "
                  f"(negative = less braking)")
