"""Mars side (28 Nov): motor-limit table of battery runs made with XT_EVAL_DUTY=1 (tools/patch_duty.py, patch_duty2.py).
For every run <sweep>/<label>/<group>/<name>_s<seed>/duty.npz, per motor type (worst of the four legs):
  run95 / run985 = share of the run's physics time with the requested torque >= 95 % / >= 98.5 % of the limit at that
                   speed (whole run to its end, start and stop included),
  1s    = the >= 95 % share in the worst 1-second window (window starts on policy ticks; "observed" if run < 1 s),
  burst = longest continuous time >= 98.5 %,
  w>40  = share of the run with the wheel faster than 40 rad/s (any wheel, worst), wheel speed max.
Printed per label: per group the WORST run, then every run that breaks the team lead's rule (run95 > 35 % on any motor or
w>40 > 0), the 93 scored runs and the 21 heavy-payload runs (group C m15_ / m20_ / m25_) apart.
Usage: duty_table.py <deva_sweep dir> <label> [<label> ...]      (detail per run: <sweep>/<label>/duty_runs.txt)"""
import csv
import os
import sys

import numpy as np

root, labels = sys.argv[1], sys.argv[2:]
TYPES = ("wheel", "calf", "thigh", "hip")
heavy = ("m15_", "m20_", "m25_")


def run_stats(f):
    z = np.load(f, allow_pickle=False)
    c95, c985 = z["c95"].astype(float), z["c985"].astype(float)
    dec, dt = int(z["decimation"]), float(z["sim_dt"])
    names = [str(n) for n in z["names"]]
    T = len(c95)
    if T == 0:
        return None
    win = max(1, int(round(1.0 / (dec * dt))))
    cs = np.vstack([np.zeros((1, c95.shape[1])), np.cumsum(c95, 0)])
    w1 = (cs[win:] - cs[:-win]).max(0) / (win * dec) if T >= win else c95.sum(0) / (T * dec)
    nsub = int(z["n_sub"]) if "n_sub" in z.files else 0
    out = {}
    for ty in TYPES:
        cols = [i for i, n in enumerate(names) if ty in n]
        out[ty] = dict(run95=100 * float((c95[:, cols].sum(0) / (T * dec)).max()),
                       run985=100 * float((c985[:, cols].sum(0) / (T * dec)).max()),
                       s1=100 * float(w1[cols].max()),
                       burst=1000 * dt * float(z["burst985"][cols].max()),
                       dq=float(z["dq_peak"][cols].max()),
                       o40=100 * float(z["over40"][cols].max()) / nsub if nsub else float("nan"))
    return out, T * dec * dt


for lab in labels:
    D = os.path.join(root, lab)
    rows = list(csv.DictReader(open(os.path.join(D, "summary.csv"), encoding="utf-8")))
    det = open(os.path.join(D, "duty_runs.txt"), "w")
    runs, missing = [], 0
    for r in rows:
        f = os.path.join(D, r["group"], f"{r['name']}_s{r['seed']}", "duty.npz")
        st = run_stats(f) if os.path.exists(f) else None
        if st is None:
            missing += 1
            continue
        s, dur = st
        hv = r["group"] == "C" and r["name"].startswith(heavy)
        runs.append((r, s, dur, hv))
        w, k, t, h = s["wheel"], s["calf"], s["thigh"], s["hip"]
        det.write(f"{r['group']} {r['name']:22s} s{r['seed']} {r['result']:5s} {dur:5.1f} s | run95 w/k/t/h {w['run95']:5.1f} "
                  f"{k['run95']:5.1f} {t['run95']:5.1f} {h['run95']:4.1f} | run985 w/k/t {w['run985']:5.1f} {k['run985']:5.1f} "
                  f"{t['run985']:5.1f} | 1s w/k/t {w['s1']:5.1f} {k['s1']:5.1f} {t['s1']:5.1f} | burst ms w/k/t/h {w['burst']:4.0f} "
                  f"{k['burst']:4.0f} {t['burst']:4.0f} {h['burst']:4.0f} | wheel>40 {w['o40']:5.2f} % max {w['dq']:5.1f} | "
                  f"cot {r.get('cot', '')}\n")
    det.close()
    print(f"== {lab}: {len(rows)} runs in summary.csv, duty traces {len(runs)}, missing {missing}")
    print("grp  n pass | worst run95: wheel knee thigh hip | worst run985: wheel knee thigh | worst 1 s: wheel knee thigh |"
          " burst ms: wheel knee thigh | wheel>40 worst % | wheel max")
    sc = [x for x in runs if not x[3]]
    for g in sorted({x[0]["group"] for x in sc}) + ["93", "C heavy"]:
        v = sc if g == "93" else [x for x in runs if x[3]] if g == "C heavy" else [x for x in sc if x[0]["group"] == g]
        if not v:
            continue
        mx = lambda ty, k: max(x[1][ty][k] for x in v)   # noqa: E731
        print(f"{g:7s} {len(v):3d} {sum(x[0]['result'] == 'PASS' for x in v):3d} | {mx('wheel', 'run95'):5.1f} "
              f"{mx('calf', 'run95'):5.1f} {mx('thigh', 'run95'):5.1f} {mx('hip', 'run95'):4.1f} | {mx('wheel', 'run985'):5.1f} "
              f"{mx('calf', 'run985'):5.1f} {mx('thigh', 'run985'):5.1f} | {mx('wheel', 's1'):5.1f} {mx('calf', 's1'):5.1f} "
              f"{mx('thigh', 's1'):5.1f} | {mx('wheel', 'burst'):5.0f} {mx('calf', 'burst'):4.0f} {mx('thigh', 'burst'):4.0f} | "
              f"{np.nanmax([x[1]['wheel']['o40'] for x in v]):5.2f} | {mx('wheel', 'dq'):5.1f}")
    over = [x for x in sc if max(x[1][ty]["run95"] for ty in TYPES) > 35.0]
    print(f"scored runs with run95 > 35 % on some motor: {len(over)} of {len(sc)}")
    for r, s, dur, _ in over:
        print(f"    {r['group']}:{r['name']} s{r['seed']} {r['result']}  wheel {s['wheel']['run95']:.1f} knee "
              f"{s['calf']['run95']:.1f} thigh {s['thigh']['run95']:.1f} hip {s['hip']['run95']:.1f}")
    o40 = sorted([x for x in sc if x[1]["wheel"]["o40"] > 0], key=lambda x: -x[1]["wheel"]["o40"])
    print(f"scored runs with any wheel time above 40 rad/s: {len(o40)} of {len(sc)}"
          + (f"; median share of those {np.median([x[1]['wheel']['o40'] for x in o40]):.2f} %" if o40 else ""))
    for r, s, dur, _ in o40[:8]:
        print(f"    {r['group']}:{r['name']} s{r['seed']} {r['result']}  {s['wheel']['o40']:.2f} % of {dur:.1f} s, max "
              f"{s['wheel']['dq']:.1f}")
