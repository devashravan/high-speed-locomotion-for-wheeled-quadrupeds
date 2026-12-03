"""Delay-jump battery (plan 38): 100 m dash at command 7 while the actuator delay changes mid-run.

m22's card names one open risk: a delay that jumps to ~20 ms mid-sprint and stays there 100-200 ms can make the
same-side wheels touch. Constant delays are in the gate; this battery covers the changing ones:
* jump: base 0 ms, a single window of 20 or 30 ms lasting 0.1 / 0.2 / 0.5 s, starting 2-8 s into the dash;
* drop: base 20 ms, a 0.2 s window at 0 ms;
* jitter: a new delay every action, uniform in [0, 20] or [10, 30] ms.
Flip law, measured curve, training-level sensor noise, as in the gate. Resumable.

    python eval_critic/run_delayjump.py --policy runs/m22_5342/final.pt --label m22_5342 --jobs 28
    python eval_critic/run_delayjump.py --summary m22_5342 m15_3598 r14d_89
"""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
EVAL = HERE / "eval_critic_dhav1w.py"
OUT = REPO / "analysis" / "delayjump"
NOISE = ["--obs-noise", 1, "--encoder-bias", 0.015]
DASH = ["--cmd-vel", 7, 0, 0, "--distance", 100, "--heading-hold", "line"]
SETTLE = 1.0                                      # eval default --settle-s: jump times below are dash time + this
SEEDS = (0, 1, 2)


def cases():
    c = []

    def add(group, name, *args):
        c.append((group, name, [str(a) for a in args]))

    for s in SEEDS:
        add("base0", f"base0_s{s}", *DASH, "--latency-ms", 0, "--seed", s)
        add("base20", f"base20_s{s}", *DASH, "--latency-ms", 20, "--seed", s)
        for ms in (20, 30):
            for dur in (0.1, 0.2, 0.5):
                for at in (2, 4, 6, 8):
                    add(f"jump{ms}_{dur}", f"jump{ms}_d{dur}_t{at}_s{s}", *DASH, "--latency-ms", 0,
                        "--latency-jump", at + SETTLE, dur, ms, "--seed", s)
        for at in (2, 4, 6, 8):
            add("drop0_0.2", f"drop0_d0.2_t{at}_s{s}", *DASH, "--latency-ms", 20,
                "--latency-jump", at + SETTLE, 0.2, 0, "--seed", s)
        add("jit0_20", f"jit0_20_s{s}", *DASH, "--latency-ms", 0, 20, "--seed", s)
        add("jit10_30", f"jit10_30_s{s}", *DASH, "--latency-ms", 10, 30, "--seed", s)
    return c


def run_one(item):
    policy, label, group, name, args = item
    out = OUT / label / name
    if (out / "metrics.json").exists():
        return "skip"
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(EVAL), "--policy", str(policy), "--name", name, "--out", str(out),
           "--actuator-model", "measured", "--brake-flip", "--no-plot", *[str(a) for a in NOISE], *args]
    env = dict(os.environ, OMP_NUM_THREADS="1")
    env.pop("PYTHONPATH", None)
    with open(out / "run.log", "w") as fh:
        fh.write(" ".join(cmd) + "\n")
        fh.flush()
        rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=REPO)
    return "ok" if rc == 0 and (out / "metrics.json").exists() else "ERROR"


def summary(labels):
    import numpy as np
    groups = {}
    for g, n, _ in cases():
        groups.setdefault(g, []).append(n)
    print("per group: runs, falls, wheel-wheel contact runs, other self-contact runs, mean t100 of finished runs, "
          "min clearance [m]")
    for label in labels:
        print(f"== {label}")
        for g, names in groups.items():
            ms_ = []
            for nm in names:
                p = OUT / label / nm / "metrics.json"
                if p.exists():
                    d = json.loads(p.read_text())
                    ms_.append((d["metrics"], d.get("contacts", {}).get("self_pairs", {})))
            if not ms_:
                continue
            fell = sum(bool(m["fell"]) for m, _ in ms_)
            ww = sum(any("wheel_collision | R" in k for k in sp) for _, sp in ms_)
            so = sum(bool(m["self_collision"]) and not any("wheel_collision | R" in k for k in sp) for m, sp in ms_)
            ok = [m["dash_time_s"] for m, _ in ms_ if m["completed"] and not m["fell"]]
            cl = min((m["min_clearance_m"] if m["min_clearance_m"] is not None else 1.0) for m, _ in ms_)
            t = f"{np.mean(ok):.2f}" if ok else "nan"
            print(f"  {g:<10} {len(ms_):>3}  fell {fell:>2}  ww {ww:>2}  self {so:>2}  t100 {t}  clr {cl:+.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy")
    ap.add_argument("--label")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--summary", nargs="+", default=None)
    a = ap.parse_args()
    if a.summary:
        summary(a.summary)
        return
    policy = Path(a.policy).resolve()
    todo = [(policy, a.label, g, n, args) for g, n, args in cases()]
    print(f"{a.label}: {len(todo)} runs", flush=True)
    res = {"ok": 0, "skip": 0, "ERROR": 0}
    with ThreadPoolExecutor(a.jobs) as ex:
        for item, r in zip(todo, ex.map(run_one, todo)):
            res[r] += 1
            if r == "ERROR":
                print("ERROR", item[3], flush=True)
    print("finished", res, flush=True)


if __name__ == "__main__":
    main()
