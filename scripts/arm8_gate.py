"""Replay the Mars CPU gate with Stab2's deployment params for every checkpoint."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np


def crossing_time(tick, distance):
    progress, t = tick["progress"], tick["t"]
    i = np.flatnonzero(progress >= distance)[0]
    return float(np.interp(distance, progress[i - 1:i + 1], t[i - 1:i + 1])) if i else float(t[0])


def run_case(rith, policy, out, spec, strict_contacts=False, heading_hold="off"):
    name, args = spec
    folder = out / name
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONPATH": str(rith),
           "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MUJOCO_GL": "egl"}
    with (out / f"{name}.log").open("w", encoding="utf-8") as log:
        subprocess.run([sys.executable, "scripts/eval_scenario_dhav1w.py", "--policy", str(policy),
                        "--name", name, "--out", str(folder), "--leg-curve", "measured",
                        "--cmd-vel", "6", "0", "0", "--heading-hold", heading_hold, "--no-plot", *args],
                       cwd=rith, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))["metrics"]
    clean = (metrics["completed"] and not metrics["fell"] and not metrics["self_collision"]
             and metrics["off_track_frac"] == 0.0 and (not strict_contacts or not metrics["body_contact"]))
    speed = None
    if name != "dash" and metrics["completed"]:
        with np.load(folder / "timeseries.npz") as tick:
            speed = 40.0 / (crossing_time(tick, 60.0) - crossing_time(tick, 20.0))
    return name, clean, speed, metrics


def gate_cases(seeds, payload_adaptive):
    yield "dash", ["--distance", "100", "--seed", "0"]
    rough = ["--distance", "60", "--runup", "20", "--terrain", "uneven", "--terrain-height", "0.10"]
    if payload_adaptive:
        for seed in seeds:
            yield f"bare_uneven_s{seed}", [*rough, "--seed", str(seed)]
    for case, dx in (("C", "0"), ("F", "0.07")):
        for seed in seeds:
            yield f"pay{case}_uneven_s{seed}", [*rough, "--payload-kg", "10", "--com-shift", dx, "0", "0.14",
                                              "--seed", str(seed)]


def launch_stats(tick):
    starts = np.flatnonzero(tick["cmd_vx"] > 0.05)
    if not starts.size:
        return (float("inf"),) * 4
    elapsed = tick["t"][starts[0]:] - tick["t"][starts[0]]
    vx = tick["vx"][starts[0]:]
    pitch = tick["pitch"][starts[0]:][elapsed <= 2.5]
    times = [elapsed[vx >= speed] for speed in (4.0, 5.0, 6.0)]
    return (float(np.degrees(pitch.max())), *(float(t[0]) if t.size else float("inf") for t in times))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Exported model_N_jit.pt")
    parser.add_argument("out", type=Path, help="New output directory")
    parser.add_argument("--rith", type=Path, default=Path.home() / "claude_stab/rith")
    parser.add_argument("--params", type=Path, default=Path.home() / "claude_stab/ckpt/pkg_stab2_250_cap6/params")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--payload-adaptive", action="store_true",
                        help="Compare both 10 kg placements with same-seed bare runs at the same 6 m/s request")
    parser.add_argument("--heading-hold", choices=("off", "heading", "line"), default="off",
                        help="Evaluator driver (ChatGPT round 7: 'line' as in the team eval; 'off' = supplementary)")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    package = out / "policy"
    shutil.copytree(args.params, package / "params")
    policy = package / args.checkpoint.name
    shutil.copy2(args.checkpoint, policy)

    def replay(spec):
        return run_case(args.rith.resolve(), policy, out, spec, strict_contacts=args.payload_adaptive,
                        heading_hold=args.heading_hold)

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for name, clean, speed, m in pool.map(replay, gate_cases(args.seeds, args.payload_adaptive)):
            speed_min = 4.5 if args.payload_adaptive and name.startswith("pay") else 5.5
            label = "FAIL" if not clean else "SLOW" if speed is not None and speed < speed_min else "PASS"
            v = "-" if speed is None else f"{speed:.2f}"
            print(f"{name:16} {label:4} {m['run_time_s']:6.2f}s {m['distance_m']:6.2f}m "
                  f"rough_v={v} fell={m['fell']} self={m['self_collision']} "
                  f"body={m['body_contact']} off={m['off_track_frac']:.3f}")
            if args.payload_adaptive and name == "dash":
                with np.load(out / name / "timeseries.npz") as tick:
                    dip, t4, t5, t6 = launch_stats(tick)
                print(f"launch nose-down (first 2.5 s)={dip:.2f} deg, "
                      f"time to 4/5/6 m/s={t4:.2f}/{t5:.2f}/{t6:.2f} s")


if __name__ == "__main__":
    main()
