"""100 m dash from standing under the scoring conditions, in plain MuJoCo (sim2sim).

The sprint test (``sprint_eval_dhav1w.py``) with the README's disturbances on every run:

* 10 kg payload, centre of mass +14 cm up and shifted 0 / +-7 cm in x or y (cycled over runs);
* one 250 N, 0.1 s sideways push at ``--push-at`` s (left and right alternate);
* wheel friction cycled over ``--frictions`` (MJCF default 0.8);
* full stick ``--vmax`` on every terrain at difficulty ``--difficulty`` (0.5 = ~10 cm obstacles).

Reported per run and in total: fell, trunk contact, self-collision, average and top speed,
heading change. Pick checkpoints by this table, not by training reward.

    python scripts/score_eval_dhav1w.py -p <run>/model_N_jit.pt --vmax 9.0
    python scripts/score_eval_dhav1w.py -p ... --vmax 7.0 --difficulty 0.5 --seeds 3 --frictions 0.4 0.8 1.2
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPT_DIR.parent))

import custom_eval_dhav1w as ce  # noqa: E402
import sprint_eval_dhav1w as se  # noqa: E402

COMS = ((0.0, 0.0), (ce.COM_XY, 0.0), (-ce.COM_XY, 0.0), (0.0, ce.COM_XY), (0.0, -ce.COM_XY))


def disturb(jobs: list[dict], args) -> list[dict]:
    for k, j in enumerate(jobs):
        cx, cy = COMS[k % len(COMS)]
        fr = args.frictions[k % len(args.frictions)]
        side = (0.0, 1.0) if k % 2 == 0 else (0.0, -1.0)
        sc = j["scenario"]
        j["scenario"] = dataclasses.replace(
            sc, payload=(args.payload_kg, cx, cy, ce.COM_Z), friction=fr,
            pushes=[(args.push_at, args.push_n, side, ce.PUSH_DUR_S)],
            desc=f"{sc.desc}, {args.payload_kg:g} kg COM ({cx:+.2f}, {cy:+.2f}, {ce.COM_Z:+.2f}), "
                 f"mu {fr:g}, {args.push_n:g} N push at {args.push_at:g} s {'left' if side[1] > 0 else 'right'}")
        j.update(com=(cx, cy), friction=fr, push_side="left" if side[1] > 0 else "right")
    return jobs


def row(job: dict, r: dict) -> dict:
    out = se.row_of(job, r)
    m = r.get("metrics") or {}
    out.update(friction=job["friction"], com_x=job["com"][0], com_y=job["com"][1], push=job["push_side"],
               self_collision_frac=round(float(m.get("self_collision_frac") or 0.0), 4),
               self_collision_fmax_n=round(float(m.get("self_collision_fmax_n") or 0.0), 1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-p", "--policy", required=True)
    ap.add_argument("--deploy-cfg", default=None)
    ap.add_argument("--vmax", type=float, default=6.0, help="full-stick command on every run")
    ap.add_argument("--difficulty", type=float, nargs="*", default=[0.5])
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--payload-kg", type=float, default=ce.PAYLOAD_KG)
    ap.add_argument("--push-at", type=float, default=4.0, help="time of the push [s]")
    ap.add_argument("--push-n", type=float, default=ce.PUSH_FORCE_N)
    ap.add_argument("--frictions", type=float, nargs="+", default=[0.8, 0.4, 1.2])
    ap.add_argument("--max-time", type=float, default=75.0)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--only", nargs="+", default=None)
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    args.flat_speeds = [args.vmax]

    policy = Path(args.policy).resolve()
    deploy = ce.resolve_deploy(policy, args.deploy_cfg)
    jobs = disturb(se.build_jobs(args), args)
    out = Path(args.out) if args.out else ce.REPO / "analysis" / "score_eval" / f"{policy.parent.name}_{policy.stem}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"[score] policy {policy}\n[score] {len(jobs)} runs at {args.vmax:g} m/s stick -> {out}", flush=True)

    rows = []
    t0 = time.perf_counter()

    def report(job, r):
        x = row(job, r)
        rows.append(x)
        st = ("ERROR " + str(x["error"]) if x.get("error") else "FELL" if x.get("fell")
              else "TRUNK" if x.get("trunk") else "ok" if x.get("finished") else "slow")
        print(f"  {x['run']:24s} {st:6s} mu {x['friction']:.1f} push {x['push']:5s} dist {x.get('distance_m', 0):6.1f} m"
              f"  avg {x.get('avg_speed_mps') or 0:5.2f}  top {x.get('top_speed_mps') or 0:5.2f} m/s"
              f"  yaw {x.get('yaw_deg') or 0:5.0f} deg  self {x['self_collision_frac']:.3f}", flush=True)

    plain = [{k: j[k] for k in ("scenario", "scene_path", "sim_timestep", "course")} for j in jobs]
    if args.viewer or args.jobs <= 1:
        ce._worker_init(str(policy), str(deploy), quiet=True)
        for j, p in zip(jobs, plain):
            report(j, ce._run_job(p, viewer=args.viewer))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs, initializer=ce._worker_init,
                                 initargs=(str(policy), str(deploy), True)) as ex:
            for j, r in zip(jobs, ex.map(ce._run_job, plain)):
                report(j, r)

    keys = ["run", "terrain", "difficulty", "stick_mps", "friction", "com_x", "com_y", "push", "fell", "trunk",
            "finished", "distance_m", "time_s", "avg_speed_mps", "top_speed_mps", "drift_m", "yaw_deg",
            "max_pitch_deg", "max_roll_deg", "self_collision_frac", "self_collision_fmax_n", "error"]
    with open(out / "score.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in keys})
    (out / "score.json").write_text(json.dumps(rows, indent=1, default=str))

    ok = [r for r in rows if not r.get("error")]
    by = defaultdict(list)
    for r in ok:
        by[r["terrain"]].append(r)
    print(f"\n{'terrain':14s} runs fell trunk self  avg   top")
    for t, rs in by.items():
        print(f"{t:14s} {len(rs):4d} {sum(bool(r.get('fell')) for r in rs):4d} {sum(bool(r.get('trunk')) for r in rs):5d}"
              f" {sum(r['self_collision_frac'] > 0 for r in rs):4d} {sum(r.get('avg_speed_mps') or 0 for r in rs) / len(rs):5.2f}"
              f" {max(r.get('top_speed_mps') or 0 for r in rs):5.2f}")
    falls = sum(1 for r in ok if r.get("fell") or r.get("trunk"))
    selfc = sum(1 for r in ok if r["self_collision_frac"] > 0)
    tops = [r.get("top_speed_mps") or 0 for r in ok]
    print(f"[score] {len(ok)} runs: {falls} falls/trunk contacts, {selfc} with self-collision, "
          f"top speed max {max(tops, default=0):.2f} / mean {sum(tops) / max(len(tops), 1):.2f} m/s, "
          f"{time.perf_counter() - t0:.0f} s -> {out / 'score.csv'}")


if __name__ == "__main__":
    main()
