#!/usr/bin/env python3
"""Scenario test suite for a DHAV-1W checkpoint: every scene x (no payload, payload).

Runs ``sim2sim_mujoco_dhav1w.py`` once per scenario -- flat (straight, turning,
250 N push), uneven bumps (6 / 10 cm), stairs (8 / 10 cm risers) and drops
(10 cm / 30 cm / 2 m) -- each without and with a payload, saving a video and
the analytics ``metrics.json`` per run, then writes ``summary.csv`` and
``summary.md`` next to them.

    python scripts/test_suite_dhav1w.py -p logs/.../model_3500.pt
    python scripts/test_suite_dhav1w.py -p ... --only flat stairs_8cm --no-video
    python scripts/test_suite_dhav1w.py -p ... --payload-kg 12 --jobs 2
    python scripts/test_suite_dhav1w.py -p ... --vx 2 3 4      # speed sweep

``--vx`` replaces each scenario's default forward command with every listed
speed (turn rate and push are kept) and scales the scene to it: the bump field
grows and the run is shortened so the robot stays on it, and the drop edge and
first stair move out so the robot reaches the commanded speed before it gets
there.

Output: ``analysis/test_suite/<run>_<ckpt>/<scenario>__<payload>/{video.mp4,
metrics.json, stdout.log}`` plus the two summaries.

"Fell" is the hardware rule: |roll| or |pitch| >= 70 deg at any point. The
analytics' own ``fell`` flag (> 1 rad sustained 0.2 s) is reported alongside.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _scene_builder import (  # noqa: E402
    build_drop_scene,
    build_flat_scene,
    build_stairs_scene,
    build_uneven_scene,
    write_scene,
)

HW_FALL_RAD = math.radians(70.0)

# name, scene builder + kwargs, (vx, vy, wz), duration [s], extra sim2sim args
SCENARIOS = [
    ("flat",        ("flat", {}),                       (3.0, 0.0, 0.0), 12.0, []),
    ("flat_turn",   ("flat", {}),                       (2.0, 0.0, 0.6), 12.0, []),
    ("flat_push",   ("flat", {}),                       (2.0, 0.0, 0.0), 12.0,
     ["--push-force-n", "250", "--push-dir", "0", "1", "0",
      "--push-start-s", "5", "--push-dur-s", "0.1"]),
    ("uneven_6cm",  ("uneven", {"noise_height": 0.06, "half_extent": 16.0}),
                                                        (1.5, 0.0, 0.0), 10.0, []),
    ("uneven_10cm", ("uneven", {"noise_height": 0.10, "half_extent": 16.0}),
                                                        (1.5, 0.0, 0.0), 10.0, []),
    ("step_10cm",   ("stairs", {"step_height": 0.10, "n_steps": 1}),
                                                        (1.0, 0.0, 0.0), 10.0, []),
    ("stairs_8cm",  ("stairs", {"step_height": 0.08}),  (1.0, 0.0, 0.0), 12.0, []),
    ("stairs_10cm", ("stairs", {"step_height": 0.10}),  (1.0, 0.0, 0.0), 12.0, []),
    ("drop_10cm",   ("drop", {"drop_height": 0.10}),    (1.5, 0.0, 0.0), 8.0, []),
    ("drop_30cm",   ("drop", {"drop_height": 0.30}),    (1.5, 0.0, 0.0), 8.0, []),
    ("drop_2m",     ("drop", {"drop_height": 2.0}),     (1.5, 0.0, 0.0), 8.0, []),
]

_BUILDERS = {
    "flat": build_flat_scene,
    "uneven": build_uneven_scene,
    "stairs": build_stairs_scene,
    "drop": build_drop_scene,
}


def _scene_path(name: str, kind: str, kwargs: dict) -> Path:
    """Write the scene once (parent process, so parallel jobs never race)."""
    content = _BUILDERS[kind](**kwargs)
    return write_scene(content, f"scene_suite_{name}.xml")


UNEVEN_MAX_HALF = 30.0   # m; the sphere count grows with the square of this


def _scaled(kind: str, kw: dict, vx: float, duration: float) -> tuple[dict, float]:
    """Scene kwargs + duration sized to a forward speed ``vx``.

    Run-ups give ~1.5 m per m/s to accelerate from standing before the feature.
    """
    kw = dict(kw)
    v = abs(vx)
    if kind == "uneven":
        need = v * duration + 4.0
        kw["half_extent"] = min(max(kw.get("half_extent", 16.0), need), UNEVEN_MAX_HALF)
        if need > kw["half_extent"]:  # stay on the field: shorten the run instead
            duration = max(4.0, (kw["half_extent"] - 3.0) / max(v, 1e-3))
    elif kind == "drop":
        kw["run_up"] = max(3.0, 1.5 * v + 2.0)
        duration = max(duration, kw["run_up"] / max(v, 1e-3) + 4.0)
    elif kind == "stairs":
        kw["start_x"] = max(1.0, 1.5 * v + 1.0)
        duration = max(duration, kw["start_x"] / max(v, 1e-3) + 8.0)
    return kw, duration


def _run_one(job: dict) -> dict:
    out = job["out"]
    out.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, str(REPO / "scripts" / "sim2sim_mujoco_dhav1w.py"),
        "-m", str(job["scene"]), "-p", str(job["policy"]),
        "--cmd-vel", *(str(v) for v in job["cmd"]),
        "--duration", str(job["duration"]),
        "--analyze", "--analyze-dir", str(out), "--plot-format", "none",
        "--no-csv", "--no-analyze-rewards", "--analyze-settle", "2.0",
        "--trace-out", str(out / "trace.csv"),
        *job["extra"],
    ]
    if job["spawn_surface_z"]:
        cmd += ["--spawn-surface-z", str(job["spawn_surface_z"])]
    if job["payload_kg"] > 0:
        cmd += ["--payload-kg", str(job["payload_kg"]),
                "--payload-com-z", str(job["payload_com_z"])]
    if job["video"]:
        cmd += ["--video-out", str(out / "video.mp4")]
    env = {**os.environ, "PYTHONUTF8": "1"}
    with open(out / "stdout.log", "w", encoding="utf-8") as log:
        rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env,
                            cwd=REPO).returncode
    row = {"scenario": job["name"], "payload_kg": job["payload_kg"],
           "cmd_vx": job["cmd"][0], "cmd_wz": job["cmd"][2], "exit": rc}
    mpath = out / "metrics.json"
    if rc != 0 or not mpath.exists():
        row["status"] = "ERROR (see stdout.log)"
        return row
    m = json.loads(mpath.read_text(encoding="utf-8"))
    st, tr = m.get("stability") or {}, m.get("tracking") or {}
    roll, pitch = st.get("roll_abs_max", float("nan")), st.get("pitch_abs_max", float("nan"))
    fell_hw = max(roll, pitch) >= HW_FALL_RAD
    row.update({
        "status": "FELL (>=70 deg)" if fell_hw else "ok",
        "vx_mean": tr.get("achieved_vx_mean"),
        "wz_mean": tr.get("achieved_wz_mean"),
        "vx_err_rms": tr.get("vx_err_rms"),
        "distance_m": st.get("xy_displacement_m"),
        "max_roll_deg": math.degrees(roll),
        "max_pitch_deg": math.degrees(pitch),
        "climb_m": st.get("climb_m"),
        "fell_at_s": st.get("fell_at_s"),
        "cot": (m.get("cost_of_transport") or {}).get("mech_cot"),
        "self_collision_frac": (m.get("self_collision") or {}).get("steps_frac"),
        "t_to_90pct_s": _time_to_frac(out / "trace.csv", job["cmd"][0], 0.9),
        "video": str(out / "video.mp4") if job["video"] else "",
    })
    return row


def _time_to_frac(trace: Path, cmd_vx: float, frac: float):
    """Seconds from the standing start until forward speed first holds
    >= frac * cmd_vx for 0.5 s (None if never, or cmd_vx <= 0)."""
    if cmd_vx <= 0 or not trace.exists():
        return None
    import numpy as np
    d = np.genfromtxt(trace, delimiter=",", names=True)
    t, v = d["t"], d["vfwd_body"]
    ok = v >= frac * cmd_vx
    if len(t) < 2:
        return None
    win = max(1, int(round(0.5 / float(t[1] - t[0]))))
    run = np.convolve(ok.astype(float), np.ones(win), "valid")
    idx = np.flatnonzero(run >= win)
    return float(t[idx[0]]) if idx.size else None


def _fmt(v, nd=2):
    return "" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-p", "--policy", required=True, help="checkpoint .pt (its run dir must hold params/)")
    ap.add_argument("--out", default=None, help="output dir (default analysis/test_suite/<run>_<ckpt>)")
    ap.add_argument("--only", nargs="+", default=None,
                    help=f"subset of scenarios: {' '.join(s[0] for s in SCENARIOS)}")
    ap.add_argument("--payload-kg", type=float, default=10.0, help="payload for the loaded pass (0 disables it)")
    ap.add_argument("--payload-com-z", type=float, default=0.14, help="payload COM height above the base [m]")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--jobs", type=int, default=3, help="parallel sim2sim processes")
    ap.add_argument("--vx", nargs="+", type=float, default=None,
                    help="forward speeds to test (overrides each scenario's default; "
                         "scenes are resized to the speed)")
    args = ap.parse_args()

    policy = Path(args.policy).resolve()
    out_root = Path(args.out) if args.out else (
        REPO / "analysis" / "test_suite" / f"{policy.parent.name}_{policy.stem}")
    out_root.mkdir(parents=True, exist_ok=True)

    scenarios = [s for s in SCENARIOS if not args.only or s[0] in args.only]
    payloads = [0.0] + ([args.payload_kg] if args.payload_kg > 0 else [])

    jobs = []
    for base, (kind, kw0), cmd0, dur0, extra in scenarios:
        speeds = args.vx if args.vx else [cmd0[0]]
        for vx in speeds:
            name = f"{base}_v{vx:g}" if args.vx else base
            cmd = (vx, cmd0[1], cmd0[2])
            kw, dur = _scaled(kind, kw0, vx, dur0) if args.vx else (kw0, dur0)
            scene = _scene_path(name, kind, kw)
            surface = kw.get("drop_height", 0.0) if kind == "drop" else 0.0
            for pk in payloads:
                tag = "nopayload" if pk == 0 else f"payload{pk:g}kg"
                jobs.append({
                    "name": name, "scene": scene, "policy": policy, "cmd": cmd,
                    "duration": dur, "extra": extra, "spawn_surface_z": surface,
                    "payload_kg": pk, "payload_com_z": args.payload_com_z,
                    "video": not args.no_video, "out": out_root / f"{name}__{tag}",
                })

    print(f"[suite] {len(jobs)} runs -> {out_root}")
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as ex:
        rows = []
        for row in ex.map(_run_one, jobs):
            rows.append(row)
            print(f"  {row['scenario']:12s} payload={row['payload_kg']:>4g} kg  "
                  f"{row['status']:16s} vx={_fmt(row.get('vx_mean'))} "
                  f"dist={_fmt(row.get('distance_m'), 1)} m")

    keys = ["scenario", "payload_kg", "status", "cmd_vx", "vx_mean", "vx_err_rms",
            "cmd_wz", "wz_mean", "distance_m", "max_roll_deg", "max_pitch_deg",
            "climb_m", "fell_at_s", "cot", "self_collision_frac", "t_to_90pct_s", "exit", "video"]
    with open(out_root / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    md = ["| scenario | payload | status | cmd vx | vx | cmd wz | wz | dist (m) | max roll | max pitch | CoT | self-coll | t to 90% (s) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(
            f"| {r['scenario']} | {r['payload_kg']:g} kg | {r['status']} | {r['cmd_vx']} | "
            f"{_fmt(r.get('vx_mean'))} | {r['cmd_wz']} | {_fmt(r.get('wz_mean'))} | "
            f"{_fmt(r.get('distance_m'), 1)} | {_fmt(r.get('max_roll_deg'), 0)} | "
            f"{_fmt(r.get('max_pitch_deg'), 0)} | {_fmt(r.get('cot'))} | "
            f"{_fmt(r.get('self_collision_frac'), 3)} | {_fmt(r.get('t_to_90pct_s'))} |")
    (out_root / "summary.md").write_text(f"# Test suite: {policy}\n\n" + "\n".join(md) + "\n",
                                         encoding="utf-8")
    print(f"[suite] wrote {out_root / 'summary.csv'} and summary.md")


if __name__ == "__main__":
    main()
