"""One continuous obstacle course, driven start to finish in a single rollout.

    python scripts/eval_obstacle_course.py -p logs/.../model_5800.pt
    python scripts/eval_obstacle_course.py -p logs/.../model_5800.pt --payload-kg 12 --vx 1.2

The course is ONE MuJoCo scene: the robot spawns once at the start and drives
straight through every section without a reset. It is run twice: first with no
payload, then from a fresh spawn with ``--payload-kg`` (default 10 kg) mounted
``--payload-com-z`` above the base.

Layout along +x (all heights above the floor, course 24 m wide):

    flat run-up  ->  bump field  ->  3 x 10 cm steps up, landing, drop back to
    the floor  ->  10 cm hurdle across the path  ->  ramp up to 60 cm  ->  deck
    ->  60 cm drop  ->  flat finish

(the ramp is only there to get the robot up to the 60 cm drop-off).

A pass FAILS at the first moment that |roll| or |pitch| reaches 70 deg (the
hardware safety cut-off), or the base stays within 12 cm of the ground under
it for 0.5 s (lying on the ground), or the robot leaves the 24 m-wide course.
Everything after that moment is ignored.

The command is a constant forward speed with zero yaw rate: sim2sim has no
steering, so nothing corrects the heading the way the driver does on the real
dash. The course is wide so heading drift does not end a pass by itself; the
report gives the drift (final heading and lateral offset) as its own number. The report gives, per section, when
the robot entered and left it, its mean speed and the worst roll / pitch, and
where it failed.

This script does not change any existing evaluator: it writes a scene file and
calls ``scripts/sim2sim_mujoco_dhav1w.py`` as a subprocess, then reads the
per-step ``timeseries_policy.csv`` that its ``--analyze`` mode writes.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
import _scene_builder as sb  # noqa: E402

FALL_DEG = 70.0
DOWN_CLEARANCE = 0.12   # base this close to the ground under it = lying down [m]
DOWN_HOLD_S = 0.5
HALF_WIDTH = 12.0       # course half-width [m] (wide: no steering in sim2sim)


@dataclass
class Section:
    name: str
    x0: float
    x1: float


def build_course(bump_h: float, step_h: float, n_steps: int, tread: float,
                 hurdle_h: float, drop_h: float, seed: int):
    """Return (mjcf string, sections, ground_height(x) function, course end x)."""
    geoms: list[str] = []
    sections: list[Section] = []
    segs: list[tuple[float, float, str, tuple]] = []   # x0, x1, kind, params for ground height
    W = HALF_WIDTH

    def box(name, x0, x1, z_top, z_bot=0.0):
        hx, hz = (x1 - x0) / 2, (z_top - z_bot) / 2
        geoms.append(f'    <geom name="{name}" type="box" material="stair" contype="1" conaffinity="1" '
                     f'size="{hx:.4f} {W:.4f} {hz:.4f}" pos="{x0 + hx:.4f} 0 {z_bot + hz:.4f}"/>')

    x = 0.0
    # 1. flat run-up
    sections.append(Section("flat", x, x + 6.0)); x += 6.0
    # 2. bump field: half-buried spheres (same construction as the suite's uneven scene)
    rng = np.random.default_rng(seed)
    bx0, bx1, k = x, x + 10.0, 0
    for xi in np.arange(bx0 + 0.3, bx1 - 0.3, 0.55):
        for yi in np.arange(-W + 0.3, W - 0.3, 0.55):
            px = xi + rng.uniform(-0.19, 0.19); py = yi + rng.uniform(-0.19, 0.19)
            h = rng.uniform(0.35, 1.0) * bump_h
            r = 0.28 * rng.uniform(0.8, 1.4)
            geoms.append(f'    <geom name="bump_{k}" type="sphere" size="{r:.3f}" pos="{px:.3f} {py:.3f} {h - r:.4f}" '
                         f'material="stair" contype="1" conaffinity="1"/>'); k += 1
    sections.append(Section(f"bumps (up to {bump_h * 100:.0f} cm)", bx0, bx1)); x = bx1
    # gap
    sections.append(Section("flat gap", x, x + 3.0)); x += 3.0
    # 3. steps up, landing, drop back to the floor
    s0 = x
    for i in range(1, n_steps + 1):
        box(f"step_{i}", x, x + tread, i * step_h); segs.append((x, x + tread, "flat", (i * step_h,))); x += tread
    top = n_steps * step_h
    box("step_landing", x, x + 1.0, top); segs.append((x, x + 1.0, "flat", (top,))); x += 1.0
    sections.append(Section(f"{n_steps} x {step_h * 100:.0f} cm steps up + {top * 100:.0f} cm drop back", s0, x + 0.6))
    # gap after the drop
    sections.append(Section("flat gap", x + 0.6, x + 2.5)); x += 3.0
    # 4. hurdle across the path
    box("hurdle", x, x + 0.4, hurdle_h); segs.append((x, x + 0.4, "flat", (hurdle_h,)))
    sections.append(Section(f"{hurdle_h * 100:.0f} cm hurdle", x - 0.5, x + 1.2)); x += 1.2
    sections.append(Section("flat gap", x, x + 2.8)); x += 2.8
    # 5. ramp up to the deck, deck, drop off
    L = 6.0; th = math.atan2(drop_h, L); t = 0.5; a = math.hypot(L, drop_h) / 2
    mx, mz = x + L / 2, drop_h / 2
    cx, cz = mx + math.sin(th) * t, mz - math.cos(th) * t   # top face through the ramp line
    qw, qy = math.cos(-th / 2), math.sin(-th / 2)
    geoms.append(f'    <geom name="ramp" type="box" material="stair" contype="1" conaffinity="1" '
                 f'size="{a:.4f} {W:.4f} {t:.4f}" pos="{cx:.4f} 0 {cz:.4f}" quat="{qw:.6f} 0 {qy:.6f} 0"/>')
    segs.append((x, x + L, "ramp", (drop_h / L, x)))
    sections.append(Section(f"ramp up to {drop_h * 100:.0f} cm", x, x + L)); x += L
    box("deck", x, x + 2.5, drop_h); segs.append((x, x + 2.5, "flat", (drop_h,)))
    sections.append(Section(f"deck + {drop_h * 100:.0f} cm drop", x, x + 3.5)); x += 3.5
    sections.append(Section("flat finish", x, x + 8.0)); x += 8.0

    def ground(px: np.ndarray) -> np.ndarray:
        g = np.zeros_like(px)
        for x0, x1, kind, p in segs:
            m = (px >= x0) & (px < x1)
            g[m] = p[0] if kind == "flat" else p[0] * (px[m] - p[1])
        return g

    mjcf = (sb._scene_header("dhav1w_obstacle_course", "dhav1w") + "  <worldbody>\n" + sb._SCENE_LIGHT
            + sb._FLOOR_GEOM + "\n".join(geoms) + "\n  </worldbody>\n</mujoco>\n")
    return mjcf, sections, ground, x


def run_pass(scene: Path, policy: Path, out: Path, vx: float, duration: float,
             payload_kg: float, payload_com_z: float, video: bool) -> int:
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(REPO / "scripts" / "sim2sim_mujoco_dhav1w.py"),
           "-m", str(scene), "-p", str(policy), "--cmd-vel", str(vx), "0", "0",
           "--duration", str(duration), "--analyze", "--analyze-dir", str(out),
           "--plot-format", "none", "--no-analyze-rewards", "--analyze-settle", "0.0"]
    if payload_kg > 0:
        cmd += ["--payload-kg", str(payload_kg), "--payload-com-z", str(payload_com_z)]
    if video:
        cmd += ["--video-out", str(out / "video.mp4")]
    with open(out / "stdout.log", "w", encoding="utf-8") as log:
        return subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=REPO,
                              env={**os.environ, "PYTHONUTF8": "1"}).returncode


def grade(out: Path, sections: list[Section], ground, end_x: float) -> dict:
    d = np.genfromtxt(out / "timeseries_policy.csv", delimiter=",", names=True)
    t, x, y, z = d["t"], d["base_x"], d["base_y"], d["base_z"]
    roll, pitch = np.degrees(np.abs(d["roll"])), np.degrees(np.abs(d["pitch"]))
    clearance = z - ground(x)
    dt = float(t[1] - t[0])
    fail_i, reason = None, ""
    tip = np.flatnonzero((roll >= FALL_DEG) | (pitch >= FALL_DEG))
    if tip.size:
        fail_i, reason = int(tip[0]), f"|roll| or |pitch| reached {FALL_DEG:.0f} deg"
    hold = max(1, int(round(DOWN_HOLD_S / dt)))
    down = np.convolve((clearance < DOWN_CLEARANCE).astype(float), np.ones(hold), "valid")
    idx = np.flatnonzero(down >= hold)
    if idx.size and (fail_i is None or idx[0] < fail_i):
        fail_i, reason = int(idx[0]), "body on the ground"
    off = np.flatnonzero(np.abs(y) > HALF_WIDTH)
    if off.size and (fail_i is None or off[0] < fail_i):
        fail_i, reason = int(off[0]), "left the course sideways"
    n = len(t) if fail_i is None else fail_i + 1
    rows = []
    for s in sections:
        inside = np.flatnonzero((x[:n] >= s.x0) & (x[:n] < s.x1))
        r = {"section": s.name, "x0": round(s.x0, 2), "x1": round(s.x1, 2)}
        if not inside.size:
            r["result"] = "not reached"
        else:
            i0, i1 = inside[0], inside[-1]
            passed = bool(np.any(x[:n] >= s.x1))
            r.update({
                "t_in": round(float(t[i0]), 2),
                "t_out": round(float(t[np.flatnonzero(x[:n] >= s.x1)[0]]), 2) if passed else None,
                "mean_speed": round((min(float(x[i1]), s.x1) - s.x0) / max(float(t[i1] - t[i0]), dt), 2),
                "max_roll_deg": round(float(roll[i0:i1 + 1].max()), 1),
                "max_pitch_deg": round(float(pitch[i0:i1 + 1].max()), 1),
                "result": "passed" if passed else ("FAILED here" if fail_i is not None else "stuck here"),
            })
        rows.append(r)
    finished = bool(np.any(x[:n] >= end_x - 0.5))
    return {
        "status": "FINISHED" if finished else ("FAILED" if fail_i is not None else "DID NOT FINISH (stuck)"),
        "fail_reason": reason if fail_i is not None else "",
        "fail_t": round(float(t[fail_i]), 2) if fail_i is not None else None,
        "fail_x": round(float(x[fail_i]), 2) if fail_i is not None else None,
        "distance_m": round(float(x[:n].max()), 2),
        "course_length_m": round(end_x, 2),
        "time_s": round(float(t[n - 1]), 2),
        "max_roll_deg": round(float(roll[:n].max()), 1),
        "max_pitch_deg": round(float(pitch[:n].max()), 1),
        "heading_drift_deg": round(float(np.degrees(np.unwrap(d["yaw"])[n - 1] - d["yaw"][0])), 1),
        "lateral_offset_m": round(float(y[n - 1]), 2),
        "sections": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-p", "--policy", required=True, help="checkpoint .pt (params/ next to it) or TorchScript")
    ap.add_argument("--payload-kg", type=float, default=10.0, help="payload for the second pass (default 10)")
    ap.add_argument("--payload-com-z", type=float, default=0.14, help="payload COM height above the base [m]")
    ap.add_argument("--vx", type=float, default=1.5, help="forward speed command for the whole course [m/s]")
    ap.add_argument("--bump-height", type=float, default=0.08)
    ap.add_argument("--step-height", type=float, default=0.10)
    ap.add_argument("--n-steps", type=int, default=3)
    ap.add_argument("--tread", type=float, default=0.35)
    ap.add_argument("--hurdle-height", type=float, default=0.10)
    ap.add_argument("--drop-height", type=float, default=0.60)
    ap.add_argument("--seed", type=int, default=0, help="bump layout")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--out", default=None, help="default analysis/obstacle_course/<run>_<checkpoint>")
    args = ap.parse_args()

    policy = Path(args.policy).resolve()
    out_root = Path(args.out) if args.out else (
        REPO / "analysis" / "obstacle_course" / f"{policy.parent.name}_{policy.stem}")
    out_root.mkdir(parents=True, exist_ok=True)

    mjcf, sections, ground, end_x = build_course(args.bump_height, args.step_height, args.n_steps,
                                                 args.tread, args.hurdle_height, args.drop_height, args.seed)
    scene = sb.write_scene(mjcf, "scene_obstacle_course.xml")
    duration = round(end_x / max(args.vx, 0.1) + 20.0, 1)
    print(f"[course] {end_x:.1f} m, {len(sections)} sections, cmd vx {args.vx} m/s, {duration} s per pass")

    passes = [("no_payload", 0.0)] + ([("payload_%gkg" % args.payload_kg, args.payload_kg)] if args.payload_kg > 0 else [])
    results = {}
    for tag, kg in passes:
        out = out_root / tag
        print(f"[course] pass '{tag}' ...", flush=True)
        rc = run_pass(scene, policy, out, args.vx, duration, kg, args.payload_com_z, not args.no_video)
        if rc != 0 or not (out / "timeseries_policy.csv").exists():
            results[tag] = {"status": f"ERROR (exit {rc}, see {out / 'stdout.log'})", "sections": []}
            print(f"[course] {tag}: {results[tag]['status']}")
            continue
        res = grade(out, sections, ground, end_x)
        res["payload_kg"] = kg
        results[tag] = res
        print(f"[course] {tag}: {res['status']} {res['fail_reason']} | {res['distance_m']} / "
              f"{res['course_length_m']} m in {res['time_s']} s")

    (out_root / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    lines = [f"# Obstacle course: {policy}", "",
             f"cmd vx {args.vx} m/s | course {end_x:.1f} m | fail at |roll| or |pitch| >= {FALL_DEG:.0f} deg, "
             f"body on the ground, or off the course", ""]
    for tag, res in results.items():
        lines += [f"## {tag}", "", f"**{res['status']}** {res.get('fail_reason', '')}"
                  + (f" at t = {res['fail_t']} s, x = {res['fail_x']} m" if res.get("fail_t") is not None else ""), ""]
        if res.get("sections"):
            lines += [f"distance {res['distance_m']} / {res['course_length_m']} m, {res['time_s']} s, "
                      f"max roll {res['max_roll_deg']} deg, max pitch {res['max_pitch_deg']} deg, "
                      f"heading drift {res['heading_drift_deg']} deg, lateral offset {res['lateral_offset_m']} m", "",
                      "| section | x (m) | in (s) | out (s) | mean speed | max roll | max pitch | result |",
                      "|---|---|---|---|---|---|---|---|"]
            for r in res["sections"]:
                lines.append(f"| {r['section']} | {r['x0']}-{r['x1']} | {r.get('t_in', '')} | {r.get('t_out') or ''} | "
                             f"{r.get('mean_speed', '')} | {r.get('max_roll_deg', '')} | {r.get('max_pitch_deg', '')} | {r['result']} |")
            if (out_root / tag / "video.mp4").exists():
                lines += ["", f"video: {out_root / tag / 'video.mp4'}"]
        lines.append("")
    (out_root / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    with open(out_root / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pass", "section", "x0", "x1", "t_in", "t_out", "mean_speed", "max_roll_deg", "max_pitch_deg", "result"])
        for tag, res in results.items():
            for r in res.get("sections", []):
                w.writerow([tag, r["section"], r["x0"], r["x1"], r.get("t_in"), r.get("t_out"), r.get("mean_speed"),
                            r.get("max_roll_deg"), r.get("max_pitch_deg"), r["result"]])
    print(f"[course] wrote {out_root / 'summary.md'}")


if __name__ == "__main__":
    main()
