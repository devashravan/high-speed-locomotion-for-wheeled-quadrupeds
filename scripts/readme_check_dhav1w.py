"""README pre-submission checks for one DHAV-1W policy, in the repo's own MuJoCo evaluator.

The README lists things that "will cost you" and that no other script here
checks. This runs them and prints PASS / FAIL per item:

  1. deploy.yaml velocity limit. "Check deploy.yaml before every push ... confirm
     the velocity limits are what you actually trained against." The trainer
     records the STARTING command box, not the trained one. ``--vmax V`` is the
     top forward command the policy was trained to; FAIL if the yaml differs.
     ``--write-vmax`` rewrites ``twist_command.lin_vel_x`` to ``[x_min, V]``
     in place (the upper bound only; nothing else in the file is touched).
  2. Standing stance at zero command. "When the velocity command is zero, your
     policy should settle into the stance the hardware is calibrated to ...
     the dash starts from standing." Holds a zero command for ``--stand-s``
     seconds and compares the leg joints with ``default_joint_pos`` and the base
     height with ``pose_command.nominal_height``.
  3. Dash from standing, per ``--dash`` speed: 100 m time, mean speed, cost of
     transport (PS: "a low cost of transport"), heading drift and tilt, with
     ``--payload-kg`` on top if given (PS: "at least 10 kgs").
  4. Whole command range (README: "Evaluate the whole command range, not your
     best point"): ``--sweep`` runs ``scripts/eval_hs_dhav1w.sh`` on the policy.

    python scripts/readme_check_dhav1w.py -p <run>/model_N_jit.pt --vmax 6.0 --dash 3.0 6.0
    python scripts/readme_check_dhav1w.py -p <run>/model_N_jit.pt --vmax 6.0 --write-vmax

Run from the repo root. The policy's ``params/deploy.yaml`` (or ``deploy.yaml``
next to it) is the one checked. Exit code 1 if any check fails.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))
os.environ.setdefault("MPLBACKEND", "Agg")

import mujoco  # noqa: E402

import eval_course_dhav1w as ec  # noqa: E402
from _actuator import add_actuator_args  # noqa: E402

STANCE_JOINT_TOL = 0.10   # rad
STANCE_HEIGHT_TOL = 0.03  # m
STANCE_TILT_TOL = 5.0     # deg


def _deploy_path(policy: Path) -> Path:
    for p in (policy.parent / "params" / "deploy.yaml", policy.parent / "deploy.yaml"):
        if p.exists():
            return p
    raise SystemExit(f"[ERROR] no deploy.yaml next to {policy}")


def check_vmax(deploy: Path, vmax: float | None, write: bool) -> bool:
    cfg = yaml.safe_load(deploy.read_text())
    lo, hi = cfg["twist_command"]["lin_vel_x"]
    print(f"[1] deploy.yaml lin_vel_x = [{lo:g}, {hi:g}]   ({deploy})")
    if vmax is None:
        print("    SKIP: pass --vmax <top trained forward command> to check it")
        return True
    if abs(hi - vmax) < 1e-6:
        print(f"    PASS: upper limit matches --vmax {vmax:g}")
        return True
    if not write:
        print(f"    FAIL: upper limit {hi:g} != trained top command {vmax:g} "
              "(rerun with --write-vmax to fix the file)")
        return False
    text = deploy.read_text()
    pat = re.compile(r"(twist_command:\s*\n\s*lin_vel_x:\s*\n\s*-\s*[-\d.eE+]+\s*\n\s*-\s*)([-\d.eE+]+)")
    new, n = pat.subn(lambda m: m.group(1) + f"{vmax:g}", text, count=1)
    if n != 1:
        print("    FAIL: could not find twist_command.lin_vel_x to rewrite")
        return False
    deploy.write_text(new)
    print(f"    FIXED: upper limit {hi:g} -> {vmax:g}")
    return True


def _setup(args, sections, start_len):
    cfg = ec.course_builder.CourseCfg(sections=tuple(sections), start_len=start_len)
    course = ec.course_builder.build_course(cfg)
    course.push_s = None
    scene = ec.course_builder.write_course(course)
    path = ec.Path2D(course.centerline)
    rt = ec.build_runtime(Path(args.policy).stem, args.policy, None, False, None,
                          height_min=ec.HEIGHT_MIN, actuator_args=args)
    model = ec.load_model(str(scene), args.payload_kg, args.payload_com_z)
    data = mujoco.MjData(model)
    idx = ec.index_model(model)
    return course, path, rt, model, data, idx


def _roll(args, course, path, rt, model, data, idx, speed, dur):
    probe = ec.ContactProbe(model, ec.drv.FOOT_GEOM_NAMES, None)
    return ec.rollout_course(model, data, rt, idx, course, path, speed, dur, 2.0, 1.0, 1.0,
                             0.0, 0.1, corridor_speed=None, viewer=None, probe=probe)


def check_stance(args, deploy: Path) -> bool:
    cfg = yaml.safe_load(deploy.read_text())
    names = cfg["joint_names"]
    nominal_h = float(cfg.get("pose_command", {}).get("nominal_height", 0.44049))
    course, path, rt, model, data, idx = _setup(args, ("start", "finish"), 20.0)
    dur = min(float(args.stand_s), ec.STUCK_S - 0.5)
    log = _roll(args, course, path, rt, model, data, idx, 0.0, dur)
    q = np.asarray(data.qpos[np.asarray(idx.qpos_idx, dtype=int)], dtype=float)
    q0 = np.asarray(rt.default_joint_pos, dtype=float)
    legs = np.asarray(ec.LEG_COLS, dtype=int)
    dev = np.abs(q[legs] - q0[legs])
    worst = int(np.argmax(dev))
    height = float(np.mean(log["pz"][-25:])) if len(log["pz"]) else float("nan")
    tilt = float(np.degrees(max(np.max(np.abs(log["roll"][-25:])), np.max(np.abs(log["pitch"][-25:])))))
    drift = float(np.hypot(log["px"][-1] - log["px"][0], log["py"][-1] - log["py"][0]))
    ok = (log["end_reason"] == "timeout" and dev.max() <= STANCE_JOINT_TOL
          and abs(height - nominal_h) <= STANCE_HEIGHT_TOL and tilt <= STANCE_TILT_TOL)
    print(f"[2] standing at zero command for {dur:g} s: ended '{log['end_reason']}'")
    print(f"    leg joints vs default_joint_pos: max |dev| {dev.max():.3f} rad at {names[legs[worst]]} "
          f"(limit {STANCE_JOINT_TOL})")
    print(f"    base height {height:.3f} m vs nominal {nominal_h:.3f} (limit +-{STANCE_HEIGHT_TOL}); "
          f"tilt {tilt:.1f} deg (limit {STANCE_TILT_TOL}); drift {drift:.2f} m")
    print("    " + ("PASS" if ok else "FAIL: the policy does not rest in the calibrated stance"))
    return ok


def check_dash(args) -> bool:
    ok = True
    course, path, rt, model, data, idx = _setup(args, ("start", "finish"), 100.0)
    print(f"[3] 100 m dash from standing, payload {args.payload_kg:g} kg")
    print(f"    {'cmd':>5} {'result':<12} {'time_s':>7} {'v_mean':>7} {'CoT':>6} {'yaw_err':>8} "
          f"{'drift_m':>8} {'roll':>6} {'pitch':>6}")
    for v in args.dash:
        log = _roll(args, course, path, rt, model, data, idx, float(v), 2.0 * path.length / max(v, 0.1) + 10.0)
        run, _ = ec.summarize_course(log, course, float(v), idx.mass, 0.1)
        wz, cwz = np.asarray(log["wz"]), np.asarray(log["cmd_wz"])
        yaw_err = float(np.sqrt(np.mean((wz - cwz) ** 2))) if len(wz) else float("nan")
        v_mean = run["distance_m"] / max(run["course_time_s"], 1e-6)
        print(f"    {v:5.1f} {run['result']:<12} {run['course_time_s']:7.2f} {v_mean:7.2f} {run['cot']:6.2f} "
              f"{yaw_err:8.3f} {float(np.max(np.abs(log['lat']))):8.2f} "
              f"{float(np.degrees(np.max(np.abs(log['roll'])))):6.1f} "
              f"{float(np.degrees(np.max(np.abs(log['pitch'])))):6.1f}")
        ok &= bool(run["finished"])
    print("    " + ("PASS: every dash finished" if ok else "FAIL: a dash did not finish"))
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", "-p", required=True, help="model_N_jit.pt (TorchScript)")
    ap.add_argument("--vmax", type=float, default=None, help="Top forward command the policy trained to [m/s].")
    ap.add_argument("--write-vmax", action="store_true", help="Rewrite deploy.yaml's upper lin_vel_x to --vmax.")
    ap.add_argument("--stand-s", type=float, default=5.0)
    ap.add_argument("--dash", type=float, nargs="*", default=[], help="Dash commands [m/s]; empty skips check 3.")
    ap.add_argument("--payload-kg", type=float, default=0.0)
    ap.add_argument("--payload-com-z", type=float, default=0.10)
    ap.add_argument("--sweep", action="store_true", help="Also run scripts/eval_hs_dhav1w.sh (full command range).")
    add_actuator_args(ap)
    args = ap.parse_args()

    policy = Path(args.policy).resolve()
    deploy = _deploy_path(policy)
    results = {"deploy vmax": check_vmax(deploy, args.vmax, args.write_vmax),
               "zero-command stance": check_stance(args, deploy)}
    if args.dash:
        results["dash"] = check_dash(args)
    if args.sweep:
        print("[4] full command range: scripts/eval_hs_dhav1w.sh")
        rc = subprocess.call(["bash", str(_SCRIPT_DIR / "eval_hs_dhav1w.sh"), str(policy)])
        results["command sweep ran"] = rc == 0
    print("\n== README checks: " + ", ".join(f"{k}: {'PASS' if v else 'FAIL'}" for k, v in results.items()))
    sys.exit(0 if all(results.values()) else 1)


if __name__ == "__main__":
    main()
