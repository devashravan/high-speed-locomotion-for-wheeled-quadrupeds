"""Which physics setting costs model_9799 its speed on xTerra's evaluator?

model_9799 runs ~6.1 m/s in mjlab (training sim) but ~4.6 m/s on the sim2sim
evaluator. Both load the same MJCF, motor law and PD gains; the solver options
differ:

    setting              mjlab (training)   evaluator (dhav1w.xml)
    timestep             0.005 s            0.0005 s
    integrator           implicitfast       RK4
    impratio             10                 100
    iterations / ls      10 / 20            100 / 50
    ccd_iterations       50                 35

and mjlab's robot cfg (dhav1w_constants.FULL_COLLISION) rewrites the wheel contact:

    wheel contact        mjlab (training)   evaluator (dhav1w.xml)
    condim               3 (slide only)     6 (slide + torsion + rolling)
    friction             0.6                0.8, torsion 0.02, rolling 0.01
    solimp width         0.023              0.001

This script runs the UNMODIFIED evaluator driver (scripts/sim2sim_mujoco_dhav1w.py)
on flat ground at a constant forward command, once per config. Each config swaps
one or more of the evaluator's options for mjlab's value, by wrapping the driver's
``load_model`` (the driver file itself is not touched). If a config brings the
speed back toward 6 m/s, that setting is what the policy exploits in training.

    .venv/Scripts/python.exe scripts/sim_gap_sweep.py                    # all configs
    .venv/Scripts/python.exe scripts/sim_gap_sweep.py --configs eval mjlab_all --duration 10

Output: one table row per config (mean speed after warm-up, time to 100 m,
lateral drift, airborne fraction, lowest base height) and a CSV + per-config
traces under analysis/sim_gap_sweep/.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts"
DEFAULT_POLICY = REPO / "runs" / "p3_s5b" / "model_9799.pt"
DEFAULT_SCENE = REPO / "xterra_loco" / "mjlab" / "assets" / "dhav1w" / "xmls" / "scene_flat.xml"
DEFAULT_OUT = REPO / "analysis" / "sim_gap_sweep"

AIR_MARGIN = 0.01        # axle this far above its own 5th-percentile height counts as off the ground [m]
WHEEL_GEOMS = tuple(f"{leg}_wheel_collision" for leg in ("FL", "FR", "RL", "RR"))

# mjlab's values (velocity_env_cfg + dhav1w env_cfgs), applied one group at a time.
MJLAB = {
    "timestep": 0.005,
    "integrator": "implicitfast",
    "impratio": 10.0,
    "iterations": 10,
    "ls_iterations": 20,
    "ccd_iterations": 50,
}
# mjlab's wheel contact (dhav1w_constants.FULL_COLLISION); the floor keeps its own values,
# and the wheel has priority 1 in both, so the wheel's friction is the pair's friction.
MJLAB_WHEEL = {
    "wheel_condim": 3,
    "wheel_friction": (0.6, 0.0, 0.0),
    "wheel_solimp_width": 0.023,
}
CONFIGS: dict[str, dict] = {
    "eval": {},
    "impratio10": {"impratio": MJLAB["impratio"]},
    "iters10": {"iterations": MJLAB["iterations"], "ls_iterations": MJLAB["ls_iterations"]},
    "implicitfast": {"integrator": MJLAB["integrator"]},
    "dt5ms_implicit": {"timestep": MJLAB["timestep"], "integrator": MJLAB["integrator"]},
    "dt2ms_implicit": {"timestep": 0.002, "integrator": MJLAB["integrator"]},
    "mjlab_solver": dict(MJLAB),
    "wheel_condim3": {"wheel_condim": 3},
    "wheel_fric06": {"wheel_friction": (0.6, 0.02, 0.01)},
    "wheel_solimp": {"wheel_solimp_width": MJLAB_WHEEL["wheel_solimp_width"]},
    "wheel_mjlab": dict(MJLAB_WHEEL),
    "mjlab_all": {**MJLAB, **MJLAB_WHEEL},
}


def apply_opts(model, opts: dict) -> None:
    """Overwrite ``model.opt`` fields with mjlab's values."""
    import mujoco

    wheels = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in WHEEL_GEOMS]
    if min(wheels) < 0:
        raise RuntimeError(f"wheel geoms {WHEEL_GEOMS} not all found")
    for key, val in opts.items():
        if key == "wheel_condim":
            for g in wheels:
                model.geom_condim[g] = int(val)
        elif key == "wheel_friction":
            for g in wheels:
                model.geom_friction[g] = val
        elif key == "wheel_solimp_width":
            for g in wheels:
                model.geom_solimp[g][2] = float(val)
        elif key == "integrator":
            model.opt.integrator = {
                "implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
                "implicit": mujoco.mjtIntegrator.mjINT_IMPLICIT,
                "euler": mujoco.mjtIntegrator.mjINT_EULER,
                "rk4": mujoco.mjtIntegrator.mjINT_RK4,
            }[val]
        else:
            setattr(model.opt, key, type(getattr(model.opt, key))(val))


def child(opts: dict, driver_argv: list[str]) -> None:
    """Run the evaluator driver in this process with ``load_model`` wrapped."""
    sys.path.insert(0, str(SCRIPTS))
    import sim2sim_mujoco_dhav1w as drv

    original = drv.load_model

    def load_model(*a, **kw):
        model = original(*a, **kw)
        apply_opts(model, opts)
        o = model.opt
        import mujoco
        g = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, WHEEL_GEOMS[0])
        print(f"[sim_gap] opts dt={o.timestep} integrator={int(o.integrator)} impratio={o.impratio} "
              f"iterations={o.iterations} ls_iterations={o.ls_iterations} ccd={o.ccd_iterations} "
              f"wheel condim={int(model.geom_condim[g])} friction={list(model.geom_friction[g])} "
              f"solimp={list(model.geom_solimp[g][:3])}", flush=True)
        return model

    drv.load_model = load_model
    sys.argv = ["sim2sim_mujoco_dhav1w.py", *driver_argv]
    drv.main()


def analyse(trace: Path, warmup: float) -> dict:
    d = np.genfromtxt(trace, delimiter=",", names=True)
    t, x, y, z, v = d["t"], d["base_x"], d["base_y"], d["base_z"], d["vfwd_body"]
    wz = np.stack([d["wheel_z_FL"], d["wheel_z_FR"], d["wheel_z_RL"], d["wheel_z_RR"]], 1)
    steady = t >= warmup
    dx = x - x[0]
    hit = np.nonzero(dx >= 100.0)[0]
    off = wz > np.percentile(wz, 5, axis=0) + AIR_MARGIN
    return {
        "mean_v": float(np.mean(v[steady])) if steady.any() else float("nan"),
        "t_100m": float(t[hit[0]] - t[0]) if hit.size else float("nan"),
        "dist": float(dx[-1]),
        "drift_y": float(y[-1] - y[0]),
        "air_all4": float(np.mean(off[steady].all(1))) if steady.any() else float("nan"),
        "air_any": float(np.mean(off[steady].any(1))) if steady.any() else float("nan"),
        "min_base_z": float(np.min(z)),
    }


def run_config(name: str, opts: dict, args, spawn_yaw: float = 0.0, tag: str = "") -> dict:
    """One evaluator rollout. ``spawn_yaw`` perturbs the start heading (rad): a rollout is
    deterministic, so repeats at different headings are how run-to-run spread is measured."""
    out = Path(args.out)
    trace = out / f"trace_{name}{tag}.csv"
    log = out / f"log_{name}{tag}.txt"
    driver_argv = [
        "--model", str(args.scene), "--policy", str(args.policy),
        "--cmd-vel", str(args.cmd), "0", "0", "--duration", str(args.duration),
        "--spawn-yaw", str(spawn_yaw), "--trace-out", str(trace),
    ]
    cmd = [sys.executable, str(Path(__file__).resolve()), "--child", json.dumps(opts), "--", *driver_argv]
    env = {**os.environ, "PYTHONUTF8": "1", "MUJOCO_GL": os.environ.get("MUJOCO_GL", "egl" if os.name != "nt" else "glfw")}
    with open(log, "w", encoding="utf-8") as fh:
        rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=str(REPO)).returncode
    row = {"config": name + tag, "opts": json.dumps(opts), "rc": rc, "spawn_yaw": spawn_yaw}
    if rc == 0 and trace.exists():
        row.update(analyse(trace, args.warmup))
    else:
        row["error"] = f"exit {rc}, see {log}"
    print(_fmt(row), flush=True)
    return row


def _fmt(r: dict) -> str:
    if "mean_v" not in r:
        return f"{r['config']:>15}  FAILED ({r.get('error')})"
    return (f"{r['config']:>15}  v {r['mean_v']:5.2f} m/s  100 m {r['t_100m']:6.2f} s  "
            f"dist {r['dist']:6.1f} m  drift_y {r['drift_y']:+6.2f} m  "
            f"air(all4) {r['air_all4']:.2f}  air(any) {r['air_any']:.2f}  min z {r['min_base_z']:.3f}")


def main() -> None:
    if "--child" in sys.argv:
        i = sys.argv.index("--child")
        opts = json.loads(sys.argv[i + 1])
        rest = sys.argv[i + 2:]
        child(opts, rest[1:] if rest[:1] == ["--"] else rest)
        return
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    ap.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    ap.add_argument("--cmd", type=float, default=5.0, help="forward command [m/s]")
    ap.add_argument("--duration", type=float, default=30.0, help="seconds per config")
    ap.add_argument("--warmup", type=float, default=8.0, help="seconds excluded from mean speed")
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    ap.add_argument("--jobs", type=int, default=3, help="rollouts run in parallel")
    ap.add_argument("--repeats", type=int, default=1,
                    help="rollouts per config at different start headings (0, +-0.05, +-0.10 rad ...); "
                         "the summary then also prints the mean and spread of the 100 m time")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.scene == DEFAULT_SCENE and not args.scene.exists():
        # scene_*.xml are generated files (gitignored): build the flat scene on a fresh checkout.
        sys.path.insert(0, str(SCRIPTS))
        import _scene_builder

        _scene_builder.resolve_scene("flat")
    print(f"[sim_gap] policy {args.policy}  cmd {args.cmd} m/s  {args.duration} s  configs {args.configs}",
          flush=True)
    yaws = [0.05 * ((k + 1) // 2) * (1 if k % 2 else -1) for k in range(args.repeats)]  # 0, +.05, -.05, +.1 ...
    jobs = [(n, yaw, f"_r{k}" if args.repeats > 1 else "") for n in args.configs for k, yaw in enumerate(yaws)]
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        rows = list(pool.map(lambda j: run_config(j[0], CONFIGS[j[0]], args, j[1], j[2]), jobs))
    print("\n=== summary (evaluator driver, flat, cmd %.1f m/s) ===" % args.cmd)
    for r in rows:
        print(_fmt(r))
    if args.repeats > 1:
        print(f"--- per config over {args.repeats} headings: 100 m time mean +- spread (min..max), speed ---")
        for n in args.configs:
            rs = [r for r in rows if r["config"].startswith(n + "_r") and "t_100m" in r]
            if rs:
                t = np.array([r["t_100m"] for r in rs], dtype=float)
                v = np.array([r["mean_v"] for r in rs], dtype=float)
                print(f"{n:>15}  100 m {np.nanmean(t):6.2f} +- {np.nanstd(t):4.2f} s "
                      f"({np.nanmin(t):.2f}..{np.nanmax(t):.2f})  v {np.nanmean(v):.2f} m/s  n={len(t)}")
    keys = ["config", "opts", "rc", "spawn_yaw", "mean_v", "t_100m", "dist", "drift_y", "air_all4", "air_any",
            "min_base_z", "error"]
    with open(args.out / "summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"[sim_gap] wrote {args.out / 'summary.csv'}")


if __name__ == "__main__":
    main()
