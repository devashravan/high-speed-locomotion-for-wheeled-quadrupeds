"""Hybrid-propulsion evaluation for the DHAV-1W CPG ablation (E0-E5s).

Shows HOW a policy reaches a speed: from the wheels, the legs, or both. For
each commanded forward speed, it runs ``sim2sim_mujoco_dhav1w.py --analyze``
(MuJoCo, CPU, the same policy I/O and actuator model the other evals use) on
flat ground and reads its time series:

- tracking: mean forward speed over the steady window, error, fall (|roll| or
  |pitch| > 70 deg, the hardware trip, or base below 0.15 m)
- propulsion split, from the realised joint torque x joint speed at sim rate:
  positive (propulsive) mechanical work of the 4 wheel joints vs the 12 leg
  joints, absolute work, and the leg share of positive work
- wheel speed saturation: fraction of time any wheel is >= 95 % of 45 rad/s
- ground reaction: per-wheel normal impulse [N s], stance duty (F_n > 1 N),
  airborne fraction (all four wheels unloaded)
- mechanical cost of transport  sum |tau dq| dt / (m g d)  (MECHANICAL, not
  electrical: no motor model is assumed)
- CPG-to-contact agreement: the best match, over Table I's trot / walk offset
  rows, a duty / frequency grid and the clock phase, between eq (2)'s C(t)
  and the measured binary contact. Diagnostic only: the actor never sees the
  CPG, so a high agreement means the gait it learned is CPG-like, not that it
  follows a clock.

Results are written to ``<out>/hybrid_metrics.json`` and
``<out>/hybrid_metrics.md``. Nothing is invented: a speed whose rollout
failed is reported as failed.

    python scripts/eval_hybrid_dhav1w.py --policy <run>/model_<N>.pt \
        --out analysis/hybrid/<run> [--speeds 3.0 3.3 3.44 3.6 3.8 4.0 5.0 6.0]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
_CHILD_ENV = dict(os.environ)  # before anything can set MUJOCO_GL etc.
if os.name == "nt" and "MUJOCO_GL" not in _CHILD_ENV:
    # sim2sim defaults to EGL when DISPLAY is unset, which Windows lacks.
    _CHILD_ENV["MUJOCO_GL"] = "glfw"


def _load_cpg_module():
    """Load mdp/cpg.py by path: importing it as a package would import mjlab,
    which sets MUJOCO_GL=egl and breaks the sim2sim child on Windows."""
    import importlib.util

    path = ROOT / "xterra_loco/mjlab/tasks/velocity/mdp/cpg.py"
    spec = importlib.util.spec_from_file_location("_xt_cpg", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_xt_cpg"] = mod  # dataclasses resolve the module by name
    spec.loader.exec_module(mod)
    return mod


TABLE_I = _load_cpg_module().TABLE_I

DEFAULT_SPEEDS = (3.0, 3.3, 3.44, 3.6, 3.8, 4.0, 5.0, 6.0)
DEFAULT_SCENE = ROOT / "xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml"
WHEEL_NO_LOAD = 45.0  # rad/s, WHEEL_NO_LOAD_SPEED (deploy wheel clip)
FALL_ANGLE = math.radians(70.0)
FALL_BASE_Z = 0.15
CONTACT_N = 1.0
SIGMA = 0.07


# ------------------------------------------------------------------ rollout
def run_rollout(args, speed: float, out_dir: Path) -> tuple[bool, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, str(HERE / "sim2sim_mujoco_dhav1w.py"),
        "--model", str(args.scene), "--policy", str(args.policy),
        "--cmd-vel", f"{speed}", "0", "0",
        "--duration", f"{args.duration}",
        "--analyze", "--analyze-dir", str(out_dir),
        "--plot-format", "none", "--no-analyze-rewards",
        "--analyze-settle", f"{args.settle}",
    ]
    if args.deploy_cfg:
        cmd += ["--deploy-cfg", str(args.deploy_cfg)]
    if args.viewer:
        cmd += ["--viewer"]
    if args.video:
        cmd += ["--video-out", str(out_dir / f"vx_{speed:g}.mp4")]
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT), env=_CHILD_ENV)
    (out_dir / "sim2sim.log").write_text(proc.stdout + "\n" + proc.stderr)
    ok = proc.returncode == 0 and (out_dir / "timeseries_sim.csv").is_file()
    return ok, f"exit {proc.returncode}"


def _read_csv(path: Path) -> dict[str, np.ndarray]:
    with open(path) as f:
        header = f.readline().strip().split(",")
    data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    return {name: data[:, i] for i, name in enumerate(header)}


# ------------------------------------------------------------- CPG matching
def cpg_contact_states(t: np.ndarray, offsets, duty: float, freq: float, phase0: float):
    """Eq (2) on the shared clock g = phase0 + f t (legs FL, FR, RL, RR)."""
    from scipy.special import ndtr

    g = np.mod(phase0 + freq * t[:, None] + np.asarray(offsets)[None, :], 1.0)
    cdf = lambda x: ndtr(x / SIGMA)  # noqa: E731
    return cdf(g) * (1 - cdf(g - duty)) + cdf(g - 1) * (1 - cdf(g - duty - 1))


def best_cpg_agreement(t: np.ndarray, contact: np.ndarray) -> dict:
    """1 - min mean |C - contact| over Table I's legged rows and a grid."""
    best = {"agreement": float(np.mean(contact)), "family": "drive (all stance)",
            "offsets": [1.0] * 4, "duty": 1.0, "freq_hz": 0.0}
    for fam in TABLE_I:
        if fam.name == "drive":
            continue
        duties = np.linspace(*fam.duty_range, 7)
        freqs = np.arange(fam.freq_range[0], fam.freq_range[1] + 1e-9, 0.05)
        for off in fam.offsets:
            for d in duties:
                for f in freqs:
                    for p in np.linspace(0.0, 1.0, 40, endpoint=False):
                        c = cpg_contact_states(t, off, d, f, p)
                        agr = 1.0 - float(np.mean(np.abs(c - contact)))
                        if agr > best["agreement"]:
                            best = {"agreement": agr, "family": fam.name,
                                    "offsets": list(off), "duty": float(d),
                                    "freq_hz": float(f), "phase0": float(p)}
    return best


# --------------------------------------------------------------- metrics
def analyse(out_dir: Path, speed: float, settle: float, cpg_match: bool) -> dict:
    sim = _read_csv(out_dir / "timeseries_sim.csv")
    pol = _read_csv(out_dir / "timeseries_policy.csv")
    meta = json.loads((out_dir / "metrics.json").read_text()).get("meta", {})
    mass = float(meta.get("body_mass") or 0.0)

    joints = [k[2:] for k in sim if k.startswith("q_")]
    tau_tag = "tau_actual" if f"tau_actual_{joints[0]}" in sim else "tau_app"
    wheels = [j for j in joints if j.endswith("_wheel_joint")]
    legs = [j for j in joints if j not in wheels]
    contacts = [k[3:] for k in sim if k.startswith("cn_")]

    ts = sim["t"]
    dt = float(np.median(np.diff(ts)))
    m = ts >= settle
    tp = pol["t"]
    mp = tp >= settle

    roll, pitch, bz = pol["roll"], pol["pitch"], pol["base_z"]
    tripped = (np.abs(roll) > FALL_ANGLE) | (np.abs(pitch) > FALL_ANGLE) | (bz < FALL_BASE_Z)
    fell = bool(tripped.any())
    t_fall = float(tp[np.argmax(tripped)]) if fell else None

    def power(js):
        return np.stack([sim[f"{tau_tag}_{j}"] * sim[f"dq_{j}"] for j in js], axis=1)[m]

    pw, pl = power(wheels), power(legs)
    pos_w = float(np.sum(np.clip(pw, 0, None)) * dt)
    pos_l = float(np.sum(np.clip(pl, 0, None)) * dt)
    abs_w = float(np.sum(np.abs(pw)) * dt)
    abs_l = float(np.sum(np.abs(pl)) * dt)
    wheel_speed = np.stack([np.abs(sim[f"dq_{j}"]) for j in wheels], axis=1)[m]

    v = pol["v_x"][mp]
    if "base_x" in pol:
        dist = float(pol["base_x"][mp][-1] - pol["base_x"][mp][0])
    else:
        dist = float(np.sum(v) * float(np.median(np.diff(tp))))
    cot = (abs_w + abs_l) / (mass * 9.81 * dist) if mass > 0 and dist > 1e-3 else None

    cn = np.stack([sim[f"cn_{c}"] for c in contacts], axis=1)[m] if contacts else None
    grf = {}
    if cn is not None:
        on = cn > CONTACT_N
        for i, c in enumerate(contacts):
            grf[c] = {"impulse_Ns": float(np.sum(cn[:, i]) * dt),
                      "stance_duty": float(np.mean(on[:, i]))}
        airborne = float(np.mean(~on.any(axis=1)))
    else:
        on, airborne = None, None

    out = {
        "cmd_vx": speed,
        "fell": fell,
        "t_fall_s": t_fall,
        "mean_vx": float(np.mean(v)) if v.size else None,
        "abs_err_vx": float(np.mean(np.abs(v - speed))) if v.size else None,
        "distance_m": dist,
        "work_pos_wheels_J": pos_w,
        "work_pos_legs_J": pos_l,
        "work_abs_wheels_J": abs_w,
        "work_abs_legs_J": abs_l,
        "leg_share_pos_work": pos_l / (pos_l + pos_w) if pos_l + pos_w > 0 else None,
        "wheel_saturated_frac": float(np.mean((wheel_speed >= 0.95 * WHEEL_NO_LOAD).any(axis=1))),
        "wheel_speed_max": float(wheel_speed.max()) if wheel_speed.size else None,
        "grf": grf,
        "airborne_frac": airborne,
        "mech_cot": cot,
        "torque_source": tau_tag,
    }
    if cpg_match and on is not None and len(contacts) == 4:
        # policy-rate sampling keeps the grid search cheap
        stride = max(1, int(round(0.02 / dt)))
        out["cpg_agreement"] = best_cpg_agreement(ts[m][::stride] - ts[m][0], on[::stride].astype(float))
    return out


def _fmt(x, nd=2):
    if x is None:
        return "n/a"
    if isinstance(x, bool):
        return "yes" if x else "no"
    return f"{x:.{nd}f}"


def write_report(out: Path, rows: list[dict], policy: str) -> None:
    (out / "hybrid_metrics.json").write_text(json.dumps({"policy": policy, "rows": rows}, indent=2))
    lines = [
        f"# Hybrid propulsion: `{policy}`",
        "",
        "| cmd vx | mean vx | |err| | fell | leg share of +work | wheel sat. | airborne | mech CoT | CPG agreement (family) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        if "error" in r:
            lines.append(f"| {r['cmd_vx']} | rollout failed: {r['error']} |||||||")
            continue
        cpg = r.get("cpg_agreement")
        cpg_s = f"{cpg['agreement']:.2f} ({cpg['family']})" if cpg else "n/a"
        lines.append(
            f"| {r['cmd_vx']} | {_fmt(r['mean_vx'])} | {_fmt(r['abs_err_vx'])} | {_fmt(r['fell'])} "
            f"| {_fmt(r['leg_share_pos_work'])} | {_fmt(r['wheel_saturated_frac'])} "
            f"| {_fmt(r['airborne_frac'])} | {_fmt(r['mech_cot'], 3)} | {cpg_s} |"
        )
    lines += ["", "Per-wheel normal impulse [N s] / stance duty:", ""]
    for r in rows:
        if r.get("grf"):
            parts = ", ".join(f"{k}: {v['impulse_Ns']:.0f}/{v['stance_duty']:.2f}" for k, v in r["grf"].items())
            lines.append(f"- {r['cmd_vx']} m/s: {parts}")
    (out / "hybrid_metrics.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True, help="model_<N>.pt (params/ beside it) or a JIT .pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--speeds", type=float, nargs="+", default=list(DEFAULT_SPEEDS))
    ap.add_argument("--duration", type=float, default=12.0)
    ap.add_argument("--settle", type=float, default=4.0,
                    help="seconds excluded from every metric (acceleration to the command)")
    ap.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    ap.add_argument("--deploy-cfg", type=Path, default=None)
    ap.add_argument("--no-cpg-match", action="store_true")
    ap.add_argument("--reuse", action="store_true", help="analyse existing rollouts only")
    ap.add_argument("--viewer", action="store_true",
                    help="watch each rollout in the MuJoCo viewer (one window per speed; close it to go on)")
    ap.add_argument("--video", action="store_true", help="also save an mp4 in each speed's rollout folder (<out>/v<speed>/vx_<speed>.mp4)")
    args = ap.parse_args()

    out = Path(args.out)
    rows = []
    for v in args.speeds:
        d = out / f"v{v:.2f}"
        if not args.reuse:
            ok, why = run_rollout(args, v, d)
            if not ok:
                rows.append({"cmd_vx": v, "error": f"{why}, see {d / 'sim2sim.log'}"})
                print(f"[FAIL] {v} m/s: {why}")
                continue
        try:
            r = analyse(d, v, args.settle, not args.no_cpg_match)
        except Exception as e:  # noqa: BLE001
            rows.append({"cmd_vx": v, "error": f"analysis failed: {e}"})
            print(f"[FAIL] {v} m/s analysis: {e}")
            continue
        rows.append(r)
        print(f"[OK] {v} m/s: mean vx {_fmt(r['mean_vx'])}, leg share {_fmt(r['leg_share_pos_work'])}, "
              f"fell {r['fell']}")
    write_report(out, rows, str(args.policy))
    print(f"[INFO] wrote {out / 'hybrid_metrics.md'}")


if __name__ == "__main__":
    main()
