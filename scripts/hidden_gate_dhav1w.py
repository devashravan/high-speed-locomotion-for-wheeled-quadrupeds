"""Worst-case stand-in for xTerra's hidden sim check (the pre-deployment gate).

    python scripts/hidden_gate_dhav1w.py --policy logs/.../model_1200_jit.pt --workers 8
    python scripts/hidden_gate_dhav1w.py --submission submission/ --strict          # exit 1 unless READY
    python scripts/hidden_gate_dhav1w.py --policy ... --vmax 6.5 7.0 7.5 8.0        # pick the deploy limit
    python scripts/hidden_gate_dhav1w.py --policy ... --seeds 3 --only slam push    # quick look

WHY. The hidden check is not shared. What we were told (doc.md §32-33): a short
sprint and uneven-ground cases "extended to realistic situations", max speed
measured at the ``deploy.yaml`` forward limit, and ONE fall or ONE
self-collision in any case fails the whole submission and blocks the hardware
run (60 % of the score). With no answers to our questions, every unknown is
taken at its worst:

* every case runs at the forward limit (``deploy.yaml`` ``lin_vel_x`` max, or
  ``--vmax``), uneven ground included;
* the COM shift is the WHOLE robot's: +-7 cm x / y, +14 cm z (a 10 kg box sits
  23 cm off-centre and 46 cm above the COM; 15 kg: 18 / 35 cm);
* the 250 N x 0.1 s push comes at full speed (and at half speed);
* friction anywhere in 0.4-1.2 (both ends tested explicitly);
* a full-stick turn command at full speed (yaw steps and a slalom);
* the stick slammed from standing (0.05 s);
* 0-40 ms action latency, motors x0.85-1.1 torque per joint, sensor noise and
  bias (every rollout draws its own world);
* kp / kd as in ``deploy.yaml`` (40 / 1.0, the only hardware-tested set).

Each case runs ``--seeds`` times (default 10) on its own random worst-case world.
A rollout FAILS on: fall (|roll| or |pitch| >= 70 deg, or the trunk touching
anything), near-fall (>= 45 deg), any self-contact, a dash that does not finish,
or < 70 % of the commanded distance on rough ground. Same rollout engine,
policy loader, DC-motor clip and checks as eval v3 (``leaderboard_eval_dhav1w``,
imported, not edited).

TRACKING LADDER (reported, gated for falls only): constant commands 1, 2, ...
up to the limit on a nominal world and on a random worst-case world; steady-state
speed error per rung (target: within 5 %).

VERDICT: ``READY`` only if every rollout of every case passed. With N clean
rollouts per case the 95 % upper bound on the per-attempt failure rate is
about 3 / N (rule of three): 10 seeds -> <= 26 %, 30 seeds -> <= 9.5 % per case.

Outputs (``--out``, default ``analysis/hidden_gate/<label>/``): ``gate.md``
(verdict first), ``gate.json``, ``run.log`` and fall traces. With several
``--vmax`` values each gets its own sub-folder and the recommended deploy
limit (the highest READY one) is printed last.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))

import leaderboard_eval_dhav1w as lb  # noqa: E402

NUM_JOINTS = lb.NUM_JOINTS
WHEEL_COLS = lb.WHEEL_COLS

# Nominal DHAV-1W at its default stance (MuJoCo, dhav1w.xml): whole-robot COM in
# the base frame and total mass. Same numbers as
# xterra_loco/.../mdp/domain_randomization.py DHAV1W_WHOLE_COM_B / DHAV1W_MASS_KG.
WHOLE_COM_B = np.array([-0.0306, 0.0, -0.0862])
ROBOT_MASS_KG = 22.914
COM_SHIFT = (0.07, 0.07, 0.14)          # [m] problem statement, read as the whole robot's
LATENCY_S = (0.0, 0.040)
MOTOR = (0.85, 1.10)
FRICTION = (0.4, 1.2)
TRACK_TOL = 0.05                        # ladder: |v - cmd| <= 5 % of cmd


def payload_position(shift, payload_kg: float) -> tuple[float, float, float]:
    """Base-frame position of a ``payload_kg`` box that moves the WHOLE robot's
    COM by ``shift`` [m]: ``c0 + shift (M + m) / m``."""
    s = np.asarray(shift, dtype=np.float64)
    p = WHOLE_COM_B + s * (ROBOT_MASS_KG + payload_kg) / payload_kg
    return tuple(float(v) for v in p)


def worst_world(label: str, rng: np.random.Generator, friction=FRICTION, rolling=(0.005, 0.02),
                solref=(0.02, 0.035), seed: int = 0) -> lb.World:
    """One random worst-case world: friction, rolling resistance, contact
    softness, motors, latency, sensor noise and bias. kp / kd unchanged."""
    return lb.World(
        label=label, friction=float(rng.uniform(*friction)), rolling=float(rng.uniform(*rolling)),
        solref_tc=float(rng.uniform(*solref)),
        motor_scale=tuple(float(v) for v in rng.uniform(*MOTOR, size=NUM_JOINTS)),
        latency_s=float(rng.uniform(*LATENCY_S)), obs_noise=float(rng.uniform(0.5, 1.5)),
        gyro_bias=tuple(float(v) for v in rng.uniform(-0.03, 0.03, size=3)),
        imu_tilt_deg=tuple(float(v) for v in rng.uniform(-1.5, 1.5, size=2)),
        encoder_bias=tuple(float(v) for v in rng.uniform(-0.015, 0.015, size=NUM_JOINTS)), seed=seed)


@dataclass
class Case:
    key: str
    note: str


CASES = [
    Case("slam", "100 m from standing, stick slammed to the limit in 0.05 s"),
    Case("rough", "60 m of 10 cm rough ground at the limit stick"),
    Case("blocks", "scattered 6-10 cm blocks at the limit stick"),
    Case("grass", "100 m football field: friction 0.4-0.6, rolling 0.02, soft, 2 cm bumps"),
    Case("payload10", "100 m, 10 kg moving the whole COM to a corner of +-7/+-7/+14 cm"),
    Case("payload15", "100 m, 15 kg moving the whole COM to a corner of +-7/+-7/+14 cm"),
    Case("push", "250 N x 0.1 s lateral push once at the limit speed (left / right)"),
    Case("push_mid", "250 N x 0.1 s lateral push once at half the limit"),
    Case("turn", "yaw steps at the full yaw stick, at the limit speed"),
    Case("slalom", "slalom at the full yaw stick, at the limit speed"),
    Case("mu04", "friction 0.4 at the limit stick"),
    Case("mu12", "friction 1.2 at the limit stick"),
    Case("brake", "100 m then stick released: braking from the limit"),
    Case("stand", "zero command with a corner payload, 250 N push while standing"),
]


def _corner(k: int) -> tuple[float, float, float]:
    sx = COM_SHIFT[0] * (1 if k & 1 else -1)
    sy = COM_SHIFT[1] * (1 if k & 2 else -1)
    return (sx, sy, COM_SHIFT[2])


def build_cases(v: float, wz: float, seeds: int, only: list[str] | None) -> list[lb.Scenario]:
    S: list[lb.Scenario] = []
    t_dash = 1.5 * lb.DASH_DISTANCE_M / max(v, 0.3) + 10.0
    for case in CASES:
        if only and not any(case.key.startswith(o) for o in only):
            continue
        for s in range(seeds):
            rng = np.random.default_rng(1000 * (CASES.index(case) + 1) + s)
            w = worst_world(f"worst#{s}", rng, seed=s)
            base = dict(group="gate", gate=True, seed=s, world=w)
            name = f"{case.key}_s{s}"
            if case.key == "slam":
                S.append(lb.Scenario(name, program="dash", program_args={"v": v, "ramp": 0.05}, duration=t_dash,
                                     stop_at_distance=lb.DASH_DISTANCE_M, note=case.note, **base))
            elif case.key == "rough":
                S.append(lb.Scenario(name, scene=f"rough:0.1:70:2.5:{s % 5}", program="dash",
                                     program_args={"v": v, "ramp": 0.05}, duration=1.5 * 60.0 / max(v, 0.3) + 8.0,
                                     min_progress=lb.LIMITS["min_progress"], note=case.note, **base))
            elif case.key == "blocks":
                S.append(lb.Scenario(name, scene=f"blocks:{7 + s % 5}", program="dash",
                                     program_args={"v": v, "ramp": 0.05}, duration=1.5 * 40.0 / max(v, 0.3) + 8.0,
                                     min_progress=lb.LIMITS["min_progress"], note=case.note, **base))
            elif case.key == "grass":
                gw = worst_world(f"grass#{s}", rng, friction=(0.4, 0.6), rolling=(0.015, 0.02),
                                 solref=(0.03, 0.04), seed=s)
                S.append(lb.Scenario(name, scene=f"rough:0.02:120:2.5:{s % 3}", program="dash",
                                     program_args={"v": v, "ramp": 0.05}, duration=t_dash,
                                     stop_at_distance=lb.DASH_DISTANCE_M, note=case.note,
                                     **{**base, "world": gw}))
            elif case.key in ("payload10", "payload15"):
                kg = 10.0 if case.key == "payload10" else 15.0
                S.append(lb.Scenario(name, program="dash", program_args={"v": v, "ramp": 0.05}, duration=t_dash,
                                     stop_at_distance=lb.DASH_DISTANCE_M, payload_kg=kg,
                                     payload_com=payload_position(_corner(s), kg),
                                     note=f"{case.note} (corner {_corner(s)})", **base))
            elif case.key in ("push", "push_mid"):
                vp = v if case.key == "push" else round(0.5 * v, 2)
                late = lb._t_reach(vp) + 2.0
                S.append(lb.Scenario(name, program="ramp", program_args={"v": vp, "ramp": 0.05},
                                     duration=late + 4.0, transient=late, push_at=late, push_when_steady=True,
                                     push_dir=1.0 if s % 2 == 0 else -1.0, note=case.note, **base))
            elif case.key == "turn":
                lead = lb.default_lead(v)
                S.append(lb.Scenario(name, program="yaw_steps",
                                     program_args={"v": v, "w": wz, "lead": lead, "win": 3.0, "ramp": 0.05},
                                     duration=lead + 13.0, note=case.note, **base))
            elif case.key == "slalom":
                lead = lb.default_lead(v)
                S.append(lb.Scenario(name, program="slalom",
                                     program_args={"v": v, "w": wz, "period": 4.0, "lead": lead, "ramp": 0.05},
                                     duration=lead + 12.0, note=case.note, **base))
            elif case.key in ("mu04", "mu12"):
                mu = 0.4 if case.key == "mu04" else 1.2
                dur = lb._t_reach(v) + 6.0
                S.append(lb.Scenario(name, program="ramp", program_args={"v": v, "ramp": 0.05}, duration=dur,
                                     transient=dur - 5.0, note=case.note,
                                     **{**base, "world": replace(w, friction=mu, label=f"mu {mu}")}))
            elif case.key == "brake":
                S.append(lb.Scenario(name, program="dash",
                                     program_args={"v": v, "ramp": 0.05, "brake_at": lb.DASH_DISTANCE_M,
                                                   "brake_ramp": 0.05, "hold": 4.0},
                                     duration=t_dash + 5.0, stop_at_distance=lb.DASH_DISTANCE_M,
                                     note=case.note, **base))
            elif case.key == "stand":
                kg = 10.0
                S.append(lb.Scenario(name, cmd=(0.0, 0.0, 0.0), duration=6.0, push_at=3.0,
                                     push_dir=1.0 if s % 2 == 0 else -1.0, payload_kg=kg,
                                     payload_com=payload_position(_corner(s), kg), note=case.note, **base))
    return S


def build_ladder(v: float) -> list[lb.Scenario]:
    S = []
    speeds = sorted({float(k) for k in range(1, int(math.floor(v)) + 1)} | {round(v, 2)})
    rng = np.random.default_rng(77)
    for wname in ("nominal", "worst"):
        w = lb.World() if wname == "nominal" else worst_world("worst ladder", rng, friction=(0.6, 1.0))
        for sp in speeds:
            dur = lb._t_reach(sp) + 6.0
            S.append(lb.Scenario(f"ladder_{wname}_v{sp:g}", "tracking", program="ramp",
                                 program_args={"v": sp, "ramp": 0.5}, duration=dur, transient=dur - 6.0,
                                 world=w, gate=False, ladder_v=sp, note=f"constant {sp:g} m/s, {w.describe()}"))
    return S


def _rollout_fail(m: dict) -> list[str]:
    """The rollout's FAIL reasons under the hidden-check rules."""
    out = list(m.get("fail_reasons") or [])
    if m.get("fell") and not any("fall" in r for r in out):
        out.insert(0, f"fall: {m.get('fall_reason')}")
    if (m.get("self_contacts") or 0) > 0 and not any("self" in r for r in out):
        out.append(f"self-contact x{m['self_contacts']}")
    return out


def run_gate(policy_path: str, v: float, wz: float, args, out: Path, log) -> dict:
    suite = build_cases(v, wz, args.seeds, args.only)
    ladder = [] if args.no_ladder else build_ladder(v)
    allsc = suite + ladder
    log(f"[gate] limit {v:g} m/s, full yaw {wz:g} rad/s: {len(suite)} gate rollouts + {len(ladder)} ladder -> {out}")
    for tok in sorted({s.scene for s in allsc}):
        lb.resolve_scene(tok, write=True)
    limits = {"vx_max": v, "vy_max": 0.5, "wz_max": wz}
    L = dict(lb.LIMITS)
    payloads = [(s, limits, L, str(out), "falls") for s in allsc]
    results: list = [None] * len(allsc)
    order = sorted(range(len(allsc)), key=lambda i: -lb._cost(allsc[i]))
    done = 0
    t0 = time.time()

    def handle(i, m):
        nonlocal done
        results[i] = m
        done += 1
        sc = allsc[i]
        fr = _rollout_fail(m) if sc.gate else ([f"fall: {m.get('fall_reason')}"] if m.get("fell") else [])
        tag = "FAIL" if fr else "ok  "
        extra = f"vx {m.get('vx_mean')}" + (f", 100 m {m.get('finish_s')} s" if m.get("finish_s") else "")
        log(f"[{done:3d}/{len(allsc)}] {tag} {sc.name:18s} {extra}" + (f"  <- {'; '.join(fr[:2])}" if fr else ""))
    if args.workers > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor, as_completed
        ctx = mp.get_context(args.start_method)
        with ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=lb._worker_init,
                                 initargs=(policy_path, "auto")) as ex:
            futs = {ex.submit(lb._run_one, payloads[i]): i for i in order}
            for fu in as_completed(futs):
                m, _keep = fu.result()
                handle(futs[fu], m)
    else:
        lb._worker_init(policy_path, "auto")
        for i in order:
            m, _keep = lb._run_one(payloads[i])
            handle(i, m)

    per_case = {}
    fails = []
    for sc, m in zip(allsc, results):
        if not sc.gate:
            continue
        key = sc.name.rsplit("_s", 1)[0]
        d = per_case.setdefault(key, {"n": 0, "fail": 0, "vx": [], "finish": []})
        d["n"] += 1
        fr = _rollout_fail(m)
        if fr:
            d["fail"] += 1
            fails.append({"rollout": sc.name, "world": m.get("world"), "reasons": fr,
                          "narrative": (m.get("forensics") or {}).get("narrative")})
        if m.get("vx_mean") is not None:
            d["vx"].append(m["vx_mean"])
        if m.get("finish_s"):
            d["finish"].append(m["finish_s"])
    ladder_rows = []
    for sc, m in zip(allsc, results):
        if sc.gate:
            continue
        vm = m.get("vx_mean")
        err = (vm - sc.ladder_v) / sc.ladder_v if vm is not None else None
        ladder_rows.append({"name": sc.name, "cmd": sc.ladder_v, "vx": vm, "err_frac": err,
                            "fell": bool(m.get("fell")), "tracked": err is not None and abs(err) <= TRACK_TOL,
                            "roll_std_deg": m.get("roll_std_deg")})
    n_roll = sum(d["n"] for d in per_case.values())
    n_fail = sum(d["fail"] for d in per_case.values())
    ladder_falls = sum(1 for r in ladder_rows if r["fell"])
    ready = n_fail == 0 and ladder_falls == 0 and n_roll > 0
    res = {"limit": v, "wz_full": wz, "ready": ready, "rollouts": n_roll, "failures": n_fail,
           "ladder_falls": ladder_falls, "per_case": per_case, "fail_list": fails, "ladder": ladder_rows,
           "wall_s": round(time.time() - t0, 1), "seeds": args.seeds}
    write_report(out, res)
    return res


def write_report(out: Path, r: dict) -> None:
    L = [f"# Hidden-check stand-in at {r['limit']:g} m/s: {'READY' if r['ready'] else 'NOT READY'}", "",
         f"{r['rollouts']} gate rollouts, {r['failures']} failed; ladder falls {r['ladder_falls']}; "
         f"{r['seeds']} seeds per case; wall {r['wall_s']} s.", "",
         "| case | pass / n | P(fail) 95 % upper | mean vx | 100 m [s] |", "|---|---|---|---|---|"]
    for k, d in r["per_case"].items():
        ok = d["n"] - d["fail"]
        upper = _wilson_upper(d["fail"], d["n"])
        vx = f"{np.mean(d['vx']):.2f}" if d["vx"] else "-"
        fin = f"{np.mean(d['finish']):.2f}" if d["finish"] else "-"
        L.append(f"| {k} | {ok} / {d['n']} | {upper:.2f} | {vx} | {fin} |")
    L += ["", "## Tracking ladder (5 % tolerance)", "", "| rung | cmd | vx | error | tracked | roll sd |",
          "|---|---|---|---|---|---|"]
    for row in r["ladder"]:
        e = f"{100 * row['err_frac']:+.1f} %" if row["err_frac"] is not None else "-"
        L.append(f"| {row['name']} | {row['cmd']:g} | {row['vx']} | {e} | "
                 f"{'FELL' if row['fell'] else ('yes' if row['tracked'] else 'no')} | {row['roll_std_deg']} |")
    if r["fail_list"]:
        L += ["", "## Failures", ""]
        for f in r["fail_list"]:
            L.append(f"- **{f['rollout']}** ({f['world']}): {'; '.join(f['reasons'][:3])}")
            if f.get("narrative"):
                L.append(f"  - {f['narrative']}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "gate.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (out / "gate.json").write_text(json.dumps(r, indent=1, default=float), encoding="utf-8")


def _wilson_upper(k: int, n: int, z: float = 1.96) -> float:
    if n == 0:
        return 1.0
    p = k / n
    den = 1 + z * z / n
    c = p + z * z / (2 * n)
    w = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return min(1.0, (c + w) / den)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--submission", help="folder with final.pt, deploy.yaml, agent.yaml")
    src.add_argument("--policy", help="a *_jit.pt checkpoint (deploy.yaml / agent.yaml under its params/)")
    ap.add_argument("--vmax", type=float, nargs="*", default=None,
                    help="forward limit(s) to test; default the deploy.yaml lin_vel_x max")
    ap.add_argument("--wz", type=float, default=None, help="full yaw stick [rad/s]; default deploy.yaml ang_vel_z max")
    ap.add_argument("--seeds", type=int, default=10, help="rollouts per case (30 for a release decision)")
    ap.add_argument("--only", nargs="*", default=None, help="case keys (prefixes) to run")
    ap.add_argument("--no-ladder", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--start-method", choices=["spawn", "fork", "forkserver"], default="spawn")
    ap.add_argument("--label", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--strict", action="store_true", help="exit code 1 unless every tested limit is READY")
    args = ap.parse_args()

    ns = argparse.Namespace(policy=args.policy, submission=args.submission, vmax=None)
    policy_path, _tmp = lb.stage_policy(ns)
    dep = lb.deploy_limits(policy_path, ns)
    label = args.label or (Path(args.submission).resolve().name if args.submission
                           else f"{Path(args.policy).resolve().parent.name}__{Path(args.policy).stem}")
    root = Path(args.out) if args.out else _SCRIPT_DIR.parent / "analysis" / "hidden_gate" / label
    root.mkdir(parents=True, exist_ok=True)
    log = lb.Tee(root / "run.log")
    vlist = args.vmax or [dep["vx_max"]]
    wz = args.wz if args.wz is not None else dep["wz_max"]
    log(f"[gate] {label}: deploy.yaml lin_vel_x max {dep['deploy_vx_max']:g}, ang_vel_z max {dep['wz_max']:g}; "
        f"testing {vlist}")
    summary = []
    for v in vlist:
        out = root if len(vlist) == 1 else root / f"v{v:g}"
        r = run_gate(policy_path, float(v), float(wz), args, out, log)
        summary.append(r)
        log(f"[gate] {v:g} m/s: {'READY' if r['ready'] else 'NOT READY'} "
            f"({r['rollouts'] - r['failures']}/{r['rollouts']} clean, ladder falls {r['ladder_falls']})")
    log("")
    for r in summary:
        bad = sorted({f["rollout"].rsplit("_s", 1)[0] for f in r["fail_list"]})
        log(f"VERDICT {r['limit']:g} m/s: {'READY' if r['ready'] else 'NOT READY'}"
            + (f"  failing cases: {', '.join(bad)}" if bad else ""))
    ok = [r["limit"] for r in summary if r["ready"]]
    if len(vlist) > 1:
        log(f"RECOMMENDED deploy.yaml lin_vel_x max: {max(ok):g}" if ok else
            "RECOMMENDED deploy.yaml lin_vel_x max: none of the tested limits is READY")
    if args.strict and len(ok) != len(summary):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
