"""Four GPUs, four questions, from Speed6 ``model_1000`` (7.76 m/s held, proxy gate
FAIL on one curb). One training run per GPU, each answering one question; the
same evaluation for all four and for the S6 1000 baseline; one report.

| GPU | run (task)                                 | question                                                             |
|-----|--------------------------------------------|----------------------------------------------------------------------|
| 0   | Q1 Robust (lanes + teacher anchor)         | Can S6 1000 pass the gate and the stand-in without losing its speed? |
| 1   | Q2 RobustNoAnchor (same env, no anchor)    | Is the teacher anchor what keeps the speed?                          |
| 2   | Q3 Speed6Knee70 (calf kp/kd 70/2)          | Is the 7.6-7.8 plateau set by the knee's PD stiffness?               |
| 3   | Q4 Speed6Tall (taller default pose)        | Is the plateau set by the leg geometry (stance height)?              |

Decision rules (``report``), against the S6 1000 baseline measured by the same tools:

* held = steady forward speed in a 100 m dash at an 8.5 command (``motor_usage_dhav1w.py``);
  run-to-run spread of held speed in the Speed line is about +-0.1 m/s;
* Q1 YES if a checkpoint holds >= 7.65 m/s, passes every proxy gate case
  (``leaderboard_eval_dhav1w.py``) and fails fewer stand-in rollouts than S6 1000
  (``hidden_gate_dhav1w.py``, 0 = READY);
* Q2: anchor NEEDED if Q1's best held speed beats Q2's by >= 0.10 m/s at equal or
  better gate results; NOT NEEDED if within 0.10; otherwise unclear;
* Q3 / Q4 YES if the best held speed beats S6 1000 by >= 0.15 m/s (more than the
  spread); NO if within +-0.10 of it or slower; unclear in between.

Usage (cluster, repo root, env ``dhav``):

    python scripts/four_questions.py train --s6 <Speed6 run>/model_1000.pt     # 4 trainings + baseline, in tmux
    python scripts/four_questions.py eval                                      # every 100 its; rerun any time
    python scripts/four_questions.py eval --final                              # + proxy / stand-in on the best
    python scripts/four_questions.py report                                    # tables + answers

``--dry-run`` prints the commands without starting anything. Evaluations run on
the CPU (``CUDA_VISIBLE_DEVICES=""``) and skip what is already done.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "analysis" / "four_questions" / "state.json"
OUT = ROOT / "analysis" / "four_questions"
LOGS = ROOT / "logs" / "him_rsl_rl" / "mjlab" / "dhav1w"

T = "xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10{}-Dhav1w-Phase3"
RUNS = {
    "q1": {"task": T.format("Robust"), "exp": "highspeed_stride3_gait_sprint10_robust", "tall": False,
           "question": "Can S6 1000 pass the gate and the stand-in without losing its speed?"},
    "q2": {"task": T.format("RobustNoAnchor"), "exp": "highspeed_stride3_gait_sprint10_robust_noanchor",
           "tall": False, "question": "Is the teacher anchor what keeps the speed?"},
    "q3": {"task": T.format("Speed6Knee70"), "exp": "highspeed_stride3_gait_sprint10_speed6_knee70", "tall": False,
           "question": "Is the 7.6-7.8 m/s plateau set by the knee's PD stiffness (calf kp/kd 40/1 -> 70/2)?"},
    "q4": {"task": T.format("Speed6Tall"), "exp": "highspeed_stride3_gait_sprint10_speed6_tall", "tall": True,
           "question": "Is the plateau set by the leg geometry (taller default pose, hip-to-axle 0.355 -> 0.389 m)?"},
}
V_DASH = 8.5
HELD_OK = 7.65
SPREAD = 0.10
STRUCT_GAIN = 0.15


# --------------------------------------------------------------------------- helpers
def sh(cmd: list[str], env: dict | None = None, log: Path | None = None, dry: bool = False) -> int:
    print("  $ " + " ".join(shlex.quote(c) for c in cmd), flush=True)
    if dry:
        return 0
    e = {**os.environ, **(env or {})}
    if log is None:
        return subprocess.call(cmd, cwd=ROOT, env=e)
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as f:
        return subprocess.call(cmd, cwd=ROOT, env=e, stdout=f, stderr=subprocess.STDOUT)


def load_state() -> dict:
    if not STATE.exists():
        raise SystemExit(f"[four_questions] no {STATE}: run `train --s6 ...` first")
    return json.loads(STATE.read_text())


def jit_of(pt: Path) -> Path:
    return pt.with_name(pt.stem + "_jit.pt")


def gpu_mem_used() -> list[int]:
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                      text=True)
        return [int(x) for x in out.split()]
    except (OSError, subprocess.CalledProcessError):
        return []


def run_dir(exp: str, after: float) -> Path | None:
    """Newest run folder of ``exp`` started after ``after`` (epoch seconds)."""
    base = LOGS / exp / "phase3"
    if not base.is_dir():
        return None
    dirs = [d for d in base.iterdir() if d.is_dir() and d.stat().st_mtime >= after - 60]
    with_ck = [d for d in dirs if any(d.glob("model_*_jit.pt"))]
    dirs = with_ck or dirs
    return max(dirs, key=lambda d: d.stat().st_mtime) if dirs else None


def checkpoints(d: Path, step: int) -> list[tuple[int, Path]]:
    out = []
    for p in d.glob("model_*_jit.pt"):
        try:
            n = int(p.stem.split("_")[1])
        except ValueError:
            continue
        if n % step == 0:
            out.append((n, p))
    return sorted(out)


# --------------------------------------------------------------------------- train
def cmd_train(a) -> None:
    s6 = Path(a.s6).expanduser().resolve()
    if not s6.exists():
        raise SystemExit(f"[train] no checkpoint {s6}")
    if not jit_of(s6).exists() or not (s6.parent / "params" / "deploy.yaml").exists():
        raise SystemExit(f"[train] {s6.parent} needs {jit_of(s6).name} and params/deploy.yaml (baseline eval)")
    gpus = [int(g) for g in a.gpus.split(",")]
    assert len(gpus) == 4, "--gpus needs four ids, e.g. 0,1,2,3"
    used = gpu_mem_used()
    busy = [g for g in gpus if g < len(used) and used[g] > 2000]
    if busy and not a.force:
        raise SystemExit(f"[train] GPUs {busy} already use > 2 GB ({used} MiB): pick others with --gpus or --force")
    OUT.mkdir(parents=True, exist_ok=True)
    tall = OUT / "s6_model_1000_tall.pt"
    print("[train] Q4 warm start: shift S6 1000 to the tall default pose (exact, same joint targets)")
    if sh([sys.executable, "scripts/mjlab/shift_default_pose.py", str(s6), "--to", "tall", "--out", str(tall)],
          env={"PYTHONPATH": str(ROOT)}, dry=a.dry_run) != 0:
        raise SystemExit("[train] shift_default_pose failed")

    py = shlex.quote(sys.executable)
    windows = []
    for (q, r), g in zip(RUNS.items(), gpus):
        ck = tall if r["tall"] else s6
        train = (f"CUDA_VISIBLE_DEVICES={g} PYTHONPATH={shlex.quote(str(ROOT))} {py} scripts/mjlab/train.py "
                 f"--task {r['task']} --experiment_name mjlab/dhav1w_{r['exp']} --logger tensorboard "
                 f"--device cuda:0 --headless --num_envs {a.num_envs} --warm_start {shlex.quote(str(ck))} "
                 f"2>&1 | tee logs/console/four_{q}.log")
        windows.append((q, train))
    base = (f"CUDA_VISIBLE_DEVICES= PYTHONPATH={shlex.quote(str(ROOT))} {py} scripts/four_questions.py "
            f"eval --baseline-only --workers {a.workers} 2>&1 | tee logs/console/four_baseline.log")
    windows.append(("base", base))

    state = {"s6": str(s6), "s6_tall": str(tall), "start": time.time(), "gpus": gpus,
             "num_envs": a.num_envs, "session": a.session}
    if not a.dry_run:
        STATE.write_text(json.dumps(state, indent=1))
        (ROOT / "logs" / "console").mkdir(parents=True, exist_ok=True)
    for i, (name, c) in enumerate(windows):
        full = f"cd {shlex.quote(str(ROOT))} && {c}; exec bash"
        tm = (["tmux", "new-session", "-d", "-s", a.session, "-n", name, full] if i == 0
              else ["tmux", "new-window", "-t", a.session, "-n", name, full])
        if sh(tm, dry=a.dry_run) != 0:
            raise SystemExit(f"[train] tmux failed (session {a.session!r} exists? `tmux kill-session -t {a.session}`)")
    print(f"\n[train] started in tmux session {a.session!r}: windows q1..q4 (GPUs {gpus}) + base (CPU).")
    print(f"        watch: tmux attach -t {a.session}   (Ctrl+b n = next window, Ctrl+b d = detach)")
    print("        evaluate as checkpoints appear: python scripts/four_questions.py eval")


# --------------------------------------------------------------------------- eval
def usage_job(label: str, jit: Path, dry: bool) -> tuple[str, int]:
    out = OUT / "usage" / label
    if (out / "usage.json").exists():
        return label, 0
    rc = sh([sys.executable, "scripts/motor_usage_dhav1w.py", "--policy", str(jit), "--label", label,
             "--v", str(V_DASH), "--out", str(out)], env={"CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(ROOT)},
            log=out / "run.log", dry=dry)
    return label, rc


def proxy_job(label: str, jit: Path, workers: int, dry: bool) -> int:
    out = OUT / "proxy" / label
    if (out / "results.json").exists():
        return 0
    return sh([sys.executable, "scripts/leaderboard_eval_dhav1w.py", "--policy", str(jit), "--vmax", str(V_DASH),
               "--mc", "8", "--workers", str(workers), "--label", label, "--out", str(out)],
              env={"CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(ROOT)}, log=OUT / "proxy" / f"{label}.log", dry=dry)


def gate_job(label: str, jit: Path, workers: int, seeds: int, dry: bool) -> int:
    out = OUT / "gate" / label
    if (out / "gate.json").exists():
        return 0
    return sh([sys.executable, "scripts/hidden_gate_dhav1w.py", "--policy", str(jit), "--vmax", "7.5",
               "--seeds", str(seeds), "--workers", str(workers), "--label", label, "--out", str(out)],
              env={"CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(ROOT)}, log=OUT / "gate" / f"{label}.log", dry=dry)


def held(label: str) -> tuple[float | None, float | None, bool]:
    """(steady vx, 100 m time, fell) from a motor_usage result."""
    p = OUT / "usage" / label / "usage.json"
    if not p.exists():
        return None, None, False
    r = json.loads(p.read_text())["runs"].get(f"v{V_DASH:g}", {})
    st = r.get("steady") or {}
    return (st.get("robot", {}).get("vx_mean"), r.get("finish_s"), bool(r.get("fell")))


def best_label(q: str) -> str | None:
    best, bv = None, -1.0
    for p in sorted((OUT / "usage").glob(f"{q}_*")):
        v, t, fell = held(p.name)
        if v is not None and not fell and t is not None and v > bv:
            best, bv = p.name, v
    return best


def cmd_eval(a) -> None:
    st = load_state()
    s6 = Path(st["s6"])
    base_jit = jit_of(s6)
    if a.baseline_only:
        print("[eval] baseline S6 1000: motor usage, proxy, stand-in")
        usage_job("s6_1000", base_jit, a.dry_run)
        proxy_job("s6_1000", base_jit, a.workers, a.dry_run)
        gate_job("s6_1000", base_jit, a.workers, a.seeds, a.dry_run)
        return
    usage_job("s6_1000", base_jit, a.dry_run)      # cheap; proxy / stand-in run in the tmux `base` window
    jobs = []
    for q, r in RUNS.items():
        d = run_dir(r["exp"], st["start"])
        if d is None:
            print(f"[eval] {q}: no run folder yet for {r['exp']}")
            continue
        cks = checkpoints(d, a.step)
        print(f"[eval] {q}: {d.name}, checkpoints {[n for n, _ in cks]}")
        jobs += [(f"{q}_{n}", p) for n, p in cks]
    with cf.ThreadPoolExecutor(max_workers=a.jobs) as ex:
        for label, rc in ex.map(lambda j: usage_job(j[0], j[1], a.dry_run), jobs):
            if rc:
                print(f"[eval] {label}: motor_usage exit {rc} (see {OUT / 'usage' / label / 'run.log'})")
    if a.final:
        for q in RUNS:
            lab = best_label(q)
            if lab is None:
                print(f"[eval] {q}: nothing to judge yet")
                continue
            d = run_dir(RUNS[q]["exp"], st["start"])
            jit = d / f"model_{lab.split('_')[1]}_jit.pt"
            print(f"[eval] {q}: best held = {lab}; proxy" + (" + stand-in" if q in ("q1", "q2") else ""))
            proxy_job(lab, jit, a.workers, a.dry_run)
            if q in ("q1", "q2"):
                gate_job(lab, jit, a.workers, a.seeds, a.dry_run)
    print("[eval] done; `python scripts/four_questions.py report`")


# --------------------------------------------------------------------------- report
def proxy_info(label: str) -> dict:
    p = OUT / "proxy" / label / "results.json"
    if not p.exists():
        return {}
    S = json.loads(p.read_text())["score"]
    lb, fld = S.get("leaderboard", {}), (S.get("ladder") or {}).get("field", {})
    gp = lb.get("gate_passed") or "?/?"
    k, n = (int(x) for x in gp.split("/")) if "/" in gp and "?" not in gp else (None, None)
    return {"top1s": lb.get("top_speed_mps"), "gate": gp, "gate_all": k is not None and k == n,
            "field": fld.get("top_achieved"), "yaw": (S.get("components") or {}).get("yaw_at_speed"),
            "gate_fail": [f["scenario"] for f in S.get("gate_failures", [])]}


def gate_info(label: str) -> dict:
    p = OUT / "gate" / label / "gate.json"
    if not p.exists():
        return {}
    r = json.loads(p.read_text())
    r = r[0] if isinstance(r, list) else r
    cases = sorted({f["rollout"].rsplit("_s", 1)[0] for f in r.get("fail_list", [])})
    return {"fail": r.get("failures"), "n": r.get("rollouts"), "ready": r.get("ready"), "cases": cases}


def f2(x, nd=2):
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def cmd_report(a) -> None:
    L = ["# Four questions from S6 1000", ""]
    bv, bt, _ = held("s6_1000")
    bp, bg = proxy_info("s6_1000"), gate_info("s6_1000")
    L += [f"Baseline S6 1000: held {f2(bv)} m/s, 100 m {f2(bt)} s, best 1 s {f2(bp.get('top1s'))}, "
          f"proxy gate {bp.get('gate', '-')}, field {f2(bp.get('field'))}, "
          f"stand-in {bg.get('fail', '-')}/{bg.get('n', '-')} failed {bg.get('cases', '')}", ""]
    best = {}
    for q, r in RUNS.items():
        rows = []
        for p in sorted((OUT / "usage").glob(f"{q}_*"), key=lambda p: int(p.name.split("_")[1])):
            v, t, fell = held(p.name)
            rows.append(f"| {p.name.split('_')[1]} | {f2(v)} | {f2(t)} | {'FELL' if fell else 'ok'} |")
        lab = best_label(q)
        best[q] = (lab, held(lab)[0] if lab else None, proxy_info(lab) if lab else {}, gate_info(lab) if lab else {})
        L += [f"## {q.upper()}: {r['question']}", "", f"Task `{r['task']}`.", "",
              "| it | held (m/s) | 100 m (s) | dash |", "|---|---|---|---|", *rows, ""]
        if lab:
            _, v, p, g = best[q]
            L += [f"Best: `{lab}` held {f2(v)} m/s; proxy best 1 s {f2(p.get('top1s'))}, gate {p.get('gate', '-')}"
                  f" {p.get('gate_fail', '')}, field {f2(p.get('field'))}, yaw-at-speed {f2(p.get('yaw'))}; "
                  f"stand-in {g.get('fail', '-')}/{g.get('n', '-')} failed {g.get('cases', '')}", ""]

    def verdict_q1():
        lab, v, p, g = best["q1"]
        if not lab or not p or not g or bv is None or not bg:
            return "not yet (needs `eval --final` and the baseline)"
        ok = v >= HELD_OK and p.get("gate_all") and g.get("fail") is not None and g["fail"] < bg.get("fail", 10**9)
        return (f"{'YES' if ok else 'NO'}: held {v:.2f} (need >= {HELD_OK}), proxy gate {p.get('gate')}, "
                f"stand-in failures {g.get('fail')} vs baseline {bg.get('fail')}")

    def verdict_q2():
        (l1, v1, p1, g1), (l2, v2, p2, g2) = best["q1"], best["q2"]
        if v1 is None or v2 is None or not g1 or not g2:
            return "not yet"
        d = v1 - v2
        gate_ok = (g1.get("fail") or 0) <= (g2.get("fail") or 0)
        if d >= SPREAD and gate_ok:
            return f"anchor NEEDED: +{d:.2f} m/s with the anchor at equal or better stand-in results"
        if abs(d) < SPREAD:
            return f"anchor NOT NEEDED: held speeds within {SPREAD} m/s ({d:+.2f})"
        return f"unclear: {d:+.2f} m/s, stand-in failures {g1.get('fail')} vs {g2.get('fail')}"

    def verdict_struct(q):
        lab, v, *_ = best[q]
        if v is None or bv is None:
            return "not yet"
        d = v - bv
        if d >= STRUCT_GAIN:
            return f"YES: {d:+.2f} m/s over S6 1000 ({v:.2f})"
        if d <= SPREAD:
            return f"NO: {d:+.2f} m/s (within the run-to-run spread or slower)"
        return f"unclear: {d:+.2f} m/s (between {SPREAD} and {STRUCT_GAIN}); rerun with another seed"

    L += ["## Answers", "",
          f"- Q1 {RUNS['q1']['question']} {verdict_q1()}",
          f"- Q2 {RUNS['q2']['question']} {verdict_q2()}",
          f"- Q3 {RUNS['q3']['question']} {verdict_struct('q3')}",
          f"- Q4 {RUNS['q4']['question']} {verdict_struct('q4')}", "",
          "Q3 / Q4 change hardware-coupled values (calf gains; default pose vs the README start in INIT_STATE):"
          " a YES is a lead to discuss with xTerra and the team, not a submission."]
    text = "\n".join(L) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.md").write_text(text)
    print(text)
    print(f"[report] wrote {OUT / 'report.md'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="start the four trainings + the baseline eval in tmux")
    t.add_argument("--s6", required=True, help="Speed6 model_1000.pt inside its run folder (params/ next to it)")
    t.add_argument("--gpus", default="0,1,2,3")
    t.add_argument("--num_envs", type=int, default=8192)
    t.add_argument("--session", default="four")
    t.add_argument("--workers", type=int, default=8, help="CPU workers of the baseline proxy / stand-in")
    t.add_argument("--force", action="store_true", help="start even if a GPU is in use")
    t.add_argument("--dry-run", action="store_true")
    e = sub.add_parser("eval", help="motor usage of every --step checkpoint; --final adds proxy / stand-in")
    e.add_argument("--step", type=int, default=100)
    e.add_argument("--jobs", type=int, default=4, help="motor_usage runs in parallel")
    e.add_argument("--workers", type=int, default=8)
    e.add_argument("--seeds", type=int, default=3, help="stand-in rollouts per case")
    e.add_argument("--final", action="store_true")
    e.add_argument("--baseline-only", action="store_true", help="only S6 1000 (the tmux `base` window runs this)")
    e.add_argument("--dry-run", action="store_true")
    sub.add_parser("report", help="tables and the four answers")
    a = ap.parse_args()
    {"train": cmd_train, "eval": cmd_eval, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
