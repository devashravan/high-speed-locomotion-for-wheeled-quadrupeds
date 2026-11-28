"""Run and grade the Round 13 DHAV-1W qualification using the existing evaluators."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from importlib import import_module
from itertools import product
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np


WORKSPACE = Path(__file__).resolve().parents[1]
RITH = WORKSPACE.parent / "rith-run-readonly"
MAIN = WORKSPACE.parent / "high-speed-locomotion-for-wheeled-quadrupeds"
OLD = WORKSPACE.parent / "hsl-soumil-old"
SCENARIO = "eval_scenario_dhav1w"
BATTERY = "custom_eval_dhav1w"
COURSE = "eval_course_dhav1w"
LAWS = ("linear", "measured")
CAPS = ["6.5", "7.0", "7.5"]
WORKERS = int(os.environ.get("QUALIFY_WORKERS", "3"))   # evaluator processes at once
VMIN = 6.5   # held-speed threshold of the flat gate [m/s] (--vmin)
SECTIONS = ("start", "uneven", "blocks", "push", "corridor", "finish")


def evaluate():
    """Child entry point. Redirect scene output to byte-identical staged assets."""
    _, _, repo, module, xml_dir, *args = sys.argv
    scripts = Path(repo) / "scripts"
    sys.path.insert(0, str(scripts))
    sys.argv = [str(scripts / f"{module}.py"), *args]

    import _scene_builder

    _scene_builder.ROBOTS["dhav1w"] = (Path(xml_dir), "dhav1w.xml")
    import_module(module).main()


def launch(case):
    command, directory, repo = case
    env = dict(os.environ, PYTHONPATH=str(repo))
    with (directory / "run.log").open("wb") as log:
        result = subprocess.run(command, cwd=directory, env=env, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        print(f"Evaluator exit {result.returncode}. See {directory / 'run.log'}", file=sys.stderr)
    return result.returncode == 0


class Qualification:
    def __init__(self, policy, out, smoke):
        self.policy = policy
        self.deploy = policy.parent / "params" / "deploy.yaml"
        self.out = out
        self.smoke = smoke
        self.runtime = out / ".runtime"
        self.runtime.mkdir()
        scratch = self.runtime / "tmp"
        scratch.mkdir()
        os.environ.update(MPLCONFIGDIR=str(self.runtime / "matplotlib"),
                          TMP=str(scratch), TEMP=str(scratch), TMPDIR=str(scratch))
        self.rows = []
        self.execution_ok = True

    def case(self, path, repo, module, *args):
        directory = self.out / path
        directory.mkdir(parents=True)
        source = repo / "xterra_loco" / "mjlab" / "assets" / "dhav1w"
        assets = self.runtime / repo.name
        if not assets.exists():
            shutil.copytree(source / "meshes", assets / "meshes")
        # Each rollout gets its own scene directory. MuJoCo resolves ../meshes from it.
        xml_dir = assets / "__".join(path.parts)
        xml_dir.mkdir()
        shutil.copyfile(source / "xmls" / "dhav1w.xml", xml_dir / "dhav1w.xml")
        command = [sys.executable, __file__, "_evaluate", str(repo), module, str(xml_dir),
                   "-p", str(self.policy), "--deploy-cfg", str(self.deploy),
                   "--out", str(directory), *args]
        return command, directory, repo

    def scenario(self, path, law, speed, *args, seed=0):
        return self.case(path, RITH, SCENARIO, "--leg-curve", law, "--cmd-vel", speed, "0", "0",
                         "--heading-hold", "off", "--seed", str(seed), "--no-plot", *args)

    def gate(self, name, number, passed):
        self.rows.append((name, number, "PASS" if passed else "FAIL"))
        return passed

    def run_scenarios(self, cases):
        cases = list(cases)
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            exits = {case[1]: success for case, success in zip(cases, pool.map(launch, cases))}
        self.execution_ok &= all(exits.values())
        return exits

    def run_single(self, case):
        success = launch(case)
        self.execution_ok &= success
        return success

    def flat(self):
        caps = (CAPS[0],) if self.smoke else CAPS
        laws = LAWS[:1] if self.smoke else LAWS
        cases = {(cap, law): self.scenario(Path(f"flat_{law}_{cap}"), law, cap, "--distance", "100")
                 for cap, law in product(caps, laws)}
        exits = self.run_scenarios(cases.values())
        eligible = []
        for cap in caps:
            results = []
            for law in laws:
                case = cases[cap, law]
                report = read_json(case[1] / "metrics.json")
                metrics = report.get("metrics", {})
                held = held_duration(case[1], report)
                elapsed = metrics.get("run_time_s")
                passed = exits[case[1]] and clean_distance(metrics) and held >= 3.0 and finite(elapsed)
                number = f"{display(elapsed)} s, {held:.2f} s at >={VMIN} m/s, {lane(metrics)} m lateral"
                self.gate(f"Flat {law} {cap}", number, passed)
                results.append((passed, elapsed))
            if all(passed for passed, _ in results):
                eligible.append((results[0][1], cap))
        return sorted(eligible)

    def robustness(self, cap):
        start = len(self.rows)
        base = Path(f"cap_{cap}")
        laws = LAWS[:1] if self.smoke else LAWS
        mixed = [self.scenario(base / f"mixed_{law}", law, cap, "--distance", "100",
                               "--runup", "90", "--terrain", "uneven", "--terrain-height", "0.10")
                 for law in laws]
        push = [self.scenario(base / f"push_{law}", law, cap, "--duration", "14", "--push-force", "250",
                              "--push-dur", "0.1", "--push-times", "4", "9", "--push-side", "alternate")
                for law in laws]
        exits = self.run_scenarios(mixed + push)
        for law, case in zip(laws, mixed):
            metrics = read_json(case[1] / "metrics.json").get("metrics", {})
            self.gate(f"{cap} mixed {law}",
                      f"{display(metrics.get('distance_m'))} m, {lane(metrics)} m lateral",
                      exits[case[1]] and clean_distance(metrics))
        for law, case in zip(laws, push):
            report = read_json(case[1] / "metrics.json")
            metrics, pushes = report.get("metrics", {}), report.get("pushes", [])
            recoveries = [p.get("recover_s") for p in pushes]
            recovered = sum(finite(value) for value in recoveries)
            times = ", ".join(display(value) for value in recoveries)
            self.gate(f"{cap} push {law}", f"{recovered}/2 recovered ({times or 'n/a'} s)",
                      exits[case[1]] and clean(metrics) and len(pushes) == recovered == 2)

        if os.environ.get("QUALIFY_SKIP_LADDER") != "1":
            self.ladder(base, cap, laws)
        else:
            self.gate(f"{cap} ladder", "skipped (QUALIFY_SKIP_LADDER=1)", True)
        self.battery(base, cap)
        self.course(base, cap)
        return all(result == "PASS" for _, _, result in self.rows[start:])

    def ladder(self, base, cap, laws):
        # Same matrix and perturbations as rith's hw_ladder_dhav1w.sh.
        rungs = ("5.5",) if self.smoke else ("5.5", "6.0", cap)
        matrix = [("0.85", 10, "uneven", 0)] if self.smoke else list(
            product(("0.85", "0.90"), (0, 10), ("flat", "uneven"), range(3)))
        for law, speed in product(laws, rungs):
            cases = []
            for torque, payload, terrain, seed in matrix:
                name = f"t{torque}_p{payload}_{terrain}_s{seed}"
                args = ["--distance", "100", "--torque-scale", torque, "--latency-ms", "20", "40",
                        "--derate-margin", "0.05", "--derate-kp-scale", "0.3", "--friction", "0.5"]
                if payload:
                    args += ["--payload-kg", str(payload)]
                if terrain == "uneven":
                    args += ["--terrain", terrain, "--terrain-height", "0.06"]
                cases.append(self.scenario(base / f"ladder_{law}" / f"v{speed}" / name,
                                           law, speed, *args, seed=seed))
            exits = self.run_scenarios(cases)
            passed = sum(exits[path] and clean_distance(read_json(path / "metrics.json").get("metrics", {}))
                         for _, path, _ in cases)
            self.gate(f"{cap} ladder {law} {speed}", f"{passed}/{len(matrix)} clean, on-lane finishes",
                      passed == len(matrix))

    def battery(self, base, cap):
        args = ["--only", "payload_com_fl"] if self.smoke else []
        jobs = "1" if (self.smoke or WORKERS < 3) else "2"  # Parent plus two workers stays within three processes.
        case = self.case(base / "battery", MAIN, BATTERY, "--suite", "full", "--vmax", cap,
                         "--ref-speed", "6.5", "--jobs", jobs, "--no-plots", *args)
        success = self.run_single(case)
        rows = read_json(case[1] / "results.json").get("scenarios", [])
        expected = 1 if self.smoke else 46
        passed = 0
        for row in rows:
            m = row.get("metrics", {})
            passed += ("error" in m and m["error"] is None and m.get("fell") is False
                       and "trunk_contact_at_s" in m and m["trunk_contact_at_s"] is None
                       and m.get("self_collision_frac") == 0)
        names = {row["scenario"]["name"] for row in rows}
        self.gate(f"{cap} battery", f"{passed}/{expected} clean",
                  success and len(rows) == len(names) == passed == expected)

    def course(self, base, cap):
        speeds = ("1",) if self.smoke else ("1", "2")
        case = self.case(base / "course", OLD, COURSE, "--speeds", *speeds, "--seed", "0",
                         "--sections", *SECTIONS, "--uneven-height", "0.10", "--block-height", "0.05", "0.10",
                         "--push-force", "250", "--push-dur", "0.1")
        success = self.run_single(case)
        number, passed = grade_course(case[1], {float(speed) for speed in speeds})
        self.gate(f"{cap} course", number, success and passed)


def grade_course(path, speeds):
    runs = read_csv(path / "course_runs.csv")
    segments = read_csv(path / "course_segments.csv")
    clean_runs = {csv_number(row, "speed_cmd"): row for row in runs
                  if row.get("finished") == "True" and row.get("result") == "finished"
                  and csv_number(row, "wall_contact_s") == 0 and finite(csv_number(row, "push_recover_s"))}
    clean_sections = set()
    for row in segments:
        speed, name = csv_number(row, "speed_cmd"), row.get("section")
        run = clean_runs.get(speed, {})
        # The old course loop breaks at course_len - 0.3 before logging that tick.
        # The finish event certifies the same threshold as the final section's CSV flag.
        terminal_finish = (name == "finish" and row.get("completed") == "False"
                           and math.isclose(csv_number(row, "s_end"), csv_number(run, "course_len_m")))
        if (row.get("entered") == "True" and (row.get("completed") == "True" or terminal_finish)
                and csv_number(row, "wall_contact_ticks") == csv_number(row, "off_track_frac") == 0):
            clean_sections.add((speed, name))
    expected_sections = set(product(speeds, SECTIONS))
    number = f"{len(clean_runs)}/{len(speeds)} clean runs, {len(clean_sections)}/{len(expected_sections)} sections"
    passed = (set(clean_runs) == speeds and len(runs) == len(speeds)
              and clean_sections == expected_sections and len(segments) == len(expected_sections))
    return number, passed


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        print(f"{path}: {error}", file=sys.stderr)
        return {}


def read_csv(path):
    try:
        with path.open(newline="", encoding="utf-8") as stream:
            return list(csv.DictReader(stream))
    except OSError as error:
        print(f"{path}: {error}", file=sys.stderr)
        return []


def csv_number(row, key):
    try:
        return float(row.get(key) or "nan")
    except ValueError:
        return math.nan


def finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def display(value):
    return f"{value:.2f}" if finite(value) else "n/a"


def lane(metrics):
    lateral = metrics.get("lateral_peak_m")
    return display(abs(lateral)) if finite(lateral) else "n/a"


def clean(metrics):
    return metrics.get("completed") is True and all(metrics.get(key) is False
                                                   for key in ("fell", "self_collision", "body_contact"))


def clean_distance(metrics):
    lateral = metrics.get("lateral_peak_m")
    return clean(metrics) and metrics.get("end_reason") == "distance" and finite(lateral) and abs(lateral) <= 2


def held_duration(path, report):
    if not report:
        return 0.0
    meta = report["meta"]
    settle = meta["args"]["settle_s"]
    tick = meta["policy_dt"]
    try:
        with np.load(path / "timeseries.npz") as data:
            t, vx = data["t"], data["vx"]
    except (OSError, KeyError, ValueError) as error:
        print(f"{path / 'timeseries.npz'}: {error}", file=sys.stderr)
        return 0.0
    samples = np.flatnonzero((t >= settle) & (vx >= VMIN))
    gaps = (np.diff(samples) != 1) | (np.diff(t[samples]) > 1.5 * tick)
    spans = np.split(samples, np.flatnonzero(gaps) + 1)
    # Time between the first and last qualifying samples, rounded for timestamp error.
    return max((round(float(t[s[-1]] - t[s[0]]), 9) for s in spans if len(s)), default=0.0)


def main():
    parser = argparse.ArgumentParser(prog="qualify.sh", description=__doc__)
    parser.add_argument("jit", type=Path, help="exported model_N_jit.pt, beside params/deploy.yaml")
    parser.add_argument("out_dir", type=Path, help="fresh output directory inside collab")
    parser.add_argument("--smoke", action="store_true", help="one rollout per gate at fixed sample speeds")
    parser.add_argument("--caps", nargs="+", default=None, help="command caps to try (default 6.5 7.0 7.5)")
    parser.add_argument("--vmin", type=float, default=None, help="flat gate: held >= 3 s at this speed (default 6.5)")
    args = parser.parse_args()
    global VMIN
    if args.caps:
        CAPS[:] = args.caps
    if args.vmin is not None:
        VMIN = args.vmin
    policy, out = args.jit.resolve(), args.out_dir.resolve()
    if not policy.is_file() or not (policy.parent / "params" / "deploy.yaml").is_file():
        parser.error("the JIT file and its run directory's params/deploy.yaml are required")
    if WORKSPACE not in out.parents or (out.exists() and (not out.is_dir() or any(out.iterdir()))):
        parser.error("out_dir must be a fresh or empty directory inside collab")
    out.mkdir(parents=True, exist_ok=True)
    run = Qualification(policy, out, args.smoke)
    eligible = run.flat()
    winner = None
    if args.smoke:
        run.robustness(CAPS[0])
        verdict = ("SMOKE ONLY. Full qualification pending." if run.execution_ok
                   else "SMOKE ERROR. See evaluator logs.")
    else:
        if os.environ.get("QUALIFY_FORCE") == "1" and not eligible:
            eligible = [(float("nan"), CAPS[0])]   # robustness gates even when the flat gate failed
        for elapsed, cap in eligible:
            print(f"Checking robustness at the eligible cap {cap} m/s.", flush=True)
            if run.robustness(cap):
                winner = cap
                verdict = f"PASS at cap {cap} m/s, linear flat 100 m in {elapsed:.2f} s."
                break
        if winner is None:
            verdict = "FAIL. No qualified candidate."

    table = ["| Gate | Number | Result |", "|---|---|---|"]
    table += [f"| {gate} | {number} | {result} |" for gate, number, result in run.rows]
    table += ["", f"Verdict: {verdict}"]
    summary = "\n".join(table) + "\n"
    (out / "summary.md").write_text(summary, encoding="utf-8")
    print(summary, end="")
    if args.smoke:
        # A smoke can run correctly and expose a failing policy gate.
        return int(not run.execution_ok)
    return int(winner is None)


if __name__ == "__main__":
    if sys.argv[1:2] == ["_evaluate"]:
        evaluate()
    else:
        sys.exit(main())
