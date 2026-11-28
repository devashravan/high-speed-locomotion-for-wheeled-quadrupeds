"""Do the new CleanScratch regression tests catch the bugs they were written for? For each review fix, undo it in a
scratch copy of the package and run the test that should notice. A mutation that the tests still pass is reported
as MISSED. Usage (on Mars): python cs_mutation_check.py <repo> <scratch dir>"""
import shutil
import subprocess
import sys
from pathlib import Path

repo, scratch = Path(sys.argv[1]), Path(sys.argv[2])
MOD = "xterra_loco/mjlab/tasks/velocity/config/dhav1w/clean_scratch_env_cfg.py"
U, R = "tests/test_cleanscratch_unit.py", "tests/test_cleanscratch_runtime.py"

MUTATIONS = [
    ("A1 robot-robot contact does not block a speed promotion", U, "test_robot_contact_blocks_every_promotion",
     '''          and m["robot_contact"] == 0)
    bad = m["rel"]''', '''          )
    bad = m["rel"]'''),
    ("A2 a failed attempt on another class still counts as a clean one", U, "test_failure_on_entering",
     "use = att & (~fell[:, None] | end)", "use = att"),
    ("D4 a failure with no attempt on its own class is charged to nobody", U, "test_failure_on_entering",
     "charged = (fell & ~home)[:, None] & att", "charged = torch.zeros_like(att)"),
    ("D5 a run-up dash is not ended at the grid edge", R, "test_top_row_run_up",
     "    return (tw.row_exam & tw.row_done & (t - tw.exit_t >= EXIT_RESET_S)) | left_grid",
     "    return (tw.row_exam & tw.row_done & (t - tw.exit_t >= EXIT_RESET_S))"),
    ("A3 demotion by the old step rule", U, "test_exam_two_windows",
     'prev_cap(ex["cap"]), X_MIN, ceiling, hold)', 'ex["cap"] - speed_step(ex["cap"] - 1e-3), X_MIN, ceiling, hold)'),
    ("A4 hysteresis timer does not restart for a new candidate", U, "test_hysteresis_needs_one_constant",
     "torch.where(raw == cand, timer + dt, torch.full_like(timer, dt)))", "timer + dt)"),
    ("A6 payload tier earned on light loads", U, "test_turn_yaw_tier",
     ''' and m["up_share"] >= g["up_share"]''', ""),
    ("A7 leaving the world does not veto a row promotion", U, "test_row_verdict",
     "& clean & ~fell & ~oob & (level < top)", "& clean & ~fell & (level < top)"),
    ("A10 a turn failure after the command is never charged", U, "test_turn_and_yaw_attempts",
     "recent = att & (ago <= window + 1e-6)", "recent = att & (ago <= 0.0)"),
    ("A16 no exact-load evidence needed", U, "test_forced_reduction_and_exact",
     '''and (not need_exact or m["exact_share"] >= EXACT_SHARE))''', ")"),
    ("A9 attempts are not flagged by the command update", R, "test_rollout_attempts",
     "self.att.scatter_(1, idx, self.att.gather(1, idx) | now.unsqueeze(1))", "pass"),
    ("A11 FREE flat episodes enter the sprint exam", R, "test_stage_jump",
     "& ~self.row_exam & ~self.is_free   #", "& ~self.row_exam & ~(self.is_free & (cls != FLAT))   #"),
    ("A12 aimed crossings enter the sprint exam", R, "test_stage_jump",
     "ok &= ~(self.is_aimed & (cls == FLAT))", "pass"),
    ("A13 a FREE dash keeps the speed of its class cap", R, "test_stage_jump",
     "            if fd.numel():", "            if False:"),
    ("A15 no run-up into the top row", R, "test_top_row_run_up", "RUNUP_FRAC = 0.75", "RUNUP_FRAC = 0.00"),
    ("A17 turn evidence survives a turn-budget move", R, "test_evidence_is_dropped",
     '''    if turn_judge(st["turn"], step):
        tw.clear_ax("turn_")''', '''    if turn_judge(st["turn"], step):
        pass'''),
    ("A17 a forced cap reduction keeps the old exam window", R, "test_evidence_is_dropped",
     '''            ex[name]["cap"], moved = ex["flat"]["cap"], -1
            reset_exam(ex[name], step)''', '''            ex[name]["cap"], moved = ex["flat"]["cap"], -1'''),
    ("A21 any exit from the spawn tile is a valid row exit", R, "test_row_exam_latch",
     "& (row == ahead) & tw.row_start", "& (row != terrain.terrain_levels.long()) & tw.row_start"),
    ("A21 no cross-track limit at the exit", R, "test_row_exam_latch", "& (cross <= ROW_MAX_CROSS_M))", ")"),
    ("A22 a queued push survives the reset", R, "test_queued_push",
     "            env._cs_push_req[env_ids] = 0  ", "            pass  "),
    ("A23 the imitation mask ignores the new command", R, "test_reset_state_and_first_steps",
     '''env.extras["stand_mask"] = ((~moving) & (self.zero_time >= JITTER_S - 1e-6) & ~is_loaded''',
     '''env.extras["stand_mask"] = (~is_loaded'''),
    ("C8 the zero-command wheel penalty is unbounded", U, "test_wiring",
     '''"max_wheel_vel": NO_CMD_WHEEL_MAX}''', "}"),
]

src = (repo / MOD).read_text(encoding="utf-8")
if scratch.exists():
    shutil.rmtree(scratch)
shutil.copytree(repo / "xterra_loco", scratch / "xterra_loco", ignore=shutil.ignore_patterns("__pycache__"))
(scratch / "tests").mkdir()
for t in (U, R):
    shutil.copy(repo / t, scratch / t)
for extra in ("conftest.py", "pyproject.toml", "pytest.ini", "setup.cfg"):
    if (repo / extra).exists():
        shutil.copy(repo / extra, scratch / extra)
    if (repo / "tests" / extra).exists():
        shutil.copy(repo / "tests" / extra, scratch / "tests" / extra)

missed = []
for label, test, key, old, new in MUTATIONS:
    n = src.count(old)
    if n != 1:
        print(f"SETUP ERROR ({n} matches): {label}")
        missed.append(label)
        continue
    (scratch / MOD).write_text(src.replace(old, new), encoding="utf-8")
    r = subprocess.run([sys.executable, "-m", "pytest", test, "-q", "-x", "-k", key, "-p", "no:cacheprovider"],
                       cwd=scratch, env={**__import__("os").environ, "PYTHONPATH": str(scratch)},
                       capture_output=True, text=True)
    tail = [ln for ln in r.stdout.splitlines() if ln.startswith(("E  ", "FAILED", "ERROR")) or " passed" in ln or " failed" in ln]
    caught = r.returncode != 0 and (" failed" in r.stdout) and "SyntaxError" not in r.stdout
    print(("CAUGHT " if caught else "MISSED ") + label)
    for ln in tail[:3]:
        print("        " + ln[:170])
    if not caught:
        missed.append(label)
(scratch / MOD).write_text(src, encoding="utf-8")
print(f"\n{len(MUTATIONS) - len(missed)} of {len(MUTATIONS)} caught" + ("; MISSED: " + "; ".join(missed) if missed else ""))
