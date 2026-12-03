log = r"D:\inter iit\collab\AUTOPILOT_LOG.md"
mem = r"C:\Users\acer\.claude\projects\D--inter-iit-high-speed-locomotion-for-wheeled-quadrupeds\memory\objectives-3dec.md"
plan = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\plans\obj4_sim2real_plan.md"
open(log, "a", encoding="utf-8").write(
    "- 19:50 m22b (from m22, drifting delay on 60 % of envs, hold 50-300 ms) vs m22 on the sweep: drifting-delay failures "
    "19 vs 28 (tau 500: dash / push / brake 2 / 1 / 1 vs 6 / 3 / 2; tau 100: 7 / 7 / 1 vs 6 / 7 / 4), BUT new failures where m22 "
    "is clean: per-step jitter dash 2/12, fixed 20 ms on 4 cm uneven 2/12, nominal closest wheel gap 168 vs 189 mm -> "
    "REJECTED (gate: no new failures elsewhere). m22 stays the objective-4 checkpoint. Mars disk fell to 678 MB during the "
    "m22b evaluation (its extra dash runs were skipped by the 700 MB guard); m22b run and all evaluation caches backed up "
    "(collab/m16/mars_runs/m22b.tar, eval_caches_3dec_night.tgz) and removed; Mars 787 MB free.\n\n"
    "## Night summary (3 Dec, autopilot)\n"
    "| objective | checkpoint | what changed | key numbers vs the previous parent |\n"
    "|---|---|---|---|\n"
    "| 2 erratic | **m20b @5033** (from m18v) | front-calf target change limited to 0.6 rad / step, taught only on flat unloaded straight rows | calf jump -18 %, braking smoother; speed equal (20 ms 0.02 s faster); battery 258 vs 251/306; blocks n.s. |\n"
    "| 3 stance / CoT | **m20b (unchanged)** | stance change rejected | hips already within 1-3 deg of 0 straight; rear-wheels-forward saves standing energy (-35 % as a rule, -16 % trained) but costs the launch (+0.054 s / 100 m trained) |\n"
    "| 4 sim-to-real | **m22 @5342** (from m20b) | drifting actuator delay in training (35 % of envs) | nominal dash 0 fails, wheel gap 189 vs 172 mm, 20 ms dash 0.026 s faster, battery even; drifting-delay wheel touches still open (28 vs 26 failures; mechanism: delay jump up to ~20 ms mid-sprint) |\n"
    "Open: drifting delay (m22b cut drift failures to 19 but broke clean cells). Next candidates: a targeted clearance "
    "fine-tune in the transition windows (Codex 232), or accepting the residual risk. Local copies: collab/sub_m20/m20b_5033, "
    "collab/sub_m22/m22_5342. Nothing committed or pushed.\n")
open(mem, "a", encoding="utf-8").write(
    "\n3 Dec 19:50 m22b rejected (drift failures 19 vs 28 but new failures in clean cells). Night chain done: obj2 = m20b, "
    "obj3 = m20b (stance rejected), obj4 = m22 @5342 (drifting delay partly open). Summary at the end of collab/AUTOPILOT_LOG.md.\n")
open(plan, "a", encoding="utf-8").write(
    "\n## m22b (3 Dec ~19:50): rejected\nFrom m22, drifting delay on 60 % of envs (hold 50-300 ms), copy x0.05: drifting-delay "
    "failures 19 vs m22's 28, but new failures in cells m22 passes (per-step jitter dash 2/12, fixed 20 ms on 4 cm uneven 2/12) "
    "and a closer nominal wheel gap (168 vs 189 mm). m22 stays the checkpoint; drifting delay remains open.\n")
print("ok")
