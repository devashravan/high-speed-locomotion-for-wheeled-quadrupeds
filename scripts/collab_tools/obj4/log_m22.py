"""Append the m22 promotion to the autopilot log and memory (heredocs break in this shell)."""
log = r"D:\inter iit\collab\AUTOPILOT_LOG.md"
mem = r"C:\Users\acer\.claude\projects\D--inter-iit-high-speed-locomotion-for-wheeled-quadrupeds\memory\objectives-3dec.md"
open(log, "a", encoding="utf-8").write(
    "- 19:00 m22 rechecks clear: uneven 8 cm at fixed 20 ms on 36 fresh seeds m22 32/36 vs m20b 30/36 (the 2 sweep failures "
    "were noise); battery 257 vs 258/306 (even). Traces (obj4/diag_drift.py): the same-side gap swings ~300-990 mm each "
    "stride; the touch comes ~80-160 ms after the delay JUMPS UP to ~20 ms mid-sprint (all 3 traces); a constant 20 ms is "
    "fine, so it is the adaptation transient (the blind policy infers delay from 0.12 s of history).\n"
    "- 19:00 **OBJECTIVE 4 CHECKPOINT = m22 @5342 (promoted per Codex 232 criteria, drifting delay partly open).** vs m20b: "
    "nominal dash 0/12 fails (vs 1), gap 189 vs 172 mm, 36 paired dashes equal at 0 ms and 0.026 s faster at 20 ms, smoother "
    "calves / braking, slopes +0.01-0.02, battery even, drifting-delay failures 28 vs 26 (tau 100: 17 vs 20, tau 500: 11 vs 6). "
    "Local copy collab/sub_m22/m22_5342 (deploy.yaml unchanged). m22 run backed up (collab/m16/mars_runs/m22.tar).\n"
    "- 19:00 Follow-up m22b launched: from m22, drifting delay on 60 % of envs with hold 50-300 ms (the failing regime), "
    "copy x0.05 there; same gates.\n")
open(mem, "a", encoding="utf-8").write(
    "\n3 Dec 19:00 OBJECTIVE 4 CHECKPOINT = m22 @5342 (from m20b; drifting-delay training). Better nominal (dash 0 fails, gap "
    "189 mm), faster at 20 ms, battery even; drifting-delay wheel touches still about m20b level (mechanism: delay jump up to "
    "~20 ms mid-sprint, adaptation transient). m22b (60 % drift envs, hold 50-300 ms) training as follow-up. Local "
    "collab/sub_m22/m22_5342.\n")
print("logged")
