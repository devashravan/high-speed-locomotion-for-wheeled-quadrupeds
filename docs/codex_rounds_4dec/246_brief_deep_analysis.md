# Round 246 — cross-check the objective 5 deep analysis before the team lead decides (4 Dec ~06:15)

Team lead, verbatim: "please have a deep look through, our approach, what the problem is, what other factors it is
related to, what other things might be breaking it, what the fix can target, consider everything, dont just keep on
doing things vaguely" and "please dont hallucinate".

Read: `high-speed-locomotion-for-wheeled-quadrupeds/plans/obj5_deep_analysis.md` (all sections, every number names its
file), and the scripts and logs it cites in `collab/obj5/` (`wheel_physics.py`, `knee_split.py`, `rt_rules.py`
(dash window, your round 245 fix), `t4teach.py` (T4a/T4b/T5), `t4_screen.log`, `t5_screen.log`, `nlgov_screen.log`,
`wcap.py`, `vhat_calib.py`, `rank_any.py` output for m26_6000 / m27_6300 / x5500f).

Write only `D:\inter iit\collab\246_codex_reply.md`. No git, no ssh, no source edits.

Please:
1. **Refute or confirm each claim in sections 1-3 and 7** from the files.
   - The wheel-loss table.
   - "70-78 % of saturated wheel time at ≥ 0.9 W".
   - Knee saturation 97 % in swing at 11.4 rad/s.
   - m14 passing at W 40.
   - The tracking conclusion ("no wheel-view teacher on m22 tracks cmd 3-5 on a slower wheel").

   Flag anything I over-claimed. Seeds are few (1-3) in several cells; say where that matters.
2. **Check the section 8 plan (m29).**
   - Command split at 5.5 via `XT_D2_P_CX` with teacher T5 + near-top governor; m26 @6000 start; the friend's W
     recipe reset-only first.
   - Will the split work in our TrackBC: launch rows, command boundary, the hold below 5.5?
   - Is anything missing or unsafe?
   - What should be measured first?
3. **Knee.** Can a trainer-side knee-request bound (like `_e_wheel_bounds` in `collab/m18s/joint_bc_m26.py`) be made
   to target "rear knee above ~10.5 rad/s in swing"? Or is a teacher-side governor (`collab/tools/gov7.py`, 30 Nov
   record in my memory: ~0.02 m/s per knee point) the better first step? Short answer with the evidence.
4. **Anything that could still be breaking us that the doc does not cover.** For example: the judge's evaluation
   differing from ours, delays, the 20 ms thigh at 41-42 %.

Keep it short and factual.
