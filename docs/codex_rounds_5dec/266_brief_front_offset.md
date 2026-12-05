# 266 — front-thigh offset wins; choose the release route (autopilot; now ~07:50 IST 5 Dec, deadline 6 Dec 23:00)

Write `D:\inter iit\collab\266_codex_reply.md` early. Decision / review only.

## Evidence since 265 (12 seeds, W 34, measured legs + mirrored braking, fixed scoring; files obj5/hw2/*.jsonl on Mars)
- Rear-thigh offsets (+0.06 / +0.08 / +0.10 / +0.15) fix wheel-wheel contacts but under kp x1.2 the rear calf hits its
  own hip (RL / RR_calf_collision3 | hip): +0.10 kp1.2 10/11/5/1 @6.5, 12/12/11/0 @7; +0.08 10/8/6/0, 12/12/9/0. Dropped.
- FRONT thighs forward (joff cols 1 / 5, -0.04 rad = "f04"), full battery (11 factors x dash/push/brake/un4 x 2 cmds,
  hw2/ff_m36b_f04): cmd 7: ALL cells 0 failures except kp1.2 dash 1 push 1 (calf-hip type, gap 314-321) and realsag
  un4 1 (gap 181). m36b @7 had drift100 6/4/3/1, jump 4/4/4/1, miss2 3/3/3/1, kp1.2 2/3/3/0, kp1.2kd1.2 0/1/2/0,
  real 0/1/0/2. Held mid-50 @7: nominal 6.10 (m36b 6.23), osf1lat6 5.83 (5.91), real 6.01 (6.09), realsag 5.47 (5.55),
  weakbatt 5.05 (5.15), drift100 5.81, jump 6.01, miss2 6.04. cmd 6.5: 0 failures except drift100 un4 1, but nominal held
  only 5.78 (m36b 6.16) -> at 6.5 the front offset changes the gait.
- f04 skill battery (zero5, W34, 12 seeds) vs m36b: failures 0 everywhere incl. blocks10 0/12 (m36b 3/12), drift20 0;
  dash peak 6.217 / 100 m 18.05 s (m36b 6.373 / 17.72); 20 ms 5.719 / 19.16 (5.732 / 19.06); slope15 / 25 3.41 / 2.13
  (3.48 / 2.17); steady cmd 2 / 3 / 4 / 5 mean 1.93 / 2.71 / 3.73 / 4.42 (m36b 2.01 / 2.90 / 4.04 / 4.78) = mid-speed
  undershoot -4 to -8 %; turn and stop unchanged.
- f07 (-0.07): 0 failures in its dash screen but held 5.93 @7, 5.44 @6.5. f04 + rear +0.04: kp1.2 8/12 @7 (rear hurts).
- The export has has_ff False, so a command-proportional offset cannot be folded exactly; only the constant bias fold
  is exact (verified for the rear version: 4.8e-7; front channels 1 / 5 also swap with sign +1 under the mirror).
- Running now: g04 = m36b + front -0.04 gated by forward command (0 below 5.0 m/s, full from 6.5), full battery + skills.
  If g04 keeps f04's robustness at 7 without the mid-speed undershoot it is a teacher for a self-distillation stage on
  the laptop GPU (85 s / update at 4096 envs, i.e. ~2.4 h per 100 updates; Mars GPU dead until reboot).

## Questions
1. Release candidate: (a) m36b + folded constant f04 at declared max 7.0 now (exact, cheap), vs (b) distil g04 on the
   laptop (100 updates ~2.4 h + qualification) and fall back to (a) if it misses, vs (c) keep m36b. Does f04's mid-speed
   undershoot (cmd 4: 3.73 vs 4.04) violate anything that matters (hidden eval sweeps commands -1..7 and reports peak per
   command; team lead wants peak and tracking)?
2. Declared max: 7.0 with f04 (6.5 gives 5.78 held). Any reason to doubt?
3. Final qualification for the chosen artifact in the remaining time (fresh seeds, which cells, how many), and what
   counts as pass given the 3 remaining failures (kp1.2 d/p, realsag un4) vs m36b's ~33.
4. Speed gate: realsag 5.47 < 5.5 target (m36b 5.55). Accept as a documented trade-off?
