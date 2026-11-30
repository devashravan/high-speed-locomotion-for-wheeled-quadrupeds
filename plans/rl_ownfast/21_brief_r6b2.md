# r6b result and next slope run: compact review request (read-only; answer in <= 200 words; read NO other files)

r6b (your reviewed config: 15 % slope envs, straight 1 - 2 m/s along the fall line, BC x 0.25 on moving slope rows,
overspeed penalty 2, 90 updates, lr 2e-5, from r6a2 @70) did NOT change slope behaviour:
- gate, 2 m ramps, cmd 1 m/s, peak speed on 20 / 25 / 30 deg: base 1.77 / 2.21 / 2.71 -> r6b @89 1.72 / 2.14 / 2.59;
  completion 8/9 -> 7/9; training log: slope level 2.0 -> 2.65, share of slope steps over cmd + 0.3 m/s rose 0.002 -> 0.21.
- no-training probes on the base: wheel overspeed brake (lower wheel target when the wheel runs faster than the
  command): no effect; level-gravity observation: worse (falls). On the descent the wheel target itself rises from
  1.0 to 1.5 - 2.1 m/s with the body and the body runs 0.7 - 0.9 m/s faster than the rim.
Side effect seen in BOTH runs continued from r6a2 @70 (r6b and the reverse run r6a3), from about update 30 on:
out-of-range cases lose margin - 40 ms dash held 5.99 -> 2.8 - 4.1, friction 0.2 + 20 ms sprint hips 13 -> 40 - 60 deg,
corner payload 14 -> 10 - 11 / 17, obstacles 14 -> 10 - 12 / 18. In-range dash (0 - 30 ms), pushes, launch at friction
>= 0.25, lateral, mid speed, stance are unchanged. Hip targets in the normal dash did not drift across stages.
The two runs share: anchor r6a2 @70, lateral teacher rows at weight 3, hip-hold teacher, 30-update ramp.
Questions, one line each:
(1) most likely cause of the shared side effect, and the cheapest test to confirm it;
(2) for slopes, the single next configuration you would run (BC scale, updates, lr, reward weight, command range), or
    say that slopes should be dropped for now given the base already crosses 20 - 30 deg ramps at 2 m/s;
(3) should r6a2 @70 simply be kept as the release candidate.
