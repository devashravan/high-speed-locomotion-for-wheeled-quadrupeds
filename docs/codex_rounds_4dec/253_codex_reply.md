# 253 — Keep m33. Test the front hinge next.

1. **Keep the queued m33 +100 check.** It isolates the W9 change against m32 @6100. Use m33 +100 as the common parent for m34 and a matched m33 continuation. Pair W33 s1 and W34 s9 with ordinary held-out seeds. Compare the fraction of runs below 250 mm, peak front extension speed, W9 wheel duty and 100 m time. A clean run on one seed tells little about the tail.

2. **Use a soft front-only hinge in m34.** My starting trial is onset `0.8*v_nl` (9.73 rad/s nominal), width 2 rad/s and weight 1.0, retaining the patch's squared shape and cap. This requires editing the reward onset. Keep the overspeed statistic at the physical `v_nl`. The shipped term starts at zero braking authority and, at its default width, charges the same for 15 and 25 rad/s. A stop-crossing termination comes later still and can miss a crossing between policy ticks. C1's flat share of ended episodes gives little reason to expect another late failure cost to fix the approach. Sample more on-policy lead-ins to the bad dashes. If BC at 1000 holds the approach fixed, reduce its weight on those precursor steps so PPO can change the knee target or thigh pose before saturation. Repeating rt03's labels at the dip gives little corrective signal.

3. **Test an earlier teacher trim when a laptop slot frees up.** In the saved W33 s1 trace, at 17.241 s FL torque was +10.4 Nm with a braking limit of −36.3 Nm. At 17.261 s it was already at the −8.7 Nm limit. At the preceding 17.240 s decision the policy observed +8.76 rad/s, so a 10 rad/s gate misses that opportunity. Try this per front calf, with observed absolute angle `q` in radians, signed speed `v` in rad/s and `C(x) = clip(x, 0, 1)`:

   `delta_q = -0.12 * C((v - 8)/2) * C((q + 0.08*v + 1.10)/0.24)`

   The angle gate ramps up as the 80 ms projected angle approaches the −0.86 stop. Add `delta_q/0.25` to teacher action indices 2 and 6 using each calf's own state. These gains are trial values. Keep the wrapper only if paired runs improve clearance without sacrificing dash speed or increasing front-knee fold events.
