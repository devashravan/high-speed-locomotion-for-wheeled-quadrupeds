e2 @1687 (28 Nov 2026) - Objective E, "inside the motor limits" candidate (rear-leg shift only). Trained network, no
wrapper. Same 360 -> 16 contract, params = the base's (limit 7.0), kp / kd unchanged. Evaluate model_1687_jit.pt.
How it was made: d2g @1528 distilled toward itself + a wheel-request bound (90 % of the wheel's torque-speed line,
motoring faded out 38 -> 39.8 rad/s) + rear thigh +0.06 rad / rear knee -0.08 rad at sprint commands; 150 updates.

Measured vs the base d2g @1528 (team evaluator, measured leg curve, sensor noise on; dashes 12 seeds):
  peak 0 / 30 ms delay                     5.926 / 6.067 m/s    (base 6.148 / 6.171)
  time the requested torque is >= 95 % of the limit, command 7, worst leg (physics-rate share of time, one seed):
      wheel 1.9 %   knee 28.9 %   thigh 17.2 %   hip 0 %         (base 100 / 28.2 / 14.3 / 0 %)   rule: <= 35 %
      >= 98.5 %: wheel 0.4 %, knee 28.5 %, thigh 14.8 %           (base 100 / 27.5 / 8.0 %)   NOT near "never"
  wheel speed maximum                      38.9 rad/s           (base 40.8)                  rule: <= 40
  battery /93, noise seeds 0 / 1 / 2       86 / 85 / 85         (base 87 / 85 / 85)
      obstacles /18                        17 / 16 / 16         (base 18 / 16 / 16); pushes 23 / 23 / 23
      self-contact cases /18               0 / 1 / 1            (base 0 / 1 / 1)
  obstacle wheel gap over 54 noisy runs    min 171.1 mm, 3 below 180   (base 169.1, 2 below 180)
  flat wheel gap, dash, 0 / 30 ms          270.0 / 211.6 mm     (base 262.0 / 187.1)
  dash tracks front / rear                 341 / 319 mm         (base 335 / 333): rear track 14 mm narrower
  falls / self-contacts in 24 dashes       0 / 0
Known gaps:
  peak with no delay is 5.93, under the 6.0 floor (6.07 at 30 ms)
  thigh torque RMS 27.1 N m at command 7 (base 25.3): about 15 % more copper heat, no continuous rating to check against
  yaw in a sprint turn, command 6 / 7 with yaw 0.5: 0.23 / 0.18 rad/s (base 0.32 / 0.27)
  payload beyond the PS: falls with 20 kg forward, 25 kg forward and 25 kg corner (base: 25 kg forward, sometimes sideways)
Kept (full screen tools/d5_full_e2.txt): speed at commands 3 / 3.5 / 4 / 4.5 / 5 = 2.85 / 3.00 / 3.36 / 4.17 / 4.85
  (base 2.93 / 3.13 / 3.35 / 4.02 / 4.85); yaw reached at 1 / 2 / 4 m/s 88 / 68 / 88 % (base 86 / 64 / 68 %)
  everything listed for d2g @1528 in LEFT_FOR_LATER.md still applies (yaw D.6 parked, payload C parked, ...)
be462246dae32c0a1f040c570596117c *model_1687_jit.pt
cd2134317e1e9f47f3197676e8b34652 *model_1687.pt
