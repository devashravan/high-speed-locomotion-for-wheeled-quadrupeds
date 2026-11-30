# Brief 22: r7t, tracking from -1 to 6 m/s on r6a2 @70 (30 Nov 2026, 23:55)

Owner: tracking of r6a2 @70 is still off (cmd 3.5 -> 3.0, 4 -> 3.5, 4.5 -> 4.12, 5 -> 4.7, -1 -> -0.5). Offered a second
policy, p16j @1700 (`runs/p16j_run`), "better tracking -1..6 and good on slopes", to be used as a teacher, without its
poor zero stance and its high body (48.5 cm) at 1 - 2 m/s.

## Measured today (flat, flipped law, measured leg curve, noise 1; steady speed after 6 s)

r6a2 @70 error [m/s] per command 3.0 / 3.5 / 4.0 / 4.5 / 5.0 / 5.5 / 6.0:

| delay | error | rms |
|---|---|---|
| 0 ms | -0.15 -0.43 -0.36 -0.32 -0.24 -0.10 -0.01 | 0.27 |
| 15 ms | -0.15 -0.21 -0.15 -0.11 +0.01 +0.36 +0.21 | 0.20 |
| 20 ms | -0.14 -0.13 -0.09 -0.02 +0.13 +0.42 +0.26 | 0.21 |
| 30 ms | -0.12 -0.08 +0.01 +0.11 +0.28 +0.42 +0.16 | 0.21 |

0.25 - 2.75 within 0.05. Reverse saturates: -0.25 / -0.5 / -0.75 / -1.0 -> -0.30 / -0.41 / -0.45 / -0.49, same at every delay.
Mechanism: above 3 m/s the wheel rims stay at 3.1 m/s (40 rad/s limit) and the extra speed comes from the leg swing;
thigh amplitude at cmd 4.5 is 0.096 rad at 0 ms and 0.170 at 20 ms, hence the delay dependence.

p16j @1700 (same evaluator, r6a2's deploy.yaml; file checked: TorchScript, tensor ops only, 360 -> 16, same obs layout;
it carries a velocity estimator, left-right mirroring and a wheel cap inside):

| | p16j | r6a2 @70 |
|---|---|---|
| mid rms (2.5 - 5.5) at 0 / 15 / 20 / 30 ms | 0.13 / 0.47 / 0.63 / 0.81 | 0.27 / 0.18 / 0.18 / 0.20 |
| cmd 4.5 at 0 / 20 / 30 ms | 4.45 / 5.16 / 5.39 | 4.18 / 4.48 / 4.61 |
| reverse -0.5 / -1.0 | -0.54 / -0.80 | -0.41 / -0.49 |
| dash held 0 / 15 / 20 / 30 ms | 6.11 / 6.20 / 6.18 / 5.75, 4 of 24 self-collide | 6.22 / 6.38 / 6.33 / 6.27, 24/24 |
| slopes (2 m ramps 20 / 25 / 30 deg) | 6/9, stalls on all three 30 deg cases | 8/9 |
| obstacles / corner payload / pushes | 7/18 (11 self-collide) / 11/17 / 17/17 | 14/18 / 14/17 / 17/17 |
| lateral 0.5 command | 0.00 m/s | 0.47 |
| stand: leg rms / drift | 0.148 rad / 0.12 m | 0.012 / 0.001 |
| height at 1 - 2 m/s | 0.483 - 0.490 | 0.457 - 0.462 |

So p16j tracks better only at 0 ms and in reverse. With the 15 - 20 ms expected on hardware it overspeeds by 0.5 - 0.75
m/s; on our ramps it is not better than r6a2.

Delay-blind floor, from r6a2's own table (one command map, inverse commands averaged over delays, weights
0.25/0.15/0.20/0.25/0.15 for 0/10/15/20/30 ms): rms 0.21 at 0 ms (-0.17 .. -0.28), 0.05 / 0.04 / 0.12 at 10 / 15 / 20 ms,
0.20 at 30 ms. So 0 ms cannot be fixed without the student telling the delay.

Delay is readable: ridge regression (quadratic) on six frames of joint pos / vel (training noise added) and last
actions from r6a2's runs, trained on cmd 3.5..5.5 and tested on held-out commands 3.75..5.25: MAE 1.2 ms, R2 0.97
(`analysis/lagprobe.py`). Caveat: one seed per case; part of the signal is the gait amplitude that the fix will change.
History: r5t (same teacher idea, 0 ms share 0.10, row weight 1) reached the delay-blind floor at 0 ms only.

## Proposed r7t (start r6a2 @70, anchor r6a2 @70)

1. Mid/high teacher = r6a2 @70 itself evaluated at the per-delay calibrated command (r5 machinery, table = today's
   sweep). Band 2.75 - 6.0, correction tapered to zero over 0.25 at both ends; dash commands (7) untouched. Rows as
   r5t (flat, unloaded, straight, settled, delay known, not a moving stop) but INCLUDING sprint-set rows 5.5 - 6.0.
2. To make the student use the delay: row weight 3 (r6a2's lateral needed 1 -> 3), 0 ms share of episodes 0.10 -> 0.25.
3. p16j is NOT used as a teacher in this run. Reverse is a separate run after it (teacher r6a or p16j at a calibrated
   reverse command, lower weight, screened at updates 20 / 30 on the 40 ms dash that r6a3 lost).
4. Everything else as r6a2 (hip hold, lateral teacher and cohort). New class R7BCPPO(R6BCPPO) reusing r5_bc helpers.
5. Accept: mid rms <= 0.15 at 0, 15 and 20 ms; dash held, lat40, launch mu 0.2, obstacles, payload, lateral, stance
   not below r6a2 @70. Screen @20, @30, @50, @70.

## Questions (answer in <= 200 words, read only this file)

a. Is leaving p16j out as mid-speed teacher right, given the table?
b. Include sprint-set rows 5.5 - 6.0 (errors +0.36 .. +0.42 at 15 - 30 ms), or keep the band at 5.5 as in r5t?
c. Is weight 3 + 0 ms share 0.25 a sound way to get delay discrimination, or would you add something (e.g. an
   auxiliary delay head is an architecture change and is excluded)?
d. Any risk you see that this run repeats the r6a3 / r6b margin loss, and what to check first?

## Codex review (1 Dec 2026, 00:05) and what changed

a. Agrees: r6a2 stays the mid-speed teacher; p16j's 0 ms advantage reverses at 15 - 20 ms. Its reverse earns a separate trial.
b. Include 5.5 - 6.0, and do not force the correction to zero at 6.0 while the error persists there. -> band 2.75 - 6.5,
   taper 0.25 (full correction 3.0 - 6.25, none at the 7 dash command). Check command steps through the upper band.
c. Weight 3 and a 0.25 share of 0 ms episodes are starting settings, not proof of delay discrimination; the probe may
   partly read the gait amplitude that training changes. -> the screen adds held-out delays (5 and 25 ms) and three
   seeds per command; if 0 ms stays at the delay-blind floor (rms about 0.21) the discrimination did not happen.
d. The margin loss of r6a3 / r6b can repeat through shared parameters. -> at update 20 check first the 40 ms dash
   (held speed, self-collision, matched seeds), then lat40 and the friction 0.2 launch; stop if they regress.

Built: rl/r7_bc.py (R7BCPPO = R6BCPPO over R5BCPPO), config phase4_r7_env_cfg.py, task ...-Phase4-R7t,
scripts/rl_ownfast/r7t_train.sh, table scripts/rl_ownfast/cal_r6a2_70.json, tests/test_r7_runtime.py (r5/r6/r7: 8 pass).

## r7t run 1 stopped, cause of the r6a3 / r6b / r7t margin loss found (1 Dec 2026, 00:50)

r7t @20: margins as r6a2 @70. r7t @30 (ramp complete): 40 ms dash held 5.97 -> 4.58, hips to 52 - 59 deg in that dash
(r6a2 @70: 15 - 22 deg), gain group 3/5. Same pattern as r6a3 and r6b.
Cause, tested without training: r6a2 @70 wrapped with ONE more hip-hold correction (hipk_wrap k 2, band 0.10, cap 0.15)
falls in the 40 ms dash and at kp 1.2 + 30 ms (roll, self-collision); the 0 ms dash is unchanged (held 6.25). The hold
label is "anchor minus correction", r6a2 had already learned it twice (r6a, r6a2), so every further stage raised the
hip feedback gain again. All three damaged stages started from r6a2 @70 with the hold on.
Fix: XT_R6_HIP_K=0 from r6a2 on (the anchor keeps the learned hold through BC). r7t2 = r7t with that one change.
r7t2 @30: 40 ms dash 5.98, friction 0.2 launch 0.391 m / 12 deg, gain 4/5 (as the base), mid rms 0 / 15 / 20 / 30 ms
0.218 / 0.086 / 0.056 / 0.098 (base 0.268 / 0.182 / 0.184 / 0.202).
Owner (1 Dec): the 40 ms case is not a target; reported only from here on.

## r7t2 result (1 Dec 2026, 01:40): candidate r7t2 @70

| | r6a2 @70 | r7t2 @50 | @70 | @89 |
|---|---|---|---|---|
| mid rms 0 ms | 0.268 | 0.170 | 0.154 | 0.128 |
| mid rms 15 / 20 / 30 ms | 0.182 / 0.184 / 0.202 | 0.072 / 0.037 / 0.046 | 0.068 / 0.037 / 0.046 | 0.052 / 0.032 / 0.055 |
| dash held 0 / 15 / 20 / 30 ms | 6.22 / 6.38 / 6.33 / 6.27 | 6.31 / 6.42 / 6.36 / 6.27 | 6.31 / 6.42 / 6.36 / 6.28 | 6.31 / 6.42 / 6.37 / 6.29 |
| launch mu 0.2 | 0.391 / 13 | 0.391 / 12 | 0.389 / 12 | 0.390 / 12 |
| obstacles / payload | 14 / 14 | 10 / 11 | 13 / 12 | 11 / 11 |
| slopes, pushes, lateral, stance | 8/9, 17/17, 8/8, 2/2 | same (@50: 30 deg 10 kg fell) | same | same |

- 0 ms is below the delay-blind floor (0.21) and still falling with updates: the student does separate the delays.
  Held-out delays 5 and 25 ms fall between their neighbours (sweep analysis/track_full/r7t2_70 on the server).
- Spread 0 -> 30 ms at one command: 4.5: 0.43 -> 0.22 m/s; 5.5: 0.51 -> 0.16.
- Payload: stop_c_pp_v3 and stop_c_pm_v5 (10 kg corner, stop from 3 / 5 m/s) now fall 2 - 3 s after the stop command.
  Obstacles / payload counts move between checkpoints with no trend (obst 9 10 7 10 13 11, payload 12 14 12 11 12 11
  at 20 30 40 50 70 89): single-seed edge cases; a multi-seed version of these two groups is needed to judge them.
- Reverse untouched (-1.0 -> -0.51). Package: runs/rl_ownfast_r7t2_70 (also holds @89).
