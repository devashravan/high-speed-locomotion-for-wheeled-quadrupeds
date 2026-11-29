# Known limitations of the final policy: p2 @2160 (`runs/all_obj`)

Written 29 Nov 2026. This is the complete list as we know it, including the items we planned to fix
before the end and did not.

**How to read it.** Every number is from the judge-style evaluator (measured leg curve, braking at
full torque, sensor noise on) unless a line says otherwise. Each item is tagged:

- **[p2]** measured on p2 @2160 itself.
- **[parent]** measured on an earlier policy of the same line (named) and not re-measured on p2. p2 was
  trained to copy its parent outside the posture changes, so these very likely still hold, but that is
  an expectation, not a measurement.
- **[not measured]** we do not know.

Source logs: `D:\inter iit\collab\LEFT_FOR_LATER.md`, `NIGHT_LOG_28NOV.md`, `NIGHT_LOG_28NOV_part2.md`.

## 1. Summary

| # | Limitation | How bad | Status |
|---|---|---|---|
| 2.1 | Runs slower than asked at commands 2.5 to 5 (command 4 gives 3.32 m/s) | up to 0.68 m/s short | two fixes built, neither shipped |
| 2.2 | Barely moves at small commands (0.5 gives about a quarter) | large | never worked on |
| 2.3 | Top speed 6.05 m/s peak, 5.96 held; commands 6 to 7 add almost nothing | ceiling of this gait | speed plan parked |
| 3 | Self-collisions if leg braking torque really follows the flipped curve | battery 87 -> 77 to 80 | fix designed, not trained |
| 4.1 | Stacked hard cases of the battery (bars or uneven ground plus other stress) | 3 of 9 pass | never fixed |
| 4.2 | 10 cm blocks and the mixed course fail now and then | 3 of 108 runs | accepted |
| 5 | Payload: front-heavy 10 kg on bars fails; launch dip about 7 deg with 10 kg forward | large on bars | objective parked |
| 6 | Control delay: limits exceeded, wheels closer, speed overshoot | moderate | accepted by the team lead for limits |
| 7.1 | Reverse gives about a third of the command | large | deferred |
| 7.2 | Sideways commands are almost ignored | large | deferred |
| 7.3 | Turning while driving gives part of the yaw asked and scrubs the tyres | moderate | objective parked |
| 8 | Hard stop from a sprint straight into reverse pitches 18 to 31 deg nose-down | can fall | open |
| 9 | Rear knee runs past its no-load speed and near its torque limit in the sprint | within the 35 % rule | open |
| 10 | Half the sprint is flight; landings of 1.8 to 2.5 x body weight per wheel | by design of the gait | not addressed |

## 2. Speed and command tracking

**2.1 Mid-range tracking [p2].** Speed held for each forward command:

| command | 1 | 1.5 | 2 | 2.5 | 3 | 3.5 | 4 | 4.5 | 5 | 5.5 | 6 | 6.5 | 7 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| speed | 0.80 | 1.31 | 1.92 | 2.38 | 2.73 | 2.95 | 3.32 | 4.01 | 4.80 | 5.42 | 5.77 | 5.91 | 5.96 |

Part of this came from the parents (p1 gave 3.47 at command 4), part from the posture fix that made p2
(0.05 to 0.18 m/s). Planned fixes that did not ship:
- a command-correction table in front of the network (commands 2 to 5.5 within 0.05 m/s, everything
  else identical to p2): dropped because the rules do not say a hand-made table in the policy file is
  allowed;
- p3 @2319, the same correction trained into the weights: within 0.14 m/s, but wheels closer than p2 on
  obstacles (174.7 against 180.9 mm) and battery 86 / 85 / 87, so rejected.

**2.2 Small commands.** Command 1 gives 0.80, 1.5 gives 1.31 [p2]. Command 0.5 gives 0.22, and a 1.0
command takes about 10 s to reach 90 % [parent: d2g 1528 and b1d 1076]. Cause found on 1076: the
wheels are asked for less than the command. Never worked on.

**2.3 Top speed [p2].** Mean peak of 12 seeds 6.051 m/s (6.023 with 30 ms delay), 5.96 held. The
declared limit in `deploy.yaml` is 7.0, so the top 1 m/s of the command range does nothing. More than
6.2 m/s inside the motor rules was never reached by any policy of this line. What the measurements say
about why (`plans/speed_gain_plan.md`): the evaluator's wheel model has a rolling resistance of
0.116 x load (26 N for the 224 N robot) that uses up the wheels' traction; the wheels slow to 35 rad/s
(front) and 31 (rear) under each landing; every wrapper that added speed did it by bringing the wheels
closer together. The speed plan (adaptive command scheduling, pre-contact penalty, less flight) is
written and parked; nothing in it was trained.

**2.4 Speed changes with control delay [parent: e6 2000].** At 30 ms delay a command of 4.5 gave 5.11
and 5 gave 5.72. Not re-measured on p2. The robot's real delay is not known.

## 3. Braking side of the leg torque-speed curve (conditional)

The review meet said "for braking, flip the existing curve for now". Everything above assumes the
legs can brake at full torque at any speed, which is what the evaluator we were given does. If braking
is instead limited like driving (zero torque past 24.3 rad/s at the motor, 12.2 rad/s at the knee) [p2]:

| | full braking | flipped braking |
|---|---|---|
| Flat dash, no delay | clean | clean |
| Flat dash, 30 ms delay: runs with a self-collision | 0 of 36 | 16 of 36 |
| Obstacle cases passed (of 18, three seeds) | 18 / 17 / 18 | 8 / 12 / 9 |
| Battery | 87 / 86 / 87 | 77 / 80 / 77 |
| Rear knees at 95 % or more of the limit, command 7 | 26 % of the time | 46 % |

Turning, pushes, payload and gain cases do not change. Cause: a front knee carrying 30 to 50 N m is
unloaded suddenly (end of stance under delay, or rolling off a block edge), extends at 13 to 21 rad/s,
and above 12.2 rad/s the flipped curve gives no torque in either direction; the leg straightens and its
wheel hits the rear wheel on the same side. The policy never saw this braking law in training.
A training fix was designed with GPT (`plans/braking_tracking_fix_plan.md`, odds put at about 10 %) and
not run. No wrapper fixes it. The judge has been asked nothing yet; the question to send is in that
plan.

## 4. Obstacles and rough ground

**4.1 Stacked hard cases [p2].** Battery group H: 3 of 9 on every seed. The flat variants pass; the
ones on bars and on uneven ground fail every time, as for every parent.

**4.2 10 cm obstacles [p2].** Six noise seeds: 105 of 108. The three failures are on the 10 cm blocks
(left the track, or a self-collision) and the mixed course (self-collision). On the team's official
eval script with the default linear motor law (no noise, one run): 85 of 93, with two 10 cm block cases
failing.

**4.3 Wheel distance on obstacles [p2].** Closest same-side wheel distance over 54 noisy obstacle runs:
180.9 mm; the wheels touch at 172 mm. There is under 1 cm of margin in the worst run.

**4.4 Not in training.** The current line never trained on bars (only on random boxes of 2 to 10 cm and
rough ground). Obstacle cases above 10 cm were not tested.

**4.5 Delay on rough ground [parent: b1d 1076].** 10 cm bars with no payload: 3 of 3 at no delay, 0 of 3
at 10 and 20 ms delay. Uneven 6 cm: 3 / 2 / 0 of 3 at 0 / 10 / 20 ms. Not re-measured.

**4.6 Stairs [parent: e6 2000 and d2g 1528].** Both stop on the 8 cm stairs of the team lead's eval. The judge
said stairs are not tested.

## 5. Payload (Objective C, parked 27 Nov)

- **10 kg on 10 cm bars [parent: b1d 1076]:** 7 of 27. Front-heavy positions (front-centre and both
  front corners) fail every time. Uneven 6 cm: 17 of 27. Flat: 27 of 27.
- **Payload plus delay on rough ground [parent: b1d 1076]:** fails.
- **Launch dip with 10 kg placed forward and high:** about 7 deg (7.0 on the parent e6, 7.1 on the
  child p3), against 3 deg unloaded. The team lead's 3 to 4 deg target was set for the unloaded robot first.
- **Speed with 10 kg at the top command:** 5.37 m/s on e6, 5.54 on p3. Not a gate (the team lead).
- **Heavy cases [parent: e6 2000]:** 15 of 21. With 10 kg 7 cm forward the wheels were above 40 rad/s
  for 12.7 % of the run.
- The PS payload cases of the battery pass on p2 [p2].

## 6. Control delay and gain changes

- **Wheel distance [p2]:** the dash minimum falls from 283.6 mm to 212.4 mm with 30 ms delay.
- **Motor limits [parent: p1 2080]:** over the battery the 35 % rule was broken in 5 of 93 runs, all
  wheels: fast turns 35 to 37 %, wheel damping x 1.2 52 %, torque x 0.8 69 %. On e6, legs went over with
  20 to 30 ms delay (thigh 38.5 / 43.5 %, knee 36.3 %) and with stiffness x 1.2. The team lead accepted limits
  being exceeded under delay. **The motor audit over the whole battery was never run on p2.**
- **Pushes at 30 ms delay [parent: b1d 1076]:** roll 13.5 deg, side shift 0.89 m, self-contact in 6 of
  6. The judge's own push cases pass 23 of 23 on p2 [p2].

## 7. Directions other than straight ahead

**7.1 Reverse [parent: b1d 1076, d2b 1240].** A command of -1.0 gives about -0.35 to -0.39 m/s. Cause:
front and rear wheels are asked for different speeds and work against each other; flat tiles never
commanded reverse in training. Deferred by the team lead on 27 Nov, never revisited.

**7.2 Sideways [parent: e6 2000].** 0 to 4 % of a sideways command at standstill, 0 % at 3 m/s.

**7.3 Turning while driving.**
- At command 4 with yaw 0.5 asked: forward 3.14 m/s, yaw 0.41 / 0.40 rad/s [p2].
- Sprint turn, commands 6 / 7 with yaw 0.5: yaw 0.24 / 0.21 rad/s at 4.92 / 5.07 m/s forward [p2].
  That is under half the yaw asked.
- Turns are sliding turns: the loaded wheels scrub 0.2 to 0.5 m/s, and at yaw 1 the inner rear wheel
  never lifts [parent: d2g 1528]. A stepping turn while driving (Objective D.6) was tried twice with
  rewards only and parked: the scrub cost was paid by turning less and slowing down.
- Yaw share at 2 m/s: 67 % [parent: e6 2000].

**7.4 Outer front knee in hard turns [parent: d2f / d2g].** Past its straight stop 18 % of the time at
4 m/s with yaw 1, 13 % at 6 m/s.

## 8. Stops

- **Sprint straight into a reverse command [parent: every policy up to d2g 1528].** Command step
  7.0 -> -0.76: mean peak nose-down pitch 18 to 31 deg and 9 to 10 m/s2 deceleration for all of them;
  falls in 0 to 3 of 12 runs depending on the policy (d2g 1528: 0 of 12). Extra braking terms in
  training did not change it. Not re-measured on e6, p1 or p2.
- **Stops into zero [p2]:** from commands 2 to 5.5, no falls, no self-contact, pitch peak 4.4 to 6.3 deg,
  stopping distance 0.48 / 0.80 / 1.15 / 2.16 / 2.63 m.

## 9. Motors in the sprint

- **Rear knee speed [p2].** It reaches 14.4 rad/s at command 7; its no-load speed is 12.2 rad/s. It then
  relies on braking torque to be caught (this is what section 3 is about).
- **Share of time at 95 % or more of the limit [p2], command 7:** rear knee 26 %, front knee 17 %,
  wheels 15 to 18 %, thighs 3 %. Inside the 35 % rule, with the rear knee the closest.
- **">= 98.5 % essentially never" [parent: e6 2000]:** not met by any policy; the knee is at or over its
  limit about 30 % of the time in push-off.
- **Knee past its straight stop in the sprint [parent: d2f / d2g]:** 8 % of the time. Not re-measured.
- **Wheels [p2]:** 39.8 rad/s typical maximum; above 40 rad/s for 0.16 % of the sprint (front).
- **Heat [not measured]:** there is no continuous torque rating from xTerra. Thigh RMS torque is 20 to
  24 N m, knee 20 to 23 N m in the sprint.
- **Wheel motor model:** the 14 N m / 45 rad/s wheel line is a placeholder until the wheel dyno data
  arrives; the wheel results depend on it.

## 10. The gait itself

Measured at every physics step at the top command [p2]:
- all four wheels are off the ground 50 % of the time; each wheel is down only 21 %;
- peak load per wheel 408 N front and 549 N rear on a 224 N robot;
- limb cycle 4.2 Hz;
- each knee makes about 70 W swinging the leg back and 6 to 14 W in stance.

This is a flying trot. It was never checked against what the real robot's structure and wheels
tolerate. Small wobble at the start of a command was noted in the review-meet rubric as "noted, not
disqualifying"; launch dip is 3.0 to 3.4 deg unloaded.

## 11. Posture and stance leftovers [p2]

- Sprint trunk 1.8 deg nose-up (the team lead's limit: 2 deg).
- Front track 346 to 376 mm at commands 2 to 5, against 395 mm standing.
- Sprint wheel spacing 380 / 295 mm (median / worst 5 %), against 537 mm standing.

## 12. What we do not know

- The real robot's control delay.
- Whether braking torque is flipped (section 3).
- p2's motor shares over the whole battery (section 6).
- p2 under payload on bars, reverse, sideways, hard stop into reverse, 30 ms speed overshoot: all
  measured on parents only.
- Cost of transport of p2 (p1: 0.749 in the flat dash; e6 was equal to d2g within 1 %).
- Anything on hardware: no real-robot run exists.
- Reproducibility: p2 can be retrained only on Mars; the code is now in `own-fast`, but the run has not
  been repeated from a clean checkout.

## 13. Planned and not done, in one place

| Planned fix | What happened |
|---|---|
| Mid-range tracking | correction table dropped (legality), trained version p3 rejected (wheels closer) |
| Speed above 6.2 m/s | plan written, parked for the braking question, nothing trained |
| Flipped braking curve | cause found, fix designed with GPT, not trained (odds about 10 %) |
| Stride gait in turns (D.6) | two reward-only trials failed, parked; needs a scripted teacher, about a day |
| Payload on bars (C) | one 15-update trial, parked |
| Reverse and slow commands | cause found, deferred |
| Hard stop into reverse | braking terms tried, no effect, open |
| Knee at 98.5 % of its limit | unmet; a plain knee cap costs about 0.2 m/s |
| Knee past its straight stop in the sprint | left for the speed phase, which did not happen |
| Motor audit of p2 over the battery | never run |
