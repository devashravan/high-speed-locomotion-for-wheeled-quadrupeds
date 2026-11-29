# Final speed plan on top of p2 @2160 (29 Nov 2026)

Agreed between Claude and GPT (Codex, astra, high effort) over two argued rounds: `collab/179_codex_reply.md`,
`collab/180_codex_reply.md`. It replaces the order in `speed_gain_plan.md`, which keeps the literature notes and the
raw measurements. **Nothing here is trained yet.** p2 @2160 stays the shipped policy unless a candidate reaches a mean
peak of 6.15 m/s AND passes every gate p2 passes.

Hard constraint (the team lead): nothing may cost stability, posture or obstacle scores.

---

## Part A. Where the speed comes from now, leg by leg

p2 @2160, top command, steady sprint. Left and right legs agree within noise. Sources:
`Desktop\torque_study\p2_2160_plateau\joint_stats\summary.csv`, `collab/tools/s3_bmp.txt`.

### A1. Each motor on each leg (FL / FR / RL / RR)

| Motor | Top speed used (rad/s) | Speed available | Peak torque (N m) | Torque available | Time at 95 %+ of limit |
|---|---|---|---|---|---|
| Hip | 1.4 / 1.4 / 1.5 / 1.5 | 24.3 | 9.5 / 9.4 / 9.9 / 9.9 | 38.7 | 0 / 0 / 0 / 0 % |
| Thigh | 9.5 / 9.5 / 8.2 / 8.1 | 24.3 (full torque to 9.9) | 38.0 / 38.2 / 38.7 / 38.7 | 38.7 | 3.0 / 3.1 / 3.3 / 3.3 % |
| Knee | 11.5 / 11.5 / 14.2 / 14.1 | 12.2 | 39.4 / 39.5 / 40.0 / 40.2 | 77.4 | 16.7 / 16.9 / 26.3 / 25.3 % |
| Wheel | 39.8 / 39.8 / 39.1 / 39.3 | 40 (rule) | 3.2 / 3.2 / 4.6 / 4.6 | its line | 14.1 / 14.3 / 17.8 / 17.8 % |

### A2. What each motor is doing (front legs / rear legs, per motor)

| Motor | Work made | Work absorbed | Verdict |
|---|---|---|---|
| Hip | about 1 W | about 1 W | **Idle.** It turns about the wrong axis to push forward. |
| Thigh | 23 / 22 W | 56 / 38 W, almost all in swing | **Torque fully used, speed range barely used.** A strut in stance and a brake in swing. This is the thin loop in the torque-speed plot. |
| Knee | 76 / 81 W, about 70 of it in swing | 18 / 28 W | **Over-used.** The engine, mostly spent swinging the leg back; the rear knee runs past its no-load speed. |
| Wheel | 71 / 77 W | 0 | **Mostly feeding its own losses**: about 55 W per wheel goes into the joint's damping and friction. |

In swing the knee makes 20 to 24 W per leg at the same instant that leg's thigh absorbs it: about 90 W over four legs
cancels out.

### A3. Where the 5.99 m/s comes from, in stance

| Contribution | Front axle | Rear axle |
|---|---|---|
| Wheel spin | 3.05 m/s | 2.88 m/s |
| Calf rotation carrying the wheel | 0.66 | 0.75 |
| Leg sweeping the axle backwards | 2.53 | 2.44 |
| Tyre slip | -0.24 | -0.08 |
| **Trunk** | **5.99** | **5.99** |

Other facts of the gait: limb cycle 4.2 Hz; each wheel on the ground 21 % of the time (about 50 ms per cycle); all four
wheels in the air 50 %; peak load 408 N front / 549 N rear on a 224 N robot; front wheels brake on balance (-1.5 N
each), rear wheels push (+1.8 N each); touchdown is 1.6 (front) / 2.15 (rear) m/s vertically, and the rear tyre lands
sliding forward at about 0.6 to 0.8 m/s.

### A4. Every motor x phase combination, with what we know

| # | Combination | Why it could add speed | Status |
|---|---|---|---|
| 1 | Thigh, stance: retract faster | more sweep | **Tried.** 6.164 m/s but wheel spacing 257 mm and self-contacts under delay. Costs spacing. |
| 2 | Thigh, swing: stop braking against the knee | recovers the 90 W that cancels; faster, cheaper leg return | **Untested.** Probe 1a. |
| 3 | Knee, stance: extend more | calf rotation adds rim speed and sweep | **Tried.** 6.069 with spacing 271 mm. Costs spacing. |
| 4 | Knee, swing: fold 0.03 rad more, release before touchdown | shorter leg = less inertia for the thigh to brake | **Untested.** Probe 1f. |
| 5 | Knee, swing: damp the flick | higher step rate | **Tried.** Step rate 4.2 -> 4.4 Hz but 5.84 m/s and nose up. |
| 6 | Wheel, any phase: more drive | loaded wheel is below its torque line | **Tried 29 Nov.** +0.02 to +0.05 m/s; wheel at its limit 81-100 % of the time and above 40 rad/s 19-28 %. Breaks two rules. Dead. |
| 7 | Hip: front wheel upright | front contact radius 84.0 mm against 85.8 at the rear = 0.065 m/s on the axle that brakes | **Untested.** Probe 1d. Hips further out cost speed; hips in must not narrow the track. |
| 8 | Front against rear timing | more same-side clearance, room for a longer stroke | **Untested.** Probe 1b. |
| 9 | Left against right wheels | the robot weaves: straight-course error is its largest sprint penalty | **Untested.** Probe 1c. |
| 10 | Rear calf rotated forward just before touchdown, thigh compensating | removes the rear tyre's forward slide and its braking impulse | **Untested.** Probe 1e (GPT's addition). |
| 11 | Stance legs extended differentially against roll | less energy into rolling the trunk | **Unmeasured.** Probe 1g, only if roll losses show up. |
| 12 | Body lower / earlier reach | less flight | **Tried.** The policy ignores the height command; reach lost 0.06 m/s. |
| 13 | Front legs shorter than rear | already in p1: it bought the speed back after the posture fix | **In the policy.** |

What the argument settled about Part A:
- Claude was wrong that the gait is proven stroke-limited (contact is 50 ms per cycle, not 28 to 38) and wrong that the
  wheel's average speed is fixed by weight alone (the motor is not on its torque line: 1.54 of 2.21 N m at the start of
  rear stance). That second error is what led to the wheel probe, which then failed on the rules.
- Claude was wrong about the calf: the rear knee moves only 0.06 rad in stance, so no gain follows from "more calf".
- GPT's reactive ideas need care: its knee damper already failed once.
- Neither side can state a speed ceiling. No measurement gives one.

---

## Part B. The papers: what is unused, and what is worth using

| Source | Unused part | Verdict (both agree) |
|---|---|---|
| arXiv 2609.13290 (companion of the team lead's paper) | imitate a reference gait early, relax it as speed rises | **Use first among the papers.** We own a reference: `hold_gait.py` held 6.45 m/s on the whole robot on 20 Nov, before the 40 rad/s cap and the 35 % rule. Stage 2 audits it under today's rules. |
| Cassie dash, arXiv 2508.03070 | sweep step rate and swing share deliberately | **Keep, both directions.** Only after a probe shows a timing change that adds speed at equal spacing. |
| Hound, arXiv 2312.17507 | penalty on the foot's VERTICAL speed just before touchdown | **Keep, conditional.** Our training has rim matching, not this. Use only if gentler landings at the same speed keep clearance and improve the push that follows. |
| the team lead's paper, arXiv 2609.13289 | next command drawn near the current body speed | **Keep, last.** The sprint is not command-limited; test separately and only after a run shows the sprint can move. |
| Hound | diagonal-pair bonus, weight ramp, carry-over starts | Deferred: p2 already has clean diagonal support (never 3 or 4 wheels down). |
| Bjelonic 2509.06342 | scale the power penalty down with speed | Deferred: the reward audit shows penalties do not outgrow the speed reward here. |
| Segas 2611.22231, DreamWaQ | balance load across motors | Deferred: spreads heat, adds no speed. |
| Margolis, STRIDE, Wang, spine gallop | curricula, impact reward, spine | No demonstrated gain for this robot. |

Reward audit that backs these verdicts (`collab/tools/s5_a.txt`): inside p2's own sprint the fastest third of the steps
earns 0.74 more reward per step than the slowest third, so the reward does not punish speed. GPT's caveat stands: that
is a correlation, not proof that training would move.

---

## Part C. Our own ideas, beyond the papers

1. Un-brake the thigh in swing (A4 #2).
2. Front-wheel camber (A4 #7).
3. Rear touchdown matching by calf rotation with thigh compensation (A4 #10).
4. Slightly deeper knee fold in swing (A4 #4).
5. Left-right wheel trim against weaving (A4 #9).
6. Rear-leg timing shift (A4 #8).
7. Roll damping by leg length (A4 #11).
8. Release the hold: every run since e6 pinned the sprint rows to the parent policy, so the sprint could not change
   whatever the reward wanted. This is the one training experiment (stage 4).

---

## The sequential plan

Every stage has a pass rule and a stop rule. Gates used throughout, all against p2:
mean peak of 12 seeds; closest wheel distance 283.6 mm (212.4 with 30 ms delay); wheel spacing 380 / 295 mm; tracks
374 / 362 mm; pitch within 2 deg; launch dip at most 4 deg on the worst seed; wheels at most 40 rad/s; requested
torque at 95 %+ of the limit at most 35 % per motor; no falls, no self-contact; obstacle group not below p2's.

**Stage 0. Done.** Physics-step audit, reward audit, wheel-drive probe (dead), body-height probes (no effect).

**Stage 1. Probes without training, one at a time, on p2.** Each acts only on straight sprint commands with the wheels
already spun up; otherwise p2 is untouched. Order agreed with GPT:

| Order | Probe | Rule |
|---|---|---|
| 1a | Thigh swing un-braking | when the knee is driving and the thigh is braking, move the thigh target up to 0.03 rad toward zero torque |
| 1b | Rear-leg timing | rear thigh and knee outputs = 80 % new + 20 % previous (about 5 ms of lag) |
| 1c | Wheel trim against weaving | slow the wheels on the side the trunk is yawing toward, by up to 0.5 rad/s |
| 1d | Front wheel upright | small front hip offset, track floor respected |
| 1e | Rear pre-touchdown calf rotation | +1 rad/s on the rear calf for 20 ms before landing, thigh compensating |
| 1f | Deeper knee fold in swing | 0.03 rad more, released before touchdown |
| 1g | Roll damping by leg length | only if the audit shows roll losses |

Pass: mean peak at least 6.08 with every gate above, then the three-seed obstacle group not below p2's.
A pass earns the right to train, nothing more. Each probe also gets the physics-step audit, so we see why it worked.

**Stage 2. Audit our own reference gait** (`hold_gait.py`) on the same evaluator under today's rules: speed, step
rate, flight, wheel top speed, motor duty, spacing. If it is legal and faster than p2, it is a second teacher.

**Stage 3. If anything passes stage 1 or 2: make it the teacher and copy it into p2.** Labels on the sprint rows,
every other row held to p2, a checkpoint every 10 updates, screens at 40 and 80, then the full gate on the exact
exported file. Promote only at 6.15 or more with every p2 gate.

**Stage 4. If nothing passes: one matched hold-release run.** Same seeds, same commands, same rewards in two arms.
Arm A releases only the eight thigh and knee outputs on flat, unloaded, straight sprint rows, with p2's spacing,
track and distance as floors. Arm B keeps the hold. Stop at update 80 unless a legal checkpoint beats its control and
reaches 6.10.

**Stage 5. Only after legal progress.** Add Hound's vertical touchdown term if the landing test passes; otherwise
step-rate shaping, and only if a measured timing change improved speed at equal spacing. Command scheduling is tested
separately and last. If neither qualifies, stop.

**Always:** the last four hours are kept for full gates. Because the network shares its weights across terrains,
training only on flat sprint rows does not guarantee obstacles are untouched: the battery, payload, turning and
obstacle cases are re-run on the exact exported file every time.

## Stage 1 results so far (29 Nov; `collab/tools/s1_dash.txt`, 12 paired seeds, pass rule 6.08)

| Probe | Peak, no delay / 30 ms | Closest wheel distance (mm) | Front / rear track (mm) | Verdict |
|---|---|---|---|---|
| none (p2) | 6.051 / 6.023 | 283.6 / 212.4 | 374 / 362 | reference |
| 1a thigh un-braking 10 % | 6.046 / 6.021 | 284.9 / 209.1 | 374 / 362 | no gain; thigh time at limit 3.3 -> 2.5 % |
| 1a thigh un-braking 20 % | 6.044 / 6.020 | 283.9 / 207.0 | 374 / 362 | no gain |
| 1b rear-leg lag 20 % | 5.935 / 5.959 | 275.2 / 203.0 | 377 / 363 | slower, wheels closer |
| 1b rear-leg lag 40 % | 5.833 / 5.901 | 277.0 / 182.8 | 377 / 364 | slower, wheels closer |
| 1c wheel trim against weaving | 6.050 / 6.019 | 284.3 / 209.0 | 374 / 362 | no change |
| 1d front hips in 0.02 rad | 6.056 / 6.064 | 284.7 / 189.1 | 352 / 355 | +0.005 only, and the track floor is broken |
| 1d front hips out 0.02 rad | 6.036 / 5.957 | 287.2 / 207.5 | 396 / 370 | slower |

None of these reaches 6.08. The wrapper was checked to leave p2 bit-identical outside the straight sprint.

**Second half of stage 1** (`s1b_dash.txt`, `s1c_dash.txt`): 1e, the rear calf rotation before touchdown, did nothing
(6.055 / 6.058). **1f, folding the knee deeper while the thigh swings forward, is the first real lever:**

| Knee fold in swing | Peak, no delay / 30 ms | Closest wheel distance (mm) | Pitch (deg) | Spacing median / worst 5 % (mm) | Time at limit: wheel / knee / thigh |
|---|---|---|---|---|---|
| none (p2) | 6.051 / 6.023 | 283.6 / 212.4 | -1.8 | 380 / 295 | 17.8 / 26.3 / 3.3 % |
| all legs 0.03 rad | 6.080 / 6.094 | 281.8 / 207.5 | -2.1 | 381 / 293 | 18.4 / 26.8 / 7.1 |
| all legs 0.06 | 6.100 / 6.150 | 280.4 / 207.5 | -2.2 | 410 / 305 | 21.1 / 25.1 / 10.6 |
| all legs 0.09 | 6.121 / 6.201 | 276.9 / 208.0 | -2.4 | 375 / 295 | 15.3 / 24.3 / 9.3 |
| all legs 0.12 | 6.129 / 6.253 | 277.2 / 207.7 | -2.3 | 383 / 293 | 21.4 / 27.9 / 14.6 |
| front legs only 0.06 | 6.046 / 6.032 | 282.9 / 212.4 | -1.8 | 382 / 294 | 16.9 / 25.8 / 3.8 |
| front legs only 0.12 | 6.051 / 6.026 | 283.7 / 212.4 | -1.7 | 387 / 323 | 18.2 / 27.2 / 4.7 |
| rear legs only 0.06 | 6.116 / 6.149 | 280.1 / 207.5 | -2.3 | 379 / 292 | 18.8 / 26.6 / 8.9 |
| **rear legs only 0.12** | **6.174 / 6.266** | 278.5 / 207.7 | -2.5 | 380 / 294 | 20.6 / 29.2 / 15.0 |

- The whole gain is in the REAR legs; folding the front knees adds nothing (but it widens the worst-case spacing and
  leaves the wheel distance alone).
- Rear 0.12 rad reaches 6.174 m/s with no delay and 6.266 with delay, above the 6.15 promotion line, with no falls or
  contacts, wheels under 40 rad/s and every motor inside the 35 % rule.
- It is NOT a pass yet: closest wheel distance 278.5 mm against the 283.6 floor (212.4 -> 207.7 with delay), and the
  nose is 2.5 deg up against the 2 deg limit.
- Next, still without training: tune a teacher around the rear fold that wins back those 5 mm and 0.5 deg (the
  posture trims that made p1 and p2), then the obstacle group, then stage 3.

**Teacher search around the rear fold** (no training; `t1_dash.txt`, `t2_dash.txt`, `t3_dash.txt`). Why the fold
works (`s3_kf.txt`): the rear leg sweeps faster in stance (2.33 -> 2.63 m/s) over a slightly longer stroke (88 -> 97
mm) at the same 4.2 Hz, and the rear knee leans less on high-speed braking (6.1 -> 3.1 % of the time).

| Teacher (all on the sprint only) | Peak, no delay / 30 ms | Wheel distance (mm) | Pitch | Launch dip | Legal? |
|---|---|---|---|---|---|
| p2 | 6.051 / 6.023 | 283.6 / 212.4 | -1.8 | 3.1 | reference |
| rear fold 0.12 | 6.174 / 6.266 | 278.5 / 207.7 | -2.5 | 3.1 | no: distance, pitch |
| + rear thigh back 0.02 | 6.226 / 6.225 | 282.3 / 210.8 | -3.4 | 3.0 | no: pitch |
| + pitch feedback | 6.112 / 6.189 | 267.6 / 207.5 | -1.3 | 3.0 | no: distance |
| + front thigh forward 0.01 | 6.130 / 6.246 | 286.9 / 211.2 | -2.6 | 3.1 | no: pitch, delayed distance |
| + front knee folded 0.02 | 6.156 / 6.244 | 285.8 / 211.7 | -2.2 | 3.3 | no, by 0.7 mm and 0.2 deg |
| + front thigh 0.01 forward, front knee 0.03 | 6.101 / 6.220 | 294.5 / 216.4 | -2.0 | 3.4 | **yes** |
| + front knee 0.04 | 6.094 / 6.206 | 291.7 / 215.4 | -1.7 | 3.6 | **yes** |
| + front knee 0.04, rear thigh back 0.005 | 6.111 / 6.204 | 293.0 / 214.7 | -2.0 | 3.5 | **yes** |
| rear fold 0.15 + front knee 0.04 | 6.109 / 6.258 | 292.1 / 214.8 | -2.0 | 3.6 | **yes** |
| rear fold 0.18 + front knee 0.04 | 6.035 / 6.292 | 288.0 / 211.9 | -2.2 | 3.6 | no |

All legal rows also keep spacing, tracks, the 40 rad/s cap and the 35 % rule, with no falls or contacts.
Shortening the front legs buys back wheel distance and pitch for about 0.07 m/s. The legal ceiling of this family
at no delay is about 6.11 (possibly 6.13-6.14 on a finer grid): above the 6.08 bar that earns training, below the
6.15 bar we set for replacing the shipped policy. With 30 ms delay the same teachers give 6.20 to 6.26.

**Fine grid** (`t4_dash.txt`): the best point is rear fold 0.12 with the front knee folded 0.025 rad:
**6.154 / 6.244 m/s**, wheel distance 288.7 / 214.1 mm (both above the floors), launch dip 3.4 deg, spacing 394 / 305,
tracks 383 / 372, wheels 39.6 rad/s, time at limit 21.1 / 28.2 / 13.0 %. Its one miss is pitch -2.1 deg against the
2.0 limit. Neighbours: front knee 0.03 gives 6.128 but a delayed distance of 206.1; front knee 0.03 with the rear
thigh back 0.005 gives 6.155 with pitch -2.2. The delayed distance jumps between 206 and 216 mm for near-identical
teachers, so that number is noisy at 12 seeds.

**Obstacle group, three seeds** (`egj_t.txt`; p2 scores 18 / 17 / 18 = 53 of 54):

| Teacher | Obstacles |
|---|---|
| rear 0.12 + front thigh 0.01 + front knee 0.03 | 17 / 17 / 15 = 49 |
| rear 0.12 + front knee 0.04 | 18 / 17 / 14 = 49 |
| rear 0.15 + front knee 0.04 | 18 / 15 / 15 = 48 |
| rear 0.12 + front knee 0.02 | 18 / 16 / 17 = 51 |

Every teacher loses 2 to 5 obstacle cases (10 cm blocks, mixed, 10 cm step). The wrapper switches on by command and
wheel speed and cannot see the terrain, so it also folds the legs on obstacle courses run at the top command. This
is the same thing that happened with the e-series trims, and the cure used for e6 is in the trainer already: the
teacher's labels are applied only on flat tiles with no payload, and rough or loaded rows stay held to p2. So the
teacher is a flat-sprint teacher only; the wrapper itself must never be shipped.

the team lead, 29 Nov: a pitch of 2.1 deg is acceptable (p2 itself is at about 2), so the 6.154 teacher passes every dash
gate. Still open in stage 1: 1g (roll damping, only if roll losses show).

## Stage 2 result: the hand-built gait is NOT a usable teacher (29 Nov)

`analysis/speed_limit/hold_audit.py` (wraps `hold_gait.py`, logs every physics step), output
`collab/tools/hold_audit.txt`. 12 s runs, no retuning.

| | "Robust" gait (`hold_c_mid`) | "Nominal" gait (`hold_c`) | Today's rule |
|---|---|---|---|
| On the motor model it was tuned on: speed held | 6.45 m/s | 6.81 m/s | - |
| Thigh: time with requested torque at 95 %+ of today's limit | 60 % on all four | 62-69 % | 35 % |
| Knee: same | 40-44 % | 48 % | 35 % |
| Closest same-side wheel distance | 237 mm | 263 mm | 283.6 mm |
| Wheel top speed | 44.4 rad/s (above 40 for 0.2 % of the time) | 47.3 rad/s (0.4-1.0 %) | 40 rad/s |
| On today's measured motor curve | **falls at 2.1 s**, self-contact from 0.13 s | **falls at 1.4 s** | - |

It was tuned open-loop on the old linear motor model (40 N m at hip and thigh, 80 at the knee, no-load 19.0 / 9.5
rad/s). On the judge's measured curve the same joint targets produce a different motion and the gait falls within
two seconds. So its 6.45 and 6.81 m/s do not exist under today's rules as it stands, and it cannot supply labels.

**Correction (29 Nov): the thigh point.** I first wrote that today's curve has no torque where this gait runs its
thigh. That was wrong, the other way round: at 17 rad/s the old linear model gives 40 x (1 - 17 / 19.03) = 4.3 N m,
while the measured curve gives 53.34 - 0.9759 x 17 - 0.04997 x 17^2 = 22.3 N m. Today's legs are several times
STRONGER at speed. The hand-built gait uses the thigh up to 17 rad/s and the knee only up to 10 rad/s at a 5 Hz step
rate; p2 uses the thigh up to 9.5 and the knee up to 14.2 at 4.2 Hz. So the under-used thigh range is real and legal
on today's curve (about 27 N m at 15 rad/s, over 400 W, against the roughly 185 W peak p2 takes from a thigh), and the
hand-built gait shows a faster trot built on it. It is not in the plan yet as its own line: see the thigh track
below.

**Teacher for stage 3: the rear-fold teacher at 6.154 m/s** (rear knee 0.12 rad, front knee 0.025 rad).

## Stage 3 plan: copy the teacher into p2, flat and straight only (agreed with GPT, `collab/181_codex_reply.md`)

Not started. It is training and waits for the team lead's go.

| Clause | Text | GPT |
|---|---|---|
| T1 | Start and anchor = p2 @2160. Teacher = p2 with `kff=0,gate=5:6,wg=30:36,kfr=0.12,fc=-0.025`. Teacher targets on all 16 outputs, weight 1, blended in over 30 updates, **only on rows that are straight (no side or yaw command), on a flat tile, with no payload, and commanded above 5 m/s**. LR 2e-5, 10 warm-up + 100 updates, a checkpoint every 10. | rewrote: I had not excluded turns, where the teacher's front-knee offset is active while the fold is not |
| T2 | Everywhere else in the high-command band (rough ground, payload, turns) the target is p2 itself at weight 1. | signed |
| T3 | Screens at updates 40 / 60 / 80 / 100 on paired seeds: 12-seed dash, motor use and wheel speed at the physics rate at both delays, obstacle group on three seeds; teacher error tracked on the rows where the rear fold acts. Stop at 80 if no checkpoint is legal at 6.10 with obstacles at 52 of 54 or better. | signed |
| T4 | Full gate on the exact exported file: every p2 gate, pitch limit 2.1 deg. Replace `all_obj` only at 6.15 or more; a legal 6.08-6.15 is reported and the team lead decides. Flipped-braking numbers reported, not gated. | signed |

Code change needed (GPT read the trainer and gave the lines): the copy code of p1 / p2 / p3 put teacher targets on
every terrain. Five lines in `patch_objd2_alg.txt` restrict them with the flat-unloaded mask the environment already
records for the e-series (`XT_D2_E_FLAT=1`) plus the straight-row test, and one assert makes the run stop if the mask
is missing. A smoke test comes before the launch.

What this run tests, in GPT's words: whether the student can keep p2's obstacle behaviour although one network
serves every terrain. The wrappers themselves score 48-51 of 54 on obstacles against p2's 53.

**Odds (GPT): 35 % for a fully gated checkpoint at 6.10 or more, 10 % at 6.15 or more.** The teacher clears the
delayed wheel distance by only 1.7 mm and the 6.15 line by 0.004 m/s, so a student that copies it imperfectly lands
below both.

## The thigh track (the team lead's point; no training; runs beside stage 3)

The measured curve gives the thigh 22 N m at 17 rad/s and 27.5 N m at 15 rad/s (about 380 to 410 W), in stance or in
swing, whenever it drives. p2 takes about 190 W at peak from a rear thigh and never goes above 9.5 rad/s.
GPT's caveat: at the start of stance p2's rear thigh already supplies 33 N m, so turning it faster there needs the
leg unloaded or a different leverage; where the hand-built gait reaches 17 rad/s (stance or swing) is not logged yet.

1. **x2 first: wrapper probe on p2** that moves swing work from the knee to the thigh on the rear legs: while the
   thigh swings forward faster than 2 rad/s, the wheel is spinning up and the knee is putting in more than 10 W, the
   thigh target moves up to 0.03 rad further and the knee target is eased in proportion. 12 paired seeds plus the
   physics-step audit of swing work, landing and wheel distances.
2. **Log the hand-built gait's thigh power against wheel load**, to see where its 17 rad/s is spent.
3. **x1: one optimisation run of the hand-built gait on today's motor curve**, tuning the trajectory and the
   feedback together, ranked on feasibility before speed: start from rest, delay, contacts, wheel cap, motor rule,
   wheel distance. CPU only.
4. Only if x1 gives a legal gait faster than the stage 3 teacher: make it a teacher by the phase-synced copying used
   for the stepping turn. That is a second training run.

## Stage 3 result: run s3a does not pass (29 Nov)

Trained on the ub cluster (Slurm job 10519, 1 GPU, 4096 envs, 110 updates, 6.7 s per update against 5.8 s on
Mars: the simulator loop is held by one CPU core there). All screens on Mars. Teacher labels covered 18 % of the
rows; below its gate the teacher equalled p2 exactly.

| checkpoint (actor updates) | peak 0 / 30 ms | wheel distance 0 / 30 ms | dip, pitch | obstacles of 54 |
|---|---|---|---|---|
| p2 @2160 (parent) | 6.051 / 6.023 | 283.6 / 212.4 | 3.1, -1.8 | 53 |
| teacher b4 (wrapper) | 6.154 / 6.244 | 288.7 / 214.1 | 3.4, -2.1 | not run (siblings 48 to 51) |
| 2180 (10) | 6.074 / 6.080 | 286.8 / 203.8 | 3.2, -2.0 | |
| 2190 (20) | 6.063 / 6.125 | 287.1 / 199.2 | 3.2, -2.2 | |
| 2200 (30) | 6.096 / 6.209 | 290.0 / 210.6 | 3.3, -2.4 | |
| 2210 (40) | 6.105 / 6.215 | 290.4 / 208.4 | 3.3, -2.2 | 44 |
| 2220 (50) | 6.112 / 6.192 | 290.0 / 198.2 | 3.3, -2.2 | |
| 2230 (60) | 6.103 / 6.196 | 292.8 / 202.2 | 3.3, -2.3 | 50 |
| 2250 (80) | 6.104 / 6.194 | 293.3 / 207.5 | 3.3, -2.2 | 44 |
| 2269 (100, final) | 6.094 / 6.176 | 293.8 / 204.4 | 3.3, -2.2 | 51 |

No falls or self-contacts on the dash; wheels 39.5 to 39.9 rad/s; time at the limit 18 to 21 / 25 to 30 / 7 to 14 %
(wheel / knee / thigh). Every checkpoint misses the 30 ms wheel distance (floor 212.4) and, from update 20, the
pitch limit of 2.1; the speed stalls near 6.10 from update 30.

The three obstacle losses of 2269 are all 10 cm blocks (one self-collision, falls at 57.7 m and 99.2 m); p2 loses one
10 cm blocks run (leaves the track). The same case on 12 noise seeds at top command (`tools/s4_blk_s3a.txt`,
`s4_blk_p2b.txt`): 2269 has a robot-robot contact in 3 of 12 runs, each time front-left wheel against rear-left
wheel, smallest same-side axle distance 147 mm; p2 has 0 of 12 and 178 mm.

p2 stays. GPT (`collab/183_codex_reply.md`): stop the plain copy; before any second run, replay the failed block
cases with a teacher whose offsets fade out when the trunk is being shaken (largest |roll rate| + |pitch rate| over
the six stored frames against the 99th percentile on flat sprints), and go on only if that gate closes before the
first clearance loss. Its odds: 20 % for such a teacher at 6.12 with 52 of 54 obstacles, 5 % for a student that
passes everything at 6.15.

## Shake-gated teacher: tested, not worth a second run (29 Nov, no training)

Wrapper key `qg` = L in rad/s: the whole correction fades out when the largest |roll rate| + |pitch rate| over the
six stored frames goes from L to 1.25 L (`tools/qg_dash.txt`, `s4_blk_qg.txt`, `s4_blk_qg2.txt`, `egj_qg.txt`).

| | peak 0 / 30 ms | wheel distance 0 / 30 ms | blocks: runs with a wheel-wheel contact, of 36 | obstacles of 54 |
|---|---|---|---|---|
| p2 @2160 | 6.051 / 6.023 | 283.6 / 212.4 | 1 | 53 |
| teacher b4, no gate | 6.154 / 6.244 | 288.7 / 214.1 | 6 | 52 |
| gate L = 4 | 6.154 / 6.244 | 288.7 / 214.1 | 2 | 50 |
| gate L = 3 | 6.161 / 6.239 | 287.8 / 216.0 | 1 of 12 | not run |
| gate L = 2.5 | 6.139 / 6.229 | 285.6 / 213.1 | 1 | 51 |
| gate L = 2 | 6.101 / 6.225 | 280.7 / 210.7 | 1 of 12 | not run |
| gate L = 1.5 | 6.069 / 6.210 | 282.6 / 211.2 | 3 of 12 | not run |

The gate leaves the flat sprint alone from L = 3 and cuts the wheel-wheel contacts on 10 cm blocks from 6 to 1 or 2
of 36, about p2's rate. It does not bring the obstacle score back: the losses become falls. And it cannot touch the
two gates the student failed on the flat (delayed wheel distance and pitch). No second run.

## Reversal: s3a @2240 passes the p2 gate (29 Nov, the team lead: "look to solve the failures, we need speed")

Two of the three "failures" above did not survive a fair measurement.

1. **The 30 ms wheel-distance floor of 212.4 mm was p2's worst of 12 seeds.** On 36 seeds p2 itself goes to 197.5 mm
   (0 ms: 283.2). Any worst-seed gate needs 36 seeds on both sides.
2. **Obstacles for every s3a checkpoint** (3 seeds, of 54; p2 53): 2180 to 2269 = 48, 50, 40, 44, 47, 50, **53**, 44,
   47, 51. Neighbouring checkpoints differ by up to 13 runs, so one checkpoint's score says little about the next.

| | p2 @2160 | s3a @2240 |
|---|---|---|
| peak, 36 seeds, 0 / 30 ms | 6.049 / 6.025 | 6.097 / 6.170 |
| wheel distance, worst of 36, 0 / 30 ms | 283.2 / 197.5 | 290.5 / 202.7 |
| obstacle group, six seeds | 105 of 108 | 104 of 108 |
| 10 cm blocks, 12 seeds: contacts / smallest distance | 0 / 178 mm | 0 / 178 mm |
| judges' battery, three seeds | 87 / 86 / 87 | 86 / 87 / 87 |
| smallest obstacle wheel distance (54 runs) | 180.9 | 180.1 |
| pitch / launch dip at command 7 | -1.8 / 3.1 | -2.1 / 3.3 |
| turning at commands 1 / 2 / 4, braking 2 to 5.5 | reference | same within 0.02 m/s and 0.02 rad/s |
| time at the limit, wheel / knee / thigh | 17.8 / 26.3 / 3.3 % | 20.2 / 28.2 / 11.4 % |

Files: `tools/ps_n36a.txt`, `ps_n36p.txt`, `egj_s3b.txt`, `egj_c40.txt`, `s4_blk_c40.txt`, `s3g_gate.txt`,
`s3g_ym.txt`, `s3g_brake.txt`.

**Why the student stalled at 6.10** (`tools/ub_s3_series.txt`): the label error on the teacher rows is flat at 0.053
action units from update 40 (the teacher's correction is about 0.12), and the copy gradient is 0.4 to 0.7 of the PPO
gradient. More updates do not help; a stronger copy term should. Run **s3b** is prepared (`tools/ub_s3b.sh`: copy
weight 100 to 1000, copy-fraction logging) and waits for the team lead's go.

**Teachers on the obstacle group** (3 seeds, of 54): rear fold alone 52, b4 52, shake gates 50 to 51, fc -0.02 51,
fc -0.03 / -0.04 variants 45 to 49. The front-leg shortening costs obstacle cases; the rear fold does not.

**Nose-down without front shortening** (`tools/p5_dash.txt`, on the rear fold alone = 6.174 / 6.266, pitch -2.5,
distance 278.5 / 207.7): rear knee 0.02 rad straighter gives 6.188 / 6.202 at pitch -2.0 (distance 273.8 / 205.7);
0.04 rad gives 6.204 / 6.150 at pitch -1.6 (269.9 / 202.9); capped pitch feedback 6.161 / 6.221 at -1.9.

Round 2 and the obstacle group for the nose-down teachers (`tools/p6_dash.txt`, `egj_p6.txt`; 12 seeds, 3 obstacle
seeds; p2 = 6.049 / 6.025, 283.2 / 197.5 on 36 seeds, 53 of 54):

| teacher on p2 (all with the rear fold 0.12) | peak 0 / 30 ms | pitch | wheel distance 0 / 30 ms | obstacles of 54 |
|---|---|---|---|---|
| rc2: rear knee +0.02, front legs untouched | 6.188 / 6.202 | -2.0 | 273.8 / 205.7 | 53 |
| F: rear knee +0.02, front knee -0.0125 | 6.194 / 6.187 | -1.9 | 281.4 / 209.7 | 50 |
| A: rear knee +0.02, front thigh -0.01 | 6.142 / 6.188 | -2.0 | 282.3 / 206.5 | 51 |
| rear knee +0.03 | 6.197 / 6.167 | -1.8 | 275.7 / 208.2 | not run |
| rc4: rear knee +0.04 | 6.204 / 6.150 | -1.6 | 269.9 / 202.9 | 45 |

Every one has dip 3.2 to 3.5, wheels at most 39.9 rad/s, time at the limit at most 23 / 31 / 11 %, no falls.
Distilling one of them (copy weight 1000) waits for the team lead's go and his choice between rc2 and F.

**More samples for rc2 and F** (`tools/ps_n36r.txt`, `ps_n36f.txt`, `s4_blk_rc2.txt`, `s4_blk_f.txt`, `egj_p7.txt`;
36 dash seeds, six obstacle seeds, 12 seeds on 10 cm blocks):

| | peak 0 / 30 ms | pitch | wheel distance, lowest of 36, 0 / 30 ms | obstacles of 108 | 10 cm blocks: runs with a contact, lowest same-side distance |
|---|---|---|---|---|---|
| p2 @2160 | 6.049 / 6.025 | -1.8 | 283.2 / 197.5 | 105 | 0 of 12, 178 mm |
| rc2 | 6.183 / 6.200 | -2.0 | 273.8 / 187.0 | 104 | 0 of 12, 175 mm |
| F | 6.186 / 6.186 | -1.9 | 271.1 / 199.9 | 101 | 0 of 12, 180 mm |

Neither teacher meets the wheels-never-closer rule on the flat dash: rc2 is about 10 mm under p2 at both delays, F is
12 mm under with no delay (its 281.4 on 12 seeds was luck). 4 of F's 7 obstacle losses are self-collisions; rc2 has 1
self-collision, 2 falls and 1 left the track. The student has to be gated on 36 seeds against p2's 283.2 / 197.5.

## Run s3b: copy of teacher rc2, copy weight 1000 (29 Nov, the team lead: "Yes, train rc2")

Trained on the ub GPU (Slurm job 10522), 110 updates, no error. One change against s3a in the training (copy
weight 100 -> 1000) and the teacher (b4 -> rc2). 12-seed dash screen of every checkpoint (`tools/s3b_screen.txt`):

| checkpoint | peak 0 / 30 ms | wheel distance 0 / 30 ms | dip | pitch | time at limit wheel / knee / thigh % | wheel max |
|---|---|---|---|---|---|---|
| 2180 | 6.077 / 6.075 | 285.1 / 197.7 | 3.1 | -2.0 | 19.7 / 26.9 / 6.5 | 39.9 |
| 2190 | 6.097 / 6.117 | 280.7 / 194.5 | 3.2 | -2.1 | 17.2 / 26.6 / 9.4 | 39.8 |
| 2200 | 6.151 / 6.142 | 277.7 / 206.3 | 3.2 | -2.2 | 20.4 / 27.3 / 8.8 | 39.7 |
| 2210 | 6.157 / 6.150 | 281.5 / 195.1 | 3.2 | -2.2 | 18.3 / 26.9 / 14.5 | 39.7 |
| 2220 | 6.161 / 6.140 | 279.3 / 199.7 | 3.2 | -2.2 | 17.2 / 28.4 / 8.9 | 39.5 |
| 2230 | 6.177 / 6.147 | 281.5 / 197.6 | 3.2 | -2.2 | 18.1 / 26.7 / 11.6 | 39.8 |
| 2240 | 6.175 / 6.141 | 281.4 / 206.2 | 3.2 | -2.2 | 18.1 / 26.1 / 10.5 | 39.8 |
| 2250 | 6.168 / 6.148 | 278.1 / 197.5 | 3.2 | -2.2 | 17.2 / 28.4 / 9.0 | 39.5 |
| 2260 | 6.172 / 6.148 | 278.5 / 200.1 | 3.2 | -2.2 | 17.8 / 26.5 / 8.6 | 39.7 |
| 2269 | 6.178 / 6.148 | 280.5 / 194.7 | 3.2 | -2.2 | 22.2 / 28.5 / 9.2 | 39.6 |

No falls, no self-contacts. Against the gate: speed is there (teacher 6.183 / 6.200); pitch is 0.1 over the 2.1 limit;
the flat wheel distance on 12 seeds is 2 to 5 mm under p2's 36-seed 283.2.

Training log (`tools/s3b_copy.txt`): the copy fraction of the rear-knee correction on the teacher rows went 0.42 ->
0.59 and stayed (s3a: about half); label error on teacher rows 0.049 (s3a 0.053); drift on the rows held to p2 0.007
(s3a 0.024); copy gradient 7 to 15 times the PPO gradient (s3a 0.4 to 0.7). Teacher rows are 0.18 of all rows and the
whole band above 5 m/s is 0.30, so 60 % of the band says "teacher" and 40 % (rough tile, payload, turning) says "p2".
The actor does not observe "flat, unloaded"; 0.59 against that 0.60 row share is my reading of the plateau (not
confirmed by a separate measurement; the patch now logs the same fraction on the non-teacher rows, `s3_copy_rear_knee_off`,
and has `XT_D2_S3_ALL=1` = teacher on every straight row of the band, for a run s3c if one is wanted). The speed came
through anyway, so the plateau is not what limits the peak.

**Obstacle group x 3 seeds, of 54** (`egj_r3b.txt`; p2 53): 2180 51, 2190 54, 2200 50, 2210 51, 2220 49, 2230 49,
2240 48, 2250 47, 2260 52, 2269 47. Losses are mostly front-rear wheel contacts on 10 cm blocks / steps / mixed and
come in clusters (one noise seed loses all three runs on one terrain).

**36 seeds and six obstacle seeds** (`ps_n36b*.txt`, `egj_r3c.txt`):

| | peak 0 / 30 ms | wheel distance lowest of 36 | pitch | obstacles of 108 |
|---|---|---|---|---|
| p2 @2160 | 6.049 / 6.025 | 283.2 / 197.5 | -1.8 | 105 |
| s3a @2240 | 6.097 / 6.170 | 290.5 / 202.7 | -2.1 | 104 |
| s3b @2190 | 6.100 / 6.117 | 280.7 / 194.5 | -2.1 | 104 |
| s3b @2210 | (12 seeds 6.157 / 6.150) | | -2.2 | 98 |
| s3b @2230 | 6.166 / 6.147 | 276.7 / 197.6 | -2.2 | (49 of 54) |
| s3b @2240 | 6.166 / 6.144 | 277.9 / 181.3 | -2.2 | (48 of 54) |
| **s3b @2260** | **6.165 / 6.146** | 277.9 / 194.9 | -2.2 | **103** |

**Weight combinations, no training** (`tools/mars_soup.py`, `chain37.sh`, `s3t_screen.txt`, `egj_s3t.txt`; 12 seeds,
3 obstacle seeds). A blend of the weights acts like the same blend of the outputs (rms 0.0004 to 0.004 against 0.04
between the models), so these fine-tunes of p2 are in one linear region.

| blend (package `pkg_s3t_<n>_c70`) | peak 0 / 30 ms | wheel distance | pitch | wheel max | obstacles of 54 |
|---|---|---|---|---|---|
| 1 = 0.5 s3b_2260 + 0.5 s3a_2240 | 6.129 / 6.147 | 287.2 / 204.1 | -2.2 | 39.7 | 52 |
| 2 = s3b_2260 + 0.5 (s3a_2240 - p2) | 6.119 / 6.218 | 283.9 / 203.3 | -2.4 | 40.2 | 50 |
| 3 = s3b_2260 + (s3a_2240 - p2) | 5.959 / 6.302 | 290.7 / 207.0 | -2.8 | 40.4 | 51 |
| 4 = mean of s3b 2190 2210 2260 | 6.144 / 6.144 | 279.6 / 195.3 | -2.2 | 39.7 | 49 |
| 5 = mean of s3b 2200 .. 2269 | 6.173 / 6.146 | 281.1 / 198.2 | -2.2 | 39.6 | 51 |
| 6 = 0.5 s3b_2190 + 0.5 s3b_2260 | 6.127 / 6.133 | 274.0 / 205.3 | -2.2 | 39.8 | 51 |
| 7 = 0.75 s3b_2260 + 0.25 s3a_2240 | 6.147 / 6.141 | 277.7 / 200.8 | -2.2 | 39.6 | 50 |

Blend 1 has the wheel distance back; nothing in this family goes under pitch -2.2.

**Teacher for a run s3c** (`p8_dash.txt`, 12 seeds, on p2 with the rear fold 0.12; `p9_dash.txt` / `p10_dash.txt` =
offsets on top of blend 1 / s3b @2260):

| teacher | peak 0 / 30 ms | wheel distance | dip | pitch | time at limit % | wheel max |
|---|---|---|---|---|---|---|
| b4 = front knee -0.025 (s3a's teacher) | 6.154 / 6.244 | 288.7 / 214.1 | 3.4 | -2.1 | 21.1 / 28.2 / 13.0 | 39.6 |
| **b = b4 + rear knee +0.01** (`pkg_ps_tb5`) | **6.155 / 6.205** | **284.0 / 209.9** | 3.5 | **-1.9** | 22.3 / 30.2 / 10.1 | 39.6 |
| b4 + rear knee +0.02 | 6.150 / 6.173 | 277.3 / 209.5 | 3.6 | -1.6 | 23.3 / 29.1 / 9.8 | 39.8 |
| front knee -0.02 + rear knee +0.02 | 6.161 / 6.169 | 282.1 / 199.1 | 3.5 | -1.7 | 22.0 / 29.2 / 9.6 | 39.7 |
| b4 + rear knee +0.03 | 6.135 / 6.132 | 283.1 / 211.8 | 3.8 | -1.4 | 20.4 / 27.8 / 8.8 | 39.8 |
| blend 1 + rear knee +0.01 (wrapper) | 6.122 / 6.115 | 284.2 / 208.6 | 3.3 | -1.9 | 19.3 / 26.7 / 10.2 | 39.8 |
| s3b @2260 + rear knee +0.01 (wrapper) | 6.158 / 6.106 | 279.6 / 202.1 | 3.3 | -1.9 | 19.0 / 25.8 / 10.8 | 39.9 |

Transfer seen so far, student against its teacher: speed at no delay about equal, speed at 30 ms 0.05 to 0.07 lower,
pitch 0 to 0.2 deg more nose-up, wheel distance 2 to 4 mm wider. Teacher b is the proposal for s3c (recipe = s3b, only
the teacher changes). Teacher b on 36 seeds (`chain40.sh`): 6.152 / 6.206, wheel distance 283.0 / 192.9 (p2 283.2 /
197.5), obstacles x 3 seeds 51 of 54. Blocks forensics and the bracket (rear knee +0.005 / +0.015) were still running
when this was written, then the full gates of s3b @2260 and blend 1 (`chain39.sh`). Needs the team lead's go.

Later the same afternoon: teacher b on 10 cm blocks 0 of 12 contacts, 182 mm (p2 178); bracket rear knee +0.005 =
6.151 / 6.216, 287.6 / 216.7, pitch -2.0; +0.015 = 6.153 / 6.194, 285.3 / 201.8, pitch -1.7. s3b @2260 on blocks:
1 of 12 runs with a contact, 168 mm. Blend 1 on 36 seeds: 6.132 / 6.150, distance 281.3 / 186.2, obstacles six seeds
102 of 108, blocks 0 of 12, 173 mm. The gates of chain39 were stopped to give Mars to s3c (the battery part of the
s3b @2260 gate ran on Mars in tmux `claude_d12`; not fetched).

## Run s3c: s3b recipe, teacher b (29 Nov, the team lead: "Yes, train s3c"; ub job 10526)

12-seed dash screen (`tools/s3c_screen.txt`):

| checkpoint | peak 0 / 30 ms | wheel distance 0 / 30 ms | dip | pitch | time at limit wheel / knee / thigh % | wheel max |
|---|---|---|---|---|---|---|
| 2180 | 6.062 / 6.060 | 283.8 / 196.1 | 3.1 | -1.9 | 17.7 / 26.5 / 6.6 | 39.9 |
| 2190 | 6.072 / 6.106 | 285.9 / 202.9 | 3.2 | -2.0 | 17.4 / 25.7 / 8.7 | 39.8 |
| 2200 | 6.099 / 6.140 | 288.2 / 207.6 | 3.2 | -2.0 | 20.0 / 27.9 / 10.8 | 39.8 |
| 2210 | 6.109 / 6.145 | 286.4 / 209.2 | 3.3 | -1.9 | 22.6 / 27.9 / 11.1 | 39.8 |
| 2220 | 6.101 / 6.138 | 289.0 / 198.3 | 3.3 | -2.0 | 15.8 / 28.2 / 10.7 | 39.7 |
| 2230 | 6.111 / 6.133 | 287.0 / 205.3 | 3.2 | -2.0 | 21.0 / 27.0 / 10.9 | 39.8 |
| 2240 | 6.110 / 6.146 | 286.5 / 206.1 | 3.3 | -1.9 | 21.4 / 28.0 / 11.2 | 40.0 |
| 2250 | 6.109 / 6.151 | 288.6 / 185.5 | 3.3 | -1.9 | 17.6 / 27.9 / 11.2 | 39.7 |
| 2260 | 6.111 / 6.143 | 288.7 / 199.2 | 3.3 | -1.9 | 23.1 / 28.3 / 11.5 | 39.8 |
| 2269 | 6.112 / 6.142 | 290.3 / 204.3 | 3.3 | -1.9 | 21.6 / 28.1 / 11.3 | 39.8 |

Posture and wheel distance are inside every limit; the speed is 0.04 under the teacher at no delay (6.152) and 0.06
under it at 30 ms (6.206), and 0.055 under s3b @2260 at no delay.

**Obstacle group x 3 seeds, of 54** (`egj_s3c.txt`): 2180 50, 2190 52, 2200 51, 2210 47, 2220 47, 2230 47, 2240 51,
2250 51, 2260 52, 2269 50. **s3c @2260 on the larger sample** (`ps_n36c60.txt`, `egj_s3d.txt`, `s4_blk_c60.txt`):
36 seeds 6.110 / 6.144, wheel distance 288.7 / 195.4, pitch -1.9; obstacles six seeds 104 of 108; 10 cm blocks 2 of
12 runs with a contact (front-right wheel on rear-right wheel at 2.6 and 3.1 m/s), 156 mm (p2 0 of 12, 178 mm).

**Blends s3c x s3b** (`chain42.sh`, packages `pkg_s3v_<n>_c70`, `s3v_screen.txt`, `egj_s3v.txt`; 12 seeds, 3 obstacle
seeds):

| blend | peak 0 / 30 ms | wheel distance | pitch | wheel max | obstacles of 54 |
|---|---|---|---|---|---|
| 1 = 0.5 s3c_2260 + 0.5 s3b_2260 | 6.129 / 6.144 | 286.6 / 207.0 | -2.0 | 39.8 | 42 |
| 2 = 0.67 s3c_2260 + 0.33 s3b_2260 | 6.124 / 6.144 | 285.8 / 205.1 | -2.0 | 39.9 | 50 |
| 3 = 0.33 s3c_2260 + 0.67 s3b_2260 | 6.143 / 6.140 | 279.5 / 200.3 | -2.1 | 40.2 | 53 |
| 4 = mean of s3c 2240 2250 2260 2269 | 6.108 / 6.140 | 289.4 / 210.2 | -1.9 | 39.7 | 50 |
| 5 = mean s3c 2240..2269 + mean s3b 2230..2269 | 6.134 / 6.144 | 283.0 / 203.9 | -2.0 | 39.7 | 49 |

Blend 1 lost the 10 cm step (front-rear wheel contact) in two of three noise seeds; the three step cases of one seed
always fail together, so that is one event counted three times. Scores of 42 and 53 for neighbouring blends of one
linear family mean a 54-run obstacle score cannot rank these models: all of them are near the same edge on the 10 cm
step and blocks.

**Flipped braking screen** (`chain43.sh`, `XT_LEG_BRAKE=mirror`; 36 seeds; obstacles x 3 seeds): s3c @2260 dash
6.157 / 6.124, wheel distance 287.2 / 141.7, self-collisions 0 / 11 of 36, obstacles 26 of 54; s3b @2260 dash 6.218 /
6.099, 274.5 / 152.9, 0 / 15 of 36, obstacles 29 of 54; p2 the same day 29 of 54 (28 Nov dash: 6.146 / 6.005, 16 of
36). The flipped law costs every model about half its obstacle runs; the speed models are not worse than p2 under it.

**Battery of s3b @2260** (`night_d12_s3b_2260.txt`): 87 / 85 / 86 (p2 87 / 86 / 87), obstacle wheel distance min
176.0 (p2 180.9), 5th lowest 192.3; posture at commands 3 / 5 / 7 clean (`p1_s3b_2260.txt`).

## Run s3d: start s3b @2260, hold target p2, teacher c (29 Nov evening, the team lead: "Yes, train s3d"; ub job 10527)

the team lead: "i need speed ... this phase has so many high speed checkpoints, instead of rejecting why dont we improve on
them". Probes first (`p12_dash.txt` on p2, `p13_dash.txt` on s3b @2260; 12 seeds):

| teacher on p2 (rear fold 0.12 +) | peak 0 / 30 ms | wheel distance | pitch | wheel max |
|---|---|---|---|---|
| **c = rt +0.01, rc +0.02, fc -0.025** (`pkg_ps_tc7`) | **6.186 / 6.158** | 288.2 / 213.3 | -2.0 | 39.6 |
| rt +0.02, rc +0.03, fc -0.025 | 6.205 / 6.109 | 284.5 / 214.0 | -2.2 | 39.8 |
| rt +0.02, rc +0.04, fc -0.025 | 6.200 / 6.088 | 281.3 / 216.8 | -2.0 | 39.8 |
| rt +0.01, rc +0.03, fc -0.025 | 6.171 / 6.138 | 281.2 / 213.6 | -1.8 | 39.9 |
| rt +0.015, rc +0.03, fc -0.03 | 6.176 / 6.111 | 284.6 / 210.9 | -1.9 | 39.9 |

(rt = rear thigh back, rc = rear knee straighter, fc = front knee shorter.) On top of s3b @2260: fc -0.0125 alone
6.136 / 6.127, 283.1 / 200.6, pitch -1.9; extra fold +0.04 with fc -0.02 6.144 / 6.204; extra fold +0.06 / +0.08
6.10 / 6.06 at no delay but 6.25 / 6.28 at 30 ms. More fold helps with delay and hurts without it; the rear thigh
sweep does the opposite.

Teacher c on 36 seeds: 6.183 / 6.162, wheel distance 281.1 / 194.4, obstacles x 3 seeds 45 of 54 (one seed loses the
three 10 cm step cases to a wheel contact), blocks 1 of 12.

s3d (110 updates from s3b @2260, label ramp 1): copy fractions rear thigh 0.87, front knee 0.87, rear knee 0.61
(unchanged from the start). Dash screen (`s3d_screen.txt`, 12 seeds), every checkpoint 2270 to 2369: peak 6.123 to
6.139 / 6.084 to 6.101, wheel distance 282.8 to 290.4 / 189.5 to 216.5, pitch -2.0 / -2.1, dip 3.2, wheels 39.8.
Best rows: 2270 6.139 / 6.101, 287.0 / 201.7, -2.0; 2310 6.135 / 6.099, 287.7 / 216.5, -2.1.

The run fixed the wheel distance and the pitch of the fast checkpoint and paid 0.03 m/s at no delay (0.05 with delay)
for it. Four runs now describe one line: 6.10 to 6.14 with every posture limit kept, 6.165 with the flat wheel
distance 5 mm under p2 and pitch -2.2.

s3d obstacles x 3 seeds (`egj_s3e.txt`, of 54): 2270 52, 2280 52, 2290 51, 2300 52, 2310 49, 2320 51, 2330 44,
2340 51, 2350 48, 2360 47, 2369 51. **s3d @2270** (6.139 / 6.101, 287.0 / 201.7, pitch -2.0, obstacles 52) is the
fastest fully clean model; packaged on the team lead's request as `runs/s3d_2270.zip` (deploy.yaml = all_obj's, jit md5 =
the screened file).

## The older fast checkpoints of this phase, re-screened with today's tools (29 Nov evening, no training)

Same evaluator, same 12-seed dash table (`old_dash.txt`, `old2_dash.txt`; packages in Mars `~/claude_stab/ckpt`):

| policy | peak 0 / 30 ms | wheel max | time at limit wheel / knee / thigh % | wheel distance | dip | pitch | tracks F / R | hips F / R | self-contacts 30 ms |
|---|---|---|---|---|---|---|---|---|---|
| p2 @2160 | 6.049 / 6.025 | 39.7 | 17.8 / 26.3 / 3.3 | 283.2 / 197.5 | 3.1 | -1.8 | 374 / 362 | -1.5 / -2.6 | 0 |
| **tqwa @750** (trained: clone + wheel cap) | **6.505 / 6.558** | 37.3 | 2.3 / 32.0 / 34.5 | 311.5 / 181.6 | 4.1 | +0.5 | 338 / 345 | -5.2 / -4.3 | 1 of 12 |
| tqwa @757 | 6.494 / 6.537 | 37.4 | 2.3 / 31.1 / 33.9 | 308.6 / 171.9 | 4.2 | +0.5 | 338 / 345 | -5.2 / -4.3 | 1 |
| tqf @769 | 6.453 / 6.527 | 34.2 | 0.0 / 33.0 / 32.8 | 304.7 / 179.2 | 4.2 | +0.4 | 334 / 338 | -5.5 / -4.9 | 1 |
| rtpd @960 | 6.516 / 6.341 | 38.0 | 4.5 / 33.4 / 36.2 | 319.6 / 165.8 | 4.6 | -2.1 | 347 / 357 | -4.3 / -3.4 | 4 |
| r3d0b @718 (raw clone) | 7.064 / 6.790 | 40.0 | 43.5 / 31.9 / 49.0 | 302.1 / 184.4 | 4.1 | -0.2 | 338 / 372 | -5.3 / -2.0 | 0 |
| clone @718 + wheel wrapper (`pkg_clone_w40`) | 6.526 / 6.631 | 37.3 | 12.3 / 31.9 / 34.2 | 302.1 / 185.5 | 4.1 | +0.1 | 335 / 346 | -5.4 / -4.2 | 0 |
| a1e @919 | 6.170 / 6.209 | 41.6 | 100 / 27.2 / 21.7 | 254.8 / 128.3 | 2.9 | -6.6 | 377 / 356 | -1.4 / -3.7 | 12 of 12 |
| b1d @1076 | 6.146 / 6.176 | 40.7 | 100 / 28.6 / 14.3 | 256.0 / 184.5 | 4.1 | -4.0 | 334 / 332 | -4.9 / -5.6 | 0 |

`pkg_clone_w40` on 36 seeds: 6.527 / 6.634, held 6.152 / 6.266, wheel distance 295.7 / 184.4, 36 / 36 finished, no
falls or contacts. Its posture at commands 3 / 5 / 7: dip 5.7 / 5.0 / 4.2, tracks 310 / 279 -> 335 / 345, hips 5 to 9
deg in; command 7 with 10 kg 4.60 m/s; 10 kg forward dip 9.6. Its battery: 76 / 70 / 78 of 93 (p2 87 / 86 / 87):
all four turning cases fail on every seed, random commands on two, obstacles 15 / 8 / 17 with self-contact in 3 / 7 /
1 cases, obstacle wheel distance min 161.6 (17 of 54 runs under 180).

Reading: the clone line was dropped on 26 Nov under the "never above 95 %" rule counted per policy step. Under the
rule as it stands (35 % of the time, counted at the physics rate) tqwa @750 is inside both motor rules at 6.505. The
0.4 m/s to p2 went in the leg-compliance runs that followed. What the clone line lacks is what p2 has: launch
posture, stance width, turning, obstacles.

Hand-over test (`tools/mars_mixwrap.py`, `chain50.sh`; no training): out = p2 + g (donor - p2) with g = command gate
5 -> 6, straight commands only, wheels spun up, optional trunk-shake fade-out; seven variants -> `mx_screen.txt`,
obstacles -> `egj_mx.txt`.

**Correction of the copy-plateau reading above.** s3c logged the copy fraction on the straight band rows that are NOT
teacher rows (`s3_copy_rear_knee_off`, 12 % of all rows): 0.18 to 0.24, against 0.65 on the teacher rows. So the
actor DOES tell flat / unloaded rows from rough / loaded ones, and the 0.59 = 0.60 match in s3b was a coincidence.
The front-knee offset is copied at 0.85 to 0.92; what stays incomplete is the rear-knee fold itself (error
concentrated at fast and mid thigh swing speed).

**Discord, 29 Nov 12:08-12:44 (organiser):** 100+ scenarios per team, leaderboard update in the evening, evaluations
daily; "torque speed curve will be used in the evaluation, for the braking you can just flip the motoring curve"; a
video of the policy across situations is wanted in the private thread. Every number in this file from s3a on is under
plateau braking (`XT_LEG_BRAKE=plateau`). the team lead's call the same afternoon: continue the speed work now, train on the
flipped braking curve last, on the final speed model (`plans/braking_tracking_fix_plan.md` section 7 has that design).

## Thigh track results (29 Nov)

1. **x2 is null.** GPT's knee-to-thigh power shift on the rear legs in swing, at 1 / 2 / 4 times its size on p2:
   6.051 / 6.050 / 6.050 (p2 6.051), with 30 ms 6.023 / 6.022 / 6.024; on top of b4 6.138 and 6.144 against 6.154
   (`tools/x2_dash.txt`).
2. **What the hand-built gait does with its thigh** (`tools/hold_power.txt`, 6.45 m/s on its own linear motor model):
   each wheel is on the ground 18.5 % of the time, so about 63 % of the stride is flight. On the ground the thigh
   makes 172 W at a mean 11.8 rad/s (top 14) with only 15 N m, the knee 150 W at 4.2 rad/s with 45 to 51 N m. The
   17 rad/s is reached in the air. Today's curve allows about 35 N m at 11.8 rad/s, so the operating point is legal;
   the gait around it is not (wheels 44 to 47 rad/s, falls on the measured curve, wheel distance 237 mm).
3. x1 (re-tuning that gait on today's curve) is deferred: hours of CPU for a different gait that would still need
   copying into a policy and passing the obstacle cases. GPT agrees.

## Odds

GPT: 15 % that this reaches 6.15 m/s inside every gate in one day. Claude agrees it is low: five of the thirteen
combinations are already tried and cost either spacing or a motor rule, and reward-only training has found nothing
new in this line four times. If it fails, p2 stays and the write-up says which lever failed on which gate.
