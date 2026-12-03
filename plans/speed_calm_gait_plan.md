# More speed on the calm gait: updated plan (30 Nov 2026)

Continues `speed_final_plan.md` (29 Nov). That plan ended with m3 / m4. This one starts from the team lead's call of
30 Nov ~03:30 after watching m4: the 6.5 gait stomps and is rejected; he wants the p2-style gait, faster, with the same
stability. Sources: the brawl round with GPT (`collab/193_claude_brawl_p2_speed.md`, `collab/193_codex_reply.md`; GPT
hit its usage limit after its first reply and is back at 08:44), twelve reader digests with every claim checked
against the files (`collab/brawl193/digests/*.md`), and the measurements of this night (`collab/tools/`).

**Status, 30 Nov 08:50.** Stage 1 is done with the team lead's go: run m5 trained, checkpoint **m5 @2420** gated
(section 13): peak 6.374 (m3 6.199), 100 m 17.70 s (18.02), wheels not closer, same pitch and start dip, softer rear
landing, obstacles 296 of 384 on 24 noise seeds (m3 304; falls 14 against 9), battery 81 / 85 / 83 (m3 83 / 84 /
81). Package in
`runs/m5_2420/`. Sections 0 to 12 are the plan as written before that run. Every further training run waits for
the team lead's go.
All numbers: measured leg curve, flipped braking, noise on, unless a line says otherwise.

---

## 0. Short version

1. The 6.5 line was never the faster line. Over 100 m from standing m3 takes 18.02 s and m4 18.20 s. m4's 6.47 is a
   speed pulse inside each stride; it lands twice as hard.
2. The calm gait loses speed in one place we had not looked at: **the rear legs land late.** The rear wheel touches the
   ground while its leg is still speeding up, so the tyre brakes for the first fifth of every rear stance.
3. Two small changes of the rear thigh fix that, and the gait lands SOFTER, not harder:
   - **Timing lead** (rear thighs about 4 ms earlier): peak 6.20 -> **6.36**, 100 m 18.02 -> **17.73 s** (36 seeds),
     wheels not closer, nose angle and start dip unchanged, rear landing 2.36 -> 2.04 m/s.
   - **Stride gain** (rear thighs swing 20 % more, 2 degrees) on top: peak **6.49**, 100 m **17.44 s** (12 seeds),
     rear landing 1.47 m/s and rear peak load 457 N (m3 576 N). Its price as measured: wheels 9 mm closer, and worse
     with 30 ms delay (section 5.5). It is not legal yet under the wheels-never-closer rule.
4. Used as a plain rule the lead cost obstacles (74 of 108 against m3's 85). Cause: it switched on from wheel speed,
   which is already above 34 rad/s at 2.6 m/s in the start and on the slow obstacle gait. With the rule acting in the
   real sprint only (speed estimate + shake gate + yaw gate) the lead teacher scores **91 of 108** (m3 85), keeps the
   same falls (1), and after a push it does exactly what m3 does (section 11). That teacher is ready to be copied.
5. The gain shrinks with action delay: the lead gives +0.17 m/s of travelling speed at 0 ms, +0.10 at 10 ms, +0.08 at
   20 ms and nothing at 30 ms (there 100 m is 0.1 s slower than m3). Stated plainly; the real robot's delay is unknown.
6. Why 20+ training runs never found this: every sprint row is pinned to a copy target with weight 1000, so the
   reward cannot move it (section 2); and random per-step action noise cannot discover a 4 ms timing change.
7. The plan: copy the gated lead teacher into m3 (run m5), make the stride gain legal and add it in a second copy
   (m6), search more levers automatically on the CPUs meanwhile, then run the one experiment we agreed three times and
   never ran: release the hold on the sprint.

---

## 1. What the brawl settled

### 1.1 What we are judged on (`digests/rules.md`)

- Final score: real robot 60 %, hidden simulation 25 %, report 10 %, novelty 5 %. The real test is a **100 m dash from
  standing, timed**, best of two; a fall scores zero. The public scoreboard's "max vx" is the trunk's peak sample and,
  in the judge's words, is unrelated to the final scoring.
- Review meet: a deployability gate first (posture, wheels under the body, hips at 0, no near self-collision, smooth
  joints, no "heavy leg use and large contact forces when not needed", command tracking), then "high-speed running and
  COT".
- So the plan optimises **100 m time and travelling speed**, reports the peak first (our convention), and treats the
  landing loads as part of the gate.
- The organiser README's "wheels cannot exceed 40 rad/s" describes the wheel motor (free spin 40.0 rad/s in the
  model). It is also the team lead's rule of 28 Nov. m3 already touches 40.6 (section 9, decision 2).

### 1.2 The 6.5 line is not the faster line (`digests/metric_audit.md`, 4 seeds; `ps_m3g_2380.txt`, `ps_m4g.txt`, 36 seeds)

| | m3 (calm) | m4 (6.5 line) |
|---|---|---|
| peak (one 50 Hz sample) | 6.20 | 6.47 |
| peak of a 0.3 s average (one stride) | 6.16 | 6.27 |
| travelling speed, metres 25 to 100 | 6.12 | 6.20 |
| "held" (best 0.5 s window's minimum) | 6.09 | 6.09 |
| time to 25 m | 5.75 s | 6.10 s |
| **100 m** | **18.02 s** | **18.20 s** |
| speed ripple per stride | 0.08 m/s | 0.32 m/s |
| largest tyre load | 610 N | 918 N |
| rear / front landing speed (vertical) | 2.36 / 1.66 m/s | 3.46 m/s front |
| all four wheels in the air | 38.5 % | 63 % |

Of m4's +0.26 peak, 0.08 is real travelling speed and 0.18 is the pulse. It loses 0.35 s in the first 25 m and would
need a 185 m track to win it back. (GPT's correction to my first statement "m4 is not faster in held speed": the held
number is a window minimum; m4 does travel 0.08 m/s faster after 25 m. Accepted.)

### 1.3 Where the calm gait's speed comes from, and what is used up (`s3_gait.txt`, `s3_ld.txt`, `digests/data_joints.md`)

Trunk speed in stance = wheel spin + calf rotation carrying the wheel + leg sweeping the axle back - slip:

| | front | rear |
|---|---|---|
| wheel spin | 3.07 | 2.82 |
| calf rotation | 0.67 | 0.82 |
| leg sweep | 2.60 | 2.56 |
| slip | -0.23 | -0.09 |
| trunk | 6.11 | 6.11 |

- **Wheels: used up.** The wheel motor's free spin is exactly 40.0 rad/s. The tyre's rolling resistance (0.113 x the
  load, about 25 N on the whole robot, the same at any speed) is the only drag in this simulator, and the wheel motors
  pay for it. Under load the wheel has to slow down to make torque (rear 37.3 -> 30.1 rad/s in every stance).
  More wheel drive was tested on 29 Nov: +0.02 to +0.05 m/s and two rules broken. Dead.
- **Rear knee: saturated.** It asks for 95 %+ of its limit 50.5 % of the time and runs past its no-load speed
  (12.16 rad/s) 17.7 % of the time, where the flipped law gives it no torque at all.
- **Front thigh: at its torque.** At 4 Hz its swing amplitude (0.33 rad) is what 38.7 N m can turn around.
  Folding the front knee deeper added nothing on 29 Nov.
- **Rear thigh: the unused motor.** p99 8.6 of 24 rad/s, about 0 % of the sweep at its limit, torque RMS 19.5 of
  38.7 N m.
- So more speed has to come from the legs' motion in stance, and the room is in the rear thigh.

### 1.4 The loss found tonight

Stance profile at the physics rate (`s3_ld.txt`, mean over stances):

| | front leg | rear leg |
|---|---|---|
| sweep speed at touchdown -> lift-off | 2.64 -> 2.68 (flat) | **1.94 -> 2.81** (still speeding up) |
| fore-aft force, first tenth of stance | -33 N | **-60 N** |
| brake / push impulse per stance | -0.41 / +0.23 N s | -0.41 / +0.87 N s |

The rear leg arrives late: its tyre lands sliding forward and brakes. On 29 Nov probe 1b tested the opposite sign
(rear legs later) and lost 0.12 / 0.22 m/s; the lead was never tried until tonight.

### 1.5 Why training never found it (`digests/code_alg.md`, `digests/history_training.md`)

- In every run since e6 each sprint row carries a copy label (weight 1 x 100 up to s3a, 1 x 1000 from s3b on; in
  m3 no row at all is free). The trainer audit's estimate of what the reward can still move there is about 13 mrad x
  the correlation between one output's noise and the advantage, i.e. of the order of 1 mrad for a rear thigh; the
  skeptic marks the number unproven (that correlation was never measured), the structure is confirmed in the code.
  The trainer is a copier on those rows **by construction**. So "reward never moves the sprint" was our recipe, not
  a shown law of the network.
- When the rows were free (24 Nov arms, LR up to 3e-4) the environment itself paid for a slower gait (reward targets
  capped below the command, contact terminations). Those runs were not a clean test either.
- White per-step action noise (0.15 action units on a rear thigh) cannot explore "the same motion 4 ms earlier".
  That kind of change has to be searched in a few gait parameters and then copied in. This is what the plan does.

---

## 2. Bugs and blockers found in the training code

From the two code audits (file and line in the digests). None crashes; all push a run toward "copy only".

| # | Finding | Where | Effect |
|---|---|---|---|
| 1 | No free rows: every sprint row has a copy label at weight 1 x lambda 1000 | `patch_objd2_alg.txt:150, 173-177`; `ub_m3.sh:19` | reward cannot move the sprint (section 1.5) |
| 2 | Hold target is p2 while the run starts from s3d / m3 | `slurm_payload.sh:73-74` | rows at 5 m/s or less carry a standing error (0.033-0.043) that spends the step on pulling back to p2. Fixed for m5: `XT_S3_ANCHOR_INIT=1` |
| 3 | Gradient clip on the SUM of reward and copy gradients, one shared Adam | rsl_rl `ppo.py:302` | logged copy gradient about 2 to 18 times the reward gradient at weight 1000 (first minibatch only, before clipping), so the reward has a small share of each step |
| 4 | No pay above the command; dashes are drawn from 5.5-6.5, the sprint cohort from 5.0-7.2 | `rewards.py:447-475`, `go2_parity_rewards.py:1037`, `cfg_m3.txt:157` | the reward rises with speed only on the 27 % of cohort rows commanded above 6.6 |
| 5 | Speed exam stuck at its 6.5 floor; the sprint cohort can overwrite exam rows (plausible, not run-verified) | `phase4_arm21s_env_cfg.py:105` | the ladder to 7.5 never rises, so no exam row is ever commanded above 6.75 |
| 6 | Sprint mask needs command >= 6.0 and a flat tile | `phase4_arm21s_env_cfg.py:130-141` | 45 % of the sprint cohort gets none of the sprint terms |
| 7 | Dead terms: motor-limit duals start at 0 and never move; wheel overspeed threshold 45 rad/s; efficiency term off above 3.5 m/s; summed impact computed but not registered | `patch_objd2.py:449-452, 545`; `slurm_payload.sh:85`; `phase4_arm21s_env_cfg.py:236` | nothing in training holds the wheels at 40 rad/s or pays for efficiency or soft landings in the sprint |
| 8 | 25 % of training robots still brake with the old plateau law | `patch_objd2.py:636-657` (`XT_M2_MIRROR 0.75`) | training is softer than the evaluation law on a quarter of the rows |
| 9 | Advantages are normalised over all row types together, with -100 contact events in the mix | rsl_rl `ppo.py:186-188` | the "faster" signal of a sprint row is a tiny part of the scale |
| 10 | Each run resumes the previous run's optimiser state and critic although the labels changed | `runner.py:125-130` | first updates of a run are driven by stale moments |
| 11 | The log's "gradient ratio" is taken on the first minibatch only, before clipping; no log separates copy motion from reward motion | `joint_bc.py:119-141` | we could not see items 1 and 3 in our own logs |
| 12 | Model card says "curriculum: none"; the config still registers terrain and speed curricula | `cfg_m3.txt:110-111` | unresolved, to check on the next launch |

---

## 3. What worked and was dropped (`digests/history_speed.md`, `digests/rounds_ideas.md`)

| Item | Result when dropped | Why it was dropped | Today |
|---|---|---|---|
| Rear-leg timing | lag lost 0.12 / 0.22 m/s (29 Nov) | only the lag sign was tested | the lead is lever 1 of this plan |
| Rear knee fold alone on p2 | 6.174 / 6.266 | a 30 ms wheel-distance floor of 212.4 mm that was a 12-seed artefact (p2's own worst of 36 is 197.5) and a pitch limit later relaxed | partly inside m3; extra fold on m3 under the flipped law never tried (stage 2) |
| s3b @2260 | 6.165 / 6.146, obstacles 103 of 108 | 5 mm of wheel distance | superseded by s3d / m3 |
| "Release the hold" matched run | agreed with GPT in rounds 172, 179, 180 | never run on the calm line (m2a was the 6.5 line with a weak hold) | stage 3 |
| Touchdown wheel matching | +0.01 to +0.05 | tested as a constant wheel offset all through the sprint, not in late swing | search space of stage 2 |
| Front pre-touchdown retraction | agreed (GPT 170), never run | deferred | after the rear lead the front is the larger brake (-0.50 against -0.16 N s per stance); stage 2 |
| Stage 1 probes 1a, 1c, 1d, 1e | all null | all on p2 under the OLD braking law | re-run on m3 under the flipped law inside stage 2 |
| Hand-built 5 Hz trot | held 6.45 on the old motor model, falls on today's curve | retune on today's curve deferred twice | stage 4 |
| The long-stance "gentle trot" the team lead picked on 23-24 Nov | equations: 7.0 m/s with 85 ms stances and tyre loads near body weight | no teacher was ever built from it | stage 4 |
| Hound's landing-speed term, held-speed reward, command scheduling near body speed | never run | "keep, last" | stage 3 reward |
| Front-shift wrappers on e6 / YS3 | 6.23-6.33 | wheel distance 242-257 mm | still fail an unchanged rule; stay dropped |

---

## 4. Research we never gave a real shot (`digests/literature.md`; paper ids as in our notes)

| Rank | Method | What we take from it |
|---|---|---|
| 1 | Swing-leg retraction rate before touchdown (Karssen, Haberland, Wisse, Kim 2011; Hound's contact-velocity term) | the mechanism of lever 1: rotate the leg backward before landing; past the optimum more retraction is worse (seen: lead 0.3 brings contacts) |
| 2 | Search a few gait-modulation parameters on a fixed policy, then distil (Cassie dash; CMA-ES / Bayesian gait tuning) | stage 2 |
| 3 | Expert iteration: teacher -> student -> search again on the student | stage 2 loop |
| 4 | Decaying copy weight / trust region instead of a fixed large copy term | stage 3 |
| 5 | Self-imitation of the policy's own best strides | stage 3 variant |
| 6 | Bounded residual on a frozen base | what the wrappers are; a learned one only if stage 3 shows the reward can move |
| 7-9 | KL-to-prior anchors, soft constraints-as-terminations, Lagrangian motor limits | stage 3 details; N-P3O changes the gait (lower frequency), against the brief |
| 10-11 | Command scheduling near body speed; adversarial style prior from m3's own rollouts | later, if stage 3 moves anything |

---

## 5. Measurements of this night

### 5.1 Lever 1, rear-thigh timing lead, 36 seeds (`le_dash.txt`, `ps_le.txt`)

Rule (wrapper, never shipped): on a straight sprint with the wheels spun up, rear-thigh output = new + 0.2 x (new -
previous output). About 4 ms earlier at the 4 Hz stride.

| | peak 0 / 30 ms | held | 100 m, 0 / 30 ms | wheel distance, worst of 36, 0 / 30 ms | delayed self-contacts | pitch | time at limit wheel / knee / thigh | wheel max |
|---|---|---|---|---|---|---|---|---|
| m3 @2380 | 6.199 / 6.060 | 6.092 | 18.02 / 18.92 s | 282.6 / 170.0 mm | 2 of 36 | -2.2 | 33.2 / 51.0 / 13.7 % | 40.6 |
| lead 0.1 | 6.289 / 6.086 | 6.174 | 17.86 / 18.94 | 285.3 / 172.5 | 4 | -2.2 | 27.3 / 51.8 / 16.2 | 40.4 |
| **lead 0.2** | **6.358 / 6.117** | **6.233** | **17.73** / 19.00 | **287.6 / 190.1** | **0** | -2.2 | 24.1 / 51.0 / 16.7 | 40.6 |
| lead 0.3 | 6.378 / 6.150 | 6.241 | 17.70 / 19.04 | 287.5 / 160.7 | 3 | -2.2 | 24.3 / 51.5 / 18.4 | 41.0 |
| lead 0.2 over two steps | 6.395 / 6.096 | 6.275 | 17.64 / 19.00 | 285.7 / 177.6 | 2 | -2.2 | 23.4 / 51.0 / 16.6 | 41.2 |
| lead 0.2 + front thighs lagged | 6.279 / 6.055 | 6.157 | 17.84 / 19.14 | 279.6 / 164.2 | 5 | -2.2 | 25.4 / 52.6 / 16.4 | 41.0 |

Misses, stated plainly: with 30 ms delay the 100 m time is 0.08 s slower than m3 (19.00 against 18.92) although peak
and held are higher; lead on the rear knee or on all legs gives nothing; 0.3 and more bring delayed contacts back.

### 5.2 What the lead does to the landing (`s3_ld.txt`, physics rate, command 7)

| | m3 | lead 0.2 |
|---|---|---|
| mean trunk speed | 6.099 | **6.229** |
| rear sweep at touchdown | 1.94 m/s | 2.45 m/s |
| rear landing speed, vertical | 2.36 m/s | **2.04 m/s** |
| rear peak load | 576 N | **534 N** |
| rear brake impulse per stance | -0.410 N s | -0.157 N s |
| front landing speed / peak load | 1.66 m/s / 416 N | 1.63 m/s / 424 N |
| all four wheels in the air | 38.5 % | 37.7 % |
| step rate / trunk height | 4.0 Hz / 0.416 m | 4.0 Hz / 0.417 m |
| front wheels above 40 rad/s | 4.45 % of the time | 2.42 % |

### 5.3 Lever 2, rear-thigh stride gain: laptop pre-screen, 2 seeds, no delay (`local_dash_a.txt`, `local_dash_b.txt`)

Rule: rear-thigh output swings G more about its sprint mean. Travelling speed = metres 25 to 100.

| | travelling speed | peak | 100 m | pitch | tyre load p99 | wheel max / time above 40 rad/s |
|---|---|---|---|---|---|---|
| m3 | 6.120 | 6.205 | 17.99 s | -2.2 | 604 N | 40.8 / 6.6 % |
| lead 0.2 | 6.275 | 6.376 | 17.67 | -2.2 | 608 | 41.4 / 2.1 % |
| lead + stride 10 % | 6.338 | 6.463 | 17.52 | -2.2 | 600 | 42.0 |
| **lead + stride 20 %** | **6.382** | **6.486** | **17.41** | -2.2 | **587** | 42.0 / 4.5 % |
| lead + stride 30 % | 6.356 | 6.485 | 17.45 | -2.1 | 584 | 43.2 |
| lead + stride 50 % | 6.264 | 6.431 | 17.67 | -2.0 | 579 | 43.2 |
| stride 20 % alone (no lead) | 6.277 | 6.353 | 17.62 | -2.4 | 591 | 42.0 |
| lead + rear KNEE stride 15 % | 6.349 | 6.446 | 17.47 | -2.6 | 643 | 41.5 |
| lead + front thigh stride 10 % | 6.281 | 6.372 | 17.63 | -2.3 | 606 | 41.9 |

The rear thigh's swing grows from 0.43 to 0.46 rad (2 degrees) and its top speed from 8.7 to 9.8 rad/s (the curve
gives full torque up to 9.94). Front thigh: nothing. Rear knee: speed but nose-up and harder landings.
**Two seeds only: the 12-seed check with delay is section 5.5.**

### 5.4 What the plain lead costs, and the gate (`egj_ldo.txt`, `egj_ldb.txt`)

| | m3 @2380 | lead 0.2 as a plain wrapper |
|---|---|---|
| obstacle group, six noise seeds, of 108 | 85 | **74** (10 cm step 3 of 18 against 12; blocks 12 against 14; mixed 5 against 6) |
| battery of 93, three seeds | 83 / 84 / 81 | 80 / 82 / 80 |
| pushes of 23 | 23 / 23 / 23 | 21 / 23 / 22 (push from the right at top speed: "not recovered") |
| dash, control, payload, friction, delay / noise / gains groups | all full | all full |

All obstacle losses of the plain lead are self-contacts, no falls.

**Cause, as far as the traces show** (`fx_lg.txt`, laptop traces, `digests/gap_lead_obstacle_failure.md`): the
rules switched on at "command above 5.5, yaw command under 0.1 and mean wheel speed above 34 rad/s". The calm start
reaches 34 rad/s at 2.6 m/s, 0.24 s before the largest nose dip of the launch (that is where the stride gain's deeper
dip came from). On the obstacle courses m3 rolls at 3.2 m/s (never above 4.1) with the wheels near 34, and the rule
comes on in short bursts (3-7 % of the time on the step course). Two cautions from the reader who re-ran it: the
"18" step runs are 6 independent ones (the three battery seeds of that course are identical), so the plain lead's
step loss is 1 pass of 6 against m3's 4 of 6, which is not statistically significant (p = 0.24); and without the step
the lead variants score like m3 (71 of 90 against 73). So part of the "obstacle loss" is seed noise. The gates below
remove the part that is real.

**Gates built and tested** (all are functions of the 360 inputs only, so a network can learn them):
1. Shake gate `qg=4.0`: largest |roll rate| + |pitch rate| over the six stored frames is at most 3.1 rad/s on m3's
   flat sprint and 3.35 with the lead; on obstacle courses it is above 4.0 a tenth of the time. The rule fades out
   between 4.0 and 5.0.
2. Speed gate `vg=5.6:6.4`: leg odometry (0.086 x wheel speed + 0.40 x thigh rate, largest over the four legs and the
   six stored frames) reads 3.4 at the launch dip, 4.7 at 4 m/s and 6.8-7.5 in the sprint. The rules fade in from
   5.6 to 6.4.
3. Yaw gate: off while a yaw command above 0.1 rad/s is active (a soft version, fading to 0.5, was worse on pushes).

Obstacle group, six noise seeds, by teacher:

| teacher on m3 | of 108 | step | blocks | mixed | falls |
|---|---|---|---|---|---|
| m3 itself | 85 | 6 misses | 4 | 12 | 1 |
| plain lead | 74 | 15 | 6 | 13 | 0 |
| lead + shake gate | 80 | 9 | 8 | 11 | 4 |
| lead + stride 20 % + shake gate | 86 | 0 | 10 | 12 | 3 |
| **lead + shake + speed gates (soft yaw gate)** | **81** | **6** | 7 | 14 | **1** |

With the speed gate the step course and the falls are back at m3's; the remaining 4 runs are one noise seed (9 of
18 against 16), inside the seed noise of this test (two six-seed totals of the same model differ with a spread of 6).

### 5.5 Stride gain on Mars, 12 seeds with delay (`lg_dash.txt`, `uu_dash.txt`, `s3_sg.txt`, `egj_lgd.txt`)

First with the shake gate only:

| | peak 0 / 30 ms | held | 100 m, 0 / 30 ms | wheel distance 0 / 30 ms | start dip | delayed contacts | wheel max |
|---|---|---|---|---|---|---|---|
| m3 | 6.196 / 6.063 | 6.092 | 18.01 / 18.84 s | 286.6 / 183.3 mm | 3.8 | 0 of 12 | 40.6 |
| lead | 6.354 / 6.121 | 6.228 | 17.73 / 18.98 | 289.3 / 199.8 | 3.7 | 0 | 40.6 |
| lead + stride 10 % | 6.437 / 6.105 | 6.313 | 17.56 / 19.11 | 285.2 / 195.0 | 4.1 | 1 | 41.0 |
| lead + stride 20 % | 6.485 / 6.068 | 6.355 | 17.44 / 19.23 | 277.9 / 174.8 | 4.6 | 2 | 41.8 |
| lead + stride 30 % | 6.489 / 6.020 | 6.361 | 17.43 / 19.28 | 272.5 / 167.3 | 5.1 | 5 | 41.8 |
| lead + stride 20 % + wheel cap | 6.469 / 6.068 | 6.335 | 17.49 / 19.18 | 281.7 / 182.6 | 4.6 | 0 | 40.9 |

Then with the speed gate as well (the start dip is back at 3.8 for every row):

| | peak 0 / 30 ms | held | 100 m, 0 / 30 ms | wheel distance 0 / 30 ms | pitch | tracks F / R | delayed contacts | wheel max |
|---|---|---|---|---|---|---|---|---|
| m3 | 6.196 / 6.063 | 6.092 | 18.01 / 18.84 s | 286.6 / 183.3 mm | -2.2 | 387 / 381 | 0 of 12 | 40.6 |
| **lead + stride 10 %** | **6.444** / 6.095 | 6.317 | **17.55** / 19.07 | **286.3** / 180.8 | -2.2 | 383 / 383 | 1 | 41.2 |
| lead + stride 15 % | 6.471 / 6.081 | 6.339 | 17.49 / 19.15 | 280.0 / 183.0 | -2.2 | 383 / 384 | 0 | 41.4 |
| lead + stride 20 % | 6.484 / 6.067 | 6.352 | 17.47 / 19.24 | 279.8 / 185.6 | -2.2 | 382 / 384 | 2 | 41.2 |
| stride 30 % at the back end only + knee coupling 1.0 | 6.490 / 5.903 | 6.360 | 17.47 / 19.15 | 281.0 / 179.6 | -2.4 | 375 / 368 | 0 | 40.6 |
| stride 20 % at the back end only + knee coupling 1.0 | 6.493 / 5.972 | 6.372 | 17.46 / 19.04 | 282.1 / 193.9 | -2.4 | 378 / 373 | 1 | 40.7 |

Reading:
- **10 % stride is free for the wheel distance** (286.3 against 286.6) and gives 6.44 / 17.55 s. From 15 % the wheels
  come 6-7 mm closer, which the wheels-never-closer rule forbids.
- The back-end-only stride with the knee coupled keeps the wheel top speed at 40.6 and takes knee time at limit
  down to 48.8 %, but narrows the tracks by 12 mm and tips the nose 0.2 deg more. Not better overall.
- **Every stride row is slower than m3 over 100 m with 30 ms delay** (19.07-19.28 s against 18.84).
- Physics rate, lead + stride 20 % (`s3_sg.txt`): trunk mean 6.344 m/s; rear landing 1.47 m/s vertical (m3 2.36),
  rear peak load 457 N (576), rear brake impulse -0.04 N s (-0.41); front 1.57 m/s, 427 N; 4.0 Hz; 37.4 % flight;
  front wheels above 40 rad/s 4.7 % of the time (m3 4.45 %), top 42.0. The faster gait is the softest of all.
- Pushes, lead + stride 20 % + shake gate: 20 / 18 / 20 of 23 (m3 23). See section 11 for why.

Delay sweep on the laptop, 2 seeds, travelling speed 25-100 m (`local_dash_c.txt`, `local_dash_d.txt`; 30 ms from
Mars):

| action delay | m3 | lead | lead + stride 10 % | lead + stride 20 % |
|---|---|---|---|---|
| 0 ms | 6.12 | 6.29 | - | 6.36 |
| 10 ms | 6.22 | 6.32 | 6.37 | 6.40 |
| 20 ms | 6.15 | 6.23 | 6.22 | 6.20 |
| 30 ms (12 seeds) | 5.72 | 5.65 | 5.63 | 5.58 |

The lead's gain is +0.17 with no delay, +0.10 at 10 ms, +0.08 at 20 ms, -0.07 at 30 ms. The stride adds on top only
up to 10 ms. With 30 ms the whole family surges (speed ripple 0.22-0.30 m/s against 0.04) and all of them are slower.

Finer sweep by a reader (`digests/gap_delay_band_scoring.md`, 2 seeds per point, 100 m time):

| action delay | 0 | 5 | 10 | 15 | 20 | 25 | 30 ms |
|---|---|---|---|---|---|---|---|
| m3 | 17.99 | 17.78 | 17.69 | 17.77 | 17.84 | 17.95 | 18.81 s |
| lead against m3 | -0.32 | -0.20 | -0.21 | -0.28 | -0.17 | -0.05 | +0.17 s |

Speed is not steady in the delay: every model of this family is fastest near 10 ms and falls off a cliff between 25
and 30 ms. The organiser's own training template delays the leg commands by 5 to 20 ms and the wheels not at all; no
organiser text gives the hidden evaluation's delay. Inside 0-20 ms the lead pays everywhere. Also: above 20 ms the
"held" number and the 100 m time disagree in sign, so the 100 m time is the number to trust.

### 5.6 A third lever nobody had priced: the start (`digests/gap_launch_budget.md`)

- At equal travelling speed (6.12 m/s) s3d runs 100 m in 17.62-17.67 s and m3 in 17.96-18.01 s. The whole 0.34 s is
  the calm start that m3 learned for the obstacles, and it is lost in the first 10 m.
- The lead and the stride do not touch the start (identical to m3 up to 10 m). So a start fix would add to them.
- In that phase the wheels use about 20 % of their torque and are almost never at 40 rad/s: the start is limited by
  the calm rule in the weights, not by a motor.
- The "start dip" we gate on is mostly the standing pose: every model stands 3.0-3.2 deg nose-down before the
  command; m3's start adds only 0.5-0.8 deg.
- It is a trade, not a free gain: s3d's fast start is why it scored 22 of 54 on obstacles at top command. The lever is
  the fastest start that keeps m3's obstacle score. Not tested yet; it is in the stage 2 search.

---

## 6. The plan

Base for everything: m3 @2380. Selection number: **100 m time and travelling speed under the flipped law, on paired
seeds**; the peak is reported first, as always. Every stage has a pass rule and a stop rule.

### Stage 1. Run m5: copy the gated lead teacher into m3 (needs the team lead's go; one GPU, about 35 min)

- Teacher = m3 @2380 with the rear-thigh lead 0.2 + shake gate + speed gate + yaw gate
  (`pwrap ld=0.2,ldm=rt,qg=4.0,vg=5.6:6.4`; section 11 has its full screen). It is the lever with no price on the flat: wheels not closer, nose and start dip unchanged, softer rear
  landing, faster at 0, 10 and 20 ms of delay.
- Recipe = run m3's, which reproduced its teacher: labels on every row commanded above 5 m/s, copy weight 1000,
  LR 2e-5, 10 critic-only + 300 updates, a checkpoint every 10, flipped braking on 75 % of robots, self-contact ends
  the episode on every tile. One change: rows at 5 m/s or less are held to m3 @2380 itself, not to p2 (bug 2).
  Prepared: `collab/tools/mars_m5.sh`.
- Screens: 12-seed dashes at both delays for every second checkpoint; 36 seeds, obstacle group on six seeds and the
  push / delay groups for the best two; full gate (section 7) for the one that survives.
- **Pass:** peak at least 6.30 and 100 m at most 17.80 s with no delay, and every gate of section 7.
- **Stop:** no checkpoint by update 100 with a peak of 6.28, or the two best below 79 of 108 on the obstacle group.
  Then read the copy logs before anything else.
- Fallback if the student loses obstacles: labels on flat rows only, obstacle and loaded rows held to m3 (the cure
  that kept s3b and s3d at the parent's obstacle score).
- Odds (mine; GPT has not seen this yet): 60 % for a fully gated checkpoint at 100 m <= 17.80 s. Earlier students
  kept their teacher's no-delay speed and lost 0.05-0.07 m/s at 30 ms. New risk: this teacher is a timing rule, not
  an offset; no student has copied one before.

### Stage 1b. Run m6: add the 10 % rear-thigh stride (needs a go; from the m5 student, about 35 min)

- Teacher = the m5 student with the stride gain under the same three gates. On m3, lead + stride 10 % gives 6.450
  peak and 17.56 s on 36 seeds.
- **Not legal as it is:** on 36 seeds its worst-seed wheel distance is 278.9 mm against m3's 282.6 (on 12 seeds it
  had looked equal, 286.3 against 286.6), and it has 4 falls on the obstacle group (84 of 108).
- Made legal on the flat without training (`qq_dash.txt`, 36 seeds, flipped law, all with the lead and its gates):

  | | peak 0 / 30 ms | 100 m 0 / 30 ms | wheel distance 0 / 30 ms | delayed contacts | start dip | pitch |
  |---|---|---|---|---|---|---|
  | m3 | 6.199 / 6.060 | 18.02 / 18.92 s | 282.6 / 170.0 mm | 2 of 36 | 3.7 | -2.2 |
  | lead alone (p1) | 6.369 / 6.123 | 17.72 / 18.98 | 287.9 / 183.3 | 0 | 3.7 | -2.2 |
  | + stride 5 % | 6.411 / 6.113 | 17.63 / 18.99 | 285.7 / 188.1 | 1 | 3.7 | -2.2 |
  | + stride 7.5 % | 6.429 / 6.093 | 17.59 / 19.04 | 283.5 / 164.9 | 3 | 3.7 | -2.2 |
  | + stride 10 %, front knee 0.005 rad shorter | 6.452 / 6.084 | 17.56 / 19.07 | 283.1 / 175.1 | 2 | 3.8 | -2.1 |
  | **+ stride 10 %, front knee 0.01 shorter** | **6.448** / 6.095 | **17.55** / 19.02 | **285.2 / 195.3** | 1 | 3.9 | -2.1 |
  | + stride 15 %, front knee 0.015 shorter | 6.480 / 6.064 | 17.48 / 19.08 | 284.4 / 178.5 | 1 | 4.0 | -2.0 |

  The front knee buys the wheel distance back (as it did for the s3 teachers) and takes a little nose-up away. Their
  obstacle and push checks are in section 12.
- Known price, to be accepted or not by the team lead before the run: with 30 ms delay 100 m is 0.1 s slower than m3
  (19.02 against 18.92 on 36 seeds), and wheel top speed 41.2 against 40.6.
- **Pass:** peak at least 6.40 and 100 m at most 17.60 s, wheel distance on 36 seeds not below m3's, every gate of
  section 7. **Stop:** as stage 1.

### Stage 2. Search the next levers automatically (CPUs only, no go needed, runs beside stage 1)

- A search (CMA-ES or coordinate steps) over 6 to 8 wrapper settings on m3, later on m5: rear-thigh lead and stride,
  rear knee fold, rear thigh and rear knee offsets, front knee offset, front pre-touchdown retraction, late-swing
  wheel matching, the stage 1 probes re-run under the flipped law, and the start (how fast the calm start lets the
  command through: 0.34 s is on the table there, against the obstacle score).
- Score = mean 100 m time over 0, 10 and 20 ms of delay (the organiser's band), 30 ms as a stress row, with
  penalties for every gate item the dash can see
  (wheel distance at both delays, contacts, pitch, start dip, tyre load, wheel speed, time at limit). About one
  candidate per minute on 16 CPUs.
- Winners are confirmed on 36 fresh seeds, the obstacle group and the push group before they may become a teacher
  (the winner of many screens is inflated: GPT 188).
- Then teacher -> student -> search again on the student. Two loops per night are possible.
- **Stop:** two search rounds in a row under +0.03 m/s of travelling speed at equal gates.

### Stage 3. Let the reward work: the matched hold-release run (needs a go; after m5)

The experiment agreed in rounds 172, 179 and 180 and never run on the calm line, with the trainer audit's design:
- Two arms from the m5 student, same seeds: A releases the eight thigh and knee outputs on flat, unloaded, straight
  sprint rows inside a band of +-0.04 action units around the start (no pull inside the band, full weight outside);
  B keeps the hold. Everything else is held to the start at full weight in both arms.
- Reward on those rows: sprint commands from 6.3 to 7.5 so the command is always ahead of the robot; a held-speed
  term (lowest speed of the last 0.5 s); the landing terms that exist but are too weak (rear tyre slip at touchdown,
  vertical landing speed, flight share at most 40 %); advantages normalised over the sprint rows alone; flipped
  braking on every robot.
- **Before the launch, no training:** score m3 and the two-lever teacher with the training reward. The faster legal
  gait must earn more per step; if not, the reward is fixed first.
- Logs every 10 updates: how far each of the eight outputs moved, how much of that points along the lead, the
  training sprint speed, the same-side wheel distance.
- **Stop at update 30** if the rear thigh has moved under 0.005 action units with flat speed (the reward is not
  moving it), or if the sprint outputs move more than 0.08 with flat or falling speed (moving the wrong way).
  **Stop at 80** unless a legal checkpoint beats its control.
- Odds: 25 % for a real gain. It is cheap and it settles the question for good.

### Stage 4. The big step, only if the team lead wants it: a long-stance trot teacher

The equations (`analysis/speed_limit/gentle_gait.py`, measured curve) say a trot with 85 ms stances and 25 cm strokes
travels at 7.0 m/s with tyre loads near body weight and 37 % flight. Today's gait uses 27-39 ms stances and loads
of 2 to 2.5 times body weight. That gait would be calmer AND faster, but it looks different (longer, slower strokes
at 3.7 Hz), no teacher exists, and the hand-built trot falls on today's motor curve untuned. Needs a model-based
teacher retuned on today's curve: a day of work, uncertain. Not started without his word.

---

## 7. Gates: "the same level of stability" in numbers (`digests/stability_gates.md`)

A child of m3 is judged **against m3 @2380 on the same seeds**, not against absolute numbers (m3 itself is outside
three of our own absolute rules: pitch 2.2, knee time at limit 51 % under the flipped law, wheel 40.6).

| Item | m3 @2380, flipped law | Rule for a child | Seeds |
|---|---|---|---|
| peak / held / 100 m, no delay | 6.199 / 6.092 / 18.02 s | must be better (that is the point) | 36 |
| wheel distance, worst seed, 0 / 30 ms | 282.6 / 170.0 mm | not below | 36 against 36 |
| self-contacts on the dash, 0 / 30 ms | 0 / 2 of 36 | 0 / at most 2; reject at 5 | 36 |
| sprint pitch / start dip | -2.2 / 3.7 (worst seed 4.3) | not more nose-up than -2.3; dip at most 3.8 | 36 |
| tracks / hips / wheel under hip | 387, 381 mm / -0.6, -1.3 deg / -42, -173 mm | within 5 mm, 0.5 deg | 12 |
| wheel top speed | 40.6 rad/s (above 40 for 4.5 % of the time) | decision 2 in section 9 | 12 |
| time at 95 %+ of limit, wheel / knee / thigh | 33.2 / 51.0 / 13.7 % | wheel and thigh at most 35 %, knee not above 51 % | 12 |
| obstacle group | 85 of 108 (bars 18, uneven 18 / 17, blocks 14, step 12, mixed 6) | at least 85 on the same seeds, read per terrain | 6 |
| pushes / delay-noise-gains | 23 of 23 / 11 of 11, three seeds | the same | 3 |
| battery of 93 | 83 / 84 / 81 | every group at least m3's | 3 |
| landing | 416 / 576 N, all four wheels off 38.5 % | rear peak at most 576 N, flight at most 40 % | physics rate |
| old braking law | 6.163, battery 86 | dash and battery re-run, not worse | 12 / 1 |
| turning, braking, posture sweep, payload start | as on m3's card | not worse | as measured |

Fast screen (about 13 min on Mars): 36-seed dashes at both delays, obstacle group on six seeds, push and delay groups.
Full gate only for finalists.

---

## 8. Not doing, and why

- The 6.5 line (m1 / m2a / m4): rejected by the team lead; not faster over 100 m; pushes 18-19 of 23; 34 of 36 delayed
  contacts.
- More wheel drive: the motor's free spin is 40.0 rad/s; tested, dead.
- Pushing the rear thigh back with a fixed rule (29-30 Nov): +0.08 m/s for 3.5 degrees of nose-up and many contacts
  under delay.
- Lanes and wider hips: the review meet wants hips at 0; failed on the 6.5 line.
- Front-leg levers (front fold, front stride, front lag): measured, nothing.
- Reward-only fine-tuning with today's trainer settings: cannot move the sprint (section 1.5).

---

## 9. Decisions needed from the team lead

1. **Go for run m5** (stage 1) on Mars's GPU: teacher = the lead with its three gates (section 11).
2. **Wheel speed.** The motor cannot drive the wheel above 40.0 rad/s; what we measure above 40 is the swinging leg
   carrying the wheel for an instant. m3 touches 40.6-40.8 and is above 40 for 4.5-6.6 % of the time; the lead
   teacher 40.9 (2.4 %); lead + stride 41.2-42.0 (4.5-4.7 %). Rule proposed: "time above 40 rad/s not above m3's".
   A hard wheel cap costs about 0.02 m/s (section 5.5) and can be added to any teacher. Note: m3 itself reaches
   42.3-43.3 rad/s with 10-20 ms of delay, so this number moves with the delay for every model.
5. **Pushes.** The lead teacher passes 20-22 of 23 push cases where m3 passes 23; no fall, no contact. The misses
   are the "speed back inside tolerance within 4 s" check on pushes at top speed, whose tolerance is 1.5 x the speed
   error before the push and so tightens as a model gets faster (section 11). Accept, or hold 23 of 23 as a hard gate?
6. **Delay.** The gain is there at 0, 10 and 20 ms and gone at 30 ms (100 m 0.06 s slower than m3 there). Accept?
3. **Knee time at limit.** Under the flipped law every model of this family, the submitted s3d included, asks the
   rear knee for 95 %+ of its limit about half the time (the 35 % rule was set under the old law). Proposed: "not
   above m3's 51 %".
4. **Which file is in the submission folder meanwhile:** s3d @2270 (there now) or m3 @2380 (package and card ready in
   `runs/m3_2380/`).

---

## 10. The brawl: where it stands

- GPT's first reply (`collab/193_codex_reply.md`) before its limit: start from m3, select on paired 100 m time and
  sustained progress under both laws, measure the ground impulse per leg and phase before choosing a teacher (done:
  section 5.2). Its corrections to my brief, all accepted: the "held" definition (section 1.2); the rear-thigh-back
  rule costs 3.44 s over 100 m at 30 ms with six new contact runs; m3's obstacle failures include one stuck run and
  one base-contact fall, not only wheel grazes.
- GPT has not seen the lead, the stride gain or this plan. Round 194 goes to it at 08:44 with one instruction: break
  this plan.
- The reader digests' claims that the skeptics could not confirm are listed in the workflow result; none is used in
  this plan without the word "plausible" or "not verified".

---

## 11. The teacher for run m5: full screen (`pp_dash.txt`, `egj_pp.txt`, `egj_ppd.txt`, `local_push_p1.txt`)

Teacher p1 = m3 @2380 + rear-thigh lead 0.2, acting only when: command above 5.5 and straight, yaw command under
0.1 rad/s, mean wheel speed above 34 rad/s, leg-odometry speed estimate above 5.6 (full from 6.4), trunk shake under
4.0 (zero from 5.0). p2 = p1 + rear-thigh stride 10 %.

| flipped law | m3 @2380 | **p1 (lead)** | p2 (lead + stride 10 %) |
|---|---|---|---|
| peak, 0 / 30 ms, 36 seeds | 6.199 / 6.060 | **6.369** / 6.123 | 6.450 / 6.076 |
| held / travelling speed 25-100 m | 6.092 / 6.12 | 6.246 / 6.26 | 6.321 / 6.33 |
| 100 m, 0 / 30 ms | 18.02 / 18.92 s | **17.72** / 18.98 s | 17.56 / 19.02 s |
| wheel distance, worst of 36, 0 / 30 ms | 282.6 / 170.0 mm | **287.9 / 183.3** | 278.9 / 187.5 |
| self-contacts on the dash, 0 / 30 ms | 0 / 2 of 36 | 0 / **0** | 0 / 1 |
| pitch / start dip | -2.2 / 3.7 | -2.2 / 3.7 | -2.2 / 3.7 |
| tracks F / R, hips F / R | 387 / 381 mm, -0.6 / -1.3 deg | 383 / 383, -0.9 / -1.2 | 383 / 383, -0.9 / -1.1 |
| time at limit, wheel / knee / thigh | 33.2 / 51.0 / 13.7 % | 24.8 / 51.6 / 16.7 | 23.3 / 52.1 / 17.3 |
| wheel top speed | 40.6 rad/s | 40.9 | 41.2 |
| tyre load p99 on the dash | 605 N | 608 | 599 |
| obstacle group, six seeds, of 108 | 85 | **91** | 84 |
| - misses: step / blocks / mixed / uneven | 6 / 4 / 12 / 1 | 0 / 3 / 13 / 1 | 3 / 7 / 14 / 0 |
| - falls | 1 | 1 | **4** |
| delay / noise / gains group, three seeds | 11 / 11 / 11 of 11 | 11 / 11 / 11 | 11 / 11 / 11 |
| push group, three seeds, of 23 | 23 / 23 / 23 | 20 / 21 / 22 | 20 / 19 / 20 |

**Pushes, traced** (six pushes at top speed for each model, laptop evaluator): no fall and no contact in any run.

| | m3 | p1 |
|---|---|---|
| speed before the push | 6.09 | 6.25 |
| mean speed 1-4 s after | 5.63 | 5.63 |
| lowest half-second | 5.43 | 5.44 |
| speed 4-6 s after | 5.88 | 5.88 |
| largest pitch / roll after | 5.8 / 8.9 deg | 7.0 / 9.4 deg |
| "recovered" by its own tolerance (1.5 x the speed error before the push) | 6 of 6 | 3 of 6 |
| "recovered" by one fixed tolerance (1.33 m/s) for both | 6 of 6 | 6 of 6 |

After a push the line hold asks for yaw for about 4 s; the rule is off and p1 behaves as m3. It misses only a
tolerance that shrinks because it was faster before the push. m3 itself "recovers in 0.00-0.04 s" by that check
because its looser tolerance is already met in the first half second, before the speed sags.

**Verdict.** p1 passes every gate of section 7 against m3 except: wheel top speed +0.3 rad/s (decision 2), 100 m at
30 ms delay 0.06 s slower (decision 6), the push check as explained (decision 5), tracks 4 mm narrower in front.
p2 is faster but not ready: wheels 3.7 mm closer on 36 seeds and 4 falls on the obstacle group.

Still to run on p1 before its student is judged: battery on three seeds, the old braking law, posture sweep,
turning, braking (all were unchanged for the plain lead's battery groups A, B, C, F, G).

---

## 12. Stride candidates on obstacles (`egj_qq.txt`, six noise seeds, flipped law, of 108)

| teacher on m3 | passed | falls | misses: step / blocks / mixed / uneven 8 cm |
|---|---|---|---|
| m3 itself | 85 | 1 | 6 / 4 / 12 / 1 |
| lead alone (p1, the m5 teacher) | 91 | 1 | 0 / 3 / 13 / 1 |
| lead + stride 5 % | 84 | 4 | 3 / 6 / 13 / 2 |
| lead + stride 10 % + front knee 0.01 shorter | 84 | 2 | 3 / 7 / 13 / 1 |
| lead + stride 15 % + front knee 0.015 shorter | 79 | 3 | 6 / 8 / 12 / 3 |

Every stride version sits at m3's count (84 against 85) and 7 under the lead alone, with 1 to 3 more falls. Seven
runs is about one spread of this test (two six-seed totals of one model differ by 6), so this is a trend, not a
proven loss. Reading for stage 1b: the stride buys 0.08 m/s of peak and 0.17 s over 100 m on top of the lead, and
the bill is on obstacles and at 30 ms of delay. It is a trade for the team lead to call after m5 is gated, not a free step.

---

## 13. Run m5: result (30 Nov, the team lead's go at ~07:36; trained on Mars 07:39-08:23)

Recipe as in stage 1 (teacher p1, labels on every row above 5 m/s, rows at 5 or less held to m3 @2380, 10 + 300
updates). Files: `collab/tools/ps_m5g_2420.txt`, `egj_m5o1.txt`, `egj_m5n.txt`, `egj_m5d.txt`, `egj_m5b.txt`,
`egj_m5p.txt`, `ps_m5p.txt`, `s3_m5.txt`, `p1_m5f.txt`, `ey_m5f.txt`, `m5_ym.txt`, `m5_brake.txt`, `card_m5/`.
Package: `runs/m5_2420/` and `runs/m5_2420.zip` (final.pt, final_weights.pt, deploy.yaml identical to m3's,
agent.yaml, MODEL_CARD.md).

**What the run showed**
- The network learned the lead in its first 10 actor updates. Checkpoints 2400 to 2500 all dash at peak 6.36-6.39
  and 100 m in 17.63-17.69 s on the laptop evaluator.
- The obstacle score drifted down with more updates while the flat numbers stayed: checkpoint 2420 = 90 of 108,
  2460 = 79, 2500 = 76, 2540 about 80 (m3 85). The same happened inside m3's own run. Pick: **2420**.
- A screen winner is inflated: on six fresh noise seeds 2420 scores 80 and m3 85. On all 12 seeds both pass
  **170 of 216**.

**Gate of m5 @2420 against m3 @2380 (flipped law unless said)**

| | m3 @2380 | m5 @2420 | verdict |
|---|---|---|---|
| peak, 0 / 30 ms, 36 seeds | 6.199 / 6.060 | **6.374 / 6.137** | better |
| held / travelling speed | 6.092 / 6.12 | 6.253 / 6.27 | better |
| 100 m, 0 / 30 ms | 18.02 / 18.92 s | **17.70 / 18.84 s** | better |
| wheel distance, worst of 36, 0 / 30 ms | 282.6 / 170.0 mm | 286.1 / 184.5 mm | not closer |
| self-contacts on the dash, 0 / 30 ms | 0 / 2 of 36 | 0 / 2 of 36 | equal |
| pitch / start dip | -2.2 / 3.7 | -2.2 / 3.7 | equal |
| tracks F / R, hips F / R | 387 / 381 mm, -0.6 / -1.3 deg | 383 / 382, -0.9 / -1.3 | front track 4 mm narrower |
| wheel top speed; time above 40 rad/s | 40.6; 4.45 % | 40.5; 2.40 % | not worse |
| time at limit, wheel / knee / thigh | 33.2 / 51.0 / 13.7 % | 25.9 / 51.4 / 16.5 % | knee +0.4 |
| landing: rear / front vertical speed | 2.36 / 1.66 m/s | 2.10 / 1.65 m/s | softer |
| landing: rear / front peak load | 576 / 416 N | 543 / 426 N | rear softer, front +10 N |
| all four wheels off / step rate | 38.5 % / 4.0 Hz | 38.0 % / 4.0 Hz | equal |
| obstacle group, 24 noise seeds, 16 independent runs per seed (section 14) | 304 of 384, 9 falls | 296 of 384, 14 falls | 2 points lower, not a clear difference (p = 0.39); 5 more falls |
| delay / noise / gains group | 11 / 11 / 11 | 11 / 11 / 11 | equal |
| push group of 23 | 23 / 23 / 23 | 20 / 23 / 22 | misses its own tighter tolerance only |
| pushes, traced: speed 1-4 s after, lowest half second, 4-6 s after | 5.63, 5.43, 5.88 | 5.68, 5.50, 5.93 | not slower |
| battery of 93, three seeds | 83 / 84 / 81 | 81 / 85 / 83 | 248 against 249 |
| old braking law: dash 12 seeds, battery seed 0 | 6.163 / 6.055; 86 | 6.222 / 6.150; 85 | dash better, battery -1 |
| posture sweep, turning at 1 / 2 / 4 / 6 / 7 m/s, braking | card of m3 | same within 0.02 m/s, 0.02 rad/s, 0.06 m | equal |
| command sweep up to 5 m/s, yaw | card of m3 | within 0.01 m/s | equal |
| CoT at commands 6 / 7 | 0.808 / 0.832 | 0.825 / 0.849 | 2 % higher |

**Misses, stated plainly:** on obstacles 296 of 384 against m3's 304 and 14 falls against 9 (24 noise seeds; the
first 12 seeds alone had shown a tie); three push cases by the battery's relative tolerance; the front track 4 mm
narrower; CoT 2 % higher at the top commands; the gain is +0.08 s at 30 ms of delay and +0.32 s without delay.

**Lessons for the next copy run:** 40 updates are enough (checkpoints every 5); pick early; confirm the pick on fresh
noise seeds next to its parent; the copy error in the log does not show whether the lead was learned, a dash does.

---

## 14. Round 194 with GPT, the reviewers, and what was measured in answer (30 Nov 08:46-09:40)

GPT's reply: `collab/194_codex_reply.md` (it ran out of usage again at 09:10; back 13:46). Four reviewers then checked
its code and numbers on the files: `collab/brawl193/review194/*.md`.

**GPT's position:** m5 @2420 is a genuine gain in travelling speed and stays the speed candidate; m3 stays the
stability reference until the paired checks are closed.

**Its attacks, and what became of them**

| GPT's point | Checked how | Outcome |
|---|---|---|
| Posture with 30 ms delay: m5's worst of three seeds dips 11.4 deg after the start (m3 7.7), rolls 15.2 (13.7) | per-seed numbers on 36 dash seeds for both (`pa_lat30.txt`) | **does not hold:** pitch after the start 7.6 against 7.5 deg on average, worst seed 15.2 against 16.4; roll 12.8 against 13.0, worst 16.8 against 33.8 |
| The 170 of 216 obstacle tie hides 20 cases lost and 20 gained, falls 7 against 5 | recount with the step course counted once (its three cases are one run); a second fresh bank, noise seeds 12-23 (`egj_m5n2.txt`, `obst_pair.py`) | **partly holds:** 12 seeds: 156 of 192 each, falls 5 against 3. All 24 seeds: m5 296 of 384, m3 304; per seed -0.33 of 16 (95 % interval -1.00 to +0.29, p = 0.39); falls 14 against 9; the gap is on the mixed course (23 against 29 of 72) and blocks (49 against 52) |
| Pushes: one case drifts 0.76 m sideways against 0.51 | all six traced pushes | **does not hold on average:** sideways 0.61 against 0.60 m, roll 9.2 against 8.9 deg; three cases worse, three better. The relative-tolerance point stands |
| The student did not learn the teacher's rule, only a motion on its own cycle (projection 0.32) | reviewer, on recorded flat-sprint inputs | **half right:** on the flat sprint it reproduces 81-94 % of the rear-thigh change (0.32 was on obstacle rows). It does not depend on the previous action as the rule does (7 % of the rule's extra term), so off its cycle it reacts like m3. Its other 14 outputs differ from m3 by 0.003-0.009 action units |
| The gain turns negative at 30 ms | reviewer + the student's 36 seeds | the TEACHER's rule is switched off on 87-91 % of the delayed sprint, because the line hold keeps a yaw command above 0.1 rad/s there. The student ignores that part of the gate and keeps a third of the lead: 18.84 s against the teacher's 18.98 and m3's 18.92 |
| The gate lets single fast samples through on obstacle courses (55 of 502 slow rows) | reviewer re-ran it on the exact inputs | **holds.** GPT's fix, a veto by the policy's own speed estimator (rule off below an estimate of 4.8, full from 5.5), removes all 55 and costs 1-3 % of the lead in the sprint. Closed loop: section 15 |
| Stride teacher q3 loses to m5 at 30 ms and on obstacles | file check | holds against m5 and the lead teacher; equal to m3 |
| A second copy must use an absolute teacher on m3, or the lead is applied twice | - | accepted for any stage 1b run |
| Braking 2.78 m against 2.72 m | file check | distance is the higher entry speed (5.48 against 5.42 m/s); 0.11 s longer to a standstill on two seeds, unexplained |
| Front-wheel "unload" pulse before touchdown as the next lever | reviewer + bench | correct as code, but its phase window sits 0.14 rad off and the real lift is 0.05-0.5 mm; bench in section 15 |

**What changes in the plan**
1. m5 @2420 is the speed candidate with one open point for the team lead: obstacles at the top command are 2 points lower
   than m3's on 24 seeds and have 5 more falls in 384 runs. It is not a clear difference, and it is not zero.
2. Every obstacle claim from now on: 16 independent runs per seed, paired with the parent, at least 12 fresh seeds.
3. The next teacher gets the estimator veto; the yaw part of the gate has to be soft or absent (the student showed
   that the lead is fine while a small yaw command is active).
4. Copy runs: 10 + 30 updates, a checkpoint every 5, pick early, then the fresh-seed check.
5. GPT's 12-hour order is adopted for the evaluation box (fresh banks: done; front lever: section 15; delay split by
   leg and wheel: open). Its GPU proposal, a frozen m3 with a two-output residual head, is a diagnostic only: the
   shipped artifact has to stay one trained network.

---

## 15. Benches run in answer to round 194 (30 Nov 09:15-09:45, no training)

**A. The teacher with GPT's estimator veto** (`lv`: the lead as in p1, plus "off below an estimate of 4.8 m/s from the
policy's own speed estimator, full from 5.5"; `ps_cx.txt`, `egj_lv.txt`), on m3 @2380, flipped law:

| | m3 | old teacher p1 | veto teacher lv |
|---|---|---|---|
| peak 0 / 30 ms | 6.199 / 6.060 | 6.369 / 6.123 | 6.356 / 6.126 (12 seeds) |
| 100 m 0 / 30 ms | 18.02 / 18.92 s | 17.72 / 18.98 s | 17.74 / 18.92 s |
| wheel distance 0 / 30 ms | 282.6 / 170.0 mm | 287.9 / 183.3 | 289.7 / 188.4 |
| obstacles, seeds 0-5, 16 independent runs per seed | 77 of 96 | 79 of 96 | **80 of 96** |
| obstacle cases newly lost / newly passed against m3 | - | 7 / 9 | **0 / 3** |
| falls | 1 | 1 | 1 |

With the veto the rule no longer touches the obstacle runs at all: not one case is lost against m3 (the three gained
are on the mixed course), where the old gate changed 16 outcomes. It costs 0.02 s on the flat. This is the teacher
to use for any further copy.

**B. Front-leg timing on m5 @2420** (`fr_dash.txt`, 12 seeds):

| | peak 0 / 30 ms | 100 m 0 / 30 ms | wheel distance 0 / 30 ms | delayed contacts |
|---|---|---|---|---|
| m5 @2420 | 6.369 / 6.141 | 17.69 / 18.88 s | 286.1 / 184.5 mm | 0 of 12 |
| front thighs lead 0.1 | 6.368 / 6.165 | 17.71 / 18.70 | 288.5 / 188.0 | 0 |
| front thighs lead 0.2 | 6.347 / 6.179 | 17.76 / 18.69 | 291.0 / 171.9 | 2 |
| front knees lead 0.2 | 6.273 / 6.144 | 17.87 / 18.85 | 298.7 / 183.0 | 0 |
| front thighs lag 0.1 | 6.324 / 6.103 | 17.78 / 19.04 | 287.3 / 189.5 | 0 |

No front lever adds speed without delay. A small front-thigh lead (0.1) takes 0.18 s off the 100 m with 30 ms delay
and keeps everything else; twelve seeds, to be confirmed before it is used.

**C. GPT's front-wheel "unload" pulse** on m5 (H = +2, +4, -2 mm; `ps_cx.txt`): 6.365 / 6.368 / 6.366 peak and
17.69 / 17.70 / 17.69 s against m5's 6.369 and 17.69 s. No effect, as the reviewer predicted from its phase window.

**D. m5's weaving on the flat** (laptop traces, 2 seeds): on one seed m5 wanders 15 cm from the line at most (m3
6 cm) and the line hold's yaw command is above 0.1 rad/s for 23 % of the sprint (m3 0 %); on the other seed the two
are equal (8 cm against 7 cm). Not measured on more seeds.

**Next training candidate, if the team lead wants the obstacle point closed (needs his go):** run m5b = the m5 recipe with
the veto teacher `lv`, 10 + 30 updates with a checkpoint every 5 (about 5 min of training), pick early, then 36-seed
dashes and the obstacle group on 24 noise seeds paired with m3. Aim: m5's flat numbers with m3's obstacle outcomes.
Not guaranteed: the trained network does not copy gates exactly (section 14).
(Later the same day, section 16: the veto teacher with the stride added keeps m3's obstacle outcomes too, so one
copy of that teacher would replace m5b.)

---

## 16. The veto-gated lead + stride teacher (no training) (30 Nov, about 12:00-13:10)

Files in `collab/tools`: `ps_tt.txt` / `tt_dash.txt` (dashes, noise seeds 0-35), `ps_tt2.txt` (second bank, seeds
36-71), `ps_tk.txt` / `tk_dash.txt` (front-knee variants), `egj_tt.txt`, `egj_tt15.txt` (obstacles), `egj_ttd.txt`,
`egj_tt15d.txt` (pushes, delay group), `local_push_t10.txt`, `local_push_t15.txt`, `push_trace_t10.txt`.
Summaries: `tt_banks.py`, `obst_pair.py`, `push_trace.py`.

**Built.** Two new keys in `pwrap.py`. `ev=V0:V1` puts every sprint rule behind the policy's own frozen speed
estimator (rule off below an estimate of V0, full from V1; mean of the estimate on the input and on its mirror).
`evo=1` puts the offset gate (here the shorter front knee) behind the same veto. Laptop test `test_ev.py` on five
recorded runs: lead + veto equals GPT's lead-veto build (largest difference 2.4e-07); without `ev` the build equals
the old teacher p1 exactly; a vetoed knee offset equals m3 on every recorded obstacle row below 4.5 m/s (1562 to
1589 rows per run) and acts on every flat-sprint row above 5.9 m/s.

**Teachers**, all on m3 @2380, all wrappers (teachers only, never shipped). A rule acts only when: command above 5.5
and straight, yaw command under 0.1 rad/s, mean wheel speed above 34 rad/s, leg-odometry speed above 5.6 (full
from 6.4), trunk shake under 4.0, speed estimate above 4.8 (full from 5.5). The knee offset has the command,
wheel-speed and estimate gates only (no yaw gate).

| name | rule | package on Mars (`~/claude_stab/ckpt`) |
|---|---|---|
| tl | rear-thigh lead 0.2 (the teacher proposed for m5b) | `pkg_ps_tl` |
| t05 | lead + rear-thigh stride 5 % | `pkg_ps_t05` |
| t10 | lead + stride 10 % + front knee 0.01 rad shorter | `pkg_ps_t10` |
| t15 | lead + stride 15 % + front knee 0.015 rad shorter | `pkg_ps_t15` |
| tlk, t10k, t15k | as tl, t10, t15 with the front knee 0.015, 0.015, 0.02 rad shorter (dash only) | `pkg_ps_tlk`, `pkg_ps_t10k`, `pkg_ps_t15k` |

**Dash, flipped law, noise seeds 0-35** (the bank every earlier gate used)

| | m3 @2380 | m5 @2420 (trained) | tl | t05 | t10 | t15 |
|---|---|---|---|---|---|---|
| peak, 0 / 30 ms | 6.199 / 6.060 | 6.374 / 6.137 | 6.364 / 6.120 | 6.409 / 6.111 | **6.448** / 6.083 | **6.471** / 6.056 |
| held | 6.092 | 6.253 | 6.239 | 6.281 | 6.317 | 6.339 |
| travelling speed 25-100 m, 0 / 30 ms | 6.117 / 5.688 | 6.270 / 5.702 | 6.253 / 5.656 | 6.300 / 5.629 | 6.335 / 5.651 | 6.355 / 5.646 |
| 100 m, 0 / 30 ms | 18.02 / 18.92 s | 17.70 / 18.84 | 17.74 / 18.98 | 17.64 / 19.05 | 17.57 / 19.02 | 17.52 / 19.05 |
| wheel distance, worst of 36, 0 / 30 ms | 282.6 / 170.0 mm | 286.1 / 184.5 | 278.5 / 188.4 | 282.8 / 179.0 | 284.6 / 169.6 | 283.2 / 187.1 |
| self-contacts on the dash, 0 / 30 ms | 0 / 2 of 36 | 0 / 2 | 0 / 2 | 0 / 1 | 0 / 4 | 0 / 0 |
| start dip / sprint pitch | 3.7 / -2.2 | 3.7 / -2.2 | 3.7 / -2.2 | 3.7 / -2.2 | 3.7 / -2.1 | 3.7 / -2.0 |
| tracks F / R | 387 / 381 mm | 383 / 382 | 384 / 382 | 383 / 383 | 385 / 385 | 385 / 385 |
| hips F / R | -0.6 / -1.3 deg | -0.9 / -1.3 | -0.9 / -1.2 | -0.9 / -1.2 | -0.8 / -1.0 | -0.7 / -0.9 |
| rear wheel behind its hip | 173 mm | 179 | 178 | 179 | 180 | 181 |
| time at limit, wheel / knee / thigh | 33.2 / 51.0 / 13.7 % | 25.9 / 51.4 / 16.5 | 24.6 / 51.3 / 16.4 | 24.3 / 51.7 / 17.0 | 23.7 / 52.3 / 17.1 | 23.0 / 52.9 / 17.8 |
| wheel top speed | 40.6 rad/s | 40.5 | 40.6 | 40.9 | 41.2 | 41.2 |
| tyre load p99 | 605 N | 608 | 608 | 602 | 598 | 593 |

No fall and no contact without delay for any of them. tl reproduces GPT's `lv` build (6.356, 17.74 s on 12 seeds).
Each further 5 % of stride adds less peak (+0.046, +0.039, +0.025 m/s on the mean of both seed banks) and about
the same cost in knee time at the limit (+0.4, +0.6, +0.6 points).

**Second bank, noise seeds 36-71** (added because the worst seed and the delayed contacts are single-seed events)

| | m3 | tl | t05 | t10 | t15 |
|---|---|---|---|---|---|
| peak, 0 / 30 ms | 6.201 / 6.060 | 6.363 / 6.134 | 6.411 / 6.115 | 6.451 / 6.092 | 6.477 / 6.063 |
| 100 m, 0 / 30 ms | 18.01 / 18.88 s | 17.73 / 18.98 | 17.64 / 18.99 | 17.56 / 19.03 | 17.52 / 19.13 |
| wheel distance, worst of 36, 0 / 30 ms | 287.3 / 170.3 mm | 284.7 / 173.1 | 281.5 / 194.0 | 284.9 / 171.7 | 281.9 / 191.1 |
| self-contacts on the dash, 0 / 30 ms | 0 / 3 of 36 | 0 / 1 | 0 / 0 | 0 / 3 | 0 / 0 |

**Wheel distance over every seed measured** (each seed's closest approach on the dash; 72 seeds, the k variants and
m5 36)

| | m3 | m5 | tl | tlk | t05 | t10 | t10k | t15 | t15k |
|---|---|---|---|---|---|---|---|---|---|
| no delay: median | 292 mm | 293 | 293 | 297 | 290 | 292 | 293 | 292 | 293 |
| no delay: 5th percentile | 287.0 | 287.8 | 287.6 | 291.5 | 284.0 | 286.6 | 285.5 | 286.0 | 288.0 |
| no delay: worst seed | 282.6 | 286.1 | **278.5** | 289.4 | 281.5 | 284.6 | 281.5 | 281.9 | 287.7 |
| 30 ms: median | 206.5 | 207 | 207 | 214.5 | 204 | 207 | 211.5 | 209 | 212 |
| 30 ms: 5th percentile | 182.6 | 195.5 | 191.6 | 203.2 | 194.0 | 181.1 | 193.8 | 192.0 | 184.2 |
| 30 ms: worst seed | 170.0 | 184.5 | 173.1 | 198.2 | 179.0 | 169.6 | 168.5 | 187.1 | 173.5 |
| self-contacts at 30 ms | 5 of 72 | 2 of 36 | 3 of 72 | 0 of 36 | 1 of 72 | **7 of 72** | 1 of 36 | **0 of 72** | 3 of 36 |
| peak / 100 m, no delay | 6.200 / 18.02 s | 6.374 / 17.70 | 6.364 / 17.73 | 6.352 / 17.76 | 6.410 / 17.64 | 6.449 / 17.56 | 6.448 / 17.57 | 6.474 / 17.52 | 6.471 / 17.53 |
| peak / 100 m, 30 ms | 6.060 / 18.90 s | 6.137 / 18.84 | 6.127 / 18.98 | 6.126 / 18.97 | 6.113 / 19.02 | 6.088 / 19.02 | 6.075 / 19.06 | 6.059 / 19.09 | 6.069 / 19.11 |

What the two banks show:
- Means repeat from bank to bank (peak within 0.014 m/s, 100 m within 0.08 s). The worst seed does not: m3's own
  worst-of-36 is 282.6 mm on one bank and 287.3 on the other. A difference under about 5 mm between two
  worst-of-36 numbers cannot be told from chance with this test.
- Typical stride: every teacher keeps m3's distance (median 292 to 297 mm against 292) except t05 (stride without
  a knee offset), which is 2 mm closer. The shorter front knee is a wheel-distance lever: 0.015 rad on the lead
  teacher gives
  +4 mm typical without delay and +7.5 mm at 30 ms, for 0.012 m/s of peak and 1.0 point of knee time at the limit.
- tl's 278.5 mm is one stride on one seed of 72, at metre 98 (re-run on the laptop: one sample of 889, next lowest
  287; m3 on the same seed 289). Its other 71 seeds are at 285 or above.
- Delayed self-contacts have no trend in stride or knee offset: 3, 0, 1, 7, 1, 0, 3 across the seven teachers
  (15 of 396 dashes, 3.8 %; m3 5 of 72, 6.9 %). t10 against t15 is 7 against 0 of 72 (p = 0.013 for that one pair,
  the largest contrast among seven teachers), but each one's nearest neighbour reverses it (t10k 1 of 36, t15k 3 of
  36). As a family the teachers are not worse than m3 under delay; this test does not rank them.
- With 30 ms of delay all teachers are slower than m3 over 100 m (18.97 to 19.11 s against 18.90), more so with more
  stride. Cause as in section 14: the line hold keeps the yaw command above 0.1 rad/s for most of the delayed sprint,
  so the hard yaw gate switches the rule off and on. m5, the trained copy of the lead, did not copy that gate and is
  faster than m3 at 30 ms (18.84 s).

**Obstacle group at the top command, noise seeds 0-11, 16 independent runs per seed, paired with m3**

| | m3 @2380 | t10 | t15 |
|---|---|---|---|
| passed, of 192 | 156 | 159 | 160 |
| cases lost / gained against m3 | - | 1 / 4 | 0 / 4 |
| per seed against m3 (95 % interval; p) | - | +0.25 of 16 (-0.08 .. +0.58; 0.38) | +0.33 (+0.08 .. +0.58; 0.13) |
| falls / stuck / self-contacts | 3 / 2 / 31 | 3 / 2 / 28 | 3 / 2 / 27 |
| uneven 4 cm, 8 cm, bars, blocks (of 36); step (of 12); mixed (of 36) | 36, 34, 36, 29; 7; 14 | 36, 34, 36, 30; 7; 16 | 36, 34, 36, 30; 7; 17 |
| raw count on seeds 0-5, of 108 (as in section 12) | 85 | 88 | 88 |

The veto does what it was built for. Without it the same stride scored 84 (10 %) and 79 (15 %) of 108 with 2 and 3
falls (section 12); with it both stride teachers hold m3's outcomes case by case (1 and 0 cases lost).

**Pushes and the delay / noise / gains group** (noise seeds 0 1 2): t10 20 / 21 / 21 of 23, t15 20 / 21 / 20, m3
23 / 23 / 23; delay group 11 / 11 / 11 of 11 for all three. Every push miss is a push at the top speed marked "not
recovered"; none is a fall or a contact. Six such pushes traced on the laptop for each (`push_trace.py`):

| | m3 | m5 | t10 | t15 |
|---|---|---|---|---|
| speed before the push | 6.09 | 6.24 | 6.30 | 6.34 |
| mean speed 1-4 s after | 5.63 | 5.68 | 5.64 | 5.64 |
| lowest half second | 5.43 | 5.50 | 5.45 | 5.45 |
| speed 4-6 s after | 5.88 | 5.93 | 5.90 | 5.89 |
| largest pitch / roll after (mean of six) | 5.8 / 8.9 deg | 6.5 / 9.2 | 6.2 / 9.1 | 6.1 / 8.7 |
| sideways move, mean / largest of six | 0.60 / 0.69 m | 0.61 / 0.76 | 0.61 / 0.79 | 0.62 / 0.81 |
| its own tolerance (1.5 x the speed error before the push) | 1.37 m/s | 1.15 | 1.06 | 1.01 |
| recovered by its own tolerance / by 1.33 m/s for all | 6 / 6 of 6 | 3 / 6 | 3 / 6 | 3 / 6 |

Same picture as for p1 and m5 (sections 11, 13): after the push the teachers travel as fast as m3 and miss only a
tolerance that tightens because they were faster before it. The largest sideways move is 0.10 to 0.12 m more.

**Verdict per teacher against section 7** (child of m3; both banks where there are two)

| gate | tl | t05 | t10 | t15 |
|---|---|---|---|---|
| faster than m3, no delay (72 seeds) | yes: +0.16 m/s, -0.29 s | yes: +0.21, -0.38 | yes: +0.25, -0.46 | yes: +0.27, -0.50 |
| faster than m5 @2420 | **no:** -0.01 m/s, +0.04 s | +0.04, -0.06 | +0.07, -0.13 | +0.10, -0.18 |
| wheel distance not below m3's worst (282.6), no delay | **no:** 278.5 on one seed of 72 | first bank yes (+0.2), second **no** (281.5) | yes on both banks (+2.0) | first bank yes (+0.6), second **no** (281.9) |
| wheel distance not below m3's worst (170.0), 30 ms | yes | yes | **no** by 0.4 mm on the first bank | yes (+17) |
| delayed self-contacts at most 2 of 36, reject at 5 | 2, 1 | 1, 0 | **4, 3** (m3 itself 2, 3) | 0, 0 |
| dip at most 3.8, pitch not more nose-up than -2.3 | yes | yes | yes | yes |
| tracks within 5 mm, hips within 0.5 deg | yes | yes | yes | yes |
| rear wheel behind its hip within 5 mm of m3 | 5 | **6** | **7** | **8** |
| knee time at limit not above 51 % | **51.3** | **51.7** | **52.3** | **52.9** |
| wheel top speed (m3 40.6; decision 2) | 40.6 | 40.9 | 41.2 | 41.2 |
| 100 m at 30 ms not slower than m3 (18.90; decision 6) | **18.98** | **19.02** | **19.02** | **19.09** |
| obstacle group not below m3 | not run (same rule as `lv`, section 15) | not run | yes | yes |
| pushes 23 of 23 | not run | not run | **20 / 21 / 21**, relative tolerance only | **20 / 21 / 20**, the same |
| delay / noise / gains 11 of 11 | not run | not run | yes | yes |

In words:
- **tl** (the m5b teacher) is not faster than m5 and has the one low stride. Nothing here speaks for training m5b.
- **t05** is the only teacher whose typical stride is closer than m3's, and its gain over m5 is 0.06 s. Out.
- **t10** and **t15** both keep m3's obstacle outcomes, pushes as m5, the delay group, dip, pitch, tracks and hips.
  Both miss: knee time at the limit (+1.3 and +1.9 points over m3), wheel top speed 41.2, rear wheel 7 and 8 mm
  further back, 100 m at 30 ms 0.12 and 0.19 s slower than m3 as teachers. On the two single-seed gates they swap:
  t10 holds the wheel-distance rule without delay on both banks and has the most delayed contacts (7 of 72, m3 5);
  t15 has no delayed contact in 72 dashes and falls 0.7 mm under m3's worst seed on the second bank.

**Teacher I would copy as run m6: t10, into m3 @2380.** (Training needs the team lead's go; nothing was trained here.)
- Why 10 % and not 15 %: the last 5 % of stride adds the least speed (+0.025 m/s, 0.04 s) for the same knee cost as
  the steps before it, costs 0.07 s more at 30 ms and leaves no peak gain over m3 at 30 ms (6.059 against 6.060;
  t10 6.088). It is also the larger change for the network to learn, and the obstacle score drifted down with the
  length of the m5 copy. t10 is the stride teacher that holds the no-delay wheel-distance rule on all 72 seeds.
- What speaks against it, plainly: its delayed self-contacts (4 and 3 of 36; m3 2 and 3; t15 0 and 0). The count has
  no trend across the family, so I read it as m3's level, not as a property of 10 %. If the delayed dash is weighted
  above the worst-seed rule, t15 is the pick; t10k (same stride, knee 0.015) had 1 of 36 and a better delayed tail
  but a 281.5 mm worst seed and no obstacle or push screen.
- Why start from m3 @2380 and not m5 @2420: the teacher is m3 plus rules, so on every row where the rules are off
  (all obstacle rows, everything below command 5.5, the start) the label is m3's own output. From m3 the copy error
  there starts at zero and the hold target (`XT_S3_ANCHOR_INIT=1`) is the teacher's base. From m5 the run would
  first have to undo m5's small differences, and m5 carries the open obstacle point (296 against 304 of 384, falls
  14 against 9). m5 learned the lead from m3 within 10 actor updates, so starting from m3 costs no time. One copy
  from m3 with t10 also answers the m5b question (does a veto teacher's student keep m3's obstacle outcomes).
- Recipe as decided in section 14: 10 critic-only + 30 actor updates, a checkpoint every 5, pick early, then 36-seed
  dashes at both delays on two banks, the obstacle group on 24 noise seeds paired with m3, pushes, delay group.
- Expected, not measured: about 6.40 to 6.45 peak and about 17.6 s if the copy is as close as m5's was (m5 reached
  its teacher's flat numbers; its worst-seed wheel distance was 1.8 mm under its teacher's, which would put m6 at
  m3's worst seed, not above it).

**Not measured here:** obstacle and push groups of tl, t05 and the k variants; the old braking law; the battery of
93; the landing audit at the physics rate (the 50 Hz tyre load p99 falls with the stride, 608 to 593 N); m5 on the
second seed bank. The teachers' 30 ms numbers include the hard yaw gate, which a trained copy did not reproduce
(section 14), so m6's delayed numbers have to be measured on the trained network. The knee time at the limit is the
subject of the main session's motor-limit work (governed versions of these same teachers); not screened here.


## 17. Motor limits: the rear knee's 51 % and the wheel's 40.5 rad/s (30 Nov, about 12:25-13:40, no training)

the team lead on the m5 card's line "rear knee asked for 95 % or more of its limit in 51 % of the sprint; wheel speed peaks at
40.5 rad/s": **"fix this while you also add speed. I am happy with around less than 6.5"**. Everything below is
wrappers and measurements; nothing was trained. Laptop numbers are one noise seed unless said (physics-rate log of a
flat 100 m dash, window 25-100 m, `tools/knee_prof.py`, `knee_prof2.py`); Mars numbers are 36 seeds with the team lead's own
eval for the limit shares (`tools/gsearch.sh`). Four reviewers checked the work (`collab/brawl193/review195/*.md`).

### 17.1 What the 51 % is made of (m5 @2420, both seeds; reviewer `duty_physics` recomputed 27 / 16 / 8)

| part of the rear leg's stride (247 ms) | points of the 51 | what happens |
|---|---|---|
| swing fold | 27-28 | the policy puts the knee target 0.8-1.1 rad ahead; the knee folds at a steady 11.4 rad/s on the falling torque curve (limit ~11 N m) while the PD asks for 20-35 N m |
| after push-off | 16 | the knee is flung out at 14-17 rad/s, above the motor's no-load speed (12.2 rad/s), until it meets the straight stop; the limit there is zero in both directions, so any request counts |
| rest (end of the extension before touchdown, fold entry) | 7-8 | |

- In the push itself (first 40 ms on the ground) the knee is at about 53 % of its limit.
- Front knee 20 %, front / rear thigh 17 / 5 %, wheels 22-25 %: all inside the 35 % rule.
- The number depends on the window: 51 % on 25-100 m and in the team lead's steady window at command 7, 46.5 % over the whole
  dash after the run-up.
- Why a request rule cannot be free: the target is held for 20 ms, and with the knee moving at w the request changes
  by 40 x w x 0.02 = 0.8 w N m inside one step (8.7 N m measured at 11.4 rad/s), as much as the limit there. A fold
  whose request stays under 95 % of the limit at every instant can run at about 11.0 rad/s at best (10.8 with a
  0.2 rad/s margin for the +-0.5 rad/s speed noise), and only if the request sits exactly at the cap.
- The 16 points above no-load cannot be removed by any rule on the request. Only a different push-off removes them.

### 17.2 Rules on m5, laptop (m5 itself: sprint speed 6.27 m/s, rear knee 51.2 %)

| rule (`tools/gov6.py`, `gov7.py`) | rear knee | sprint speed |
|---|---|---|
| cut the knee target so that the request stays inside the curve (0.9 / 0.3) | 22.8 % | 5.85 |
| same, fold only / extension only | 27.3 % / 42.9 % | 5.96 / 6.02 |
| force the fold to ride the allowed torque | 17.8 % | 5.51, leg cycle moves to a tucked range |
| same with a release at the normal fold depth | 22-35 % | 5.76-6.00 |
| **hidden governor**, fold only (0.93 / 0.2) | 30.6 % | 6.08 |
| hidden governor retuned (0.945 / 0), reviewer `alternatives`, two seeds | 34.3 / 34.9 % | 6.15 / 6.15 |
| hidden governor with an exact repair (stateful cache, reviewer `gov7_code`), 0.93 / 0.2 and 0.945 / 0 | 34.7 / 37.4 % | 6.16 / 6.21 |

- Why the plain rules cost 0.3-0.45 m/s: the policy's knee output follows its own last action (+0.35 per unit on the
  newest history frame, +0.55 over all six). Once the issued target is pulled back it asks for less and less
  (lead 1.1 -> 0.5 rad, a third of the torque the motor still has).
- Margin test (`XT_KNEE_SPD` in the laptop actuator copy): m5 with a knee MOTOR 5 / 10 % slower than the organiser's
  curve does 6.27 / 6.19 peak (-0.10 / -0.16 m/s), no fall; 5 % faster +0.03. The 51 % is not a cliff.
- Hidden governor = squash the motoring request to G x limit(|dq| + margin) and, before the base policy runs, put back
  into its last-action history the action it would have issued (recovered by inverting the squash with that step's
  own angle and speed, which are in the history). Reviewer: the frame pairing is right, but the repair fails on
  60-64 % of the governed steps (the wheel-speed gate sits in its fade band 24-39 % of the sprint; requests above
  3.3 x the cap are clipped by the inverse). With an exact repair the speed rises and so does the knee share: the
  points come from how hard the fold is driven, not from the hiding.
- Along every variant the trade is the same: about 0.02 m/s per knee point below ~40 %. At 35 % a wrapper on this gait
  is about 0.12 m/s below its own base.

### 17.3 Governed teachers on Mars (36 seeds, flipped law, wrappers on m3; `gg_dash.txt`, `gh_dash.txt`)

| | peak 0 / 30 ms | 100 m 0 / 30 ms (s) | worst wheel distance 0 / 30 ms (mm) | pitch | wheel / knee / thigh at limit (%) | wheel max |
|---|---|---|---|---|---|---|
| m3 @2380 | 6.199 / 6.060 | 18.02 / 18.92 | 282.6 / 170.0 | -2.2 | 33.2 / 51.0 / 13.7 | 40.6 |
| m5 @2420 | 6.374 / 6.137 | 17.70 / 18.84 | 286.1 / 184.5 | -2.2 | 25.9 / 51.4 / 16.5 | 40.5 |
| t10 (lead + stride 10 %) | 6.448 / 6.083 | 17.57 / 19.02 | 284.6 / 169.6 | -2.1 | 23.7 / 52.3 / 17.1 | 41.2 |
| gl = lead + governor 0.93 / 0.2 | 6.194 / 5.821 | 18.12 / 19.29 | 279.4 / 167.4 | -1.1 | 23.8 / 30.4 / 13.2 | 40.6 |
| g10 = t10 + governor 0.93 / 0.2 | 6.269 / 5.776 | 18.01 / 19.44 | 278.5 / 171.4 | -0.7 | 21.6 / 31.4 / 14.6 | 40.9 |
| g15 = t15 + governor 0.93 / 0.2 | 6.295 / 5.767 | 17.98 / 19.51 | 275.3 / 188.5 | -0.5 | 22.5 / 30.6 / 12.9 | 40.5 |
| g10b = t10 + governor 0.95 / 0.1 | 6.314 / 5.825 | 17.90 / 19.46 | 277.9 / 171.0 | -1.0 | 23.0 / 33.1 / 15.2 | 40.8 |

- The knee rule is met (30-33 %) and the dip stays 3.7. The price at no delay is 0.13-0.18 m/s of peak against the
  same teacher without the governor; g10b is 0.06 under m5.
- With 30 ms delay the governed teachers do 5.77-5.83 (m3 6.06). Reviewer: the request is sized on a state that is
  30 ms old when it lands, so a motoring request turns into a braking one against a limit of ~10 N m.
- Worst-seed wheel distance is 4-7 mm under m3's (bank-to-bank noise of that number is about 5 mm, section 16).
- Side effect found by the reviewer in the laptop logs: 7-23 short ground strikes of a REAR wheel per dash 40-90 ms
  into its swing (200-336 N for 1-5 ms); m5 has none. They are what throws the rear wheel joint speed to 42-43 rad/s
  in those runs. The slower fold lifts the wheel later.

### 17.4 The wheel above 40 rad/s

- It is the wheel JOINT speed (wheel against calf) and it is not the motor driving it: free spin is exactly 40.0.
  On the speed line it happens in the first 20 ms after a FRONT touchdown: the calf stops rotating when the tyre
  lands, the wheel keeps its spin. Peak against the front thigh's backward speed at touchdown: r = -0.93 over 193
  touchdowns; 55 % of m5's front touchdowns pass 40 (t10: 78 %), by at most 1.4 rad/s, for at most 26 ms.
- A cap on the wheel drive does not remove it (Mars, 36 seeds, `gh_dash.txt`, `gi_dash.txt`):

| t10 with | peak | 100 m (s) | wheel max |
|---|---|---|---|
| no cap | 6.448 | 17.57 | 41.2 |
| all wheels, no drive above 39 (fade from 38) | 6.418 | 17.64 | 41.0 |
| front wheels, no drive above 38.2 | 6.391 | 17.70 | 41.1 |
| front wheels, no drive above 37.4 | 6.341 | 17.82 | 40.3 |

- A front knee that extends ~4 ms later raises the thigh speed at touchdown (2.2 -> 3.0 rad/s) and cuts the front
  touchdowns above 40 from 78 % to 6 % on the laptop, but on Mars the official wheel max got worse (42.4, the wheel
  now overshoots in the air) and the worst wheel distance fell to 263.5 mm. Rejected.
- So "never above 40.0" costs more than 0.11 m/s on this gait and was not reached by anything tried.

### 17.5 Where this leaves the order

- **Fix and more speed together: not found, and the reviewers found no way either.** At the 35 % edge the best
  wrapper is about 0.05 m/s under m5; at 31 % about 0.10-0.15 under.
- Speed line: t10 copied into m3 (section 16), expected about 6.40-6.45, knee 52 %, wheel 41.2.
- Legal-knee line: t10 + governor 0.95 / 0.1, teacher 6.31 / 17.90 s with knee 33 %; open: 30 ms delay (5.83), rear
  wheel strikes in swing, worst wheel distance, obstacles and pushes (chain123), and whether a copy keeps the knee
  number (earlier rear-knee copies reached 42-65 % of a knee rule; reviewer `student`: needs ~90 %, or a one-sided
  knee-request bound in the trainer next to the existing wheel bound, which is a trainer change).
- A gait that keeps the knee under its no-load speed in the push-off is a training job, not a wrapper.

### 17.6 After the review: the governor behind the obstacle gates (`tools/gov9.py`, 13:50-14:15, no training)

The first governed teachers had no veto and no shake gate, and on obstacles they were not neutral: g10b against m3
on six noise seeds passed 77 = 77 of 96 independent runs, but 9 were lost and 9 gained and the falls were 3 against 1
(`egj_gb.txt`; pushes 21 / 22 / 22 of 23, delay group 11 / 11 / 11, `egj_gbd.txt`). `gov9.py` puts the governor
behind the inner teacher's estimator veto and the shake gate and lowers its wheel-speed band to 24:30 rad/s, so that
it is fully on in the sprint (gov7's band 30:36 left it half on in 24-39 % of the sprint steps).

- On recorded obstacle runs (4715 policy steps below 4.5 m/s from three m3 runs) the gated governor changes the
  output on 0 steps; on the flat sprint it acts on 682 of 711 steps above 5.5 m/s.
- Mars, 36 seeds, flipped law (`gk_dash.txt`):

| | peak 0 / 30 ms | 100 m 0 / 30 ms (s) | worst wheel distance 0 / 30 ms (mm) | pitch | rear track (mm) | wheel / knee / thigh at limit (%) | wheel max |
|---|---|---|---|---|---|---|---|
| k10 = t10 + gated governor 0.95 / 0.1 | 6.182 / 5.806 | 18.16 / 19.29 | 272.7 / 179.5 | -0.2 | 374 | 23.0 / 31.4 / 9.7 | 40.3 |
| k15 = t15 + same | 6.182 / 5.789 | 18.15 / 19.38 | 272.1 / 176.1 | +0.0 | 375 | 19.4 / 31.2 / 7.5 | 40.4 |
| k10c = t10 + gated governor 0.98 / 0.0 | 6.236 / 5.847 | 18.08 / 19.26 | 271.9 / 169.3 | -0.3 | 375 | 21.3 / 32.3 / 9.5 | 40.5 |
| k15c = t15 + same | 6.232 / 5.841 | 18.06 / 19.32 | 272.0 / 183.6 | -0.1 | 376 | 21.4 / 31.7 / 7.7 | 40.3 |

- With the governor fully on, the knee-legal teacher is at m3's speed (6.18-6.24 against 6.199), not m5's, and its
  worst wheel distance is 10 mm under m3's 282.6 (rear wheels 16-18 mm further forward, rear track 8 mm narrower):
  outside the ~5 mm noise of that number, so it breaks "wheels never closer". The trunk runs level (pitch 0).
  gov7's 6.27-6.31 was a governor that was half off for a quarter to two fifths of the sprint.
- "Decode" instead of the exact inverse (read any issued request above 0.6 x cap as "the base asked for 2.8 x cap",
  to be robust to the student's sampled last actions): worse in closed loop, 5.93 against 6.09 mean sprint speed on
  the laptop at the same knee share. Dropped.
- Label noise in training (the worry of reviewer `student`): on governed sprint states (603 steps of the governed
  teacher's own dash), noise of 0.18 action units on the rear-knee last-action entries moves the governed teacher's
  labels by 0.131 (rear knee, 90th percentile) and 0.080 (rear thigh) against 0.122 and 0.068 for the plain teacher,
  mean shift 0.004 or less. So the labels are about as noisy as an ordinary teacher's; the exact inverse is usable.

**So the knee rule on this gait, with everything gated as it must be: peak about 6.2, 100 m about 18.1 s, wheels
10 mm closer, 5.8 with 30 ms delay.** The speed line stays 6.448 / 17.57 s with the knee at 52 %.

### 17.7 New target from the team lead (14:05): "a speed b/w 6.3 to 6.4 is acceptable to me without hitting limits and that 35% can be relaxed to 40%"

A lighter governor: cap = G x limit with G above 1 (the request starts a step above the 95 % line and falls under it
inside the step), still behind the veto and the shake gate (`gov9.py`, `km=0`, fold only, exact input repair).
All rows: wrappers on m3 @2380 with the t10 rules (lead 0.2, rear-thigh stride 10 %), Mars, 36 seeds, flipped law,
the team lead's eval for the limit shares and the wheel max (`gm_dash.txt`, `gn_dash.txt`, `go_dash.txt`, `gp_dash.txt`).

| teacher | peak 0 / 30 ms | 100 m (s) | worst wheel distance 0 / 30 ms | pitch | wheel / knee / thigh at limit (%) | wheel max |
|---|---|---|---|---|---|---|
| G 1.05 | 6.257 / 5.878 | 18.03 | 272.4 / 171.6 | -0.4 | 23.8 / 32.9 / 9.8 | 40.2 |
| G 1.15 | 6.289 / 5.912 | 17.97 | 272.1 / 172.6 | -0.6 | 25.1 / 33.7 / 10.4 | 40.2 |
| G 1.25 | 6.332 / 5.936 | 17.88 | 274.7 / 176.2 | -0.8 | 24.8 / 35.1 / 11.9 | 40.4 |
| G 1.275 | 6.337 / 5.943 | 17.87 | 273.1 / 167.2 | -0.8 | 25.6 / 35.4 / 10.6 | 40.3 |
| G 1.30 | 6.338 / 5.945 | 17.87 | 273.3 / 169.8 | -0.9 | 24.4 / 42.6 / 16.4 | 40.6 |
| G 1.40 | 6.358 / 5.963 | 17.83 | 275.4 / 164.8 | -1.0 | 25.1 / 40.8 / 14.6 | 40.5 |
| G 1.30 + rear thigh 0.02 / 0.03 / 0.04 rad back | 6.346 / 6.345 / 6.340 | 17.83 | 277.8 / 278.3 / 281.8 | -1.7 / -2.1 / -2.5 | knee 44.0 / 43.4 / 44.4 | 40.7-40.8 |
| G 1.25 + rear thigh 0.02 / 0.03 back | 6.341 / 6.338 | 17.85 | 279.7 / 281.8 | -1.6 / -2.0 | knee 40.8 / 43.1 | 40.9 / 40.5 |
| G 1.25 + front knee 0.025 rad shorter (a25f) | 6.345 / 5.919 | 17.86 | 276.3 / 184.1 | -0.7 | 25.8 / 31.9 / 8.4 | 40.0 |
| G 1.20 + front knee 0.035 shorter (b20f35) | 6.340 / 5.903 | 17.87 | 280.1 / 173.1 | -0.6 | 25.3 / 33.4 / 11.3 | 40.4 |
| **G 1.25 + front knee 0.035 shorter (b25f35)** | **6.334 / 5.908** | **17.88** | **284.0 / 175.1** | -0.6 | 25.6 / **33.7** / 11.5 | 40.3 |
| G 1.20 / 1.25 + front knee 0.045 shorter | 6.345 / 6.348 | 17.85 | 281.1 / 280.9 | -0.5 | knee 43.0 / 40.4 | 41.0 / 40.7 |

- The knee share has two levels, 32-35 % and 40-44 %, and small changes switch between them (G 1.275 -> 1.30, any
  rear-thigh-back trim, front knee 0.035 -> 0.045). On the higher level the thigh share is higher too (15-18 %
  against 8-12 %) at the same speed. So the teacher must sit well inside the lower level.
- Rear thigh back restores the wheel distance (+1.5 mm per 0.01 rad) but lifts the knee share to the higher level and
  costs 0.03-0.05 m/s per 0.01 rad at 30 ms. A shorter front knee restores it without that: per-seed worst wheel
  distance of b25f35 = 284 284 284 lowest three, median 289.0 (m3: 283 287 287, median 293.0); at 30 ms worst 175,
  median 219.5 (m3 170, 206.5).
- The same teacher on four laptop dashes with the physics-rate logger (dash with heading hold, window 25-100 m):
  rear knee 37-39 % per leg (m5 on that measure: 51 %), wheel joint speed peaks 41.3-42.5 rad/s at the physics rate
  (m5 41.4). the team lead's eval (straight command, policy-rate samples) reads 33.7 % and 40.3 for it.
- Misses of b25f35, plainly: 30 ms delay (peak 5.908 against m3's 6.060, 100 m 19.26 against 18.92 s), wheel max
  40.3 by the official measure, and the knee number sits 5 points higher on the dash measure than on his.
- Reviewer-built launcher and checkpoint screen for the copy run: `collab/brawl193/m6prep/` (`mars_m6.sh`, copied to
  `collab/tools`; `chain_m6_screen.sh`, `m6_table.py`, notes). Codex's round 195 (`collab/195_codex_reply.md`, written
  before the new target) prefers a copy with a one-sided knee-request bound on the student's own mean
  (`brawl193/codex/student-knee195.patch`, not applied); forecast 6.20-6.32 for a student in the low thirties.

### 17.8 Runs m6 and m7: plain copies of teacher b25f35 (30 Nov 15:20-16:30, the team lead's go for each)

Recipe as m5 (labels on rows commanded above 5, copy weight 1000, LR 2e-5, flipped braking on 75 % of envs), teacher
`pkg_ps_b25f35`, 10 critic-only + 70 actor updates, labels blended in over the first 15 actor updates, hold target =
start checkpoint. m6 started from m3 @2380 (checkpoints 2390-2459), m7 from m5 @2420 (2430-2499). Launcher
`collab/tools/mars_m6.sh` (`XT_M6_INIT_RUN / XT_M6_INIT_CK` pick the start), screen `collab/brawl193/m6prep/
chain_m6_screen.sh` (results in `m6prep/out_m6`, `out_m7`). Mean action std of both: 0.237 (frozen).

| Mars, 36 seeds, flipped law | peak 0 / 30 ms | travelling | 100 m (s) | worst wheel distance 0 / 30 ms | delayed self-contacts | rear knee at limit (worst leg) | thigh | wheel max |
|---|---|---|---|---|---|---|---|---|
| teacher b25f35 | 6.334 / 5.908 | 6.186 | 17.88 | 284.0 / 175.1 | 2 | 33.7 % | 11.5 % | 40.3 |
| m6 @2420 | 6.256 / 5.969 | 6.150 | 17.94 | 283.8 / 181.9 | 2 | 41.8 % | 12.5 % | 40.4 |
| m6 @2440 | 6.248 / 5.959 | 6.145 | 17.95 | 285.1 / 170.7 | 1 | 42.1 % | 12.5 % | 40.7 |
| m6 @2450 | 6.259 / 5.948 | 6.155 | 17.93 | 283.2 / 174.5 | - | 42 % | - | - |
| m7 @2450 | 6.258 / 5.981 | - | - | 284.3 / 178.7 | 3 | 42.0 % | 12.9 % | 40.5 |
| m7 @2480 | 6.239 / 5.945 | - | - | 284.1 / 177.9 | 1 | 41.8 % | 12.7 % | 40.5 |

- Every checkpoint of both runs lands at peak 6.24-6.26 and knee 42-43 %: outside the 6.3-6.4 / 40 % window on both
  counts, and independent of the start checkpoint (the m5 start did not keep m5's speed).
- Training log: the copy reaches a plateau after ~25 actor updates (share of the teacher's change taken over, m6:
  rear knee 0.45, rear thigh 0.57, front knee 0.72; RMS error to the teacher 0.07 action units on teacher rows).
- Physics-rate log of m6 @2420 against its teacher on the same seed: equal travelling speed (6.123); the student's
  fold asks 23 / 18 N m in its first 20 ms where the teacher asks 17 / 11 (limit 10-11), and less than the teacher
  afterwards: a smoothed knee rule. Rear knee 40.9 % against 38.0 % on that noisy dash.
- the team lead's eval has no sensor noise: the teacher's 33.7 % there is 37-39 % with noise; the students read 41-42 % on both.
- Half of the peak gap to the teacher is speed ripple (0.067 against 0.041 m/s), not travelling speed.
- Obstacles, m6 checkpoints paired with m3 on six seeds (96 independent runs; m3 77, falls 1): 2410 76 (falls 7),
  2420 75 (4), 2430 71 (3), 2440 78 (2), 2450 74 (2), 2459 72. Not better than m3; more falls.
- Organiser on Discord the same afternoon: mean_action_std under 0.3 (ours 0.237); derating applies to SUSTAINED peak
  torque, not brief periodic peaks; deployment "mostly" needs zero falls and zero self-contacts in sim. Peak-torque
  numbers (`collab/tools/peak_hold.py`): only the front thigh is near peak (>= 90 % of peak 16-21 % of the sprint in
  stretches of 45-57 ms, RMS 65-69 % of peak); with all motors at 80 % / 70 % torque m5 does 5.98 / 5.69 and m6
  5.93 / 5.68, no fall.

Tools: `collab/tools/knee_prof.py`, `knee_prof2.py`, `td_front.py`, `gov6.py`, `gov7.py`, `gov9.py`, `mars_gsearch.sh`
(two-stage teacher build on Mars), `chain120.sh`-`chain123.sh`; logs `kp_*` under `rith-eval-local/out`; results
`knee_prof_*.txt`, `margin_*.txt`, `ps_gg.txt`, `ps_gh.txt`, `ps_gi.txt`; laptop evaluator copy with the substep
logger `rith-eval-local/scripts/eval_scenario_dhav1w_sub.py`; `_actuator.py` there has `XT_KNEE_TQ`, `XT_KNEE_SPD`.
Mistakes of mine in this stretch: four laptop evaluators with physics logging ran the laptop out of memory (12:55,
the other chain died); I overwrote a running `chain111.sh` of the parallel screen and killed it (Mars untouched); my
first cause for the rear-wheel bursts (50 Hz torque ripple) was wrong, the reviewer found the ground strikes.
