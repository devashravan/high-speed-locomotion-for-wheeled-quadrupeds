# Speed gain plan on top of p2 @2160 (28 Nov 2026, evening)

Status: **plan only.** Nothing here is trained. Measurements and wrapper probes need no training; every training step
waits for the team lead's go. Codex's review is in section 7.

## 1. Where the sprint stands

| Quantity (p2 @2160, flat dash, command 7) | Value |
|---|---|
| Mean peak of 12 seeds, no delay / 30 ms | 6.051 / 6.023 m/s |
| Held speed | about 5.96 m/s (command 6.5 gives 5.91, command 6 gives 5.77) |
| Wheel rim ceiling (40 rad/s x 0.086 m) | 3.44 m/s |
| Wheel speed used | 39.8 rad/s, at 97 % of its torque-speed line in stance |
| Share of the run at >= 95 % of the limit: wheel / knee / thigh | 17.8 / 26.3 / 3.3 % (rule: 35 %) |
| Wheel spacing front-rear / dash gap | 380 / 295 mm, 283.6 mm (gates) |

Motor roles in the sprint (`collab/tools/s2_power_c7.txt`; tick-approximate, to be redone at the physics rate):

| Motor | What it does now | Room left |
|---|---|---|
| Hip (abduction) | idle, about 10 N m, about 1 W | none useful for straight speed |
| Thigh | brake and strut: 36-37 of 38.7 N m, +8-12 W, -50 to -76 W, never above about 9.5 rad/s | torque: almost none; speed: a lot (the curve allows 320-380 W) |
| Knee | the engine: +53-60 W each | limited by the 35 % rule (26.3 % used) |
| Wheel | about 300 of 566 W; front wheels brake on balance (-1.5 N each), rear wheels push (+1.8 N each) | speed: none (cap 40); braking loss: to be measured |

## 2. The physics that sets the limit

In stance the tyre must roll on the ground, so at every instant

`trunk speed = rim speed + speed at which the leg sweeps the axle backwards under the trunk`

- With pure rolling, the wheel at its full 40 rad/s and no calf rotation, 6.0 m/s needs the legs to sweep the axle
  back at 2.56 m/s; 6.5 needs 3.06 (+20 %), 7.0 needs 3.56 (+39 %). Our rough measurement at 5.96 m/s gives
  5.96 - 3.66 = 2.30 m/s, because the wheel sits on the calf and the calf's own rotation adds rim speed, and because
  the tyre may slip. The exact split (axle movement, calf rotation, wheel spin, slip) is step 1.
- Sweep speed x stance time = stroke length. A longer stroke brings the front wheel back towards the rear wheel, but
  the spacing depends on the phase of both legs, so it does not fix one leg's stroke exactly (Codex).
  **Every wrapper probe so far bought speed only by closing the wheel spacing** (front thigh drive: 6.164 but spacing
  257 mm and self-contacts at 30 ms).
- With the stroke limited, more speed means a **shorter stance**. If the share of the stride spent on the ground falls
  with it, the same weight is carried in less time and leg forces rise. Thigh torque peaks at 36.6 of 38.7 N m and the
  knee is the motor nearest its 35 % allowance (peaks, not sustained saturation: step 1 measures the headroom).
- So three things bind together: stroke length (spacing gate), stance force (thigh torque, knee duty) and rim speed
  (40 rad/s cap). Pushing one alone moves the problem to another.

What this leaves as real levers:

| Lever | Why it could give speed without breaking a gate | Evidence |
|---|---|---|
| L1. Stop losing speed at touchdown | front wheels brake on balance; if the tyre patch lands moving forward over the ground it scrubs speed every stride | our measurement (approximate); Hound's pre-contact term; Karssen 2015 (snippet only) |
| L2. Give the sprint a learning signal again | every distillation since e6 holds sprint rows to the parent at weight 1, so the sprint cannot improve by design; at command 7 the robot is 1 m/s short | our launchers; 2609.13289; Hound |
| L3. Spread the stance load evenly | thigh and knee peaks decide the limit; uneven legs waste allowance | Hound diagonal-pair reward (6.0 -> 6.5 in their ablation); thermal p-norm paper |
| L4. Shorter stance with moderate airtime | the only way to more sweep speed at fixed stroke; the team lead allows about 45 % airtime | teammate's Robust3: 7.55 m/s at 54-66 % airtime but 3x weight impacts |
| L5. Change cadence / duty deliberately | PPO settled on one cadence; the best sprint gaits in two papers are found by a sweep | Cassie dash 2508.03070; Alqaham 2303.04861 |

## 3. What the papers offer, and what we have not used

### 3.1 The team lead's paper, arXiv 2609.13289 (13.2 m/s treadmill; companion 2609.13290)

| Ingredient | Used by us? | Use here |
|---|---|---|
| Refined torque-speed envelope in the simulator | yes (measured leg law, wheel line) | - |
| **Adaptive command scheduling**: next command drawn within +-1 m/s of the current body speed (12.4 vs 11.0 m/s, a simulation ablation) | **no** | step 3B: sprint lane command near the body speed. Their schedule also allows slowing down, so it does not by itself guarantee a pull towards more speed |
| Two-stage reward weights | no | covered by the ramp in step 3B |
| Imitation-relaxation: imitate a reference gait early, relax as speed rises (2609.13290) | no | step 5; our held gait (6.45 robust / 6.81 nominal m/s, whole robot, `hold_gait.py`) is a ready reference |
| Parallel leg springs, coupled-pendulum leg timing | hardware; no | not available |
| Gait | their model is a symmetric trot | supports keeping our trot |

No code for 2609.13289. The older imitation-relaxation code is public (MIT, RaiSim): `WoodenJin/High_Speed_Quadrupedal_Locomotion_by_IRRL`.

### 3.2 Hound, arXiv 2312.17507 (6.5 m/s treadmill, 45 kg)

| Ingredient | Used by us? | Use here |
|---|---|---|
| Motor operating region clipped in the simulator | yes | - |
| **Pre-contact velocity penalty** on the foot's vertical speed, active only in the step before touchdown | **no** | step 3A. The fore-aft tyre-patch version is our own adaptation, not in the paper |
| **Diagonal-pair reward** +1.2 when exactly one diagonal pair is down (6.0 -> 6.5 m/s) | **no** | step 3C, only if step 1 shows uneven or overlapping support |
| **Tracking weights ramped up during training** (penalties grow with speed and the policy gives up) | **no** | step 3B |
| Command change limited to 2 m/s; 25 % of episodes start from the previous final state | no | step 3B |
| Command ramped over the first second | partly (our ramp lanes) | - |
| Foot slip penalty | partly | step 3A uses the patch speed |

No code, no independent reproduction.

### 3.3 Other papers (literature round 2, `collab/LIT_28NOV_speed_round2.md`)

| Paper | Unused idea | Where it goes |
|---|---|---|
| Bjelonic 2509.06342 | power penalty multiplied by 1 / (v^2 + 1) so it cannot outweigh tracking at speed | step 2 check, then 3B |
| Segas 2611.22231 | soft maximum (p = 20 norm) over joints of predicted motor temperature; using torque over its limit instead is our adaptation | step 3C |
| DreamWaQ 2301.10602 | variance of joint power across motors | step 3C alternative |
| Cassie dash 2508.03070 | policy conditioned on stride frequency and swing ratio, then a grid search | step 4 |
| Alqaham 2303.04861 | speed from stride length at near-constant stride time | step 4 |
| Margolis 2205.02824 (code, MIT) | open a faster command bin only when the one below tracks | step 3B variant |
| Spot 2504.17857 | knee limit = min(torque-position, torque-speed); flying trot above 5.2 m/s | supports L4 |
| Wang 2510.09543 | impact-mitigation reward | only if airtime is raised |

Not found anywhere: a driven-wheel quadruped whose wheels saturate while the legs add speed. Published driven-wheel
results stop at 3-5 m/s. This part is ours to work out.

## 4. The plan

One step at a time; each has a stop rule. Gates for anything promoted: mean peak >= 6.051 (must beat p2), spacing
>= 380 / 295 mm, dash gap >= 283.6, obstacle gap >= 180.9, pitch within +-2 deg, launch dip <= 4 deg, wheels <= 40
rad/s, 35 % rule, battery >= 87 / 86 / 87 and six-seed obstacles >= 105, no self-contact.

**Step 1. Measure (no training, about 2 h).** On p2 at command 7, sampled at the physics rate:
1. signed power and torque of every motor per gait phase (fixes the tick artefact in `s2_power.py`);
2. tyre patch velocity over the ground (including calf rotation and camber) and the fore-aft impulse in the first 20 ms
   after each touchdown; braking impulse against propulsive impulse per wheel and stride;
3. gait numbers: stride frequency, stance time, airtime, stroke length, sweep speed, how often exactly one diagonal
   pair is down, torque share front / rear and left / right;
4. p2's limit shares and wheel speed over the whole battery (still owed).

Decision: braking >= about 10 % of propulsion -> L1 is real (steps 2 and 3A). Uneven or overlapping support -> 3C.

**Step 2. Reward audit (no training, about 1 h).** In the training environment with fixed commands 5.5 / 6 / 6.5 / 7:
what each reward term pays at the speed reached and what it would pay 0.3 m/s faster. Decision: if the total falls or
is flat when going faster, the reward itself is the wall, and 3B comes first.

**Step 3. Wrapper probes (no training, about 2 h).** Phase-gated on the joint history, one at a time, 12 paired seeds:
front leg moving back just before touchdown (+0.1 to 0.2 m/s); rear thigh pulse in stance (+0.02 rad); late-swing
wheel target; +-3 mm front / rear support height. Keep only what beats 6.051 with the spacing kept. A winner becomes a
teacher for the usual distillation.

**Step 4. Training experiments (each needs a go; about 1.5 h each with checks).** All start from the current base,
hold everything below the sprint band to the base, and **free the sprint rows** (the hold is replaced by spacing, gap,
wheel-speed and duty guards):
- **3A touchdown term**: penalty on the patch's vertical and fore-aft speed in the step before contact. Run only if
  step 1 shows the braking.
- **3B command scheduling**: sprint command = body speed + up to 1 m/s (cap 8), command change <= 2 m/s, tracking
  weight ramped, power penalty scaled down with speed if step 2 says so.
- **3C even load**: diagonal-pair reward and a soft maximum on the worst motor. Run only if step 1 shows the imbalance.
Each is compared against a control run with the same start and no new term.

**Step 5. Larger changes (only if 3A-3C give less than about 0.2 m/s).** Stride frequency / duty sweep with a
clock-conditioned sprint; imitation-relaxation from the held gait. Both take most of a day.

## 5. What I would not do
- More offsets on the thigh or knee without phase gating: tried, always paid for by spacing.
- A gallop or bound: no source shows it beating a trot on a rigid trunk; the 13.2 m/s robot trots.
- Copy the teammate's 54-66 % airtime: 3x weight impacts.
- Raise wheel speed above 40 rad/s or touch gains: ruled out.

## 6. Honest expectation
The paper gains (+0.5 m/s for Hound's gait reward, +1.4 m/s for command scheduling) were measured on other robots
trained from scratch. On this family, fine-tunes have not passed about 6.16 m/s inside the limits. Steps 1-2 cost no
training and tell which lever is real; I cannot give a number for the gain before them.

## 7. Codex's review (`collab/172_codex_reply.md`) and the order for the one day left

Corrections are folded into sections 2 and 3 above. Its other points:

- **Order for one day of Mars time.** Run steps 1 and 2 together. If the tyre's forward slip at touchdown predicts the
  braking impulse, try the front pre-touchdown retraction probe first and distil it if it passes. Otherwise run **one**
  guarded training experiment with a matched control: the touchdown cost if braking responds, the speed reward if
  faster trajectories earn less. Defer cadence, diagonal / load balancing and imitation-relaxation. Keep the last four
  hours for gates and packaging.
- **Freeing the sprint.** Relax the sprint hold only on flat, unloaded, straight command-7 rows; keep the hip hold and
  every other lane. Turn on the existing speed, fore-aft, track, over-speed and per-motor limit terms (30 % training
  budget), set the fore-aft floor to 295 mm and the track targets to 374 / 362 mm, and add a gap hinge covering the
  launch. Soft costs cannot certify minima: every checkpoint is still checked per motor at the physics rate and
  rejected below 380 / 295 mm, 283.6 mm, or outside 40 rad/s and 35 %.
- **One more probe (its idea).** Retime the calf rotation so that it adds to wheel spin during loaded stance and
  unwinds in swing. First split the tyre's speed into axle movement, calf rotation and wheel spin (step 1); test a small
  knee timing shift only if it reduces forward slip and braking at the same spacing and wheel speed.

Agreed order: step 1 + step 2 together -> touchdown retraction probe (and the calf-timing probe if step 1 supports it)
-> distil a passing probe, or one guarded training experiment with a control -> final gates.

## 8. Step 1 result: the sprint at the physics rate (28 Nov evening)

p2 @2160, command 7, three seeds, last 5 s, every physics step (0.5 ms, 2000 Hz). Tool: `collab/tools/s3_sub.py`
(logger `patch_sub.py` on a copy of the evaluator), output `collab/tools/s3_p2b.txt`. Trunk speed 5.98 mean, 6.06 max.

**Measured**

| Quantity | Front | Rear |
|---|---|---|
| Share of time each wheel is on the ground | 21.4 % | 20.9 % |
| Peak wheel load (robot weight 224 N) | 408 N | 549 N |
| Axle speed over the ground in stance | 3.46 m/s | 3.56 m/s |
| of which wheel spin | 3.05 m/s | 2.88 m/s |
| of which calf rotation | 0.66 m/s | 0.75 m/s |
| Leg sweep (trunk minus axle) in stance | 2.53 m/s | 2.3-2.4 m/s |
| Wheel joint speed through the stance | 37.5 -> 35.2 rad/s | 37.9 -> 31.2 rad/s |
| Wheel motor traction in stance (torque / radius) | 26 N | 34 N |
| Fore-aft force through the stance | -32 N -> +6 N | -76 N -> +42 N |
| Tyre fore-aft speed over the ground just before touchdown | -0.7 m/s (rim faster) | +0.8 m/s (lands sliding forward) |

- All four wheels are in the air 50.3 % of the time; exactly one diagonal pair is down 34.9 %; a single wheel 14.7 %;
  never three or four. It is a flying trot with half the time in flight.
- Motors, share of time at >= 95 % of the limit: thigh 3.3 / 2.7 %, knee 16.6 / 23.8 % (requested 25.9 % rear), wheel
  15.4 / 17.8 %. Wheel above 40 rad/s: 0.16 % (front).
- Power per motor (time average): knee +70 / +67 W in swing against +6 / +14 W in stance; thigh -51 / -36 W in swing,
  +15 / +17 W in stance; wheel +53 / +56 W in swing, +18 / +21 W in stance; hip about 1 W. In swing the knee makes
  20-24 W per leg at the same instant as that leg's thigh absorbs it. Knee power peaks are 305 / 337 W (the 463 W
  from the tick-rate tool was an artefact, as Codex said).

**From the judge's model file** (`xmls/dhav1w.xml`): wheel contact has rolling friction 0.01 m, so rolling resistance is
0.01 x load / 0.086 = 26 N for the 224 N robot whatever the gait. The wheel joint has damping set so that it free-spins
at exactly 40 rad/s, which leaves a net torque for the ground of 0.345 x (40 - wheel speed) N m.

**Codex's check of the reading below (`collab/173_codex_reply.md`)**: the 26 N is an upper bound, not a measured
force (the simulator solves the rolling moment inside a friction cone; the contact moments were not logged in this
run and are logged from the next one). The wheel's own inertia matters: the rear wheel slowing by 6.7 rad/s in a stance
is worth about 20 N at the rim. So neither the 38.4 rad/s average nor the +0.25 / +0.4 m/s follows from the torque
balance alone; they are hypotheses to test. The 17.7 Hz in the output counts contact onsets, not strides. Agreed
probes, no training: sprint height command 10 mm lower, then knees +0.02 / thighs -0.01 rad; accept only with less
flight, lower peak loads, faster loaded rims, spacing >= 380 / 295, gap >= 283.6 and mean peak above 6.051. If these
fail, rear pre-touchdown retraction next. Chain: `collab/tools/post_step9.sh` (runs after the p3 gate).

**Contact moments, measured afterwards (`collab/tools/s3_bmp.txt`):** the rolling moment on the axle, divided by the
radius, is -44 N -> -17 N through the front stance and -59 N -> -18 N through the rear stance, i.e. 0.114 x the load at
every point of the stance. That is the model's 0.01 m rolling coefficient fully used the whole time the wheel is down,
so item 1 below is now measured, not inferred: rolling resistance takes 0.116 x weight = 26 N on average, and the
wheels' traction (about 25 N) goes into it. Item 2 (how much rim speed less flight would return) is still a hypothesis.
The limb cycle is 4.20 Hz.

**What follows (my inference; item 2 is a hypothesis)**

1. The wheels' time-averaged traction (about 25 N in total) equals the model's rolling resistance (26 N). The early-stance
   "braking" is mostly this rolling resistance at the landing load, not a timing loss. Lever L1 (touchdown matching)
   is small: only the rear wheel lands sliding forward, for the first third of its stance.
2. Balance of torque on the wheel fixes its **average** speed near 38.4 rad/s. In stance it is lower (36.5 front, 34.6
   rear on average) because the whole load arrives in 21 % of the time and the wheel slows under it. With the load
   spread evenly the rim would give 3.30 m/s instead of 3.05 / 2.88: up to +0.25 (front) and +0.4 (rear) m/s.
   **That points to less flight and longer, softer ground contact, the opposite of lever L4.**
3. Any fore-aft push has to pass through the wheel motor's torque (a leg cannot push a free-rolling wheel backwards), so
   the legs add speed only through geometry: sweep and calf rotation. In stance the leg joints are not at their speed
   limits; what stops a faster sweep is not shown by this measurement (step 2, the reward audit, is the next check).
4. Most leg power goes into swinging the legs back, not into stance. A lower, shorter swing would free knee allowance.
