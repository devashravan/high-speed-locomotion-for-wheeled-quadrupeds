# 30: dash speed plan r9s, Claude + Codex (1 Dec 2026, night)

Facts: 29_speed_facts.md. Codex's independent plan (round 0) and Claude's are summarised here, then the discussion.

## Round 1 probes (no training, r7t2 @70 wrapped, flip law, 6 seeds per delay; t100 s / held m/s)
| | 0 ms | 15 ms | 20 ms | 30 ms | min clearance 15 / 20 ms |
|---|---|---|---|---|---|
| r7t2 @70 | 17.23 / 6.31 | 16.84 / 6.42 | 16.94 / 6.36 | 17.07 / 6.28 | 0.056 / 0.056 |
| lb44 launch boost | 17.18 / 6.30 | 16.77 / 6.43 | 16.86 / 6.36 | 16.97 / 6.28 | 0.056 / 0.057 |
| lb22 | 17.21 / 6.31 | 16.80 / 6.42 | 16.88 / 6.36 | 17.02 / 6.27 | 0.056 / 0.056 |
| ag10 rear stride +10 % | 16.91 / 6.44 | 16.75 / 6.45 | 16.88 / 6.39 | 17.12 / 6.26 | 0.055 / 0.056 |
| **ld20 rear-thigh lead 0.2** | 17.21 / 6.29 | **16.61 / 6.53** | **16.68 / 6.49** | 16.87 / 6.39 | 0.054 / 0.055 |
| lb44 + ag10 | 16.85 / 6.45 | 16.70 / 6.45 | 16.79 / 6.39 | 17.01 / 6.27 | 0.056 / 0.055 |
All 24/24 dashes clean (no contact, no fall). ld20 gain group 4/5 as base (kp0.8 lat0 5.43 vs 5.36, lat40 6.08 vs 5.96);
launch heights equal (mu 0.2: 0.389 m), widest launch hip 13 / 12 deg vs 12 / 9 at mu 0.2 / 1.0.
Launch physics: the wheel targets reach the rim-speed ceiling (~3.5 m/s) 0.5 s after the step and the robot is already
bounding (each wheel airborne 40 - 100 %); the remaining launch time is leg-limited, so a wheel boost has little room.

## Codex plan (round 0, summary)
Measure the wrappers at 15 / 20 ms (then 0 / 30), add a 6.5 m/s dash; sprint lever needs >= 0.08 m/s held gain at both
target delays and no loss at 6.5; launch boost only if >= 0.15 s. One stage from r7t2 @70 (base = anchor), PPO + BC 100,
hip hold off, wrapper labels blended over 30 updates, weight 1, flat unloaded straight rows with all six commands >= 6.5;
GPU 0 best sprint teacher, GPU 3 + launch or runner-up. Screens 20 / 30, then 50 / 70 / 90. Accept at 15 / 20 ms:
peak >= 6.56 / 6.49, held >= 6.47 / 6.41, t100 <= 16.69 / 16.79; 6.5 m/s gain; no 0 / 30 ms dash regression; zero
contacts, clearance >= 0.056; pushes 17/17, slopes >= 8/9, obstacles >= 13/18, payload >= 12/17, low speed and mid rms
<= 0.068 / 0.037 at 15 / 20 ms; obstacles / payload multi-seed.

## Claude plan (round 1) and where it differs
1. Agree: lever rule, ld20 is the only lever that passes (+0.11 / +0.12 held); no launch arm (best boost -0.07 s).
2. Round 2 probes running: ld 0.3, lead on rear thigh + knee, ld20 + ag10, two-step lead (ldk 2), and the 6.5 m/s dash
   (new gate group dash65) for base and all variants. Teacher = the variant with the best worst-delay held gain at
   15 / 20 ms that keeps clearance and gain / launch groups; ld20 + ag10 only if it beats ld20 at 15 / 20 ms (it would
   add the 0 ms gain).
3. Arms (DIFFERENT from Codex's GPU 3 choice, since no second lever qualifies): both arms the same teacher, GPU 0 row
   weight 1 (Codex), GPU 3 row weight 3 (as the lateral / mid teachers, which needed 3 to copy). Reason: the known
   failure of teacher stages is a partial copy (0.6 - 0.9 in the repo); this pair measures copy strength vs side effects.
   Implementation: XT_R9_W multiplies the sprint row weight (r9s_bc.py), nothing else differs.
4. Stage r9s (built, CPU smoke passed): env = r7t2's env unchanged; trainer = R6BCPPO (r7t2's lateral teacher, hip hold
   off) + R4BCPPO sprint teacher, rows: flat, unloaded, straight, not stopping, all six frames command > 6.5. No r5
   mid teacher (anchor already carries it, as in r8s / r8l). Base = anchor = r7t2 @70, seed 42, 90 updates, 4096 envs,
   lr 2e-5, labels blended over 30 updates.
5. Screens (CPU, flip): updates 30 / 60 / 89 with dash, dash65, gain, launch; full gate (both laws) on the best
   checkpoint of each arm. Stop an arm early if at 30 it has a dash contact / fall, clearance < 0.050 or the launch
   mu 0.2 height < 0.385.
6. Acceptance: Codex's numbers, except clearance: >= 0.052 m at 15 / 20 ms (the wrapper itself gives 0.054 / 0.055;
   0.056 would reject the teacher it is distilling; r7t2's own 30 ms is 0.048) and zero contacts. 6.5 m/s: no loss at
   15 / 20 ms vs r7t2.

## Questions for Codex
a. Weight 3 arm instead of a runner-up lever: agree?  b. Clearance >= 0.052 instead of 0.056: agree?
c. Anything to change before launch (rows, CX 6.5, 90 updates)?

## Codex review (round 1) and the AGREED PLAN
a. AGREE: same teacher at weights 1 and 3, same seed and settings; XT_R9_W only on the sprint rows.
b. AGREE: final clearance floor 0.052 m at 15 / 20 ms, zero contacts over all seeds; early stop at 0.050. Before
   accepting, per-seed clearance, roll, ripple and foot loads against the base.
c. CHANGE (accepted): include the exact 6.5 command (XT_R4_CX = 6.49, R4's strict ">" kept for r4s); add an update-20
   screen (both arms) with the same early-stop check; check that teacher rows are populated (r9s_sprint_rows).
Agreed: teacher chosen from round 2 by the lever rule; arms r9sa (w 1, GPU 0) and r9sb (w 3, GPU 3) from r7t2 @70,
90 updates; screens 20 / 30 / 60 / 89 (dash, dash65, gain, launch), early stop at 20 / 30; full gate at 89; acceptance
as Codex's numbers with clearance >= 0.052.

## r9s result (1 Dec 05:17; flip law, 6 seeds; t100 s 0 / 15 / 20 / 30 ms, held 15 / 20)
| | t100 | held | peak 15 / 20 | 6.5 m/s t100 15 / 20 | clearance 15 / 20 |
|---|---|---|---|---|---|
| r7t2 @70 | 17.23 / 16.84 / 16.94 / 17.07 | 6.42 / 6.36 | 6.51 / 6.44 | 17.06 / 17.08 | 0.056 / 0.056 |
| ld30 wrapper | 17.25 / 16.52 / 16.58 / 16.78 | 6.59 / 6.54 | 6.68 / 6.63 | 16.79 / 16.80 | 0.054 / 0.054 |
| r9sa @89 (w 1) | 17.15 / 16.64 / 16.75 / 16.93 | 6.52 / 6.45 | 6.60 / 6.54 | 16.96 / 16.97 | 0.055 / 0.056 |
| r9sb @89 (w 3) | 17.18 / 16.53 / 16.60 / 16.81 | 6.57 / 6.52 | 6.66 / 6.61 | 16.91 / 16.91 | 0.054 / 0.055 |
r9sb copies ~95 % of the teacher; every dash bar passes (all 36 dashes clean). Full gate vs r7t2 @70 (flip):
pushes 17/17, launch 16/16 (heights equal; widest hip at mu 1.0 14 deg vs 9), lateral 8/8, payload 12/17 (=),
obstacles 13/18 (=), slopes one new fall (slope30_10kg, r7t2 already incomplete there), gain 3/5 (kp1.2_lat30 now a
self-contact, clearance 0.008 -> -0.004; r9sa 5/5), stop_c_pp_v5 (10 kg corner stop from 5 m/s) falls in both arms
under both laws. Mid rms 15 / 20 ms: r9sa 0.073 / 0.042, r9sb 0.077 / 0.049 (bar 0.068 / 0.037): FAIL.
Cause of the mid drift: r9s dropped r7t2's mid-speed teacher (r5, weight 3); r8s @89, which has no sprint teacher but
also no r5, drifts the same way (0.079 / 0.048, -0.14 at 5.5). Multi-seed rerun of payload, gain, slope stress and
obstacles (eval_critic/run_multiseed.py, 141 runs per policy) is running for r7t2, r9sa, r9sb.

## Round 2 proposal (Claude): r9t
Trainer R9tBCPPO = r7t2's own R7BCPPO (r6 lateral + r5 mid teacher, same table cal_r6a2_70.json, mid jit r6a2 @70,
weight 3, band 2.75 - 6.5) + the r4 sprint teacher (ld30 on r7t2 @70, rows all six frames >= 6.5, weight 3). Anchor
r7t2 @70. Built, CPU smoke passed (both teachers active, sprint teacher = anchor below its gate).
Arms: r9ta base r7t2 @70 (clean repeat of r9sb with r5 restored, GPU 1); r9tb base r9sb @89 (continuation: keeps the
copied speed, r5 pulls the mid band back, GPU 3). 90 updates, same screens / early stop / acceptance as r9s.
Questions: (a) agree on r9t and the two bases? (b) is the stop_c_pp_v5 / kp1.2_lat30 / slope30_10kg evidence enough
to need anything else in r9t, or wait for the multi-seed counts before judging them?

## Codex review round 2 and AGREED (r9t)
(a) AGREE r9t and both bases, with the anchor pinned to r7t2 @70 in both arms (launcher: XT_R9_ANCHOR, set by the
chain) and the same ld30-on-r7t2 teacher. (b) Add kp1.2_lat30, stop_c_pp_v5, slope30_10kg under both laws to the
update-30 (and 89) screens; judge them on the matched multi-seed counts; reject checkpoints with a reproducible rise in
contact / fall rate or worse slope progress on matched seeds. Recipe unchanged while the multi-seed results come in.

## r9t result (1 Dec 06:10) and multi-seed check (06:22)
r9tb @89 (base r9sb @89, anchor r7t2 @70, ld30 sprint teacher w 3 + r7t2's mid teacher), flip law:
t100 0 / 15 / 20 / 30 ms 17.23 / 16.59 / 16.68 / 16.88 (r7t2 17.23 / 16.84 / 16.94 / 17.07); held 15 / 20 6.54 / 6.48;
peak 6.62 / 6.56; dash65 16.96 / 17.00 (17.06 / 17.08); dash clearance 0.053 / 0.053, 36/36 clean.
Matched multi-seed (flip): mid rms over 21 runs 0 / 15 / 20 / 30 ms r7t2 0.163 / 0.077 / 0.046 / 0.044, r9tb 0.111 /
0.063 / 0.047 / 0.046; obstacles 14/36 vs 11/36; payload 65/85 vs 63/85; kp1.2_lat30 0/5 both (falls 0 vs 2); slope
25 / 30 deg + 10 kg 5/5, 0/5 both (30 deg progress 17.8 / 23.6 m vs 11.4 m, flip / plateau seed 0). pushes 17/17, launch
16/16, lateral 8/8, stance as base. r9ta @89 (from r7t2) is slower (16.61 / 16.69) with slopes 18/21 under flip.
=> r9tb @89 passes the agreed acceptance on matched seeds: the new candidate.

Round 3 probe (no training): rear-thigh lead on r9tb @89 stacks: ld20 t100 15 / 20 ms 16.35 / 16.38, held 6.66 / 6.63,
clearance 0.050 / 0.051, gain 3/5 (1 fall), launch equal; ld30 16.26 / 16.31 but one dash self-contact.

## Round 3 proposal (Claude): r9u
Base r9tb @89, anchor r7t2 @70, r7t2's mid teacher, sprint teacher = ld20 on r9tb @89 (w 3), 90 updates. Arm B: ld15 on
r9tb @89 (milder, for clearance). Same screens and acceptance; clearance floor stays 0.052 (so the arm may well fail it,
since the ld20 wrapper itself is 0.050 / 0.051). Question: run it, change it, or stop at r9tb?

## Codex round 3 and the acceptance checks (06:35)
Codex: r9tb @89 provisional until (1) plateau-law matched seeds, (2) per-case failure modes, (3) a milder stacked lead
is probed; STOP before r9u unless a probe clears 0.052 m at both target delays with zero dash contacts.
(1) Plateau, matched seeds: mid rms 0 / 15 / 20 / 30 ms r7t2 0.164 / 0.076 / 0.046 / 0.044, r9tb 0.111 / 0.063 /
    0.048 / 0.046; kp1.2_lat30 3/5 -> 4/5; lat40 5/5 both; obstacles 22/36 both (r9tb 2 falls on 10 cm blocks seeds 5 / 6,
    r7t2 0; under flip r9tb 0 falls on blocks, r7t2 1); payload 65/85 both; slopes equal.
(2) Flip per case: falls 26 -> 21 (turns and kp1.2 fixed), body contacts 35 -> 27, self-contacts 21 -> 25 (lat40 +2,
    mixed / step10 / uneven8 / stop_c_pp_v7 +1 each); stops from 7 m/s with 10 kg fall 5/5 for both (existing weakness).
(3) Stacked lead on r9tb @89, flip: ld10 t100 15 / 20 ms 16.44 / 16.53, clearance 0.051 / 0.053; ld15 16.38 / 16.47,
    0.050 / 0.052 (gain 1 fall); ld20 16.35 / 16.38, 0.050 / 0.051. None clears 0.052 at both delays: r9u NOT run.
Status: r9tb @89 = candidate for the owner's decision (package runs/rl_ownfast_r9tb_89, local); no further training tonight.
Speed beyond it is limited by leg clearance at 15 ms (every stronger lead brings the closest limb gap to 0.050 - 0.051 m).
