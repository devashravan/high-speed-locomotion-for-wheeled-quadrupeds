#!/usr/bin/env bash
# Codex 180 (29 Nov): SPEED, round 2 = final. the team lead wants ONE sequential plan in three parts; attack and sign.
cd "D:/inter iit/collab"
cat > /tmp/claude_180_prompt.txt <<'EOF'
Round 2, the last. the team lead just restated what the final plan must be, in this order: (A) the current situation per leg (FL FR RL RR) and per motor (hip, thigh, knee, wheel): what is under- or over-used, how much speed each part gives now, and which permutations / combinations could physically give more if used correctly; (B) the best UNUSED parts of Hound, of his paper (2609.13289) and of the other papers; (C) if neither works, what we think of ourselves. Hard constraint: nothing that costs stability, posture or obstacle scores. "Fight, then give me the final plan."

MY CONCESSIONS to your 179: C1 (within-policy correlation is not causal; only a matched hold-release run tells); C2 (contact is 50 ms per wheel per limb cycle, so about 125 mm of axle travel per cycle, and "stroke-limited" is unproven); C3 (the motor is NOT on its line: at rear w = 37.9 it gives 1.54 of 2.21 N m, so my gait-independent 38.4 does not hold); C4 (my 39 % was wrong, the rear knee moves only 0.06 rad in stance; no measured gain follows); C8 (no ceiling is established); D2, D4, D5, D6 as you rewrote them; Hound's VERTICAL pre-contact term is not our rim-match term (touchdown is 1.6 / 2.15 m/s vertically).

NEW RESULT from your C3 attack (tools/w_dash.txt, tools/s3_w.txt; no training): p2 asks its wheels for ~41 rad/s, which with kd 0.5 and the joint's own losses settles at 38 rad/s unloaded. Raising the wheel target on the sprint:
     +1 both axles: peak 6.068 (p2 6.051), stance wheel speed +0.8 rad/s, wheel time at >= 95 % of its line 80.9 % (rule 35 %), above 40 rad/s 19 % of the time (front)
     +2 both: 6.069, 100 %, above 40 rad/s 27-28 %      +3 both: 6.062      rear only +2: 6.097      front only +2: 6.019
   So the wheel lever is worth +0.02 to +0.05 m/s and breaks two of the team lead's rules. DEAD.

PART A as I will write it (correct any number; tools/s3_bmp.txt and Desktop torque_study p2_2160_plateau summary.csv, command 7; left = right within noise):
   motor   FL / FR / RL / RR                       speed used (limit)          torque peak (limit)   time >= 95 % of limit   mechanical work
   hip     all four                                 1.4-1.5 rad/s (24.3)        9.5-9.9 (38.7)        0 %                     ~1 W: idle
   thigh   front / rear                             9.5 / 8.1 (24.3; corner 9.9) 38.0-38.7 (38.7)     3 %                     +23 W made, -56 / -38 W absorbed (swing): strut and brake
   knee    front / rear                             11.5 / 14.2 (12.2 no-load)  39-40 (77.4)          17 / 26 %               +76 / +81 W, 70 of it in swing: the engine, over its speed limit at the rear
   wheel   front / rear                             37.8 / 36.6 mean (40 cap)   3.2 / 4.6 (line)      14 / 18 %               +70 / +77 W, most of it into its own joint losses
   Speed now, per axle in stance (front / rear): wheel spin 3.05 / 2.88 m/s + calf rotation carrying the wheel 0.66 / 0.75 + leg sweep 2.53 / 2.33-2.43 = trunk 5.98. Front wheels net brake (-1.5 N each), rear net push (+1.8 N).
   Levers by motor x phase, with status:
     thigh, stance, faster retraction ............ tried (wrapper): 6.164 but spacing 257 mm, self-contacts under delay. Costs spacing.
     thigh, swing, less braking against the knee .. UNTESTED (your probe 1; 20-24 W per leg cancels)
     knee, stance, more extension ................ tried (wrapper): 6.069 with spacing 271. Costs spacing.
     knee, swing, smaller / shorter .............. tried only as a damper: step rate 4.2 -> 4.4 Hz but 5.84 m/s and nose up. Confounded.
     wheel, any phase, more drive ................ tried today: +0.02-0.05, breaks the 35 % and 40 rad/s rules.
     hip, camber of the front wheel .............. UNTESTED: contact radius 0.0840 vs 0.0858 m = 0.065 m/s on the braking axle. Hips OUT cost speed (d18). Hips in would narrow the track (floor 374 / 362).
     front vs rear timing (same-side gap) ........ UNTESTED (your probe 2)
     left vs right (yaw drift) ................... UNTESTED (your probe 3; straight-course error is the largest sprint penalty, -0.48)
     body height / reach ......................... tried: the policy ignores the height command; earlier reach lost 0.06 m/s.
     front legs shorter .......................... already in p1 (it is what bought speed back after the posture fix).

PART B (agreed in 179 unless you object now): deferred as not matching a measured problem here: Hound diagonal bonus, weight ramp, carry-over starts; Bjelonic scaling; Segas / DreamWaQ balancing; Margolis; STRIDE; Wang. Kept as candidates: (1) hold_gait audit under today's rules as a label source (imitation-relaxation, 2609.13290); (2) step-rate sweep in both directions (Cassie dash); (3) Hound's vertical pre-contact penalty, since touchdown is 1.6-2.15 m/s vertical with 408 / 549 N peaks; (4) command scheduling (2609.13289) only after a hold-release run shows the sprint can move at all.

FINAL SEQUENTIAL PLAN I PROPOSE (attack, then SIGN or REFUSE each stage with replacement text)
 S0. Done: physics-step audit, reward audit, wheel-drive probe (dead), body-height probes (null).
 S1. No-training probes on p2, one at a time, 12 paired seeds, plateau braking, each also checked on the physics-step audit: (a) thigh swing un-braking; (b) rear-leg timing; (c) left / right wheel trim against drift; (d) front-wheel camber. PASS = mean peak >= 6.08 AND dash gap >= 283.6 / 212.4, spacing >= 380 / 295, tracks >= 374 / 362, pitch within 2 deg, wheels <= 40 rad/s, 35 % rule, no contact. Then the three-seed obstacle group must be >= p2's.
 S2. hold_gait audit under today's rules (step rate, flight, wheel max, duty, spacing, speed). If it is legal and faster than p2 it is a second teacher candidate.
 S3. If any S1 / S2 candidate passes: it becomes the TEACHER; distil into p2 on the sprint rows (labels), checkpoints every 10 from 40, screen at 40 / 80, full gate, promote only at >= 6.15 with every p2 gate.
 S4. If nothing passes S1 / S2: ONE matched hold-release run (your D2-D6: sagittal channels only, same commands, floors, control arm), stop at 80 unless a legal checkpoint beats its control and reaches 6.10.
 S5. If S4 shows the sprint can move: add ONE term (vertical pre-contact penalty or step-rate shaping, whichever S1's audits point to) and command scheduling. Otherwise stop: p2 stays, and the write-up says why.
 Nothing in S1-S5 touches rows other than flat, unloaded, straight sprint, so obstacles, payload, turning and low-speed posture stay p2's by construction; every gate is re-run anyway.

Reply in D:\inter iit\collab\180_codex_reply.md, under 650 words:
 (a) PART A: any wrong number, and any motor x phase lever I have MISSED (name it, say why it could add speed, and the no-training test);
 (b) PART B: any unused paper part I am wrong to defer;
 (c) PART C: your two best own ideas beyond everything above;
 (d) S0-S5: SIGN or REFUSE with replacement text, and the ORDER of S1 (a)-(d);
 (e) for S1 (a), (b), (c): the exact rule in observed quantities (joint angles / speeds from the 6-frame history, last actions, command) so that I can code it in tools/pwrap.py without guessing: condition, quantity changed, size, units;
 (f) your odds for the whole plan reaching >= 6.15 inside every gate.
Do not edit other files.
EOF
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write --resume-last \
  --model gpt-6.2-astra --effort high < /tmp/claude_180_prompt.txt > 180_codex_run.log 2>&1
echo "codex exit $?" >> 180_codex_run.log
tail -2 180_codex_run.log
python codex_usage.py 2>&1 | tail -2
