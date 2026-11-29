#!/usr/bin/env bash
# Codex 188 (29 Nov evening, Codex back after ~7 h): day's results + the clone re-screen + the hand-over plan. Attack.
cd "D:/inter iit/collab"
cat > /tmp/claude_188_prompt.txt <<'EOF'
Project: Inter IIT xTerra, DHAV-1W wheeled quadruped, one RL policy (360 obs = 6 frames x 60, 16 actions, 50 Hz), leaderboard = max forward speed plus 100+ stability scenarios. This is a fresh thread (the old one was lost); your earlier replies are D:\inter iit\collab\18[1-6]_codex_reply.md if you want them. You were unavailable for about seven hours; round 187 was never answered. Here is what happened, then a plan to attack. No file reading needed unless you want to check a number (files named in brackets are in D:\inter iit\collab\tools).

TODAY, all on the judge-style evaluator, measured leg curve, plateau braking, 12 or 36 noise seeds, peak = mean of per-seed max vx at 0 / 30 ms delay. p2 @2160 = 6.049 / 6.025, flat wheel distance 283.2 / 197.5 mm, pitch -1.8, battery 87 / 86 / 87, obstacles 105 of 108.
 - s3b (teacher rear fold .12 + rear knee +.02, lambda 1000): @2260 = 6.165 / 6.146, distance 277.9 / 194.9, pitch -2.2, obstacles 103 of 108, battery 87 / 85 / 86.
 - s3c (teacher + front knee -.025 + rear knee +.01): @2260 = 6.110 / 6.144, 288.7 / 195.4, pitch -1.9, obstacles 104 of 108.
 - s3d (start s3b @2260, teacher fold + rear thigh back .01 + rear knee +.02 + front knee -.025 = 6.183 / 6.162): @2270 = 6.139 / 6.101, 287.0 / 201.7, pitch -2.0, obstacles 52 of 54. Packaged for the team lead.
 - Copy fractions: front knee and rear thigh offsets ~0.87, rear-knee fold stuck at ~0.6 in every run, also after 100 more updates. On straight band rows that are NOT teacher rows (rough / loaded) the copy is 0.2: the actor does tell flat from rough. My 187 reading (label conflict) was wrong.
 - Weight blends of these fine-tunes act like output blends (one linear region), but a 54-run obstacle score cannot rank them: 42 vs 53 for neighbouring blends; the three sub-cases of a terrain fail together per noise seed.
 - Discord 29 Nov, organiser: "torque speed curve will be used in the evaluation, for the braking you can just flip the motoring curve"; 100+ scenarios per team; evaluations daily. Flipped-law screen: p2 / s3b / s3c pass 29 / 29 / 26 of 54 obstacle runs and touch wheels in 16 / 15 / 11 of 36 delayed dashes. the team lead: speed first, flipped-braking training last.

THE FINDING (the team lead: "this phase has so many high speed checkpoints, instead of rejecting why dont we improve on them"). I re-screened the 26 Nov clone line with today's table [old_dash.txt, old2_dash.txt]:
   policy                      peak 0 / 30     wheel max   time >= 95 % of limit w / k / t (physics rate)   distance      dip   tracks F / R   hips
   tqwa @750 (TRAINED)         6.505 / 6.558   37.3        2.3 / 32.0 / 34.5                                  311.5 / 181.6  4.1   338 / 345      -5.2 / -4.3
   tqf @769                    6.453 / 6.527   34.2        0.0 / 33.0 / 32.8                                  304.7 / 179.2  4.2   334 / 338      -5.5 / -4.9
   r3d0b @718 raw clone        7.064 / 6.790   40.0        43.5 / 31.9 / 49.0                                 302.1 / 184.4  4.1   338 / 372      -5.3 / -2.0
   clone 718 + wheel wrapper   6.527 / 6.634 (36 seeds, 0 falls / contacts), held 6.152
   p2 @2160                    6.049 / 6.025   39.7        17.8 / 26.3 / 3.3                                  283.2 / 197.5  3.1   374 / 362      -1.5 / -2.6
 The clone line was dropped under the "never above 95 %" rule counted per policy tick. Under the rule as it now stands (35 % of the time, physics rate, wheels <= 40) tqwa @750 passes both motor rules. Its defects, measured on the wheel-wrapped clone: launch dip 5.7 / 5.0 / 4.2 at commands 3 / 5 / 7, hips 5-9 deg in, narrow tracks, command 7 + 10 kg only 4.60 m/s; battery 76 / 70 / 78: ALL turning cases fail, obstacles 15 / 8 / 17 of 18 with self-contacts, obstacle wheel distance min 161.6.

PLAN (nothing trained yet; needs the team lead's go)
 Step 1, running now, no training [mars_mixwrap.py, chain50.sh]: hand-over wrapper out = p2 + g (tqwa750 - p2), g = clamp(cmd_x 5 -> 6) x straight-command gate x wheels-spun-up gate (mean wheel speed 30 -> 36 rad/s) x optional trunk-shake fade-out (max over the 6 frames of |roll rate| + |pitch rate|, L = 6 or 9 rad/s). Variants: wheel gate 34:38, no wheel gate, raw clone or tqf as donor. Dash table, then obstacles x 3 seeds.
 Step 2: posture trims on the donor part (hips out, front legs, as for p1 / p2) if the dash shows the tuck / dip survive the hand-over.
 Step 3: one copy run into p2 (or s3d @2270) with the hand-over wrapper as teacher on ALL rows (the gates are observable, so no privileged flat mask), TrackBCPPO, lambda 1000, LR 2e-5; longer than 110 updates because this is a different gait, not an offset.

QUESTIONS (under 350 words, reply in D:\inter iit\collab\188_codex_reply.md, edit nothing else)
 1. Attack the finding itself: what could make 6.505 for tqwa @750 an artefact of today's screen? (I know: peak vs held is 6.53 vs 6.15, the trunk speed swings more in this gait; the leaderboard counts max vx.)
 2. The hand-over: both policies are memoryless on a 6-frame history. What breaks at the switch (different stance width and hip angle, different phase), and which ONE measurement in the dash traces tells me early whether a copy run can learn it? Is fading on wheel speed the right variable, or should it be body-speed / gravity-pitch?
 3. Obstacles at top command: wheels are near their ceiling there too, so the wheel gate does not send obstacle rows back to p2. Is the trunk-shake fade the right observable, and what would you use instead?
 4. Step 3: copy into p2 with the wrapper on all rows, or keep the flat-only label mask (measured: the student applies only 0.2 of a correction on rough rows)? One recommendation and the stop rule you would set.
EOF
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write --fresh \
  --model gpt-6.2-sol --effort high < /tmp/claude_188_prompt.txt > 188_codex_run.log 2>&1
echo "codex exit $?" >> 188_codex_run.log
tail -2 188_codex_run.log | cut -c1-200
python codex_usage.py 2>&1 | tail -2
