#!/usr/bin/env bash
# Codex 190 (29 Nov night, astra high on the team lead's request): m1 worked (6.56 m/s in one network). Joint plan to make it
# stable: posture, obstacles, launch dip, push recovery. Speed may drop a little.
cd "D:/inter iit/collab"
cat > /tmp/claude_190_prompt.txt <<'EOF'
the team lead, verbatim: "discuss with codex gpt astra high effort. you both give your best and help me get this model to be stable, accurate posture, not failing on obstacles, less nose dip, good push recovery etc. please give it your all both of you. if speed drops a bit from current 6.546 it is okay still we are at very good speed". He decides on every training run; we owe him ONE agreed plan. Give me your best design, not a review of mine. Files named are in D:\inter iit\collab\tools; you may read them. Reply in D:\inter iit\collab\190_codex_reply.md (edit nothing else), under 700 words, concrete enough to implement tonight.

WHAT EXISTS NOW
 m1 = p2 @2160 trained 300 actor updates (TrackBCPPO, lambda 1000, LR 2e-5, full labels from update 1, labels on every row with cmd_x > 5, everything else held to p2) to copy the wrapper "p2 below command 5 and on steering commands, tqwa @750 with hips out 0.03 rad on straight commands above 6" (mixwrap.py; tqwa @750 = the 26 Nov Robust3-clone line with the wheel cap learned). Copy fraction 0.995, teacher-row leg error 0.36 -> 0.062, rest rows ended 0.053 from p2 (rest-row copy weight is only 0.01; in the small runs it was 0.007).
                          p2 @2160          m1 @2340           m1 @2460
 peak 0 / 30 ms, 36 seeds 6.049 / 6.025     6.561 / 6.463      6.523 / 6.472      (0 falls / contacts in all 144 runs)
 flat wheel distance      283.2 / 197.5     296.5 / 184.5      294.4 / 198.4      (wheels touch at 172 mm)
 wheel max, duty w/k/t    39.7, 18/26/3 %   37.6, 6/32/34 %    37.4, 6/31/33 %    (rules: <= 40 rad/s, <= 35 % of time at >= 95 % torque)
 launch dip, cmd 7        3.1 deg           4.2-4.3            4.2                (limit 3-4; the wrapper teacher had 3.7, plain tqwa 4.0-4.1)
 hips in, tracks F / R    1.5 / 2.6, 374 / 362   1.9 / 0.2, 373 / 392
 cmd 3 and cmd 5          2.73 / 4.80 m/s   2.73 / 4.82, posture identical to p2 at cmd 3, tracks 357 / 349 at cmd 5 (p2 370 / 361)
 cmd 7 + 10 kg            5.53 m/s          4.45 m/s, dip 5.1; 10 kg forward: dip 9.7 (p2 about 7)
 cmd 7 trunk roll         about 3.7 deg     5.3 deg (9.4 with 30 ms delay)
 battery /93 x 3 seeds    87 / 86 / 87      83 / 79 / 81       (running)
   push group D /23       23 / 23 / 23      18 / 17 / 20: max_left, max_right every seed; max_three on 2; max_back on 1
   obstacle group E /18   18 / 17 / 18      17 / 15 / 14: blocks_10cm, mixed, step_10cm; self-contact cases 0 / 3 / 3
   obstacle wheel distance min 180.9        161.1 (6 of 54 runs under 180)
 The plain wrapper (no hip trim), not trained: battery 84 / 80 / 84, D 20 / 17 / 21, E 17 / 16 / 17. With the hip trim its obstacle group x 3 is 41 of 54 (plain: 50). tqwa @750 alone: 76 / 76 / 73, D 13-15, E 16 / 17 / 13.
 Flipped braking (the organiser's rule, our reading): tqwa @750 at no delay 6.500 with 0 contacts; at 30 ms delay 32 of 36 dashes touch wheels and 4 fall (p2: 16 of 36). m1 not screened under it yet.

WHAT THE FAILURES ARE
 - Group D cases are top-command dashes with a side push and heading hold (yaw correction gain 2 /s, cap 1 rad/s). The fast gait does not steer; the wrapper hands back to p2 when |yaw cmd| passes 0.3-0.6, i.e. at 6+ m/s body speed, a state p2 never visited. Half-speed pushes pass.
 - Group E at top command: front-rear same-side wheel contacts and falls on 10 cm blocks / step / mixed. A trunk-shake fade-out to p2 (max over the 6 frames of |roll rate| + |pitch rate|, L = 4-12 rad/s) left the dash untouched from L = 6 and did nothing for obstacles (39-45 of 54 vs 41): it reacts after the contact.
 - Training env: falls (trunk contact, tilt > 70 deg, runaway state, lane exit) terminate on every terrain; the SELF-CONTACT termination is flat-tile only (XT_B_TERM_ALL=0 in today's launcher), rough tiles only pay the limb_contact reward.
 - Launch: dip is in the first half second from rest at command 7; a hand-over that lets p2 do the first push (wheels 5 -> 15 rad/s) gave dip 3.6 but 6 of 12 delayed dashes touched wheels.

TOOLS WE HAVE (each training run about 40 min on one GPU + 1-1.5 h of screens on a 28-core CPU box; submission 30 Nov; evaluations daily)
 - stateless wrappers on any policy: joint offsets per leg group (hip out, thigh, knee), pitch feedback on leg length, wheel cap; hand-over mixes of two policies gated on command / steering / wheel speed / trunk shake. Wrappers are teachers only; the shipped file must be one trained network; controller gains may not change.
 - TrackBCPPO copy runs with per-row label masks (command band, straight, flat / unloaded via a privileged flag), per-group hold weights, PPO alongside, start from any checkpoint. Measured: offsets copy at 0.6-0.9, a whole gait at 0.995; with a flat-only mask the student applied 0.65 of an offset on flat rows and 0.2 on rough rows.
 - Weight blends only work inside one family of small fine-tunes of the same parent.
 - Running now, no training: six switch-back variants on the push group (earlier steering switch 0.15 -> 0.3, later 0.6 -> 1.2, trunk-shake switch L = 6 / 8 alone and with the early steering switch).

MY CURRENT THINKING (attack it or replace it)
 1. Next run m2 starts from m1 @2460 and turns the self-contact termination on for every tile.
 2. Push recovery: either the wrapper learns to hand back earlier / on the push itself (if tonight's test shows a variant that keeps group D), or the fast gait must learn to steer and slow down under a yaw command (PPO freed on sprint rows that carry a yaw command, fast-gait labels kept on straight rows).
 3. Obstacles at top command: label rough-tile rows with p2 (privileged flat mask) so that the student falls back to p2 when the history looks rough, accepting partial discrimination; or free the eight thigh / knee outputs to PPO on obstacle tiles with contact termination.
 4. Launch dip: teacher = wrapper with a front-leg offset that acts only while the wheels are slow (wheel speed < 10 rad/s), tested on the dash first.
 5. Raise the rest-row hold weight from 0.01 so the non-sprint rows stop drifting.

QUESTIONS
 A. Your ranked plan for ONE training run tonight (m2) and what waits for a second run. For each element: the exact label / mask / reward / termination change, in terms of the tools above.
 B. Top-speed push recovery: what is the right behaviour to teach (brake first, then steer with p2? steer inside the fast gait?) and how do we get labels for it without a policy that already does it?
 C. Top-speed obstacles with no terrain perception: is "fall back to p2 on rough rows via a privileged mask" sound, given 0.2 vs 0.65 discrimination measured on offsets? What would you do instead?
 D. Launch dip 4.2 -> under 4, also with 10 kg: the cheapest thing that works.
 E. The gate you want before the team lead ships m2 instead of m1, as numbers.
EOF
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write --resume-last \
  --model gpt-6.2-astra --effort high < /tmp/claude_190_prompt.txt > 190_codex_run.log 2>&1
echo "codex exit $?" >> 190_codex_run.log
tail -2 190_codex_run.log | cut -c1-220
python codex_usage.py 2>&1 | tail -2
