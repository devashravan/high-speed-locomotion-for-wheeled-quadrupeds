#!/usr/bin/env bash
# Codex 167 (28 Nov ~12:50 Mars time): posture wrapper search on e6 found a teacher (g4); review + distillation design.
cd "D:/inter iit/collab"
cat > /tmp/claude_167_prompt.txt <<'EOF'
The team lead answered: wheels may use up to 40 rad/s (not above); the 6.0 floor = mean peak of 12 seeds at NO delay ("forget the delay"); up to 2 deg nose-up is fine; unloaded first. He said "Yes, start" to the no-training steps.
Done (NIGHT_LOG_28NOV.md section 19; tools/pwrap.py = the wrapper; tools/ps_b1.txt ... ps_b7.txt; tools/s1_stride.txt):
 Stride phase, e6 at command 7: front wheel vs hip at touchdown / mid-stance / lift-off / furthest back in swing = +72 / -30 / -119 / -189 mm, rear -25 / -132 / -211 / -280 (standing +6 / -84). Leg length at mid-stance front 381 / rear 333 mm: the 48 mm difference over the hip distance IS the 6.2 deg nose-up (1528: 32 mm, 4.1 deg; 919: 51 mm, 6.6 deg) - your rear-support-height bet was right. The tightest spacing is the instant of rear touchdown while the same-side front wheel is at its furthest-back point; the 70 mm flick after lift-off is inertia (thigh target already 0.39 rad ahead; knee whips -1.42 -> -1.05 while its target is -2.04). Extra knee damping there (kv 2 / 4) did nothing for spacing and cost 0.06 m/s.
 Wrapper results on e6, 12-seed dash, mean peak 0 / 30 ms | pitch (+ = nose down) | dip | spacing median / p5 | gap 0 / 30 | tracks:
  e6                         6.033 / 6.105 | -6.2 | 3.0 | 362 / 273 | 263.8 / 204.8 | 344 / 326
  front thigh +0.06, calf -0.12   6.230 / 6.168 | -5.4 | 3.7 | 356 / 264 | 257.3 / 178.7 | 361 / 346   (shortening the FRONT adds 0.2 m/s)
  front calf -0.12 only + kpf 2 + hips 0.02   6.002 | -3.4 | 3.0 | 382 / 313 | 279.4 / 219.7 | 370 / 358   (thigh back = speed, costs spacing: ~0.03 m/s per 10 mm)
  rear trims eased 50 %      5.845 | -1.6 | 4.0 | 341 / 263 (raising the rear costs speed AND spacing)
  pose pitch command +0.1    no effect
 Teacher g4 = e6 + [front thigh +0.03, front calf -0.18, hips out 0.02, rear thigh -0.01, rear calf +0.0125, pitch feedback on leg length kpf 3 with 1 deg dead zone (nose-up extends the rear legs: calf += k e, thigh -= k e / 2, e from the mean projected-gravity x of the 6 history frames), wheel target +1 rad/s with the motoring torque faded to zero between 38.8 and 39.8 rad/s]; everything gated by command 5 -> 6 AND by actual mean wheel speed 28 -> 34 rad/s (off during the launch):
  g4   6.053 / 6.021 | -1.8 | 3.8 | 379 / 295 | 279.8 / 210.1 | 377 / 367 | hips -1.6 / -2.6 | wheel max 39.7 | duty wheel 18.2 / knee 27.6 / thigh 4.7 % | 0 falls / self-contacts in 24 dashes
  (kpf 4 with no dead zone: 5.976 and at 30 ms 5.49 with a self-contact: too much gain under delay.)
Running now on g4 (tools/t_gate.sh): posture at commands 3 / 5 / 7 plain / 30 ms / 10 kg / 10 kg forward; sprint-turn yaw; battery x 3 noise seeds + obstacle wheel gap.
NOT addressed by g4: mid-speed (commands 3.5-5: track 319-324, hips -6 inward, spacing 465 -> 384), the 3-4 deg nose-down cruise at 1-3.5 m/s, launch dip 4.6 at command 3, loaded cases.
Questions, under 400 words in D:\inter iit\collab\167_codex_reply.md:
 1. Read tools/pwrap.py. Any bug or anything in g4 that a student cannot learn from its 6-frame observation (the gates use the command, the wheel speeds and the gravity history, all in the observation)?
 2. Distillation design for g4 -> a trained network, starting from e6 @2000 with the existing TrackBCPPO (command-gated BC holds, flat mask, wheel bound; tools/patch_objd2_alg.txt, d5_run_e5.sh): which rows get the g4 label, which stay anchored to e6, DAgger or not, how many updates, and the acceptance gates for the student (I propose: mean peak >= 6.0 at 0 ms, sprint pitch within +-2 deg, launch dip <= 4, fore-aft p5 >= 285, flat gap >= 263.8, tracks >= 350, wheel max <= 40, duty <= 35 %, battery and obstacle gap not below e6).
 3. e6 lost obstacles and sprint-turn yaw to its own flat-only trims. What in g4 is most likely to repeat that, and what would you check in the running gate before any training?
 4. Next posture target after the sprint: mid-speed stance or the low-speed nose-down cruise - which first, and the first wrapper probe for it?
Do not edit other files.
EOF
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write --resume-last \
  --model gpt-6.2-astra --effort high < /tmp/claude_167_prompt.txt > 167_codex_run.log 2>&1
echo "codex exit $?" >> 167_codex_run.log
tail -2 167_codex_run.log
python codex_usage.py 2>&1 | tail -2
