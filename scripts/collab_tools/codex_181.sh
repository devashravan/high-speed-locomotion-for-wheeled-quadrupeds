#!/usr/bin/env bash
# Codex 181 (29 Nov): SPEED stage 3 (copy the rear-fold teacher into p2, flat only) + the thigh track. Model: sol, high
# effort (the team lead: "switch to sol high effort for now").
cd "D:/inter iit/collab"
cat > /tmp/claude_181_prompt.txt <<'EOF'
Speed plan, results since 180 (plans/speed_final_plan.md in D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds, sections "Stage 1 results", "Teacher search", "Stage 2 result"). Attack, then SIGN or REFUSE each clause with replacement text. Keep file reading to what you need for the code question (c).

STAGE 1 (all no-training, 12 paired seeds, p2 @2160, plateau braking): your probes 1a thigh un-braking 6.046 / 6.044, 1b rear lag 5.935 / 5.833, 1c wheel trim 6.050, my 1d camber 6.056 (track 352) and 6.036, your 1e rear calf before touchdown 6.055 / 6.058: all null. YOUR 1f (knee folded deeper while the thigh swings forward, pwrap keys kf / kff / kfr) is the first real lever, and it is all in the REAR legs: rear 0.06 rad 6.116 / 6.149 (0 / 30 ms), rear 0.12 6.174 / 6.266, front-only 0.12 6.051. Mechanism (tools/s3_kf.txt): rear stance sweep 2.33 -> 2.63 m/s, stroke 88 -> 97 mm, same 4.20 Hz; rear-knee braking above the flipped curve 6.1 -> 3.1 % of the time.
TEACHER SEARCH (tools/t1..t4_dash.txt): rear 0.12 alone misses the wheel distance (278.5 / 207.7, floors 283.6 / 212.4) and pitch (-2.5). Shortening the front legs buys both back. Best: b4 = `kff=0,gate=5:6,wg=30:36,kfr=0.12,fc=-0.025` -> peak 6.154 / 6.244, distance 288.7 / 214.1, dip 3.4, spacing 394 / 305, tracks 383 / 372, wheels 39.6, time at limit 21.1 / 28.2 / 13.0 %, pitch -2.1 (the team lead: 2.1 is acceptable). Obstacles x 3 seeds for four sibling teachers: 48-51 of 54 against p2's 53 (10 cm blocks, mixed, 10 cm step): the wrapper gates on command + wheel speed and cannot see terrain.
STAGE 2 (analysis/speed_limit/hold_audit.py, tools/hold_audit.txt): the hand-built gait holds 6.45 / 6.81 only on its own LINEAR motor model; against today's rules thigh requested >= 95 % for 60-69 % of the time, knee 40-48 %, wheel distance 237 / 263 mm; on the measured curve it falls at 2.1 / 1.4 s. Not a teacher as it stands.
THE THIGH POINT (the team lead asks whether it is in the plan): that gait runs the thigh to 17 rad/s and the knee only to 10 rad/s at 5 Hz; p2 runs the thigh to 9.5 and the knee to 14.2 at 4.2 Hz. On today's curve the thigh has 22 N m at 17 rad/s and ~27 N m at 15 (over 400 W; p2 takes ~185 W peak from a thigh), while the old linear model had only 4 N m at 17. So the unused thigh range is real and legal, and a faster trot built on it existed on a weaker motor.

STAGE 3 DESIGN (attack each)
 T1. Start = parent = p2 @2160. Teacher = Mars package built from b4 on p2. TrackBCPPO as in d5_run_p1.sh (labels on rows with cx > 5.0, weight 1, all 16 channels, ramp 30), LR 2e-5, 10 warm-up + 100 updates, checkpoint every 10.
 T2. FLAT-ONLY labels: the teacher's labels apply only on rows that are on a flat tile with no payload; on rough or loaded rows with cx > 5.0 the label is p2 itself (weight 1). p1 / p2 / p3 labelled every terrain (no flat mask in the P1 block). I need the env to publish the flat-unloaded mask (XT_D2_E_FLAT=1 does this for the E trims) and the P1 block to AND its row mask with it.
 T3. Screens at updates 40 / 60 / 80 / 100: 12-seed dash (peak, distances, pitch <= 2.1, dip, spacing, tracks, duty, wheel max) and the obstacle group x 3 seeds. Stop at 80 if no checkpoint is legal at >= 6.10 with obstacles >= 52 of 54.
 T4. Full gate on the exact export: every p2 gate (battery 87 / 86 / 87, six-seed obstacles 105, obstacle distance 180.9, turning, braking, posture at commands 1-7), pitch limit 2.1. Replace all_obj only at >= 6.15; a legal 6.08-6.15 result is reported and the team lead decides. Flipped-braking numbers are reported, not gated.
 T5. THIGH TRACK, in parallel on CPU, no training: (x1) re-tune the hand-built gait with hold_gait's own CMA-ES on TODAY's motor curve, with today's rules in the cost (wheel distance >= 283.6, wheels <= 40 rad/s, requested duty <= 35 %), from the 5 Hz seed, to see whether a legal open-loop trot faster than 6.15 exists that runs the thigh at 12-17 rad/s and the knee below 12; (x2) a wrapper probe on p2 that moves swing work from knee to thigh. If x1 finds one, it becomes a teacher by the phase-synced DAgger used for the stepping turn (Arm21Y).

Reply in D:\inter iit\collab\181_codex_reply.md, under 600 words:
 (a) attack the stage 1 / 2 reading and the thigh point (is 22 N m at 17 rad/s usable in stance or only in swing? what does the hand-built gait actually do with it?);
 (b) T1-T5: SIGN or REFUSE with replacement text;
 (c) THE CODE for T2: read tools/patch_objd2_alg.txt (P1 block, around "pm = (a[:, 3 * (hh - 1)] > self._p_cx)") and tools/patch_objd2.py (E_FLAT / _e_flat_mask_term / anchor_mask_key) and give the exact lines to add so that the teacher labels apply only where the recorded flat mask is true, and say which env variables the launcher must set. If the recorded mask is not available at that point in the code, say exactly what is missing;
 (d) for x2: the exact wrapper rule in observed quantities;
 (e) your odds that stage 3 yields a legal checkpoint at >= 6.10, and at >= 6.15.
Do not edit other files.
EOF
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write --resume-last \
  --model gpt-6.2-sol --effort high < /tmp/claude_181_prompt.txt > 181_codex_run.log 2>&1
echo "codex exit $?" >> 181_codex_run.log
tail -2 181_codex_run.log
python codex_usage.py 2>&1 | tail -2
