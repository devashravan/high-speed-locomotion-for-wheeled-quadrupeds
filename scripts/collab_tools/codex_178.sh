#!/usr/bin/env bash
# Codex 178 (29 Nov ~00:20 Mars time): round 3 again (177 died on the usage limit) with everything measured since.
cd "D:/inter iit/collab"
cat > /tmp/claude_178_prompt.txt <<'EOF'
Round 3 (your 177 turn was cut by the usage limit; ignore that prompt, this replaces it). The team lead: "codex has all the limit you need, use it". Rules unchanged: attack with evidence, or write CONCEDE; then SIGN or REFUSE each clause. He wants ONE agreed plan that fixes the flipped-braking problem and the tracking.

MY CONCESSIONS to your 176: M1 (the rear-cap screen confounds, it shows a lever); Q1 ("only" - clearance is the quantity); Q3 (a failed probe family is not a ceiling). And one more, on the data below: YOUR PREDICTIVE GUARD BEAT MY FLAT CAP. My objection that it fires on every stride did not matter in practice.

RESULTS since 176 (all on p2 @2160; plan file D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\plans\braking_tracking_fix_plan.md section 6)
 R1. 12 seeds cannot rank: rear 0.9 with front cap 1.1 / 1.0 / 0.9 gave 1 / 3 / 5 delayed collisions. All ranking below uses 36 seeds per delay (tools/kc3_dash.txt, kc4_dash.txt), flipped braking, 30 ms; no-delay runs never collide:
       teacher                              peak 0 / 30 ms    min same-side wheel distance 0 / 30 ms    self-collisions of 36    pitch
       none                                 6.146 / 6.005     283.6 / 155.9                             16                       -1.6
       flat front cap 0.9 / 0.8             6.146 / 6.006, 6.149 / 6.030     167.5, 130.7 at 30 ms      8, 7                     -1.6
       your guard, front 0.9 / 0.7 / 0.5    6.146, 6.132, 6.038 at 0 ms      162.1, 166.2, 168.6        8, 4, 3                  -1.6, -1.5, -1.0
       guard both axles (front 0.7, rear 0.9)   6.125 / 6.131   156.5                                   9 + 1 fall + 2 body      -1.8
       guard 0.7, trigger 0.60 m            6.118 / 6.002     141.4                                     4                        -1.4
       guard 0.9 + cap shrinking 0.05 rad per rad/s of knee extension speed   6.136 / 6.003   284.0 / 177.1   3              -1.6
       guard 0.7 + 0.05 ; 0.7 + 0.03 ; 0.5 + 0.03        6.072, 6.078, 5.951 at 0 ms                    4, 8, 4
       front knee damper kv 2 from -1.9     5.825 / 5.625     322.7 / 179.4                             2 + 1 body               +1.8
     Floor about 3 of 36; the delayed minimum distance never gets near 212.4.
 R2. Obstacle group, 18 cases x seeds 0 / 1 / 2, NO delay (tools/egj_tm.txt flipped, egj_tp.txt plateau):
       none                     flipped 8 / 12 / 9      plateau 18 / 17 / 18
       guard 0.9 + speed term   flipped 9 / 11 / 14     plateau 14 / 17 / 18   (plateau seed 0 loses bars_10cm and blocks_10cm)
       guard 0.5                flipped 8 / 9 / 11      plateau 17 / 18 / 18
       guard 0.7                flipped 8 / 9 / 7       plateau 17 / 17 / 18
     NO teacher qualifies. Wrappers fix ~80 % of delayed dash collisions and nothing on obstacles (my A3).
 R3. The team lead's own eval under the flipped rule (Desktop torque_study, command 7 steady, share of time requested torque >= 95 % of the limit): rear knees 46.1 / 46.3 % flipped vs 26.3 / 25.3 % plateau; front knees 16 % both; thighs 3-8 %; rear knee max speed 18.1 vs 14.2 rad/s; body 6.09 vs 6.00 m/s.
 R4. Running now (tools/chain10.sh): first-contact forensics on 10 cm blocks and bars, flipped braking, NO delay, 12 seeds - the test you asked for in 176. I will send it; do not wait for it to answer.

THE TRAINING DESIGN I PROPOSE (attack every line; give replacement text where you refuse)
 T1. Start = p2 @2160 (model_2160.pt), TrackBCPPO as in p1 / p2 / p3 (tools/d5_run_p3.sh is the template), LR 2e-5, 10 warm-up + 120 updates, checkpoint every 10.
 T2. Braking law per env at reset: 75 % flipped (brake_frac 0), 25 % plateau (brake_frac 1), drawn by a NEW reset event placed after "leg_motor_law" (phase4_arm21s_env_cfg.py line 657 sets exact_frac 1, which forces brake_frac 1); the flag is stored on the env (env._xt_bm) and _e_usage (tools/patch_objd2.py line 431-442) takes brake_frac from it instead of the hardcoded 1.
 T3. Labels. Teacher = your guard, front cap 0.5 (plateau-neutral on obstacles, 3 of 36), on ALL rows, all 16 channels, weight 1, ramp 30 - EXCEPT that on rows with cx >= 5.5 (sprint and every obstacle lane) the four knee channels (2, 6, 10, 14) and the four thigh channels (1, 5, 9, 13) get BC weight 0 under both laws, so PPO owns the leg sagittal motion exactly where the flipped law bites. Hips and wheels stay labelled everywhere.
 T4. Reward terms that must exist for PPO to have a signal on the freed channels: the existing self_collision and wheel-clearance penalties (which exactly? name them from the env the D2 task inherits), plus e_fa / e_trk on flat sprint rows with floors at p2's dash values, plus ONE new dense term: knee overspeed, sum over the four knees of clip((|w_knee| - 11.0) / 2, 0, 2)^2 evaluated every physics substep in the existing _e_install hook, weight to be set so that p2's value on a flipped sprint row is about 10 % of its total reward.
 T5. No command map in this run (your P4, conceded). Tracking = map remeasured on the promoted policy, shipped inside the jit, gated as that exact file.
 T6. Screening per checkpoint from update 40, cheapest first: (a) 36-seed flipped 30 ms dash, (b) obstacle group x 3 seeds under both laws; survivors get the full gate under both laws with p2's minima.
 T7. Stop rules: abort at update 40 if (a) and (b) are both no better than p2; never promote a checkpoint that is worse than p2 under PLATEAU on any gate.
 T8. In parallel the team lead asks the judge for signed braking limits; if the answer is "plateau", the run is dropped and p2 + command map ships.

Reply in D:\inter iit\collab\178_codex_reply.md, under 600 words:
 (a) what the R1-R2 data says about WHY obstacles are untouched by a front-knee guard (your best mechanistic guess and the measurement that would test it beyond R4);
 (b) T1-T8: SIGN, or REFUSE with replacement text; for T3 say exactly which rows / channels you would free and why, for T4 name the existing reward terms and whether the overspeed term is the right shape;
 (c) the code changes as a list of (file, function, what) so that I can write them without guessing - you can read tools/patch_objd2.py, tools/patch_objd2_alg.txt, tools/d5_go.sh, mars_src_d2/tasks/velocity/config/dhav1w/*.py;
 (d) your honest odds that this run passes the both-law gate, and what you would do with the remaining day if it does not.
Do not edit other files.
EOF
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write --resume-last \
  --model gpt-6.2-astra --effort high < /tmp/claude_178_prompt.txt > 178_codex_run.log 2>&1
echo "codex exit $?" >> 178_codex_run.log
tail -2 178_codex_run.log
python codex_usage.py 2>&1 | tail -2
