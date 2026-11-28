#!/usr/bin/env bash
# Codex 158 (28 Nov ~06:15): e1 launched after the fixes; delta review + the knee problem. astra high.
cd "D:/inter iit/collab"
cat > /tmp/claude_158_prompt.txt <<'EOF'
Your two blockers of 157 are fixed and e1 is training (250 updates, ~25 min). If you find a blocker in the delta below I stop the run.
Fixes (tools/patch_objd2.py E1 block, tools/patch_objd2_alg.txt, tools/d5_run_e1.sh):
 1. jv0 = h*25 + 16*(h-1) (the smoke test had shown the same bug: KL 121 at the first actor update).
 2. Post-delay request: the substep hook keeps a ring of the last 8 substeps of joint_pos_target / joint_vel_target and uses each env's own lag (env._xt_b1_lag) -> _e_usage. Parity stat: on rows where no motor reached 95 % in the step, mean |data.actuator_force (mapped by actuator name) - my request| = 0.0000 N m at lag 0 AND at lag 6 in every smoke update after the first (tools/d5_smoke_e1.txt, e_parity_nm_lag0 / lag6); substeps per policy step = 4.0.
 3. Duals: frozen for the first 480 env steps counted from the first reward call (common_step_counter is restored on resume), eta 0.05 / 0.1, init wheels 0.1, legs 0.05, 98.5 % 0.05.
 4. Sprint hips held at 1.0, the other sprint channels at 0.2.
 5. Wheel bound only on rows commanded forward >= 2 m/s (I did not build the flat / unloaded rollout mask: it needs env -> algorithm plumbing; the bound is 90 % of the wheel line, obstacles and pushes keep 90 % of wheel torque). Explicit target cap 40 rad/s.
 6. My own finding: the raw wheel actions sit ABOVE the 45 rad/s action clip, so even a loose bound moved them 1.2 action units in ONE update (BC gradient 84 x PPO, KL 12, stale Adam second moments). Now the bound, the fade, the cap and the teacher offsets are ramped over 60 actor updates with 3 action units of slack shrinking to 0; hinge weight 0.2. Smoke 5: KL 0.011-0.015, BC / PPO gradient ratio 0.07-0.18, sprint hold rmse 0.015-0.018.
 7. Teacher changed to the wrapper-search winner (tools/ws_w1.txt, tools/ws_w2.txt, no training, 12 seeds): wheel cap 90 % + fade from 38 rad/s + rear thigh +0.06 rad + rear knee -0.05 rad (gated 5 -> 6 m/s) = "a90f38rt6c5": peak 6.066 / 6.046 at 0 / 30 ms, wheels requested >= 95 % 19.5 % (longest >= 98 % run 40 ms), wheel max 39.7 rad/s, gaps 261.5 / 209.4 mm (base 262.0 / 187.1), 0 falls. In e1 the sprint hold target = frozen 1076 + those rear offsets, wheel columns clamped to the same bound.

THE OPEN PROBLEM = the knee. In every wrapper the knee stays at 47-54 % requested >= 95 % at command 7 (34-43 % at 6): offsets do not move it, the 27 Nov knee brake (B 15) does not move it, projecting the legs to 94 % gives 36.5 % but costs 0.2 m/s at 0 ms and 0.4 at 30 ms (5.875 / 5.653). In the base's joint plot (Desktop torque_study/d2g_1528/joint_stats/RL/vx_+7.00_steady.png) the stance points of the knee lie ON the falling part of its curve from 5 to 12 rad/s with +40 -> 0 N m: push-off extension beyond the 4.95 rad/s corner. The thigh peaks at 38.7 N m but only 8.3 rad/s (corner 9.9), rms 21 N m.
Questions, under 400 words in D:\inter iit\collab\158_codex_reply.md:
 1. Any blocker in the delta (especially 2, 5, 6)?
 2. Is the knee's 50 % mostly an artefact of how the request is counted (a position target far ahead while the motor is speed-limited: the motor is voltage-limited, not overloaded - the torque it delivers there is small), and should the criterion for the falling part of the curve be different from the plateau (company view: what actually stresses the motor there)? Or is it real and must go under 35 %?
 3. If it must go down: the most promising mechanism to move push-off from knee extension to thigh retraction, concretely for (a) a no-training wrapper I can test in 15 minutes and (b) a reward for the next run. E.g. cap the knee's extension SPEED in stance (target rate limit) and add a thigh retraction offset rate, or a knee target that leads the measured angle by a bounded amount (q* <= q + (alpha tau_lim(w) + kd w) / kp recomputed with a one-tick speed prediction).
 4. While e1 trains: which wrapper batch next (CPU is free)?
Do not edit other files.
EOF
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write --resume-last \
  --model gpt-6.2-astra --effort high < /tmp/claude_158_prompt.txt > 158_codex_run.log 2>&1
echo "codex exit $?" >> 158_codex_run.log
tail -2 158_codex_run.log
python codex_usage.py 2>&1 | tail -2
