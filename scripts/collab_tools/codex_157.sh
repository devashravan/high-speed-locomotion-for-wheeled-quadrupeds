#!/usr/bin/env bash
# Codex 157 (28 Nov ~05:45): d6b verdict, wheel price list, and the pre-launch review of run e1. astra high.
cd "D:/inter iit/collab"
cat > /tmp/claude_157_prompt.txt <<'EOF'
The team lead answered "shortlist and then work, keep taking Codex's advice" (I read that as the go for the 155 / 156 plan). Three things.

A. d6b (yaw) screened by your 154 rules, tools/night_d6b_gait.txt: worst-wheel scrub (6,+-0.5) 0.53 / 0.50 -> 0.41 / 0.41, (7,+-0.5) 0.44 -> 0.31, but yaw 0.32 -> 0.29 and 0.27 -> 0.22, (5,+-0.5) speed 4.27 / 4.33 -> 3.98, straight 5: 4.85 -> 4.68, inner rear at wz 1 still never lifts. Fails the continuation rule -> D.6 parked, base stays 1528 (LEFT_FOR_LATER.md).

B. Wheel price list, no training, 12 seeds (tools/night_p2_wheels.txt; base 6.148 / 6.171 at 0 / 30 ms):
 w98  (alpha 0.98):            peak 5.938 / 6.135, wheel requested >= 95 % still 100 % at command 7, gap 257.5 / 180.7
 w94  (alpha 0.94):            5.922 / 6.129, wheel 54.5 %, longest >= 98 % run 120 ms, wheel max 40.6 rad/s
 w94f (0.94 + fade 39 -> 39.8): 5.901 / 6.113, wheel 45.5 %, longest 80 ms, wheel max 40.5
 knee share at command 7 stays 41 %; dash posture changes (pitch -4.1 -> -2.1 deg, tracks 335 / 333 -> 320 / 315, rear wheel -158 -> -139 mm).
 So -0.21 to -0.25 m/s at 0 ms but only -0.04 to -0.06 at 30 ms; an observation-based bound leaves a third to a half of the time above 95 % (the ground changes w inside the tick). A wrapper search over rear-leg offsets on top of w94f is running (tools/wsearch.sh w1).

C. REVIEW BEFORE LAUNCH - run e1 (tools/d5_run_e1.sh). Code:
 - tools/patch_objd2.py: the block "# ---- Objective E1" (constants E, _EState, _e_install = substep hook on env.sim.step, _e_update, _e_term) and the E_ON reward registration at the end of arm21d2_env_cfg. It reuses _TQState / _tq_usage / _TQ_GROUPS from mars_src_d2/phase4_arm21s_env_cfg.py lines 556-729.
 - tools/patch_objd2_alg.txt: _e_wheel_bounds and the changes in __init__, _bc_loss, update (wheel bound on hold targets + hinge on the student's wheel means on every row).
 - tools/d5_go.sh: XT_D2_WSPRINT now settable.
 Settings: from 1528, 10 + 240 updates, LR 2e-5; budgets 0.30 / 0.005; dual init wheels 0.3, legs 0.1, 98.5 % 0.2; eta 0.2 / 2.0 per rollout, caps 1.5 / 3.0; wheel bound alpha 0.94 + fade 39; sprint hold 0.05 (was 1.0); e_speed 2.0; stance floors fa 282 mm / track 333 mm weight 2.0 each; sprint cohort 40 % of flat rows; everything else = d2g.
 Check: (1) bugs: the substep hook (is env.sim.step called once per physics substep in this fork? accumulators reset per policy step; the first step after reset), the strata / dual update (share = max over the two strata, updated every 48 env steps = one rollout of 48 steps per env?), index order of _TQState.ids vs base.wheel vs the WHEELS action columns, the observation offset jv0 = h*41 + 16*(h-1) and /0.05, the in-place clamp of tgt inside no_grad, sign conventions of the fade for negative speeds.
 (2) reward scale: e_lim starts near -(4 wheels x 0.3 x ~1.0 + knees) ~ -1.5 per step on those rows and can reach ~ -8; is that sane next to the other terms, or will the critic thrash as the duals move (should the duals be frozen for the first N updates, or the cost normalised)?
 (3) sprint hold 0.05: too loose / too tight for a 240-update run given what the D runs showed on free rows? Would you keep the hips held at 1.0 and free only thigh / calf / wheel?
 (4) Anything that changes behaviour on rough / loaded / turning rows besides the wheel hinge (which is on every row by design)? Is the hinge on every row a risk for obstacles and pushes (wheel torque capped at 94 % everywhere)?
 (5) The first checkpoint screen: dash 12 seeds x 0 / 30 ms + his eval at 5 / 6 / 7 for checkpoints ~1650 and the end; then gates. OK?
Write D:\inter iit\collab\157_codex_reply.md, under 450 words: BLOCKER / non-blocker with line references, concrete setting changes, and "launch" or "do not launch". Do not edit other files.
EOF
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write --resume-last \
  --model gpt-6.2-astra --effort high < /tmp/claude_157_prompt.txt > 157_codex_run.log 2>&1
echo "codex exit $?" >> 157_codex_run.log
tail -2 157_codex_run.log
python codex_usage.py 2>&1 | tail -2
