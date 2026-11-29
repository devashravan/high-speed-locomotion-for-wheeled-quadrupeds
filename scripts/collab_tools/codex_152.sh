#!/usr/bin/env bash
# Codex 152 (28 Nov): pre-launch review of the D.6 trial code (d6a) + the fore-aft wrapper result. astra high.
cd "D:/inter iit/collab"
cat > /tmp/claude_152_prompt.txt <<'EOF'
The team lead said "Yes, go" to the plan of 151 (D.6 trial first, D.5 inside E). Two things.

A. The fore-aft wrapper result you could not see (tools/d19_thighwrap.txt, base 1528, 12 seeds, 0 falls; base peak 6.148 / 6.171 at 0 / 30 ms, min same-side distance 262.0, fore-aft 362 / 282):
 front wheels +30 mm: peak 5.943 / 6.010, distance 283.0, fore-aft 393 / 308, front wheel -31 mm
 front wheels +60 mm: peak 5.572 / 5.858
 rear wheels 30 mm back: peak 6.178 / 5.903 (12/12 seeds >= 6.15 at 0 ms, but -0.27 at 30 ms), distance 283.3, fore-aft 384 / 297, pitch -6.7 deg (base -4.1)
 at 30 ms the dash minimum stays 187.1 for every wrapper (they switch on 2 s after the start: it is a launch event).
No action now; it goes to E.

B. Review before launch (I launch after your reply unless you find a blocker). Code: tools/patch_objd2.py - the block of constants starting "# d6a (28 Nov, Objective D.6", the kind-6 sampling lines (D2_HARD_VX / D2_HARD_WZ), _D2State (sites4, t_load, off), the "---- D.6 (d6a)" section of _d2_update, and the three RewardTermCfg at the end. Run settings: tools/d5_run_d6a.sh (everything else identical to d2g; start = d2g model_1528.pt; 10 warm-up + 150 actor updates, LR 2e-5; XT_D2_MIX 0.10,0.10,0.15,0.20,0.15,0.30; hard turns vx U(5,7), |wz| U(0.3,1); weights scrub 0.5, dwell 0.3, guard 1.0).
I raised your start weights (0.2 / 0.2) to 0.5 / 0.3 because the scrub cost now has a 0.08 m/s free band (the straight dash's own level) and the d_calf fix needed weight 4 to move anything in 120 updates; the guard is +1.0 x 0.5 [clip(sgn wz/|c_wz|) + clip(vx/c_vx)].
Check specifically:
 1. Mask: d6 = live & kind in {5, 6} & c_vx >= 5.0 & |c_wz| >= 0.3 & unloaded. TrackBCPPO's free set is (cx >= 5.0) & (|cw| >= 0.3) -> BC weight 0 on exactly these rows? Any row in d6 that still gets the 919 hold or the 0.01 rest hold (kind 5 samples vx up to 5.5)?
 2. Contact logic: touched = max over substeps of |F| > 1 N (force_history); off counts consecutive untouched policy steps; t_load resets when off >= 3; "lifted" stat fires when off == 3. Off-by-one or reset bugs? Does site_lin_vel_w rotated into the base frame give the ground-relative sideways speed of the axle (it includes the yaw term wz * x), as intended?
 3. Guard: can 1.0 dominate so the policy trades the trot for raw yaw, or slows the sprint rows? (d6 rows only.) Is forward clip(vx / c_vx) at c 7 (achievable ~5-6) harmless?
 4. Anything that changes behaviour on NON-d6 rows versus d2g (besides the command mix and the hard-turn range).
 5. Screen I will run on checkpoints 80 and 160 vs 1528: d17 contact-force gait table at (5,+-0.5) (6,+-0.5) (7,+-0.5) (5,1) (6,+-1) (7,1) (6,0) (7,0) (0,1) (2,0.5) (4,0.5), 2 noise seeds each; 12-seed dashes at 0 / 30 ms (peak, gaps); then full gate only for a checkpoint that passes. Missing case?
Write D:\inter iit\collab\152_codex_reply.md, under 350 words: BLOCKER / non-blocker list with line references, and "launch" or "do not launch". Do not edit other files.
EOF
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write --resume-last \
  --model gpt-6.2-astra --effort high < /tmp/claude_152_prompt.txt > 152_codex_run.log 2>&1
echo "codex exit $?" >> 152_codex_run.log
tail -2 152_codex_run.log
python codex_usage.py 2>&1 | tail -2
