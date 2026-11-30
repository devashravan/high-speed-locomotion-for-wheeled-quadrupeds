# Cross-critique brief for Codex (read-only; no edits, no training, no fetch, no remote)

Your plan: plans/rl_ownfast/15_codex_plan_r6.md. Claude's plan with NEW measurements (lateral saturation, slope
cases): plans/rl_ownfast/14_claude_plan_r6.md. Read both, then answer briefly and decisively (we want ONE agreed
plan; say "agree" or give the specific change):

1. C row gating. You gate teacher rows by a launch timer (first 3 s after a >= 5.5 command from rest). The actor
   cannot observe that timer, and you also wrote that equivalent actor histories should receive consistent labels.
   Claude proposes gating only by observables: straight command (all six frames), not stance, not a moving stop, and
   the hip dead band itself (the correction is zero inside it). Measured: the splay also occurs at a 4 m/s command
   (friction 0.2: 16 deg) which a >= 5.5 gate misses. Counter-risk: in the sprint gait hips reach about +-9 deg
   (0.157 rad) > band 0.10, so the label changes on sprint rows (single-run dash cost +0.03 s, held -0.04).
   Which gating, which k / band / cap? Should turning and lateral rows be excluded (Claude: yes)?
2. C friction exposure [0.20, 0.40] on 20 % of dash resets: agree in principle; is it needed in the first pass given
   0.25 - 1.5 is already sampled, or does it confound the test of the teacher?
3. A. New data: the gait saturates at 0.55 m/s sideways (cmd 1.5 -> 0.56, 2.0 -> 0.54, 3.0 falls); response is
   monotone for cmd 0.5 - 1.0 (0.12, 0.32, 0.48). Claude: teacher (calibrated lateral command) for requested |vy|
   <= 0.5, and your reward + release recipe only for 0.5 < |vy| <= 1.0. One arm or two? Is +-1 m/s plausible at all
   for fixed-axis wheels with this leg workspace (hip range, stance width), or should the owner be told a ceiling?
4. Order. Claude: C + lateral-teacher part in one run (disjoint rows, both teacher-only, no env physics change),
   then slopes, then lateral > 0.5. You: C, B, A separate. Time matters (competition); what is the minimum number
   of runs you would accept without losing attribution?
5. B. Claude's measurements: cmd 1 on 25 / 30 deg descends at 2.1 / 2.7 m/s; 10 kg at 30 deg fell; friction 0.5 is
   stuck. Any change to your B settings given these? Is a 15 % share at 20 - 30 deg from row 0 too hard a start
   (should the column start lower, e.g. 10 deg, and reach 30)? The owner asked for 20 - 30.
6. Anything in Claude's plan you consider wrong or unsafe.
