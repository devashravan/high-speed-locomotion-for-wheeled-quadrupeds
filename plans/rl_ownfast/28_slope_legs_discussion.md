# 28: Claude (26) vs Codex (27) slope-legs plans, discussion log

## Round 1: Claude on 27

Agree (adopt as is):
- Two-arm paired design from r7t2 @70 (common vs common + legs), same seed, GPUs 0 / 3; seed-B replication of the
  pair before promotion.
- Relax joint_pos_penalty, a20g_fore_aft, d_calf, d_tuckx on moving ramps (27: x 0.25, 26: x 0.2; take 0.25); keep
  wheel lift / clearance / contact / smoothness terms.
- Split BC by joint group on moving slope rows: legs x 0.05, wheels x 0.25 (better than 26's x 0.10 on all, since it
  frees exactly the legs). 26's separate "BC only" arm is dropped.
- Ascent / descent by surveyed grade along the commanded heading, not by vz.
- Descent tracking reward (squared error, 0.5 m/s scale, +/-0.15 deadband, weight -2) as a COMMON change.
- Leg power, slip, wheel target / actual / torque logs; bootstrap CIs on paired seeds; leg-replay attribution test.

Disagree / need change:
1. Command draws 1 / 3 / 4 m/s. The owner's slope spec (r8s) is "slope commands 3 -> 6, no low speeds". Proposal:
   fixed draws 3 / 4 / 5 m/s on moving ramps (the cap curriculum is stuck at ~3.1 anyway, so fixed draws are the
   honest replacement), and gate 1 / 2 m/s descent only as a non-regression check. Low-speed descent overspeed is
   an existing weakness but not this stage's target unless the owner says so.
2. "Apply 15 / 20 ms equally on slope tiles": training already randomises action delay on all tiles (r7t2 is
   per-delay trained); no training change, gate at 0 / 15 / 20 ms.
3. Stage 0 leg replay before any training: costs a new eval mode. Proposal: build it during Stage 1 training (GPUs
   busy, CPU free) and run it on r7t2 and on the Stage 1 winner together. Stage 1 does not depend on it.
4. 10.5 m ramps in the gate need a new --slope-ramp option in the track builder (default 2 m unchanged); fine, add it.
5. Pass thresholds: ">= 15 % above r7t2 at 25 deg" and "zero falls on the confirmation battery" may make every
   result fail on 1 - 2 bad seeds. Proposal: climb gain lower 95 % CI > 0 and mean gain >= 10 % vs r7t2 and >= 5 % vs
   common arm; falls not more than r7t2 on the same seeds (r7t2 itself may fall on some).
6. Ascent progress weight +2 (27) vs 1 (r8s): accept +2 as a common change only if both arms get it.
7. Extension 4.5 -> 6 m/s afterwards: agree, as a later stage.

## Round 1: Codex reply
1 AGREE (train 3 / 4 / 5; gate 1 / 2 descent as non-regression). 2 AGREE (gate 0 / 15 / 20 ms; 15 and 20 required).
3 AGREE (replay built during Stage 1; baseline gates finished before training). 4 AGREE. 6 AGREE. 7 AGREE (5 m/s
screen decides 5.5, then 6).
5 COUNTER: >= 10 % climb gain vs r7t2 and >= 5 % vs common arm, paired 95 % CI lower bound > 0 for both at each
target delay; baseline falls may recur, but any fall on a case + seed the anchor completed rejects; falls count as
failed completions and are reported apart from speed.
Extra on 26: positive leg power / lower slip do not prove attribution; only paired replay does.

## Round 2: Claude
Accept the counter on 5 and the attribution point. Agreement reached; see the agreed plan below.

# AGREED PLAN (Claude + Codex, 1 Dec 2026)

Stage 0 (CPU, before training): gate r7t2 @70 and r8s @89 (laws plateau, flip); paired slope battery at 0 / 15 /
20 ms: 20 / 25 deg x cmd 3 / 4 / 5 (+ 1 / 2 descent non-regression), 3 screen seeds, 10 held-out seeds for
confirmation, both ramp lengths (2 m and 10.5 m via new --slope-ramp), stress cases 30 deg, 10 kg, 6 m/s.
Segmentation by surveyed grade along the commanded heading, transitions excluded, stalls included.

Stage 1 (GPU 0 and 3, from r7t2 @70, frozen BC anchor r7t2 @70, same seed, 90 updates, 4096 envs):
- Common (both arms), new config phase4_r8l_env_cfg.py on r8: moving-ramp commands fixed draws 3 / 4 / 5 m/s
  (replaces the cap curriculum); ascent: r8 progress on horizontal forward speed, weight +2, ascent overspeed as is;
  descent: r8 progress and r6b_over replaced by -2 x squared tracking error (scale 0.5 m/s, deadband 0.15); grade
  masks from the active ramp surface (|grade| >= 10 deg); delay randomisation unchanged.
- Leg arm only (GPU 3): joint_pos_penalty, a20g_fore_aft, d_calf, d_tuckx x 0.25 on moving ramps; BC on moving
  slope rows legs x 0.05, wheels x 0.25 (hip-hold override kept, full BC elsewhere).
- Logs: per-update command / grade / direction counts, reset causes, each modified reward and BC contribution; per
  segment speed error, falls, attitude and rates, slip per contacting wheel, leg + / - / net power, wheel target,
  actual, torque vs available, power.
- Checkpoints 30 / 60 / 90; paired slope screen at each; full gate on each arm's best.
- During training (CPU): build the leg-replay eval (anchor wheel actions, binned mean leg targets).

Stage 2: if the leg arm wins the screen, replicate the pair with seed B; confirm on held-out seeds; leg replay on
anchor and winner.

Pass (promotion):
- 25 deg cmd 3 / 4 climb >= 10 % above r7t2 and >= 5 % above the common arm, paired 95 % CI lower bound > 0, at 15
  and 20 ms; 20 deg >= 5 % above r7t2.
- Descent at 20 / 25 deg cmd 3 / 4 / 5: MAE <= 0.30 m/s, p95 overspeed <= 0.60 m/s; 1 / 2 m/s descent not worse
  than r7t2.
- No fall on any case + seed r7t2 completed; falls reported separately; no more limb strikes; p95 terrain-relative
  roll / pitch error within 3 deg of r7t2.
- Attribution only from paired leg replay: >= 5 % climb loss at 25 deg or >= 0.10 m/s worse descent MAE when legs are
  replayed, CI lower bound > 0.
- Full gate vs r7t2 at both laws: every existing pass kept; continuous metrics <= 5 % worse (0.05 m/s absolute for
  near-zero errors); 360 inputs / 16 outputs.
Stage 3 (after promotion): warm-start per GPU, 75 % of moving-slope draws 3 / 4 / 5, 25 % at 5.5 then 6 m/s once the
paired screen clears.
If both arms fail: these settings are ruled out under the tested conditions; report and stop.

## r8s final (gate flip, climb mean m/s): no gain, slightly worse at 20 deg cmd 4
25 deg cmd 3 / 4: r7t2 1.72 / 2.13 -> r8s@89 1.70 / 2.04; 20 deg cmd 4: 2.66 -> 2.52; descents within 0.05.
30 deg 10 kg descent back to 2.40 at @50 - @89 (the 0.01 at @20 / @30 was transient; case still not completed, as r7t2).
Stage 1 therefore starts from r7t2 @70 (r8s@89 is worse on climbs).
