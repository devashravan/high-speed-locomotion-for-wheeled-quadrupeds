# rl_ownfast r3 (30 Nov 2026, 03:40): finish the stance and start on peak speed, in one round of two matched runs

Owner (after r2a2 @89): raise the share of zero-standing commands a little; move on to increasing the peak speed.

## Base and what stays
Warm start and BC anchor: r2a2 @89 (low speed 0.47 at 0.5, reverse -0.34 at -0.5, stance 0.113 rad, held 6.13 /
6.14 / 6.01 m/s at 15 / 20 / 30 ms). All r1 / r2a / r2a2 settings stay (flipped law, Kp, contact termination,
low-speed teacher with r2a2 @89 as the teacher now, stance gate and rewards).

## Stance (both runs)
1. Standing share `rel_standing_envs` 0.15 -> 0.25 (owner). In r2a2 stance rows were ~8 % of samples.
2. Stance target uses the STUDENT's own current action as its base (not the anchor's): label = mu_student (detached)
   + clip(-(q - q_default), +-0.15 rad) / action scale, weight 1, on flat unloaded stance rows. Anchoring the
   correction to a fixed policy has a fixed point short of the target (r2a2 stalled at 0.113 rad between @50 and @89);
   with the student's own action each update moves it further until the measured error is zero (integral action).
3. Stance-creep sequences may start at ANY command resample on flat, unloaded, non-dash rows (probability 0.10 per
   resample), not only at episode start (r2a2: 1-4 % of new episodes were eligible, 0.4 % of robots ran a sequence).

## Speed (matched arms, one GPU each)
4. Both arms: sprint wheel-overspeed cost threshold `XT_S_WTH` 45 -> 40 rad/s (the 15-20 ms "speed" is partly wheels
   above 40, a rule violation; agreed plan 08 item 7).
5. Arm A (control): sprint rows' thigh / knee BC weight as in r1 (0.35).
   Arm B (released): sprint rows' thigh / knee BC weight 0.1; hips / wheels held. Evidence: the team's own speed plan
   (plans/speed_final_plan.md part C.8) names releasing the sprint hold as the one untested training lever; every
   stage since e6 held the sprint to the parent. r1 at 0.35 did not change held speed.
6. Screens at 40 / 60 / 80 actor updates on both arms; promotion needs: no new contacts or falls, wheels <= 40 rad/s
   for <= 5 % of the 15 / 20 ms dashes, held speed at 15 / 20 ms not below r2a2 (6.13 / 6.14), stance <= 0.06 rad.

## Codex review (folded in) and implementation
- Stance label base frozen per update (student mean on every stored transition at the start of the update), gain 0.5,
  applied correction capped at 0.05 rad (`rl/r3_bc.py`). Obs-based pose (with its noise / encoder bias) is kept as the
  feedback signal; Codex preferred simulator pose for the label: noted, not done (the deployed policy only sees the
  measured pose, and the label is averaged over thousands of rows).
- Sprint release split from obstacle rows: `XT_R3_SPRINT_RELAX` acts on straight sprint rows only.
- Sequences at a resample: not on standing / dash / sprint-cohort / exam / paired / loaded / rough rows, only when
  slower than 0.3 m/s; a running sequence is dropped if the parent draw made the row a dash or sprint-cohort row.
- Low-speed teacher stays r1b @89 (the command map is calibrated on r1b), the base / anchor is r2a2 @89.
- `XT_S_WTH=40` in `scripts/rl_ownfast/r3_train.sh`. Note from Codex: at 43 rad/s on all four wheels the overspeed
  cost equals the full sprint progress reward, so some speed loss is plausible; arm A vs arm B both carry it.
