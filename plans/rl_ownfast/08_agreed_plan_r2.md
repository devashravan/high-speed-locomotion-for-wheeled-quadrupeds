# rl_ownfast iteration 2: agreed plan (Claude + Codex, 30 Nov 2026)

Record: 07 (Claude's draft, from the owner's direction), Codex's critique (summarised below), Claude's checks.

## Facts settled in this round
- Standing 30 s (flipped law, noise): p2 net drift 0.405 m, path 0.698 m; r1b @89 net drift 0.002 m, path 0.479 m.
  The gate's "creep" is PATH length: r1b's 0.48 m is rocking in place, not drift. Codex's "@89 drifts 0.50 m" read the
  path figure; the net drift is fixed. What is still wrong at zero command is the STANCE (r1b leg offsets from the
  calibrated pose: front knees -0.20, rear knees +0.27, rear thighs +0.15 rad; rms 0.155 vs p2 0.070) and the rocking.
- Low-speed tracking, steady mean, measured on both (flipped law, noise): command 0.25 / 0.5 / 1.0 / -0.5 / -1.0 ->
  p2 0.01 / 0.24 / 0.80 / -0.18 / -0.40; r1b 0.04 / 0.26 / 0.83 / -0.15 / -0.41. r1b changed nothing here.
- Codex: r1b's BC "band" pins only clean rows with 0.5 < cx < 5.5; 0.25, exactly 0.5 and reverse rows already sit at
  the free weight 0.2. So the hold is not the whole cause; the reward shape matters (d_track sigma 0.25 is as wide as
  a 0.25 m/s command; d_over penalises overshoot asymmetrically).
- Speed: r1b holds 6.11 / 6.12 m/s at 15 / 20 ms with the wheels above 40 rad/s 16 / 21 % of the dash; repo levers:
  wheel drive +0.02-0.05 m/s with rule violations (dead), rear-knee fold +0.05-0.12 m/s peak (s3 line), m1 6.12 held
  with contacts under delay.

## Iteration 2 = two stages from r1b @89
### r2a: stance at zero command + low-speed tracking (train, screen)
1. One shared stance gate (env + trainer): enter after |vx|, |vy|, |wz| commands stay <= 0.01 for 0.25 s, leave at any
   >= 0.02; never during a moving stop (existing window: >= 2 s and 0.25 s below 0.2 m/s, also after the 6 s cap);
   blend in over 0.5 s; stays active through pushes.
2. On stance rows on FLAT, UNLOADED tiles: reward on MEASURED leg joint positions vs default_joint_pos
   (`stand_pose_cost`, scale 0.10 rad, weight -0.5) - measured, not the action, so load / support compensation stays
   possible (r1 lesson; with PD control a static offset needs a target offset ~ tau / Kp). Leg BC there ramps to 0.1
   (parent labels); wheel labels stay 0. Loaded / rough stance rows keep the leg hold at 1. Overlapping inherited idle
   pose costs are suppressed on these rows; the ordinary moving pose cost stays elsewhere.
   Evidence: review meet ("a simple joint-position penalty to hold it"), README section 5, r1 @50 failure.
3. On all stance rows: capped squared planar speed (scale 0.10 m/s) and yaw rate (0.20 rad/s), weight -0.5, and mean
   squared wheel rate (scale 2 rad/s), weight -0.1; each normalised value capped at 3. (Targets the rocking.)
4. Low-speed tracking (mix corrected to sum to 1; Codex's 0.20,0.25,0.15,0.20,0.20,0.10 summed to 1.1): clean-flat D cohort mix `XT_D2_MIX_FLAT=0.20,0.25,0.15,0.15,0.15,0.10` (reverse, creep,
   forward, mid, turn, hard turn). On clean straight rows with 0.20 <= |cx| < 2.0, wheel BC -> 0.1 (legs keep their
   row weight). For settled low-speed rows the tracking kernel uses sigma = clip(0.30 |cx|, 0.075, 0.25) and a
   normalised absolute error |v - c| / max(|c|, 0.25) with a linear tail (precision near the command, gradient far
   from it). Transition shaping (`XT_D2_RAMP_DEC`) unchanged.
5. Logging: per-row termination cause (fall / contact / timeout) by row class; applied stance reward and BC weights;
   wheel target vs measured wheel speed.
6. Paired maximum-corner stops disabled (owner); those corners excluded from forced-stop sampling.
Budget 10 critic + 80 actor updates, lr 2e-5; screens at 40 / 60 actor updates on the server.
Pass: unloaded stance leg rms <= 0.04 rad, net drift <= 0.10 m and path <= 0.20 m in 30 s, corner-load standing roll
<= 7 deg; tracking error <= 20 % at 0.25 / 0.5 and <= 0.15 m/s at 1 / 1.5 / -0.5 / -1, no regression at 2-5; no
regression vs r1b on delayed dashes, obstacles, pushes, payload turns.

### r2b: peak speed (after r2a passes)
7. Sprint overspeed cost in `_s_update` at 40 rad/s (r1 uses 45) at its existing weight 0.5, both arms.
8. Probe first, no training: the rear-knee fold teacher (0.12 rad + 0.025 rad front-knee trim) on r2a. Distil it only
   if it passes paired dash / push / obstacle screens under the flipped law. If it fails: matched sprint arms, thigh /
   knee BC 0.35 vs 0.1 on clean straight sprint rows only, hips / wheels held.
Pass: 18 fresh paired seeds per delay; physics-rate wheel cap 40 rad/s, <= 35 % duty per motor, no falls or new
contacts, clearance, obstacles, pushes and stance preserved; target held 6.12-6.15 m/s legally at 15-20 ms (6.2 is a
stretch, unverified).

## Risks accepted
- The blind policy may still need load-dependent leg offsets; the stance cost is flat-unloaded only for that reason.
- Shared weights: flat-only changes can still move obstacle behaviour; the screen checks it.
- Retaining "legal" speed (wheels <= 40 rad/s) may cost the 0.05-0.1 m/s that overspeed currently buys at 15-20 ms.

## Implementation notes (Claude, 30 Nov)
- Code: `phase4_r2_env_cfg.py` (task `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-R2a`), `rl/r2_bc.py`,
  `scripts/rl_ownfast/r2a_train.sh`, `tests/test_r2_env_runtime.py` (2 tests pass on CPU).
- Base and BC anchor = r1b @89 (both), so r1b's gains are what the holds keep.
- The inherited `stand_still` / `joint_pos_penalty` terms are KEPT, not suppressed (deviation from item 2): they pull
  toward the same calibrated pose, and r1b showed the stance signal was too weak, not too strong.
- The clean-flat mix in item 4 summed to 1.1; corrected to 0.20,0.25,0.15,0.15,0.15,0.10 (mid and turn lowered).
- Gate gains low-speed / reverse cases (0.25, 0.5, -0.5, -1) and reports stance leg rms and net drift.
