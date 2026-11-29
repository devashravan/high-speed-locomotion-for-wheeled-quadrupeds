# rl_ownfast: agreed plan for recovery stage "r1" (Claude + Codex, two argued rounds, 29 Nov 2026)

Record of the argument: 01 (Claude r1), 02 (Codex r1), 03 (Codex review), 04 (gate + Claude r2), 05 (Codex r2).

## Tie-break that closed the last dispute (flipped braking law, 18 noise seeds per delay)
| base | contacts 0 / 30 ms | t100 0 / 30 ms (s) | speed over 50-100 m, 0 / 30 ms | closest wheel centres at 30 ms (min / median) | obstacles (30 runs) |
|---|---|---|---|---|---|
| p2 @2160 | 0 / 8 of 18 | 17.76 / 18.55 | 6.07 / 5.68 | 162 / 180 mm | 13 |
| s3d @2270 | 0 / 10 of 18 | 17.66 / 18.66 | 6.12 / 5.64 | 159 / 179 mm | 11 |
Base = **p2 @2160** (`runs/all_obj/model_2160.pt`). s3d is 0.1 s faster with no delay but no better with delay or on
obstacles; m1 @2460 is shelved (worst with delay: 20.0 s, contact in 5 of 6 dashes).

## Goal of r1
Same network interface (360 -> 16, mirror averaging, estimator), trained from p2 with PPO + behaviour-cloning anchor
(`TrackBCPPO`, the trainer of every stage since e6), under the braking law the organiser confirmed.
Robustness: no self-contact in delayed dashes or on 10 cm obstacles; no fall with a 10 kg corner payload in turns
and stops; less dependence on Kp. Speed: recover what is lost with control delay (0.4 m/s over the second half of
the dash, 0.8 s over 100 m at 30 ms) without losing the 0 ms speed.

## Changes (each with its evidence)
1. Flipped braking law on 100 % of training envs (brake limit = motoring curve; in `measured_leg_limits` this is
   `brake_frac = 0`). Evidence: organiser statement (CHANGES.md 29 Nov); gate: 8-10 of 18 delayed dashes touch and
   13 of 30 obstacle runs pass under it. Theory: train on the actuator you are judged with (Hwangbo et al. 2019;
   Tan et al. 2018, arXiv 1804.10332; Shin et al. 2023, arXiv 2312.17507).
2. Cross-leg and same-leg (calf-hip) self-contact ends the episode on every tile (`XT_B_TERM_ALL=1` + the C1
   sensor block). Evidence: contacts happen on obstacles, where the termination is currently off. Theory: a
   termination is a constraint that cannot be traded against speed (Chane-Sane et al. 2024, arXiv 2403.18765).
3. BC anchor to the original p2 with per-output weights. Hips and wheels stay held; thigh and knee weights ramp
   1 -> 0.35 over 30 updates on sprint and obstacle rows, and to 0.2 on loaded turns and moving stops. The standing
   anchor does not switch on until the robot has actually stopped (>= 2 s and speed < 0.2 m/s), then blends in.
   Evidence: p2's stage held every 0.5 < vx < 5.5 row and every zero-command row at weight 1 (launcher
   d5_run_p2.sh), and all three candidate bases fall in the same loaded turn / stop cells. Theory: imitation labels
   are valid only where the teacher is competent (Ross et al. 2011, DAgger); teacher term as a regulariser that RL
   can override (Schmitt et al. 2018, arXiv 1803.03835).
4. Paired exposure: 15 % of flat resets get 10 kg at a corner together with a turn (2 / 4 m/s, 0.5-1 rad/s, both
   ways) or a stop (from 3 / 5 / 7 m/s), with per-row records so falls can be attributed to exposure or to the hold.
   Evidence: gate payload group 8-9 of 17. Theory: dynamics / task randomisation must cover the test distribution
   (Peng et al. 2018, arXiv 1710.06537).
5. Leg stiffness x U(0.85, 1.15) per episode in simulation only (half of sprint episodes nominal; deploy gains
   unchanged). Evidence: held speed 5.25 at Kp x 0.8 and 6.44 at x 1.2. Kept narrow on purpose (Xie et al. 2021,
   arXiv 2011.02404: wide randomisation costs performance).
6. Standing target = calibrated stance and zero wheel speed instead of p2's own standing output.
   Evidence: 0.7 m of creep in 30 s standing with noise; README section 5; review-meet advice.

Not in r1: knee-speed penalty (only if unload contacts persist, front knees only), leg kicks, push changes (trunk
pushes pass 17 of 17 under both laws), launch or sprint-gait changes, sideways / reverse tracking.

## Training budget and stop rules
90 updates = 10 critic-only + 80 actor, lr 2e-5, lambda 100, 4096 envs x 48 steps, checkpoint every 10.
Screens with `eval_critic/run_gate.py` at actor updates 40 and 60. Stop at 60 if neither delayed-dash contacts nor
loaded manoeuvres improve, or if the 0 ms dash slows. One retry allowed, changing only what the records implicate.

## Promotion gate (flipped law, 0 and 30 ms, fresh seeds, compared with p2 on the same seeds)
- delayed dashes: contacts <= 2 of 18 (p2: 8), no falls; 0 ms: 0 of 18;
- t100 at 0 ms not worse than p2 + 0.1 s (17.86); t100 at 30 ms <= 18.1 s (p2: 18.55);
- obstacles >= 22 of 30 (p2: 13); trunk pushes 17 of 17;
- payload group >= 14 of 17 with no fall in the turn cells (p2: 9);
- wheels above 40 rad/s for less of the delayed dash than p2 (27 %); motor duty reported per motor.
A checkpoint that passes robustness but is slower than p2 at 0 ms is reported, not promoted.

## Follow-up stage (decided after r1, by measurement)
Speed: either the phase-gated rear-knee fold (s3 line: +0.05 to +0.12 m/s peak, 0.1 s over 100 m) or shortening
the 3 -> 5.8 m/s acceleration (1.2-1.3 s of every dash). Robustness: leg kicks, creep band.

## Risks accepted before training
- Holding wheel outputs to p2 can keep the wheel overspeed under delay; a wheel fix may be needed afterwards.
- The termination can buy clearance by slowing down; the 0 ms t100 gate is there to catch it.
- Exposure and hold are changed together, so attribution relies on the per-row records.
- 80 actor updates may not be enough to pass the gate.

## Implementation notes (Claude, 29 Nov, after the CPU tests)
- Code: `xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase4_r1_env_cfg.py` (env, task
  `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-R1`), `xterra_loco/mjlab/rl/r1_bc.py` (per-output BC),
  `scripts/rl_ownfast/r1_train.sh` (launcher with the p2 stage's full recipe), `tests/test_r1_env_runtime.py`.
- `xterra_loco/mjlab/rl/joint_bc.py` is brought to the state the team launcher patches in before every run
  (`patch_objd2_alg.txt`, 29 Nov); the branch copy was one revision behind.
- Paired exposure is drawn from the episodes that already carry 10 kg at a corner (cases 5-8 of
  `payload_full_extent_cases`, frac 0.3) instead of forcing new payloads, so the payload code is untouched. With
  `XT_R1_PAIR_P=1.0` that is about 13 % of flat resets (plan: 15 %).
- Flipped braking: `brake_frac = 0` on both measured leg banks after `leg_motor_law` (p2 itself trained with the exact
  measured law and brake_frac 1.0). Unit test: the knee's braking limit equals its motoring limit and both are zero
  past 12.15 rad/s.
- CPU smoke (32 envs, 13 updates, warm start from p2): critic warm-up 10 updates, then KL 0.014-0.020 per update,
  BC/PPO gradient ratio 0.2-0.3, no errors.

## r1 screen at 40 actor updates, and the fix for r1b (29 Nov, night)
Flipped law, same cases as p2: delayed-dash contacts 3/6 -> 0/6, 100 m at 30 ms 18.58 -> 18.12 s, at 0 ms
17.75 -> 17.84 s, obstacles 10 -> 12 of 18, pushes 17/17, standing creep 0.71 -> 0.06 m; but the 10 kg corner group
9 -> 4 of 17: every rear-corner turn falls. Cause: before any command, with 10 kg at a corner, r1 @50 stands rolled
19-22 deg and 4-5 cm low (p2: 5-6 deg); leg-action rms in the last 100 ms before the command 0.74 (p2) -> 0.23-0.25.
The standing label "every output -> action 0" removed the parent's load compensation (a blind policy cannot see the
load). Fix (Codex reviewed, agreed): standing label zeroes only the four wheel outputs (the drift came from wheel
commands), legs keep the parent's label (`XT_R1_STAND_ZERO=wheels`, now the default). r1b restarts from p2 @2160 with
the same settings, 90 updates; screens at 40 / 60 actor updates against p2 and r1 @50. Front-corner stop falls (p2
4 of 6, r1 @50 5 of 6) are left to the r1b screen.
