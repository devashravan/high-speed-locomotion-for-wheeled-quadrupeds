# rl_ownfast: Codex's round-2 review (29 Nov 2026), condensed by Claude; file / line references are Codex's

Verdict: use p2 @2160 for the recovery stage, s3d as fallback, shelve m1 (at 30 ms under the flipped law it touched
in 5 of 6 dashes and was slower over 100 m on every paired seed, including its clean one). Caveats on the gate: six
seeds give an imprecise contact rate, the gap numbers are one seed, the 0.5 s "held" speed can favour a brief fast
segment; the full-distance times support the decision independently.
s3d vs p2: s3d held 5.93 vs 5.86 m/s at 30 ms with one fewer contact, but 18.67 vs 18.58 s and 8 vs 10 of 18 flipped
obstacles. Before training: a paired flipped sentinel, 12 fresh dash seeds per delay and three seeds on the disputed
obstacle cells; switch to s3d only if it matches obstacle clearance and keeps the delayed clearance advantage with no
t100 penalty.
Speed: recovering delayed speed is the right first objective, but clearance alone may recover little time (all 18
delayed dashes completed; m1's clean run still took 20.09 s). For the follow-up the phase-gated rear fold has stronger
evidence than shortening 3 -> 5.8 m/s: `D2_RAMP_DEC` shapes deceleration only, and the older W3A launch intervention
improved time to 4 m/s while worsening t100 (CHANGES.md 2955-3019). Wheel overspeed at 30 ms means neither base is
already compliant.

Agreed plan as Codex wrote it
1. Flip both delayed leg banks: `flip_brake` on `MeasuredLegActuatorCfg` -> `measured_leg_limits` (brake = drive before
   scaling and sign selection), set on both measured banks in `arm21d2_env_cfg` under `XT_R1=1`; `leg_motor_law`
   `measured_frac=1.0`; `brake_range (0.7, 1.0)` affects the plateau law only. (measured_leg.py 68-132, 179-230;
   phase4_arm21s_env_cfg.py 945-994)
2. Self-contact terminates on all tiles: `XT_B_TERM_ALL=1`, reuse the C1 sensor / termination block in ObjD2 including
   four same-leg calf-hip pairs. (phase4_arm21s_env_cfg.py 1009-1043, 1670-1694, 1834-1852)
3. BC to the ORIGINAL base with per-output weights (`TrackBCPPO._d2_target / _bc_loss` extended from row weights to
   [N, 16]; today only a sprint hip special case exists). Weight 1 on clean sprint hips / wheels and on protected flat
   unloaded mid-band rows (0.5 < vx_cmd < 5.5); ordinary turn / free 0.2; rest 0.01. Sprint and obstacle rows: thigh /
   knee ramp 1 -> 0.35 over 30 actor updates. Loaded turns and moving stops: hips / wheels 1, thigh / knee -> 0.2.
   Stop mask for >= 2 s after a moving-to-zero transition and until planar speed < 0.2 m/s for 0.25 s, then blend to
   standing over 0.5 s. Standing label = calibrated leg position and zero wheel velocity. (patch_objd2_alg.txt 110-145,
   196-222)
4. Paired exposure, recorded: 15 % of eligible flat resets get a shared assignment, half turns, half stops, with 10 kg
   forced to one of four balanced corners; turns at 2 / 4 m/s with 0.5-1 rad/s both ways; stops from 3 / 5 / 7 m/s.
   Record terrain, corner, lag, command, speed, target source, effective weights and the terminal cause per row.
   (deploy_payload.py 179-254; patch_objd2.py 104-199)
5. Leg stiffness x U(0.85, 1.15) per episode in `measured_leg_law`, half of sprint episodes nominal, config gains
   untouched so deploy.yaml is unchanged. Runtime setter behaviour UNVERIFIED. (measured_leg.py 114-120, 202-230)
6. Budget 90 updates: 10 critic-only + 80 actor, save every 10, screens at actor 40 / 60, stop at 60 if clearance and
   loaded manoeuvres stagnate or the sprint regresses. lr 2e-5, lambda 100 (from d5_run_p2.sh / d5_go.sh); the new
   weights, quota, gain range and budget are Codex's judgement.

Launch on a fresh Linux server (after implementing r1): the p2 recipe's XT_* variables, `XT_R1=1`,
`XT_Y_ANCHOR=$BASE`, `XT_B_TERM_ALL=1`, `XT_D2_TURN_PARENT=1 XT_D2_TURN_JIT=unused`, and
`python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2 --device cuda:0
--num_envs 4096 --num_steps_per_env 48 --max_iterations 90 --seed 42 --warm_start $BASE --run_name ownfast_r1
--logger tensorboard --headless`. Estimator-state parity and a server smoke test are UNVERIFIED.

TensorBoard watch-list (thresholds are judgement): Loss/learning_rate (must stay 2e-5), Loss/kl_ppo (> 0.03
repeatedly), Loss/jbc_grad_ratio (> 3 or < 0.1 after the ramp), Loss/jbc_grad_cos (< -0.5), Loss/d2_rmse_sprint_legs
(> 0.15 and rising), Loss/d2_rmse_sprint_wheels (> 0.10 and rising), Loss/d2_frac_sprint (-20 %), Loss/d2_bc_rows
(< 0.99), Train/mean_episode_length (-20 %), Train/mean_reward (falling with episode length).

Remaining disagreements: base (p2 pending the sentinel); speed follow-up (probe the fold first, rank by paired t100).
Risks to accept: holding wheel outputs can preserve the wheel overspeed; hard termination can buy clearance by
slowing down; changing exposure and BC together limits attribution; the stage may miss promotion within budget.
