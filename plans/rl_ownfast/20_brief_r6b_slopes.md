# r6b slope stage: compact review request (read-only; answer in <= 200 words; read ONLY the files named here)

Files: xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase4_r6b_env_cfg.py (whole file, its docstring has the
measurements), scripts/rl_ownfast/r6b_train.sh (last 12 lines). Trainer unchanged (rl/r6_bc.py, R6BCPPO).
Design vs our agreed plan 17 run 2, simplified to what was measured:
- two appended columns (pyramid = descend from the top platform, inverted = climb), 7.5 % of envs each, gradient
  tan 20 -> tan 30 deg with the row (the terrain curriculum promotes after 12 m travelled), cap 2 m/s through the
  existing terrain_speed_caps, no dashes, wheel friction on these envs redrawn in [0.75, 1.5];
- slope rows are non-flat, so BC treats them as the obstacle class (thigh / knee 0.35 while moving; wheels at the
  D2 free / rest weights 0.2 / 0.01); ordinary command draws there (vx, vy, yaw, 25 % standing);
- one new reward: planar overspeed on slope envs (free band 0.3, scale 0.5, weight 2);
- server build check (2048 envs): share 0.150, cap 2.00, no dashes, no NaN; the existing columns keep their indices.
- NOT done from plan 17: toe / crest resets with along-grade heading, stop-and-restart episodes, a nose-down mask
  (checked: flat_orientation is terrain-relative with max_slope 40 deg; nose_down acts on launch / loaded rows only;
  forward_high_nose_down is tied to the rough column; d_pitch acts only while overspeeding by > 1 m/s).
Base: r6a3 if it passes, else r6a2 @70; lateral / reverse / hip-hold teachers stay on as in r6a3; 90 updates.
Gate: 2 m ramps 20 / 25 / 30 deg at cmd 1 and 2 and with 10 kg (new gate group "slope": completion, peak speed at
cmd 1), plus everything else not below the base.
Questions: (1) blocking bugs in the file; (2) is pyramid geometry with random heading and lateral / yaw commands
acceptable for a first pass, or must commands be restricted on these columns (say what, minimal); (3) is a 90-update
run at lr 2e-5 with BC lambda 100 likely to move slope behaviour at all, given reward-only changes were weak before
(r2a) - if not, name the single cheapest change; (4) go / no-go.
