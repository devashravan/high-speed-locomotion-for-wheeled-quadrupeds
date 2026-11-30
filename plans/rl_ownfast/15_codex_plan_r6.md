# rl_ownfast r6, Codex's independent plan (30 Nov 2026, 17:45; condensed by Claude from Codex's report)

Order: C (launch) -> B (slopes) -> A (lateral), one opt-in arm per run, each from the last checkpoint that passed the
full gate (r5t only if it passes its mid-speed and regression gates).

C. Launch. Facts: foot_friction 0.25 - 1.5 (phase2_env_cfg.py:248-252), so friction 0.2 is outside training;
   Arm20a launch-height term on flat unloaded dash rows; sprint BC set = straight command >= 5.5 with hip and wheel
   weight 1 from the first row, thigh / knee 1 -> 0.35. Probe: paired seeds, friction 0.2 / 0.25 / 0.4 / 0.6 / 1.0,
   delays 0 / 15 / 20 / 30 ms, reset launches and stop-relaunches, k 1 band 0.17 vs k 2 band 0.10 vs a version capped
   at 0.15 rad, plus a loaded launch and a lateral manoeuvre as spill-over checks.
   Train: XT_R6_LAUNCH_P = 0.20 of flat unloaded dash resets get friction in [0.20, 0.40]; teacher rows = first 3 s
   after a straight command >= 5.5 from speed < 0.3 (fade over the last 0.5 s) AND observable hip deviation; hip label
   = anchor hip - clip(k * dead(q), +-cap) / 0.125; hip and wheel weight 1; no new reward. Do not build the label on
   the student's own target (offsets accumulate).
   Gate: friction 0.2: median min height >= 0.37 m, front hip <= 20 deg; 0.4: >= 0.375 m, <= 15 deg; no falls or
   contacts; time to 3 m/s within 0.15 s of the base.
B. Slopes. Probe on the real tile geometry: >= 6 m of grade, both directions, cmd 1 / 2 / 3.5, 0 and 10 kg, uphill
   restart, downhill stop; friction 0.6 / 0.8 / 1.0 (tan = 0.364 / 0.466 / 0.577 at 20 / 25 / 30 deg).
   Train: append r6_slope after the Arm15 grid (other shares 0.2465 / 0.306 / 0.2635 / 0.034), 20 + 10 r / 19 deg,
   resets at toe and crest heading along the grade, zero dash quota, cap 2 m/s, 25 % stop-and-restart episodes,
   friction on the column in [max(0.60, tan + 0.15), 1.5]; base as label, wheels 1, hip / thigh / knee 1 -> 0.35 while
   moving, frozen anchor on stop rows; slope-only along-grade tracking term (weight 1), downhill stop reference
   0.5 m/s^2; mask D2's absolute nose-down braking term on slope rows. Update sub_terrains / num_cols /
   dash_terrains / dash_frac_by_terrain / terrain_target_caps together; audit loaded_col, rough_col, flat_col.
   Gate: 10 / 10 each direction at 20 / 25 / 30 deg, cmd 1 and 2, friction >= 0.8, 0 and 10 kg; 30 deg uphill >= 1.5
   m/s at cmd 2; downhill <= 2.4 m/s; stop <= 4.5 m from 2 m/s; restart rollback <= 0.25 m.
A. Lateral. No basis for a teacher at the high end. Lateral flag after super()._resample_command, XT_R6_LAT_P 0.20
   of ordinary flat unloaded draws, |vy| U(0.2, 1.0), half vx 0 / half U(0, 2), held 4 - 6 s; r2 tracking shape on
   vy (weight 1), forward 0.5, yaw-rate cost 0.25; leg BC -> 0.2, wheel BC -> 0.5 on the cohort; scrub cost only if
   the policy slides under load. Gate: |vy| 0.5 within 0.15, 1.0 within 0.25, forward 0.25, yaw 0.10 rad/s.
Promotion: 4096 envs, 2e-5, 90 updates, screen at 30; held within 0.05 m/s and t100 within 0.15 s of the base per
delay; no new failures; r5t's mid rms kept within 0.05. Not: wheel slew, global friction floor, broad pose rewards.
