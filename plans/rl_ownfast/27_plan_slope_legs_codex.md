# Slope leg training and evaluation

## Stage 0 — measure before changing training
- Freeze r7t2 @70 as policy and BC reference. Snapshot the latest available r8s checkpoint as a secondary comparator.
- Run the stock CPU gate on both with `--laws plateau,flip`. Add a paired slope eval at 15 and 20 ms using the same seeds, starts, actuator/friction settings and profiles for every checkpoint.
- Screen on 20°/25° at 1/3/4 m/s (3 seeds). Confirm on 10 held-out seeds, both ramp directions, 2 m and 10.5 m slopes, and both laws. Also report 5/6 m/s, 30° and the stock 10 kg slope cases as stress tests.
- Label climb/descent from surveyed grade projected onto commanded heading, using the base position and excluding ramp transitions. Include stalled samples. Score speed in horizontal command coordinates and record along-slope speed separately.
- At baseline, test paired leg replay: retain anchor wheel actions, substitute the anchor’s mean leg targets by grade, direction and command, and keep the same delays and actuator model. Measure how much active legs already contribute.

## Stage 1 — paired 90-update screen
- GPU 0: run the common changes below, seed A. GPU 3: same seed and common changes plus the leg changes below. Both start at r7t2 @70 with frozen BC reference, 4096 envs, same PPO settings and 15% slope allocation (~17 min each).
- Common changes in `phase4_r8_env_cfg.py`: replace the cap curriculum with equal fixed moving-slope draws at 1, 3 and 4 m/s. Keep 20–25° tiles, existing friction randomization and standing draws. Apply 15/20 ms equally on slope tiles via existing delay handling.
- Use local terrain grade along commanded heading (active ramp surface, |grade| ≥10°) to split ascent/descent. Gate all new rewards on moving slope ramps, retaining existing rewards on flats, transitions and standing samples.
- On ascent use r8 progress with horizontal forward velocity at weight +2. On descent replace r8 progress and r6b overspeed with weight −2 on squared horizontal tracking error scaled by 0.5 m/s, with a ±0.15 m/s deadband. Keep ascent overspeed as-is.
- GPU 3 only: multiply joint_pos_penalty, a20g_fore_aft, d_calf and d_tuckx by 0.25 on moving ramps. Keep contact, wheel lift/clearance, action smoothness and terrain-relative posture terms.
- GPU 3 only in `r6b_bc.py`: multiply inherited BC weights on moving slope rows by 0.05 for legs and retain 0.25 for wheels. Keep the hip-hold override and preserve full BC off moving slope rows. Route masks through training metadata. Preserve the export ABI and actor observations.

## Stage 2 — replicate and extend
- Save at updates 30/60/90. Run paired CPU slope screens at each and a full CPU gate on each arm’s best screen checkpoint. Stop an arm for repeated falls or a failed flat gate. Rank survivors by climb gain and descent error, with contact and gait as constraints.
- If the leg arm beats the common arm and clears the screen, rerun that pair from r7t2 @70 with seed B on GPUs 0/3 respectively. Confirm both leg-arm seeds on the held-out battery before promotion.
- After promotion at 1/3/4, warm-start one 90-update run per GPU from its passing leg-arm checkpoint, keeping r7t2 as BC reference. Keep 1/3/4 draws for 75% of moving slope commands. Use the other 25% for 4.5 m/s, advancing by 0.5 up to 6 only once a paired screen at the current speed clears the criteria below. Report the highest validated speed per grade.

## Logs and pass criteria
- Archive seeds, config and checkpoint hashes, gate JSON/NPZ, and per-update command/grade/direction counts, reset causes, tracking and each modified reward/BC contribution. Log per segment speed error, completion, falls, body attitude/rates, slip/contact, joint targets and speeds, leg positive/negative/net power, and wheel target/actual speed, torque/available torque and power.
- At 25° and cmds 3/4, paired mean climb speed ≥15% above r7t2 and ≥5% above the common arm at both delays. At 20° require ≥5% above r7t2. Use paired episode bootstrap 95% CIs with lower bound above zero for the climb gains.
- At 20°/25° and cmds 1/3/4, descent mean absolute error ≤0.30 m/s, 95th-percentile overspeed ≤0.60 m/s. Require zero falls on the confirmation battery, full ramp completion, no increase in limb strikes, and p95 terrain-relative roll/pitch error within 3° of baseline. Apply the same tracking and stability limits before promoting an extension speed.
- Repeat grade/command-binned leg replay for the candidate with its own mean targets and live wheel policy. Require ≥5% climb speed loss at 25° and ≥0.10 m/s worse descent MAE in pooled paired replay, with lower 95% CI above zero. Report power/slip changes to distinguish propulsion from traction or braking. Replay runs in simulation only.
- Full CPU gate against r7t2 at both laws. Preserve every existing pass and established flat margin for dash, mid-speed, launch, pushes, lateral, stand, obstacles and payload. Where no numeric margin exists, require no new failure and ≤5% adverse change in continuous metrics (use absolute 0.05 m/s for near-zero speed errors). Require no new gait/contact faults and verify 360 actor inputs and 16 outputs before promotion.
