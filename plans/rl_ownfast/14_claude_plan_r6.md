# rl_ownfast r6, Claude's plan (30 Nov 2026, 17:40) - before cross-critique with Codex

Goals (owner): A lateral command +-1 m/s; B slope column 15 %, 20 -> 30 deg; C low-friction launch posture.
Base: r5t if it passes its screen, else r4s @89. All numbers: r4s @89, flipped law, noise, single runs.

## Measurements (no training)
C. Launch to a 7 m/s command (first 3 s): friction 1.0 / 0.4 / 0.2 -> min height 0.399 / 0.364 / 0.339 m, max hip
   12 / 19 / 31 deg. Same in p2 and r3a (inherited).
   - Wheel spin-up limit 2 / 3 / 4 m/s^2: worse (friction 0.4: 0.241 / 0.309 / 0.333 m, hips 48 / 37 / 30 deg) and
     0.3 - 0.8 s slower over 100 m. Refuted: not wheel spin.
   - Time series, friction 0.2: hip target within +-6 deg, measured front hips +-30 deg at 1.4 s. The front legs slide
     apart sideways against the hip PD; the body drops because the legs spread. The policy asks for the right pose and
     does not react to the hip error it can see in its joint positions.
   - Hip target -= k * dead(q_hip, band): k 2, band 0.10 rad -> friction 0.2: 0.388 m / 13.5 deg, friction 0.4:
     0.387 m / 10.6 deg (friction 1.0 itself dips to 0.399 m / 12 deg); 100 m 17.67 s vs 17.64 (0 ms), 17.11 vs 17.10
     (20 ms). k 1 band 0.17: 0.368 / 18.3 and 0.373 / 14.7, dash unchanged.
A. Lateral, steady vy for a commanded vy at vx 0: 0.25 -> 0.00, 0.5 -> 0.12, 0.75 -> 0.32, 1.0 -> 0.48, 1.5 -> 0.56,
   2.0 -> 0.54, 3.0 -> falls. (vx 1, vy 1) -> 0.44; (vx 2, vy 1) -> 0.34; (vx 2, vy 2) -> 0.55. Symmetric (-1 -> -0.47).
   The present gait saturates near 0.55 m/s sideways; a larger command cannot give 1 m/s.
B. Slopes (2 m ramps up and down, command along the slope):
   | case | 25 deg | 30 deg |
   | cmd 2, friction 1 | done, 1.47 m/s | done, 1.21 |
   | cmd 1 | done, mean 0.57, peak 2.13 on the descent | done, 0.40, peak 2.66 |
   | cmd 3.5 | done, 2.41, peak 3.76 | done, 2.05, peak 4.04 |
   | cmd 2, 10 kg | done | FELL (hips 47 deg) |
   | cmd 2, friction 0.5 | stuck on the ramp (tan 25 = 0.47) | stuck (tan 30 = 0.58 > 0.5: not climbable) |
   Real gaps: descent overspeed at low commands (cmd 1 -> 2.1 - 2.7 m/s), slow climbing at low commands, 10 kg at 30 deg.

## Plan
r6a (one run; two teacher terms on disjoint rows; no env physics change):
 C. Hip-hold teacher: on flat / rough straight rows (|vy cmd| < 0.05, |wz cmd| < 0.1, not stance, not a moving stop)
    hip label = anchor hip - 2 * dead(q_hip, 0.10 rad) / 0.125, hip weight 1 (q_hip from the newest joint-position
    frame; the same measured-error correction that fixed the stance in r2a2 / r3). Other outputs unchanged. Friction
    is already randomised 0.25 - 1.5 (phase2_env_cfg.py:252), so the rows where it acts exist in training.
    Before training: 6-seed dash gate at 0 / 15 / 20 / 30 ms and the obstacle / push groups on the wrapped base, to
    confirm no cost (single runs show none).
 A1. Lateral to what the gait can do (0.5 m/s): a lateral cohort (flat, unloaded: vy U(0.1, 0.5) random sign,
    vx in {0, U(0, 2)}, wz 0, share ~8 % of flat rows, as its own flag so D2's six kinds stay untouched); label =
    anchor at the lateral command that gives the requested speed (table above: 0.12 <- 0.5, 0.32 <- 0.75,
    0.48 <- 1.0), weight 1: the calibrated-command method of r2a2 / r5t. Gate: vy 0.25 / 0.5 within 0.1 m/s, forward
    and yaw leakage not above the base.
r6b (separate run after r6a; env change): slope column, 15 % of envs, HfPyramidSloped 20 -> 30 deg, appended after the
    grid is built (Codex: update sub_terrains / num_cols / dash_terrains / dash_frac_by_terrain together), commands
    on it capped to |vx| <= 3.5, no dashes; rows treated as the obstacle class in BC (thigh / knee 0.35) so the
    existing tracking and overspeed rewards can shape climbing and descent braking. Wheel friction on slope envs
    floored at 0.7 (below tan 30 = 0.58 the tile is not climbable and only teaches sliding). CPU test of every
    column-index consumer before any GPU time. Gate: the slope table above, plus all r6a gates.
r6c (exploratory, only if the owner wants more than 0.5 m/s sideways): reward-driven lateral rows with released
    hips / thighs / knees and a vy tracking reward. No teacher exists and the gait saturates at 0.55, so this is
    unproven; deploy.yaml's lateral limit is raised only to what the gate shows is tracked.

## Not doing
- Wheel spin-up limiting (measured worse). - Raising hip PD gains (deploy contract). - Lateral range +-1 in
  deploy.yaml before a policy tracks it. - Slopes in the same run as r6a (terrain plumbing risk, confounds the gate).
