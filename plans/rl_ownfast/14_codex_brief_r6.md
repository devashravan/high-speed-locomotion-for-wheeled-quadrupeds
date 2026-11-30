# Brief for Codex: independent plan for stage r6 (read-only; no edits, no training, no fetch, no remote)

Repo /home/shravan/hsl-rl-ownfast, branch rl_ownfast. Partial clone: never run `git ls-tree -l`, never check out runs/.
Read plans/rl_ownfast/13_plan_r5.md (measurements, your review in section 6), the trainers
xterra_loco/mjlab/rl/{r1_bc,r2_bc,r2a2_bc,r3_bc,r4_bc,r5_bc}.py and the env chain
xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase4_r{1,2,2a2,3,5}_env_cfg.py with the parents they build on
(phase4_arm21s_env_cfg.py D2 command draw ~2030-2250; arm15 / arm12 / arm10 / stab cfgs for the terrain grid).
Base: r4s @89 (r5t, mid-speed tracking, is training on it and will likely become the base).

Owner's rules: every change backed by measurement, theory or proven results; sprint gait and robustness must not
degrade; modest speed / robustness compromise; actor observation, action scales, PD gains and network are fixed.

## Three goals for r6
A. Lateral command range +-1 m/s. r4s @89: cmd vy 0.5 -> 0.12 m/s; 1.0 -> 0.48; -1.0 -> -0.47; (vx 2, vy 1) -> 0.34.
   The D2 draw zeroes vy on D rows (XT_D2_FRAC 1.0 flat, 0.25 rough). Wheels cannot roll sideways.
B. Slopes: a slope column with 15 % of envs, 20 -> 30 deg over the rows, to learn climbing and descending. No slope
   column today (obstacles 0.29, flat 0.36, random_rough 0.31, a15_uneven 0.04; 24 m tiles, 20 rows). r4s @89 already
   crosses 2 m ramps of 15 / 20 / 25 / 30 deg at a 2 m/s command (1.76 / 1.64 / 1.47 / 1.21 m/s, no fall).
C. Low-friction launch posture (owner: "not a good / stable stance" at friction 0.4 and below). r4s @89, launch from
   rest to a 7 m/s command, first 3 s (the same in p2 and r3a, so inherited):
   | friction | min body height | max hip angle | wheel slip |
   | 1.0 | 0.399 m | 12 deg | 0.6 m/s |
   | 0.4 | 0.364 | 19 | 1.0 |
   | 0.2 | 0.339 | 31 | 2.2 |
   Probes on r4s @89 (no training):
   - wheel spin-up limit of 2 / 3 / 4 m/s^2 (scripts/rl_ownfast/wslew_wrap.py): WORSE (friction 0.4: height 0.241 /
     0.309 / 0.333, hips 48 / 37 / 30 deg) and 0.3 - 0.8 s slower over 100 m. So wheel spin is not the cause.
   - time series at friction 0.2: hip TARGET stays within about +-6 deg while the measured front hips reach +-30 deg at
     1.4 s: the front legs slide apart sideways against the hip PD (Kp 40); the body drops because the legs spread.
   - extra hip stiffness outside a dead band, hip target -= k * dead(q_hip, band) (scripts/rl_ownfast/hipk_wrap.py):
     | variant | friction 0.2: height / hip | friction 0.4: height / hip | t100 0 ms | t100 20 ms |
     | base | 0.339 / 30.7 | 0.364 / 19.3 | 17.64 | 17.10 |
     | k 1, band 0.17 rad | 0.368 / 18.3 | 0.373 / 14.7 | 17.63 | 17.10 |
     | k 2, band 0.17 | 0.375 / 16.7 | 0.376 / 13.5 | 17.66 | 17.12 |
     | k 2, band 0.10 | 0.388 / 13.5 | 0.387 / 10.6 | 17.67 | 17.11 |
     | k 4, band 0.17 | 0.381 / 15.6 | 0.380 / 12.6 | 17.63 | 17.10 |

## What to produce: YOUR OWN concrete plan for r6 (Claude writes one independently; then we cross-critique)
1. For A, B, C: mechanism (rows, labels / teachers, BC weights, rewards, command sampling, terrain config), where it
   goes in this code base (file, function, env vars, assertions / column-index assumptions to update), evidence
   (measurements above, code facts with file:line, literature by name - do not invent citations).
2. What to measure BEFORE training (no-training probes) and the acceptance gate after.
3. One run or separate runs / arms, order, and what could conflict with each other or with the sprint, stance and
   low-speed behaviour already achieved.
4. For C: what in the training env sets launch behaviour (friction range and where it is set, launch / ramp rewards,
   sprint cohort, wheel and hip BC weights on launch rows) and whether the hip-correction teacher is sound.
5. Risks, and what you would NOT do.
Concrete and compact, file:line references, numbers. No code changes.
