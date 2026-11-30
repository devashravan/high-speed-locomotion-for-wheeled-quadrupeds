# Changes: Phase 8 (`p8_4400`) → Phase 10 (`p10_400`)

Full design: `docs/phase10.md`. Code: `xterra_loco/mjlab/rl/phase10_model.py`,
`xterra_loco/mjlab/tasks/velocity/mdp/phase10.py`, `config/dhav1w/phase10_env_cfg.py`, `phase10_rl_cfg.py`,
`phase10_tasks.py`, `scripts/train_phase10.sh`; checks in `scripts/test_phase10.py`.

## Goal

Keep p8_4400's stability, remove its heading drift (42–78° on a straight flat sprint) and push speed,
using parts of member A's "soup" policy (mirror actor, leg-propulsion rewards).

## What changed

1. **Mirror-symmetric actor, trained in** (member A's method, unchanged): μ(s) = ½ [ f(s) + M_a f(M_s s) ],
   `MirrorPhaseAdaptiveModel`. The estimator loss is applied to both branches. See `runs/p8_4400_mirror`.
2. **Leg-propulsion rewards** (from member A's Phase 3 Sprint / Robust tasks), switched on with the target speed
   of the tile under the robot (0 below 3.0 m/s, full at 3.5 m/s):
   - `stance_retraction` +1.0: grounded legs sweep backwards (push the body);
   - `wheel_brake` −0.003: a loaded wheel rolling slower than its axle moves (skidding, braking), × its load;
   - `wheel_air_time` +1.0: swing wheels in the air 0.05–0.25 s;
   - `wheel_overspeed` −0.005: wheel speed above 44 rad/s.
   Action-rate and smoothness penalties fade by 0.8 at speed (was 0.6).
3. **Gait weights start relaxed** (the donor is already past Phase 8's imitation phase):
   `gait_imitation` 0.75, `gait_clock_contact` 0.5, `energy_eff` 1.5, `cot_excess` −0.4; CaT at full strength
   from iteration 0.
4. **Stricter fall exam:** raise a speed limit only below 1 % falls, lower it above 2.5 % (Phase 8: 5 % / 12 %),
   at once above 8 %; 120 episodes per exam (was 40); tighter shortfall bars (raise below 20 % / 0.55 m/s,
   lower above 35 %). Environment overrides: `XT10_FALL_UP`, `XT10_FALL_DOWN`, `XT10_FALL_HARD`.
5. **Episodes examined on the tile they ended on.** At 4–5 m/s a robot leaves its 24 m spawn tile within
   seconds, so every finished episode (fall or time-out) is pooled into the cell under the robot; episodes
   that end off the grid are not examined.
   *Bug fixed before this run:* the first Phase 10 run moved only the falls (and put off-grid falls on flat),
   so flat read a 75 % fall share and its limit dropped 5.4 → 1.95 m/s. That run (`2026-11-12_18-50-35_p10`)
   was discarded; this checkpoint comes from the fixed rerun `2026-11-12_20-54-15_p10`.
6. **Flat-ground speed push:** flat spawn share 0.14 → 0.22, full-stick dash lane 0.15 → 0.25,
   `flat_sprint` reward +1.5 (forward speed above 3.0 m/s on flat tiles under a stick ≥ 3.5 m/s, paid up to the
   stick, reduced when the robot veers), flat limit ceiling 7.0 m/s.
7. **TensorBoard: measured speed next to the limits.** `Curriculum/actual_speed/<terrain>/easy|hard|all`
   (forward speed while the robot is asked for the tile's limit) and `Curriculum/actual_speed/flat_dash`, next to
   `Curriculum/speed_levels/cap/<terrain>/*`.

## What the run did (4000 iterations)

| Tag | it 200 | it 400 | it 1400 | it 4000 |
|---|---|---|---|---|
| easy speed limit, mean of 13 terrains | 5.15 | 5.16 | 5.01 | 4.64 |
| hard speed limit, mean | 2.52 | 2.27 | 1.35 | 1.08 |
| measured speed, all terrains | 3.47 | 3.36 | 2.49 | 1.98 |
| measured speed, flat easy | 5.34 (it 300) | 5.2 | 4.9 | 4.7 |
| training fall share, mean | 0.12 | 0.12 | 0.20 | 0.13 |

The policy never met the 2.5 % bar (training fall share stayed 10–12 %), so the exam lowered limits for most
of the run and the policy slowed down with them. Iteration 400, before the decline, is the best checkpoint.

## Effect against p8_4400_mirror (70-run MuJoCo sprint)

| | p8_4400_mirror | p10_400 |
|---|---|---|
| Fell | 0 | 3 (obstacles d1 ×1, steps d1 ×2) |
| Flat avg / top at 6 m/s | 4.49 / 4.78 | **4.73 / 5.02** |
| Terrain average | 3.27 | **3.52** |
| Heading mean | 13° | 13° |
| Side slope d1 heading | 67° | **4°** |
| Stairs d0.5 | 0 / 3 climbed | 1 / 3 climbed |

## Lessons for a next phase

- A 2.5 % fall bar is too strict for this policy at 4096 envs: use about 4 % to lower and 2 % to raise
  (`XT10_FALL_DOWN=0.04 XT10_FALL_UP=0.02`), or keep hard cells out of the bar.
- Pick checkpoints by the MuJoCo sprint, not by training reward: training reward fell after iteration 300
  mostly because limits fell.
