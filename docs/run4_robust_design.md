# Run 4 (Phase3-Robust): one checkpoint that dashes above 5.15 m/s and still climbs, steps and turns

Date: 2026-11-09. Evidence: `analysis/s5i` (Run 2 battery), `analysis/s5j`
(Run 3 battery), `analysis/run3/tb/*.csv` (TensorBoard dumps of every stage-5 run),
`analysis/s5j/soups_*.log` (checkpoint averaging).

## 1. Where we stand

| | 14799 (Run 2) | 15800 (Run 3) | 17000 (Run 3) |
|---|---|---|---|
| 100 m dash (5 headings) | 19.46 s = 5.14 m/s | 19.59 s | **19.44 s** |
| cruise speed (50-100 m) / gait | 5.44, pitch +10 deg | 5.46, trot | 5.44 |
| suite | **20/22** | 18/22 | 19/22 |
| stairs probes (18) | **0 falls** | 4 | 1 |
| course cmd 1 / 2 / 3 / 5 | fin / corridor / corridor / hurdles | **fin / fin** / push / push | hurdles x4 |
| corridor alone 1.5 / 2 / 2.5 / 3 | stuck / fell / fell / fell | fin / fin / fin / stuck | fin / fin / stuck / fin |

The leader is at 5.15 m/s. Every checkpoint is good at some of this and bad at the rest, and
neighbouring checkpoints of the same run differ by up to 1 s on the dash and by 0-4 stairs falls.

## 2. Diagnosis

### 2a. The dash: start + cruise, and the cruise depends on the gait

100 m time = a 1-2 s start (0 -> 5 m/s: 14799 in 3.2 s, 13500 in 3.9 s, 12200 in 2.8 s) plus
100 m at the cruise speed. Cruise speeds over the last 50 m (per-wheel analysis of the `sim_gap_sweep.py` dash traces):

| ckpt | cruise | pitch (+ = nose down) | front wheels airborne | FL-RR correlation | 100 m |
|---|---|---|---|---|---|
| 13500 | **5.63** | +1.6 | 52 % | **+0.62** (trot) | 19.58 |
| 13900 | 5.58 | -2.7 | 53 % | +0.67 (trot) | 19.98 |
| 15200 | **5.66** | +7.7 | 12 % | +0.10 | 19.85 |
| 14799 | 5.44 | +10.5 | 34 % | +0.23 | 19.46 |
| 17000 | 5.44 | +7.9 | 34 % | +0.19 | 19.44 |
| 17100 | 5.05 | **+14.9** | 35 % | +0.22 | 20.24 |
| 16600 | 4.92 | **+14.7** | **0 %** | +0.03 | 20.96 |
| 17798 | 4.94 | **+16.9** | 29 % | -0.06 | 20.45 |

Physics: the wheels roll out at 40 rad/s x 0.086 m = 3.44 m/s (`dhav1w_constants.py`). Above that
every grounded wheel is dragged: its contact point slides forward at (v_body - 3.4) m/s and
kinetic friction (mu 0.8) brakes the robot. The only ways to go faster are a stance leg that
sweeps its axle backward at the skid speed (the wheel then rolls, `stance_retraction`) and
flight. The fast checkpoints are diagonal trots at ~0 deg pitch; the slow ones run nose-down at
15-17 deg with the front wheels pressed into the ground and dragging (16600: front wheels never
leave the ground over 50 m).

Why training drifts there: `bound_gait` (+0.25 x gate) pays front-pair and rear-pair synchrony,
i.e. the bound, not the trot that is actually fastest; the brake penalty `wheel_brake` at -1e-3
logs -0.008 per step fleet-wide (about -0.04 per sprint step) against +4.9 of `sprint_speed` at
5.4 m/s, so dragging two front wheels at 2 m/s skid is nearly free; touchdown penalties
(`soft_landing` -0.22 to -0.28 fleet-wide) charge the trot's extra touchdowns. The fleet
`sprint_v` metric averages every sprint env over rough tiles and partial segments and never
tracked the dash (Run 3's end: 3.75 m/s fleet, 4.9-5.4 m/s cruise), so there was no training-time
signal to select checkpoints by.

Checkpoint averaging (`scripts/soup_checkpoints.py`, mean of actor and critic weights): 13500 + 14799 dashes in
**18.66 s (5.36 m/s)**, faster than both parents; 14799 + 17000 19.22 s; the Run 3 neighbour
soups land between their parents (19.78, 19.98). The parents share one lineage, so the average
sits in the same basin and combines 14799's start with 13500's cruise. Whether a soup keeps
stairs / suite / course is measured in `analysis/soups`.

### 2b. Stairs: the test is 64 consecutive risers, training has at most 4

`scene_suite_stairs_10cm.xml`: 64 steps of 10 cm x 0.20 m tread (6.4 m climb) from x = 1.0, then
a landing; 12 s at cmd 1. `BoxStairHillsTerrainCfg` (training): hills of at most **4** risers
(5-12 cm, treads 0.2-0.4) with a landing and a descent. Every probe fall of 15800 (4/18) and
17200 happens 7.9-8.9 m in (riser 35-40): the robot stalls on a riser, slides back at
-0.5 to -1.8 m/s, yaws 30-40 deg and rolls over (`analysis/s5j/probe`). 14799 (0/18) climbs the
same stairs at 0.36-0.72 m/s and reaches only 4.7-8.7 m in 12 s, so it is slower, not more
robust. Training hazard on the exam rows (riser >= 9.8 cm) is 0.22-0.51 falls per 30 s against
0.03 on flat: the stairs cap never left 1.0 m/s in Runs 2-3. The track also narrows from the
nominal 0.40 m to 0.30 m on stairs in every checkpoint (min 0.21-0.27 m).

### 2c. Hurdles: thin bars taller than the wheel radius, never seen in training

Course hurdles: 4 bars 12 cm high x 5 cm deep, 2 m apart (18 cm in HARD). The obstacles column
(`HfDiscreteObstaclesTerrainCfg`) has boxes 0.3-1.0 m wide; nothing in training is a bar. 14799
crosses them at 1-1.9 m/s and 15800 at every command; 17000 and 17200 slow to 0.3-0.6 m/s at the
first bar and stall with the rear wheels against the second (vx ~ 0, rocking), so late Run 3
lost a skill it never trained on directly.

### 2d. Corridor and push: solved by Run 3, keep it

Turn budget 1.0 m/s^2 on the target, side pushes, yaw-respecting sprint pay: corridor alone
finished at 1.5 and 2.0 m/s by every Run 3 finalist (14799: stuck / fell), push roll 10-24 deg
(14799: 27-43 deg). 15800 is the first checkpoint to finish the course at cmd 2. The remaining
failure (15800 at cmd 3/5) is a 0.8 m lateral offset at the corridor mouth after the push.

### 2e. Drift between checkpoints

Adjacent checkpoints differ by up to 1 s on the dash and by 0-4 stairs falls (Run 2: 8/18 at
11800, 0/18 at 13900 and 14799). The curriculum (terrain caps, speed cap) and the terrain levels
keep moving, PPO at desired_kl 0.01 keeps moving the gait, and no logged metric tracks the
evaluator. Selection needs a training-time dash metric and a cheap post-hoc combiner (soups).

## 3. Run 4 design: `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Robust`

Phase3-Turn (Run 3) plus the following. Resume from `model_15800` (Run 3): it has the corridor
and push skills, a trot at 5.46 m/s cruise and a 19.59 s dash; its stairs (4/18) and the dash
start are what Run 4 trains. Obs groups, actions, actor and `deploy.yaml` are unchanged.

### 3a. Terrain

1. Stairs: `max_steps` 4 -> **12** (hills of up to 12 risers; at difficulty 1: 12 x 12 cm, 0.2 m
   treads, hill width 6.0 m in the 24 m tile). Rows >= 13 (the exam rows) get 9-12 risers of
   9.8-12 cm: the suite's and course's stairs, in sequence.
2. New column **bars** (`BoxBarsTerrainCfg`, `terrains/bars.py`): concentric thin square rings on
   a flat slab, depth 0.05-0.10 m (per tile), spacing 1.5-2.5 m, height 0.04 m at difficulty 0 ->
   0.15 m at 1 (course 0.12, HARD 0.18 at row >= 19). Spawn share 0.10.
3. Spawn proportions: flat 0.30, random_rough 0.175, slopes 0.025 + 0.025, obstacles 0.175,
   stairs 0.20, bars 0.10 (no evaluator scene has a slope; the suite and course are all stairs,
   blocks, bars, uneven, drops, pushes and the corridor).
4. Target caps: bars (1.5, 3.0), exam row >= 10 (bar >= 0.10 m); bars join the sprint terrains.
5. Runner: a resume whose terrain column count changed keeps every env's terrain LEVEL and
   re-draws its column by the new spawn proportions (today: levels restart at 0).

### 3b. Commands

6. **Dash lane**: `rel_dash_envs` 0.25 of the envs that spawn on flat (~7.5 % of the fleet) get,
   at episode reset, `(U(5, 6), 0, 0)` held for the whole 30 s episode (the 4.5 s resample skips
   them; they are sprint envs for every exam, so they never certify). Metrics
   `dash_v_sum` / `dash_cnt`: forward speed over the first 18 s from the standing start, i.e. the
   100 m dash as the evaluator runs it. Logged as `Metrics/twist/dash_*`; 14799 would read ~5.1.
7. `sprint_turn_frac` 0.35 -> 0.20 (more straight sprint samples; the normal lane already turns
   at speeds up to the 3.6 m/s cap under the same budget).

### 3c. Rewards

8. `wheel_brake` weight -1e-3 -> **-3e-3**: two front wheels dragged at 110 N and 2 m/s skid
   cost ~1.3 per step against the ~1.0 per step that 0.5 m/s of extra cruise pays; a trotting
   stance that sweeps the axle costs ~0.
9. `bound_gait` removed (it pays the bound; the fast gait is the trot).

Everything else is Run 3: turn budget 1.0, sprint turns, yaw-respecting sprint pay, side pushes,
Run 2 target caps and exam, Sprint2 PPO cfg (entropy 0.001, std cap 0.4).

### 3d. Not in Run 4 (deferred, with the reason)

- B3 stance-width floor: every checkpoint narrows to 0.30 m on stairs, fallers and non-fallers
  alike, so it is not the discriminating cause; an A/B arm later.
- A trot-shaping term: the brake penalty and the dash metric should select the trot without
  prescribing it; revisit if the cruise does not reach 5.6.
- A polish phase (desired_kl 0.004, caps frozen): a second step once Run 4's best is known.
- Soft-landing relax 0.8 -> 0.9: not measured to matter; one change to the touchdown price at a
  time.

## 4. Selection and gate

Checkpoints are ranked by the logged dash metric, then the top few and their 2-3 soups
(adjacent and with 14799 / 13500) go through the battery (`analysis/soups/battery.sh`):
100 m dash (5 headings), course 1/2/3/5, corridor alone 1.5-3.0, 18 stairs probes, suite.

A Run 4 submission candidate must have: dash <= 18.9 s (>= 5.29 m/s, leader 5.15 with margin),
stairs probes 0/18, suite >= 20/22, course cmd 1 and 2 finished, corridor alone at 2.0.

## 5. Run

    python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Robust \
        --num_envs 4096 --device cuda:0 --max_iterations 3000 --experiment_name mjlab/dhav1w/highspeed \
        --run_name p3_s5k_robust --logger tensorboard --headless \
        --resume_from logs/him_rsl_rl/mjlab/highspeed/highspeed/2026-11-08_19-27-54_p3_s5j_turn/model_15800.pt
