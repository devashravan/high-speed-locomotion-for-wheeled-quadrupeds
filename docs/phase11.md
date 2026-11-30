# Phase 11: speed stage from `p8_4400_mirror`

Task `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase11` · launcher `scripts/train_phase11.sh` ·
checks `scripts/test_phase11.py` · eval `scripts/score_eval_dhav1w.py` · logs `logs/him_rsl_rl/mjlab/dhav1w/phase11/`

Continues `runs/p8_4400_mirror` (Phase 8 weights inside Phase 10's mirror-symmetric actor). Same deploy
contract: blind 60 × 24 input (term-major), 16 actions, one TorchScript file with its own gait clock and
the mirror. Goal: more top speed (6–7+ m/s) while keeping its no-fall record.

## Why Phases 8–10 stopped near 5 m/s

| Cause | Evidence |
|---|---|
| The fall-gated limits never asked for top speed | flat limit peaked at 5.55 m/s; Phase 10's 2.5 % bar lowered limits all run (easy mean 5.19 → 4.64) |
| Fall share counted per 30 s episode, not per terrain | an episode crosses several 24 m tiles; Phase 10's training fall share stayed 10–12 %, so no cell met the bar |
| The trot reference stops growing at ~6.2 m/s | stride ≤ 0.40 m (leg reach at the nominal height), clock ≤ 4 Hz, duty 0.5 |
| Exploration squeezed out by the warm-start chain | action std capped at 0.4, entropy 0.001, adaptive LR ~1e-5 |
| Every episode starts from standstill | hard terrain is met at speed only after a 3 s run-up |
| Speed-growing penalties | pitch rate ×3 and orientation ×2 at 6 m/s, CoT terms, wheel brake |
| Terrain beyond the evaluation envelope | remaining sprint falls are on 15–18 cm d1 steps/obstacles |

## Changes

### 1. One medium difficulty, one speed limit per terrain

* All 10 terrain rows lie in difficulty 0.4–0.6 (`XT11_DIFF_LO/HI`): obstacles 8–12 cm, rough noise ~6 cm,
  slopes ~13°, stairs ~10 cm, steps ~9 cm. No terrain-level curriculum. Same 13 terrain types.
* Spawn shares: flat 0.25, rough 0.20, obstacles 0.10, slopes 0.06 + 0.06, perlin 0.06, waves 0.05,
  steps 0.05, washboard 0.04, side slope 0.04, stairs / rubble / ridges 0.03.
* `speed_cells11` (`mdp/phase11.py`) keeps one forward limit per terrain type. The terrain under the robot
  sets its target speed, as in Phase 8/10.
* Exam per terrain, on robots asked for ≥ 70 % of that terrain's limit:
  * fall rate = falls on that terrain / robot-seconds spent there, reported as the probability of a fall
    during one 15 s run at the limit (`Curriculum/speed_levels/p_fall_run/<terrain>`);
  * raise +0.25 m/s if that probability is < 2 % and the shortfall is < 15 % and
    < 0.5 m/s + 0.08 per m/s above 3.4;
  * lower −0.25 if > 5 % (two failed exams in a row) or > 12 % (at once), or if the shortfall is large;
  * an exam needs 4000 robot-seconds at the limit; 30 iterations of cooldown after a change;
  * ceilings: flat 9.5, rough 9.0, stairs 1.0, others 8.0 m/s.
* Start: p8_4400's limits at medium difficulty (mean of its difficulty bins 1–2; flat 5.4, rough 5.4,
  slopes 5.75 / 4.3, obstacles 3.5, …), read from the warm-start checkpoint.
* Full-stick lane up to 9 m/s on every terrain, flat included (`XT11_STICK_MAX`). deploy.yaml's forward
  range is [−1, 9.5].

### 2. Running starts and commands near the current speed

* `running_start` reset event, 25 % of resets (`XT11_RUN_START`): the robot spawns moving at 30–100 % of its
  tile's limit along its heading, wheels at v0 / R. Its gait clock starts at a random phase and the reward
  reference `twist_ref` starts at v0. This follows KAIST Hound, which carried 25 % of episodes over.
* Near-speed lane, 25 % of mid-episode segments (`XT11_NEAR`): forward command = current speed + U(−1.0, +1.5)
  m/s, capped by the tile's limit. This follows BlackPanther2, which sampled commands within ±1 m/s of the
  current speed.
* Episodes 20 s (was 30).

### 3. Legs for speed, wheels when they suffice

* Clock `f = clip(1.6 + 0.4·|vx|, 2.0, 5.2)` Hz: unchanged up to 6 m/s, 5.2 Hz at 9 m/s (`XT11_F_MAX`).
  The exported TorchScript runs the same clock.
* `gait_imitation` (trot reference, IRRL) fades out between 5.5 and 7.0 m/s (`XT11_IMIT_OFF0/1`). The
  reference cannot follow a stride longer than the leg reaches, so above that it would hold the gait back.
  `gait_clock_contact` (contact timing) stays.
* Leg drive, gated on the tile's target speed (off below 3.0 m/s, full at 3.5):
  * `stance_retraction` (+1.0): body faster than the axles of loaded wheels, i.e. a stance leg sweeping
    back. Now pays up to 4.5 m/s (was 2.0); at 8.5 m/s the legs must add ~4.6 m/s on top of the wheels'
    ~3.9 m/s.
  * `swing_protraction` (+0.5, new): airborne axles moving forward faster than the body, the recovery
    stroke.
  * `wheel_air_time`, `wheel_brake`, `wheel_overspeed` unchanged.
* `easy_sprint` (+1.5): Phase 10's `flat_sprint` on flat and rough tiles, up to the observed stick (9.5).
* Tracking kernels slightly wider: x std up to 1.25 (was 1.0), averaged xy up to 1.0 (was 0.8).
* Below 3 m/s nothing asks the legs to move; the robot rolls.

### 4. Two-stage penalties (BlackPanther2)

`penalty_stages` holds these at stage-A values for 2000 iterations, then ramps them to the Phase 10 values
by iteration 3500 (`XT11_STAGE_A`, `XT11_STAGE_RAMP`):

| Term | Stage A | Final (Phase 10) |
|---|---|---|
| `ang_vel_xy` speed gain | 1.0 | 2.0 |
| `flat_orientation` speed gain | 0.5 | 1.0 |
| `straight_yaw_rate` speed gain | 1.0 | 2.0 |
| `cot_excess` | −0.15 | −0.4 |
| `energy_eff` | 0.75 | 1.5 |
| `wheel_brake` | −1.5e-3 | −3e-3 |
| `joint_torques` | −1e-5 | −2e-5 |
| `action_rate`, `smoothness` fade at speed | 0.9 | 0.8 |

CaT, terminations, `straight_line_hold`, `heading_hold` and the base-height and contact terms are unchanged.

### 5. Exploration

* Action std cap per dimension: legs 0.8 (was 0.4), wheels stay at 0.4 (`XT11_STD_LEG`, `XT11_STD_WHEEL`).
  Leg std is raised to ≥ 0.45 at the warm start (`XT11_STD_LEG_INIT`).
* Entropy 0.004 (was 0.001); adaptive-KL learning rate starts at 1e-4 (was 1e-5), desired KL 0.01.
* 4096 environments (8192 did not fit on mars' 12 GB GPU).

### 6. Robustness

* Pushes keep full strength (150–250 N, 0.1 s) at every speed; Phase 8/10 scaled them to 0.8 at speed.
* Payload, COM shift, friction, actuator, encoder and latency randomization unchanged (README envelope).

### 7. Evaluation that matches the scoring

`scripts/score_eval_dhav1w.py`: the 100 m dash from standing on all 12 terrain types, every run with
10 kg payload (COM +14 cm, shifted 0 / ±7 cm), one 250 N push at 4 s, wheel friction 0.4 / 0.8 / 1.2. It
reports falls, trunk contacts, self-collision, average and top speed. Choose checkpoints with it.

Baseline, `p8_4400_mirror` at a 6 m/s stick, difficulty 0.5, 2 seeds (23 runs): 2 falls (stairs, steps),
0 self-collision, top speed 4.48 m/s max / 4.13 mean.

### Not done

* Base-height and contact outputs for the estimator: the history encoder already regresses foot contact
  and the height scan through the extrinsics loss (Phase 7), so no deploy-side change was made.
* Mixture-of-experts teacher–student (go2_rl_gym): left for a later phase.

## Research behind the choices

| Choice | Source |
|---|---|
| Per-cell speed curriculum, raise on tracking | Rapid Locomotion (Margolis et al. 2022), grid adaptive curriculum |
| Running starts | KAIST Hound (2024), 25 % carried-over episodes |
| Commands near the current speed, two-stage penalties | BlackPanther2 (2025) |
| Gait frequency rising with speed, contact clock | Walk These Ways (Margolis & Agrawal 2022) |
| Imitation then relaxation of a trot reference | IRRL (Jin et al. 2022), Phase 8 |
| Legs and wheels together, `v_des·v` progress | ETH ANYmal on wheels (Science Robotics 2024) |
| Mirror-symmetric actor | member A's Phase 3, Phase 10 |

## Run

```bash
bash scripts/train_phase11.sh
```

The launcher runs the checks (`test_phase11.py`, ~1 min), then trains 5000 iterations from
`runs/p8_4400_mirror/model_4400_mirror.pt` with 4096 environments (8192 did not fit on mars).

The training machine needs the local Phase 7–10 code plus the files in `p11_files.txt`.

## What to watch (TensorBoard)

| Tag | Healthy |
|---|---|
| `Curriculum/speed_levels/cap/flat`, `cap/random_rough` | rising past 6 by ~1000 iterations, still rising at 2500 |
| `Curriculum/speed_levels/measured/<terrain>` | within ~0.7 m/s of that terrain's `cap/` |
| `Curriculum/speed_levels/p_fall_run/<terrain>` | mostly under 0.05; `.../worst` under 0.12 |
| `Curriculum/speed_levels/measured/flat_dash` | starts ~4.5, rises |
| `Episode_Reward/stance_retraction`, `swing_protraction` | rise as the limits pass 4 m/s |
| `Episode_Termination/fell_over`, `base_contact` | do not climb above their first-100-iteration level |
| `Curriculum/penalty_stages/stage` | 0 until 2000, 1 at 3500; watch speed and falls across the ramp |
| `Policy/mean_std` | leg std may rise toward 0.8; if falls climb with it, lower `XT11_STD_LEG` |

Knobs if needed: limits stuck → `XT11_FALL_DOWN=0.07`; falls climbing → `XT11_FALL_UP=0.01`
or `XT11_STD_LEG=0.6`; no leg cycling above 5 m/s → `XT11_PROTRACT_W=1.0`.

Checkpoints: run `score_eval_dhav1w.py` on every 500th (`--vmax` 7 and 9), plus `sprint_eval_dhav1w.py`
for the difficulty-1 terrains. Keep the checkpoint with no falls and the highest top speed.

## Verified locally (CPU, mjlab 1.5.3 / rsl_rl 5.4.0)

`scripts/test_phase11.py --ckpt runs/p8_4400_mirror/model_4400_mirror.pt`: PASS. It checks:

* the config;
* the exam decisions;
* the medium seed from a 4-bin grid;
* that the cell under each robot is its terrain type;
* running start: body velocity v0, wheels at v0 / R, reference at v0, random clock phase, still moving
  after 3 steps;
* near-speed commands inside [v − 1, v + 1.5];
* that a fall at the limit is charged to its tile and a slow fall is not;
* that the exam raises flat and lowers obstacles at once;
* the penalty stages before and after the ramp;
* that every reward is finite, and imitation is off at 7.5 m/s;
* that the exported TorchScript (5.2 Hz clock + mirror) equals the model, max |Δa| 1.4e-6;
* the std caps.

3 training iterations at 104 environments from `p8_4400_mirror`: limits seeded from its grid, mirror
active, leg std 0.45, no falls. Export → MuJoCo, 4 runs: flat at 6 m/s stick 4.67 avg / 4.97 top,
rough and obstacles d0.5 finished, 0 falls.

Not verified, and known only from the GPU run: whether speed above 6 m/s appears.

Until Phase 11 has trained, the policy drives worse at sticks above 6 m/s than at 6, because the clock
there is faster than anything the Phase 8 policy saw: flat 8 m/s stick gave 4.26 avg.
