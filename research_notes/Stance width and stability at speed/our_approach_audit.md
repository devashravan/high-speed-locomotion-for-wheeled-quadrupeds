# Audit of the DHAV-1W high-speed training approach (branch tg-teacher-wip, HEAD 032a682)

Scope: read-only audit of this repository. Every claim cites `file:line` (paths relative to the repo root; links go
`../../<path>`) or a number read from a log/CSV. "Inference" marks reasoning that is mine, not something a file states.
The trained configuration of the Sprint run is taken from its saved `runs/p3_s5f/params/env.yaml` (ground truth for what
model_11000 was trained on), not from the docs. The new stance-width measurement (model_11000, xTerra evaluator, flat,
after 4 s) was supplied by the user; its probe is the untracked `scripts/leg_width_probe.py` (records wheel centres in the
base frame, lines 1-10). I did not re-run it.

User-supplied measurement used throughout (model_11000, cmd 1/2/3/4/5 m/s -> actual 1.06/2.30/3.44/4.90/5.10 m/s):
front track 0.42/0.30/0.24/0.17/0.19 m, rear 0.39/0.33/0.24/0.17/0.16 m; mean hip adduction front 0.03/0.13/0.20/0.27/0.25
rad, rear up to 0.31 rad; front-rear wheel gap median ~0.53 m, oscillating 0.33-0.71 m at speed.

## Q0. What was tried, what was measured, and which decisions were sound or mistaken?

### Takeaway
The project went from 3.55 m/s (Phase2) to a 5.12 m/s evaluator dash (model_11000) through a long series of measured,
mostly well-diagnosed stages. The decisive late gains came from two root-cause finds: the straight-ahead sprint lane, and
training on the evaluator's wheel contact. The costly mistakes were (a) training on the wrong wheel contact for every
stage up to 5e, which also mis-calibrated the whole TG-teacher effort, and (b) a sprint reward stack that only pays for
straight-line speed, with nothing pricing what speed does to turning, stance width or terrain.

### Cited Findings
- Stage history and measured results (from CHANGES and the run artefacts):
  - Phase2 `p2_run5/model_3500`: ~3.55 m/s top speed in sim2sim — [CHANGES.md:10-11](../../CHANGES.md).
  - Stage 1: the full-slip penalty plus energy -0.1 removed the leg-assisted gait (3.69 -> 3.08 m/s, 409 -> 309 W); slip
    became lateral-only — [CHANGES.md:310-317](../../CHANGES.md). The overshoot fix (`cmd_cap_factor` 1.05) took
    model_3500 from 2.32 back to 2.0 m/s at a 2.0 command — [CHANGES.md:281-288](../../CHANGES.md).
  - Per-terrain friction and wheel command delay were trained, measured worse (lost the 10 cm curb, flipped on stairs
    with 10 kg, ~3.0 m/s) and reverted — [CHANGES.md:334-341](../../CHANGES.md).
  - Stage 3, model_7299: all 20 steps on 8/10 cm stairs with and without 10 kg; stairs falls 0.17 -> 0.085; regression of a
    left yaw drift of +0.086 rad/s — [CHANGES.md:479-492](../../CHANGES.md). It is still the submitted model —
    [submission/MODEL_CARD.md:7](../../submission/MODEL_CARD.md).
  - Stage 4: the mirror-symmetric actor cut post-hoc drift from 14.6 m to 0.4 m over 12 s at 3 m/s — [CHANGES.md:531-533](../../CHANGES.md).
    The first attempt (yaw-moment DR plus a `stance_symmetry` penalty) swung drift between +14 and -20 m and was dropped —
    [CHANGES.md:505-511](../../CHANGES.md). Leaderboard at that point: ours 3.7 m/s (2nd), 1st 5.15, xTerra baseline 5.54 —
    [CHANGES.md:553-555](../../CHANGES.md).
  - Stage 5 first run: with the exam's x_max at 6 the cap never passed 4.2; the best checkpoint rolled at 3.59 m/s —
    [phase3_env_cfg.py:388-392](../../xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase3_env_cfg.py).
  - Stage 5b (sprint lane), model_9799: 100 m in 22.44 s, steady 4.55-4.65 m/s — [runs/p3_s5b/README.md:21-23](../../runs/p3_s5b/README.md).
    5-heading evaluator dash 22.46-22.60 s, 4.65 m/s, all-four-airborne 0.087-0.092 — `analysis/dash_9799_x5/summary.csv`.
  - Stage 5c (clock teacher) was reverted — git `922874e`.
  - Stage 5d (TG teacher): the pre-flight library was cut to 2.5 Hz cells only, after every 3.0-3.5 Hz cell failed the
    PD-tracking gate — [CHANGES.md:708-716](../../CHANGES.md). The teacher's best probe row was bound 4.99 m/s at cmd 5.0
    against 9799's 6.10 in the same mjlab harness —
    `analysis/probe_tg_teacher/2026-11-07_13-04-44_p3_s5d_tg_teacher/summary.csv` rows 4/7 and
    `analysis/probe_tg_teacher/control/summary.csv` row 2. On the evaluator contact it read 4.16-4.36 against 9799's
    4.65-4.66 — [CHANGES.md:1086-1088](../../CHANGES.md).
  - Stage 5e: with the evaluator driver unmodified, 9799 runs 4.65 m/s as scored and 5.79 m/s with only the wheel condim
    set to 3; no solver setting changes it (4.64-4.66) — `analysis/sim_gap_sweep/summary.csv` rows 2-12;
    [CHANGES.md:1047-1055](../../CHANGES.md); [dhav1w_constants.py:143-173](../../xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py).
    The EvalContact fine-tune plateaued: single-heading dash 21.82-24.34 s across 9800-10500 —
    `runs/mars_results/dash/model_*/summary.csv` (CHANGES quotes "22.37-24.34", [CHANGES.md:1061-1067](../../CHANGES.md);
    the 9800 checkpoint's 21.82 s is not mentioned there).
  - Sprint (p3_s5f, 9799 -> 11798): model_11000, 5 headings: 20.56-20.66 s, 5.12 m/s —
    `runs/mars_results/dash_sprint/model_11000/summary.csv`. Neighbouring checkpoints swing 20.6-22.9 s (10900 22.88,
    11500 22.91) — `runs/mars_results/dash_sprint/model_10900|11500/summary.csv`. At cmd 6 the same checkpoint runs 5.28
    m/s, 19.98-20.02 s — `analysis/battery/dash_11000_cmd6/summary.csv` rows 2-4.
  - Sprint2 (exam hysteresis, entropy 0.001, std cap 0.4) is defined —
    [phase3_env_cfg.py:901-910](../../xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase3_env_cfg.py);
    [rl_cfg.py:540-546](../../xterra_loco/mjlab/tasks/velocity/config/dhav1w/rl_cfg.py). No Sprint2 results are in the repo.
- Decisions the evidence supports:
  - Moving the exam to flat ground, judging it on tracking with a settle window, and checkpointing curriculum state —
    [CHANGES.md:79-103](../../CHANGES.md).
  - The bounded, tracking-gated CoT bonus (AER), adopted because the linear energy penalty "could always be lowered by going
    slower" — [CHANGES.md:380-393](../../CHANGES.md).
  - Riser-flag stair shaping — [CHANGES.md:444-462](../../CHANGES.md); results at [CHANGES.md:479-490](../../CHANGES.md).
  - The mirror actor (above).
  - The sprint lane, which gets commands above the exam ceiling — [commands.py:601-621](../../xterra_loco/mjlab/tasks/velocity/mdp/commands.py).
  - The condim root-cause sweep and the EvalContact task.
  - Judging checkpoints on xTerra's unmodified evaluator driver ([CHANGES.md:1103-1104](../../CHANGES.md)) rather than on
    mjlab speed (mjlab read 6.10 m/s against ~4.6 — [CHANGES.md:884-898](../../CHANGES.md)).

### Inferences
- The FULL_COLLISION contact mismatch (condim-3 wheels with no rolling friction in training; condim 6 with rolling friction
  0.01 in the evaluator) went unnoticed through roughly 10k iterations and through the whole TG design. The TG spec takes
  the ~1.5 m/s mjlab-vs-evaluator offset to be a property of the harness ([docs/superpowers/specs/2026-11-07-tg-teacher-design.md:26](../../docs/superpowers/specs/2026-11-07-tg-teacher-design.md), :514).
  The teacher env is built on the stage-5 FULL_COLLISION env ([phase3_env_cfg.py:674](../../xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase3_env_cfg.py)).
  Stage 5e later showed that this offset is mostly the wheel contact model. In hindsight, a sim-gap sweep should have come
  before the ~25 TG commits (`b0d9e0c`..`80aaecf`).
- The TG library's 2.5 Hz restriction excluded the cadence the learned policy actually uses: 9799 strides at 3.23 per
  second (`analysis/probe_tg_teacher/control/summary.csv`, `leg_strides_per_s`). The teacher's own probe refuted the
  premise "a structured gait beats the skate", which was the stated risk ([spec:503-505](../../docs/superpowers/specs/2026-11-07-tg-teacher-design.md)).
  The path is parked, not open.
- Everything after 9799 optimises one number, the straight 100 m dash. The test battery and the course were run only after
  the fact, on single checkpoints (Q2, Q4).

### Gaps
- Lineage of 9799 is contradictory: the README says "resumed from `p3_s4/model_8400`-era weights"
  ([runs/p3_s5b/README.md:5](../../runs/p3_s5b/README.md)), CHANGES says "resume from model_7800" ([CHANGES.md:557](../../CHANGES.md)).
  I could not resolve it.
- CHANGES.md has no Stage 5b section, although that stage produced 9799. Its design lives only in commit `a282371` and in
  the docstring at [phase3_env_cfg.py:65-88](../../xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase3_env_cfg.py).
- The leaderboard metric (steady speed or 100 m time; which command) is not stated in the repo. I did not open `xTerra Robotics.pdf`.

## Q1. What is the full reward chain active at 5 m/s, what is relaxed or gated by speed, and what is left unpriced?

### Takeaway
At any command of 3.5 m/s or more, the Sprint/Sprint2 reward is dominated by command-independent speed pay:
`sprint_speed` at weight 2.0 (+4.2/s at 5.1 m/s) plus `directional_progress`. Almost every posture and contact penalty is
faded 50-100 %. What is left unrelaxed prices lateral body velocity, yaw rate, joint limits, torque and leg/self contact.
Nothing meaningfully prices stance width. The cost of the measured 0.17-0.19 m track at 5 m/s is about 3 % of the
`sprint_speed` carrot. Overshooting the command is rewarded. Turning, roll margin and stairs at speed are never asked for.

### Cited Findings
- The speed gate is keyed on the commanded |vx|, `g = clamp((|cmd_x| - v0)/(v1 - v0), 0, 1)`
  ([rewards.py:2572-2587](../../xterra_loco/mjlab/tasks/velocity/mdp/rewards.py)). The wrapper is
  `inner * (1 - relax*g)` ([rewards.py:2593-2616](../../xterra_loco/mjlab/tasks/velocity/mdp/rewards.py)). Sprint moves every
  gate to v0 = 3.0, v1 = 3.5 ([phase3_env_cfg.py:845, 856-859](../../xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase3_env_cfg.py)).
  The trained env.yaml confirms `_v0: 3.0 / _v1: 3.5` on every wrapped term (`runs/p3_s5f/params/env.yaml:1778-1820, 1880-1960, 2432-2443, 2663-2830`).
- Full chain at cmd >= 3.5 (g = 1). Weights are from `runs/p3_s5f/params/env.yaml:1732-2830`; the effective factor is
  weight x (1 - relax):

| term | weight | relax at g=1 | effective | prices | source |
|---|---|---|---|---|---|
| track_lin_vel_x (exp, std clip(0.4\|cmd\|, 0.1, 2.4)) | 1.0 | none | 1.0 | fwd speed error; std 2.0 at cmd 5 (very flat) | env.yaml:1733-1740; [rewards.py:378-428](../../xterra_loco/mjlab/tasks/velocity/mdp/rewards.py) |
| track_lin_vel_x_lin (1-\|e\|/5) | 0.3 | none | 0.3 | 0.06 per m/s error | env.yaml:1741-1746; [rewards.py:1126-1150](../../xterra_loco/mjlab/tasks/velocity/mdp/rewards.py) |
| track_avg_lin_vel_xy (1 s window) | 0.5 | none | 0.5 | std_max 1.62 | env.yaml:1761-1769 |
| track_lin_vel_y (exp std 0.5) + _lin (scale 1) | 1.0 + 1.0 | none | 2.0 | body-frame lateral velocity | env.yaml:1747-1760 |
| track_ang_vel_z (std clip(0.4\|wz\|, 0.1, 0.5)) + _lin (scale 1.5) | 1.0 + 1.0 | none | 2.0 | yaw-rate error (std 0.1 at wz_cmd 0) | env.yaml:1770-1777, 2242-2247 |
| directional_progress | 1.0 | none | 1.0 | world progress along the commanded heading, capped at min(6, 1.05\|cmd\|) | env.yaml:2216-2223; [go2_parity_rewards.py:1036-1040](../../xterra_loco/mjlab/tasks/velocity/mdp/go2_parity_rewards.py) |
| **sprint_speed** | **2.0** | n/a (cmd >= 3.5 only) | 2.0 | **body vx - 3.0, clamp 0..3, independent of the command** | env.yaml:2655-2662; [rewards.py:2780-2794](../../xterra_loco/mjlab/tasks/velocity/mdp/rewards.py) |
| stance_retraction | 0.5 x g | | 0.5 | body outruns grounded axles | [rewards.py:2678-2714](../../xterra_loco/mjlab/tasks/velocity/mdp/rewards.py) |
| wheel_air_time (floor 0.05 s, cap 0.25) | 1.0 x g | | 1.0 | swing time | [rewards.py:2717-2737](../../xterra_loco/mjlab/tasks/velocity/mdp/rewards.py); env.yaml:2729-2738 |
| bound_gait | 0.25 x g | | 0.25 | pair sync without four-wheel overlap | [rewards.py:2619-2656](../../xterra_loco/mjlab/tasks/velocity/mdp/rewards.py) |
| energy_eff | 0.5 | 1.0 | **0** | — | env.yaml:2432-2444 |
| lin_vel_z | -2.0 | 0.9 | -0.2 | v_z² | env.yaml:1778-1786 |
| ang_vel_xy | -0.05 | 0.8 | **-0.01** | roll/pitch rate² | env.yaml:1787-1795 |
| flat_orientation | -2.5 | 0.5 | -1.25 | tilt | env.yaml:1796-1807 |
| base_height | -5.0 | 0.5 | -2.5 | height error (clamp 0.3) | env.yaml:1808-1819 |
| action_rate / smoothness (legs) | -0.08 / -0.04 | 0.8 | -0.016 / -0.008 | leg action jerk | env.yaml:1880-1907 |
| soft_landing (max 300 N) | -0.002 | 0.8 | -0.0004 /N | touchdown force | env.yaml:1954-1966 |
| wheel_air_dwell / wheel_contact_cycles | -1.0 / -0.005 | 1.0 | **0** | — | env.yaml:1926-1953 |
| joint_pos_penalty (L2 norm, all 12 leg joints) | -0.5 | 0.9 | **-0.05** | leg pose | env.yaml:2025-2040; [rewards.py:1843-1861](../../xterra_loco/mjlab/tasks/velocity/mdp/rewards.py) |
| **joint_deviation_hip (L1, 4 hips)** | **-0.1** | **none** | -0.1 | \|q_hip\| (default 0) | env.yaml:1967-1975; [go2_parity_rewards.py:515-518](../../xterra_loco/mjlab/tasks/velocity/mdp/go2_parity_rewards.py); [dhav1w_constants.py:124-127](../../xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py) |
| off_direction (lateral_scale 0.5, dead zone 0.1) | -0.5 | none | -0.5 | world motion off the commanded heading | env.yaml:2224-2232; [go2_parity_rewards.py:1206-1244](../../xterra_loco/mjlab/tasks/velocity/mdp/go2_parity_rewards.py) |
| heading_hold (\|wz_cmd\| <= 0.35, clip 0.5 rad, resets each resample) | -0.5 | none | -0.5 | heading error | env.yaml:2650-2654; [rewards.py:792-821](../../xterra_loco/mjlab/tasks/velocity/mdp/rewards.py) |
| wheel_slip (lateral only) | -0.05 | none | -0.05 | sideways scrub of grounded wheels | env.yaml:2248-2253; [rewards.py:865-866](../../xterra_loco/mjlab/tasks/velocity/mdp/rewards.py) |
| wheel_brake | -1e-3 x g | | -1e-3 | \|F\| x forward skid | env.yaml:2809-2830; [rewards.py:2740-2777](../../xterra_loco/mjlab/tasks/velocity/mdp/rewards.py) |
| GRF moving (ref 250 N, max excess 150) | -2e-5 | none | -2e-5 | per-wheel overload | env.yaml:2233-2241 |
| joint_torques / joint_torque_rate / joint_pos_limits | -2e-5 / -5e-8 / -1.0 | none | same | | env.yaml:1820, 2368-2372 |
| wheel_action_rate / smoothness | -0.01 / -0.005 | none | same | | env.yaml:1908-1925 |
| leg_terrain_contact / self_collision | -1 / -1 | none | same | | env.yaml:2445-2457 |
| wheel_overspeed (>44 rad/s) | -0.005 | none | same | | env.yaml:2747-2808 |
| riser_lift/push, pair_double_lift, terrain_rise | 1/-1/-1/3 | riser flag | ~0 on flat | | env.yaml:2458-2649 |

- The measured narrowing costs almost nothing. With hip default 0 ([dhav1w_constants.py:124-127](../../xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py)),
  hips at ~0.27 front / ~0.31 rear rad give an L1 of ~1.16 rad, so `joint_deviation_hip` = -0.12/s. The hips' share of
  the 90 %-relaxed `joint_pos_penalty` L2 norm is at most -0.05 x 0.58 = -0.03/s. Against that, `sprint_speed` pays
  2 x (5.1 - 3.0) = +4.2/s (formula [rewards.py:2794](../../xterra_loco/mjlab/tasks/velocity/mdp/rewards.py)).
- No track-width, foot-placement, support-polygon or COM-margin term is registered in the trained env. Such functions
  exist in the code but are unused: `feet_nominal_position` and `feet_distance_from_hips`
  ([rewards.py:1546, 1662](../../xterra_loco/mjlab/tasks/velocity/mdp/rewards.py)), `support_polygon_margin` and
  `com_outside_support_polygon` ([rewards.py:2317, 2433](../../xterra_loco/mjlab/tasks/velocity/mdp/rewards.py)). None of
  them appears in the reward list at `runs/p3_s5f/params/env.yaml:1733-2830`.
- Hip deviation and leg-pose cost grew during the Sprint fine-tune. 200-iteration means of the console log over the 2000
  iterations: `joint_deviation_hip` -0.041 -> -0.055 -> -0.060; `joint_pos_penalty` -0.171 -> -0.241 -> -0.264;
  `self_collision` -0.0011 -> -0.0010 -> -0.0023 — my aggregation of `runs/mars_results/sprint.log`.
- Hip actions are cheap to make noisy. The hip action scale is 0.125 rad per unit ([dhav1w_constants.py:205-209](../../xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py)).
  CHANGES reports "all four hips and wheels at the 0.5 cap" at the end of Sprint ([CHANGES.md:1114-1115](../../CHANGES.md)),
  and the log at iteration 10999 shows `action std min/med/max 0.37 / 0.42 / 0.50` (`runs/mars_results/sprint.log`).
- Overshoot above the command, from the user measurement: cmd 4 -> 4.90 m/s, cmd 5 -> 5.10. In the suite, flat cmd 3.0
  gives 3.44 (0 kg) / 3.52 (10 kg) for 11000 against 3.20 / 3.10 for 9799 — `analysis/battery/suite_11000/summary.md:5-6`,
  `analysis/battery/suite_9799/summary.md:5-6`.
- Lateral and heading pricing at speed is small next to the speed pay. A 0.05 rad heading error at 5 m/s costs
  heading_hold -0.025 plus off_direction -0.5 x 0.5 x (0.25 - 0.1) = -0.04, about -0.06/s in total (formulas
  [rewards.py:820-821](../../xterra_loco/mjlab/tasks/velocity/mdp/rewards.py),
  [go2_parity_rewards.py:1234-1244](../../xterra_loco/mjlab/tasks/velocity/mdp/go2_parity_rewards.py)). heading_hold's
  reference resets at every 4.5 s resample ([rewards.py:814-818](../../xterra_loco/mjlab/tasks/velocity/mdp/rewards.py);
  resampling 4.5 s at env.yaml:2956-2958). Logged means over the Sprint run: off_direction -0.077 -> -0.091,
  heading_hold -0.042 -> -0.051 (`sprint.log`).
- The flat dash shows no lateral drift: 11000 drifts -0.14 m over 148 m at heading 0
  (`analysis/battery/dash_11000_cmd5/summary.csv:2`). Under perturbation it does: in the course at 5 m/s the push section
  peaks at 2.02 m lateral and the max lateral deviation there is 1.34 m; at 1 m/s the push peak is 0.37 m —
  `analysis/battery/course_11000/course_runs.csv:2,5`, `course_segments.csv:35`.

### Inferences
- **Overshoot is the reward optimum above 3.5 m/s.** At cmd 4.0, going 4.9 instead of 4.0 changes track_lin_vel_x by
  1 - exp(-(0.9/1.6)²) = -0.27, `_lin` by -0.05, the 1 s average by about -0.14, progress by +0.2 (cap 4.2), and
  sprint_speed by +1.8: about +1.5/s in favour of overshooting. At cmd 3.5, running at 5.1 nets about +2.2/s. The policy
  therefore learns a "go flat out whenever cmd >= 3.5" mode, which matches cmd 4 -> 4.90 and cmd 5 -> 5.10 (reasoning
  from the formulas above). The overshoot at cmd 3.0 (3.44) is not paid by sprint_speed (cmd < 3.5); its cause is
  unknown. It may be wheel saturation at 40 rad/s x 0.086 = 3.44 m/s
  ([dhav1w_constants.py:44-50](../../xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py)) or generalisation of the
  flat-out mode.
- **Narrow stance may be functional, not just unpriced.** 9799 already had only 1.38 wheels on the ground on average at
  speed ([CHANGES.md:1057-1059](../../CHANGES.md)); 11000's all-four-airborne fraction doubled to 0.18-0.19 against 9799's
  0.09 (`analysis/battery/dash_11000_cmd5/summary.csv:2`; `analysis/dash_9799_x5/summary.csv`). Pulling the wheels under
  the body line shortens the roll lever arm during one- and two-wheel support, as running animals do. Forcing a wide
  track at all speeds could cost dash speed. That has to be measured, not assumed.
- **Rough quasi-static tipping margin.** a_y,max ≈ g·(w/2)/h with h ≈ 0.44 m (nominal base height, env.yaml base_pose
  default_height 0.44049). w = 0.17 m gives ≈ 1.9 m/s², so ≈ 0.38 rad/s of yaw at 5 m/s. w = 0.40 m gives ≈ 4.5 m/s², so
  ≈ 0.9 rad/s. The operator in the course commands up to 1.0 rad/s ([scripts/eval_course_dhav1w.py:213-214, 492](../../scripts/eval_course_dhav1w.py)).
  This ignores dynamics, leg compliance and the true COM height, which is probably below the base origin and would raise
  the margin. Treat it as an order-of-magnitude argument.
- Unpriced at speed, ranked: (1) stance width; (2) overshoot above the command; (3) turning (never commanded: Q3);
  (4) roll margin (ang_vel_xy effective -0.01, flat_orientation halved, no support-polygon term); (5) stairs and obstacles
  at speed (Q2/Q3); (6) slow heading drift, weakly priced and forgiven every 4.5 s.

### Gaps
- No stance-width measurement exists for 9799 or for earlier checkpoints, so I cannot tell how much of the narrowing the
  Sprint fine-tune created and how much it inherited. The log trends above suggest it grew during Sprint, but they are
  averaged over all envs and all speeds.
- There is no A/B of track width against speed. Whether the narrow stance buys dash speed is untested.
- The robot's COM height is not in the repo notes I read, so the tipping estimate is approximate.

## Q2. Is the staged pipeline (robust policy -> sprint fine-tune) causing terrain or turn regressions? What does the evidence say about 9799 vs 11000?

### Takeaway
The evidence is mixed and weak (n = 1 run per scenario). 11000 is clearly faster on the dash and on the course at 5 m/s,
and better on 10 cm stairs. It regressed at intermediate speeds (2-3 m/s) and on 8 cm stairs without payload: it falls
or deviates where 9799 did not, enters obstacles faster, and rolls harder on blocks. The Sprint stage was not a flat-only
fine-tune: it kept all six terrain columns. The likelier causes are the sprint-reward re-weighting (flat-out above 3.5,
gate from 3.0), the contact-model change, and selecting the checkpoint on the dash alone.

### Cited Findings
- The Sprint run kept the stage-5 terrain mix (flat 0.30, rough 0.20, slopes 0.05 + 0.05, obstacles 0.20, stairs 0.20) —
  [phase3_env_cfg.py:417-423](../../xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase3_env_cfg.py). It resumed from
  9799 on EvalContact — [CHANGES.md:1099-1101](../../CHANGES.md). Terrain level mean was 12.68 at iteration 10999
  (`sprint.log`).
- Suite, 11000 vs 9799 (`analysis/battery/suite_11000/summary.md` vs `analysis/battery/suite_9799/summary.md`, lines 5-26):
  - stairs_8cm 0 kg: 11000 **FELL** (vx 0.22, roll 180°) vs 9799 ok (0.61). Reproduced in a standalone re-run —
    `analysis/battery/stairs8_11000/summary.md:5`.
  - stairs_10cm 10 kg: 11000 ok (0.72) vs 9799 **FELL**.
  - stairs_10cm 0 kg 0.82 vs 0.49; stairs_8cm 10 kg 0.80 vs 0.43 (11000 faster).
  - Stairs max roll/pitch is higher for 11000 (e.g. stairs_10cm 10 kg roll 21 vs 10). On stairs 11000 has self-collision
    fractions of 0.004-0.031; 9799 has 0.000 on every stair run it completed.
  - flat_turn (2.0 m/s, 0.6 rad/s): 0 kg wz 0.51 vs 0.56; 10 kg 0.50 vs 0.44.
  - Time to 90 % of the command is shorter for 11000 in every row; drop_2m fails for both.
- Course (pure-pursuit operator; `analysis/battery/course_11000.log:27-44`, `analysis/course_cmp/model_9799.log:27-34`,
  `model_7299.log:27-34`):

| cmd | 7299 | 9799 | 11000 |
|---|---|---|---|
| 1 m/s | finished 56.1 s | finished 53.3 s | finished 55.6 s |
| 2 m/s | stuck@blocks 16.3 m | stuck@corridor 44.4 m (wall 5.3 s) | fell@corridor 44.9 m, **bypassed stairs + drop** |
| 3 m/s | fell@corridor 44.5 m | fell@corridor 44.7 m | **fell@blocks 17.7 m** |
| 5 m/s | fell@blocks 13.1 m | fell@stairs 19.3 m | fell@corridor 47.5 m |

- Per-segment detail (`analysis/battery/course_11000/course_segments.csv` vs `analysis/course_cmp/model_9799/course_segments.csv`):
  - 2 m/s blocks: roll max 38.1° vs 11.0°, lateral deviation max 2.37 m vs 0.11 m, vx 1.15 vs 0.78; then off-track
    fractions of 0.54 (stairs) and 0.60 (drop).
  - Lateral deviation RMS of the run: 1.07 vs 0.19 m at 2 m/s; 0.60 vs 0.25 m at 3 m/s
    (`course_runs.csv`, `lat_dev_rms_m`).
  - 3 m/s: uneven vx 3.25 vs 2.85, then blocks roll 52.8° (fell) vs 39.6° (survived).
  - 5 m/s: 11000 passes uneven, blocks, stairs (vx 2.67), drop, hurdles and push before falling in the corridor
    (70 wall ticks).
- 7299 -> 9799 was not worse on the course; 9799 got further at 2 and 5 m/s (table above). This matches the memory note
  "9799 not worse than 7299".
- Corridor geometry: 1.4 m wide with a sharp 90° left turn ([scripts/_course_builder.py:64-70](../../scripts/_course_builder.py)).
  The operator commands vx = the test speed and wz = clip(2·heading_err, ±1.0)
  ([scripts/eval_course_dhav1w.py:211-214, 491-495](../../scripts/eval_course_dhav1w.py)).
- Stairs were never trained above 1.0 m/s (cap at [phase3_env_cfg.py:126-127, 347-349](../../xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase3_env_cfg.py);
  trained values at `runs/p3_s5f/params/env.yaml:3005-3009`); see also [CHANGES.md:1090-1094](../../CHANGES.md).
- Training falls in the Sprint run are highest on flat, where the sprint lane runs: `fall_frac/flat` 200-iteration means
  0.22 / 0.16 / 0.20 against stairs 0.056 / 0.078 / 0.061 (`sprint.log`). The single value at 11798 is 0.29 (the
  "14 % -> 29 %" in [CHANGES.md:1114](../../CHANGES.md) reads end points, not a trend).

### Inferences
- The regression shows up where sprint-mode behaviour leaks into speeds and terrain it was not meant for. 11000 holds
  more speed into obstacles (2 m/s blocks vx 1.15 vs 0.78; 3 m/s uneven 3.25 vs 2.85) and rolls harder there. This fits
  the flat-out incentive (Q1) and the Sprint gate starting at 3.0 instead of 3.2, which fades orientation, height and
  roll-rate penalties from cmd 3.0. The narrower stance from 2 m/s on (user measurement: front 0.30 m at cmd 2) would also
  lower roll margin on blocks. Neither cause is isolated.
- Two factors confound any 9799 vs 11000 terrain comparison: (a) 9799 is evaluated on a contact model it never trained on
  and 11000 on the one it did; (b) body geoms went from frictionless condim 1 to condim 3 with friction
  ([dhav1w_constants.py:143-173](../../xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py)), which changes how legs
  interact with stair edges. Some stair differences may come from (b) rather than from the reward.
- 11000 is the best of about 20 checkpoints on one metric. Neighbours swing by about 2.3 s (Q0), so the dash figure carries
  selection bias, and its suite/course behaviour may not represent the run. A multi-metric choice could prefer 10600/10700
  (20.83/20.92 s).
- The corridor at 2 m/s and above cannot be passed by a policy that tracks the operator: the minimum radius v/1.0 rad/s
  is 2-5 m against a 0.7 m half-width. "fell@corridor" therefore measures crash behaviour, not turning ability. Without
  `--corridor-speed` or `--turn curve` it is not a usable turning test.

### Gaps
- Every suite and course entry is a single deterministic run (no seeds, no repeats); the 5-heading dash spread (±0.05 s)
  is start-heading sensitivity, not independent noise.
- No suite/course runs exist for 10600/10700 or for the EvalContact fine-tune, so the reward-stack effect cannot be
  separated from the contact effect.
- No turning test above 2 m/s exists for 9799 or 11000 (the suite's flat_turn is fixed at 2.0 m/s, 0.6 rad/s:
  [scripts/test_suite_dhav1w.py:55](../../scripts/test_suite_dhav1w.py)); `analysis/yaw/*` covers only 7299m at 2-3 m/s.

## Q3. Where are commands sampled (vx, vy, yaw at high speed)? Is turning at speed ever trained? Is the heading command used?

### Takeaway
Above 4.0 m/s the policy is only ever commanded straight ahead: sprint envs get vy = wz = 0, and the exam cap, which bounds
every other command, tops out at 4.0. Turning combined with speed exists only in the 3.0-4.0 m/s band, through the at-cap
lane and heading envs. Heading control is used in 30 % of training envs, which are excluded from the sprint lane. The
evaluator's course sends direct yaw-rate commands.

### Cited Findings
- Trained command config: resample every 4.5 s; standing 15 %, heading envs 30 % (stiffness 0.5, heading ±π),
  forward-only 20 %, initial ranges vx (-0.5, 0.5) (curriculum-driven), vy ±0.5, wz ±1.0; probe 10 %, at-cap 25 %
  (band 0.1), axis-only 15 %, sprint 0.7 on (3.5, 6.0) over flat + random_rough; caps stairs 1.0 m/s / 0.3 rad/s,
  random_rough 4.5 m/s — `runs/p3_s5f/params/env.yaml:2954-3009`.
- Exam: x_max 4.0, flat only, raise gates fall 0.15 / abs err 0.50, lower at abs err > 0.50 or falls > 0.20 —
  `runs/p3_s5f/params/env.yaml:3040-3059`; rule at [curriculums.py:238-258](../../xterra_loco/mjlab/tasks/velocity/mdp/curriculums.py);
  range written as (-min(x_reverse, cap), cap) ([curriculums.py:258](../../xterra_loco/mjlab/tasks/velocity/mdp/curriculums.py)).
- Sprint lane: excludes standing and heading envs, flat/rough only, `vx = U(lo, hi)`, **vy = 0, wz = 0** —
  [commands.py:608-621](../../xterra_loco/mjlab/tasks/velocity/mdp/commands.py).
- At-cap lane: vx pinned to [0.9·cap, cap], "y and yaw keep their sampled values", heading envs not excluded —
  [commands.py:623-650](../../xterra_loco/mjlab/tasks/velocity/mdp/commands.py).
- Axis-only lane: pure yaw or pure lateral, non-heading envs —
  [commands.py:675-701](../../xterra_loco/mjlab/tasks/velocity/mdp/commands.py).
- Terrain caps scale the xy norm down per column (yaw untouched except on stairs) —
  [commands.py:542-575](../../xterra_loco/mjlab/tasks/velocity/mdp/commands.py).
- The yaw exam band excludes heading envs and only scores direct-yaw envs —
  [commands.py:766-781](../../xterra_loco/mjlab/tasks/velocity/mdp/commands.py).
- The exam uses the symmetric absolute error |cmd - v| — [commands.py:783-793](../../xterra_loco/mjlab/tasks/velocity/mdp/commands.py).
- Speed cap actually reached in the Sprint run, from the console log (counts of iterations by
  `speed_levels/speed_cap_x`): 3.2: 27, 3.3: 68, 3.4: 292, 3.5: 331, **3.6: 475**, 3.7: 281, 3.8: 161, 3.9: 162,
  4.0: 155 — `runs/mars_results/sprint.log`. The cap sat at 4.0 in about 8 % of iterations.
- Sprint envs are ~25 % of moving envs in the EvalContact run (284/1136) — [analysis/reward_audit_stage5.md:78](../../analysis/reward_audit_stage5.md).
  In the Sprint run at iteration 10999: 424/1251 moving, mean sprint-env body speed 1567.3/424.1 = 3.70 m/s (mjlab,
  including rough terrain, acceleration and falls) — `sprint.log`.
- The evaluator's course operator sends `[v, 0, clip(2·heading_err, ±1)]`, a direct yaw rate, not a heading —
  [scripts/eval_course_dhav1w.py:211-214](../../scripts/eval_course_dhav1w.py).
- `deploy.yaml` of p3_s5f lists twist ranges vx [-0.5, 0.5], vy [-0.5, 0.5], wz [-1, 1] —
  `runs/p3_s5f/params/deploy.yaml:328-337`.

### Inferences
- Turning at speed is trained only up to the cap (≤ 4.0 m/s, mostly 3.4-3.7): at-cap envs with their uniform wz
  (|wz| ≤ 1) and heading envs whose vx comes from the at-cap or uniform draws. Above 4.0 m/s, and in the whole 3.5-6.0
  sprint band, wz = 0 and vy = 0 always. A 5 m/s command with any yaw rate is therefore out of distribution. The narrowing
  measured at 4-5 m/s was never tested against a turning demand in training.
- The 3.5-4.0 band holds both at-cap envs (with yaw) and sprint envs (straight), but sprint_speed pays any env with
  cmd ≥ 3.5. Turning envs in that band are also paid to go flat out, which works against slowing into a turn.
- About 60 % of rough-terrain sprint draws are pinned at exactly 4.5 m/s: uniform 3.5-6.0 is scaled down to the 4.5 cap
  per [commands.py:558-561](../../xterra_loco/mjlab/tasks/velocity/mdp/commands.py). Rough-terrain sprint training is
  effectively single-speed.
- The heading mode is a training convenience only. The evaluator never sends a heading, and the heading-controller yaw
  (0.5 x error, clip ±1) differs statistically from operator pure pursuit (gain 2.0, clip ±1).

### Gaps
- I found no measurement of yaw tracking at 3-4 m/s (where it is trained) or at 5 m/s (where it is not) for 9799 or 11000.
- Whether xTerra's official course run uses `--corridor-speed` or the "curve" turn is not documented in the repo.

## Q4. Bugs, inconsistencies and untested assumptions in the configs

### Takeaway
I found no outright crash bug. There are several design-level defects with direct evidence (command-independent sprint
pay, no exam hysteresis in Sprint, a deploy.yaml carrying the starting range, an XT_STAGE default that silently changes
the Sprint tasks) and a handful of doc/log inconsistencies.

### Cited Findings
- **sprint_speed ignores the command above 3.5**: `(cmd >= cmd_min) * clamp(v - v_floor, 0, v_ceiling - v_floor)` with a
  6.0 ceiling — [rewards.py:2792-2794](../../xterra_loco/mjlab/tasks/velocity/mdp/rewards.py); env.yaml:2655-2662. The
  docstring says it pays "whatever the tracking kernel thinks of the shortfall"
  ([rewards.py:2788-2790](../../xterra_loco/mjlab/tasks/velocity/mdp/rewards.py)); it equally pays for overshoot.
- **The Sprint exam has no hysteresis**: raise needs abs err < 0.50, lower fires at abs err > 0.50 (env.yaml:3058-3059;
  [phase3_env_cfg.py:894-897](../../xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase3_env_cfg.py); stage-1 down
  0.50 at [phase3_env_cfg.py:213-217](../../xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase3_env_cfg.py)).
  Acknowledged and patched in Sprint2 (down 0.70, [phase3_env_cfg.py:901-910](../../xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase3_env_cfg.py)).
  Fall-driven demotion (`min_fall_frac_down` 0.2, [curriculums.py:250](../../xterra_loco/mjlab/tasks/velocity/mdp/curriculums.py))
  is unchanged. The logged at-cap fall fraction averaged 0.13-0.16 (`sprint.log`), and 0.215 at iteration 10000.
- **XT_STAGE default mismatch**: code default 8 ([phase3_env_cfg.py:8, 116-118](../../xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase3_env_cfg.py));
  CHANGES says "XT_STAGE (1–5, default 5)" ([CHANGES.md:275-276](../../CHANGES.md)). Sprint and Sprint2 take their stage
  from the env var at import ([__init__.py:66, 89-105](../../xterra_loco/mjlab/tasks/velocity/config/dhav1w/__init__.py)).
  Without `XT_STAGE=5` they would build stage 8: stage-6 `lateral_trot_sync`, energy bonus 0.75, and a stage-7 wheel
  feed-forward in the actor ([rl_cfg.py:264-275](../../xterra_loco/mjlab/tasks/velocity/config/dhav1w/rl_cfg.py)), which is
  documented as "not meant to be combined with speed training" ([rl_cfg.py:240-243](../../xterra_loco/mjlab/tasks/velocity/config/dhav1w/rl_cfg.py);
  [CHANGES.md:1001-1002](../../CHANGES.md)). The p3_s5f run was built correctly: no `lateral_trot_sync` in its env.yaml
  reward list, and `wheel_ff: null`, `entropy_coef: 0.003` in `runs/p3_s5f/params/agent.yaml:45, 67`.
- **deploy.yaml twist range**: p3_s5f writes the curriculum's starting range, vx [-0.5, 0.5]
  (`runs/p3_s5f/params/deploy.yaml:328-331`). 9799's run copy was hand-edited to [-1.0, 5.0]
  ([runs/p3_s5b/README.md:13](../../runs/p3_s5b/README.md)); `submission/deploy.yaml` says [-1.0, 4.0] (diff against
  p3_s5f, lines 330-331). The writer states the controller uses these bounds "to clamp operator input"
  ([xterra_loco/deploy/mjlab_writer.py:241-247](../../xterra_loco/deploy/mjlab_writer.py)), and `custom_eval_dhav1w.py`
  reads its vx ceiling from them with a warning
  ([scripts/custom_eval_dhav1w.py:1427-1435](../../scripts/custom_eval_dhav1w.py)).
- **Noise and exploration caps**: action std cap 0.5 from stage 2 ([rl_cfg.py:257-261](../../xterra_loco/mjlab/tasks/velocity/config/dhav1w/rl_cfg.py)),
  0.4 in Sprint2 ([rl_cfg.py:540-546](../../xterra_loco/mjlab/tasks/velocity/config/dhav1w/rl_cfg.py)). Hips and wheels
  ended Sprint at the cap ([CHANGES.md:1114-1115](../../CHANGES.md)); mean std rose 0.40 -> 0.44 -> 0.45, and the adaptive
  learning rate fell to 2.25e-5 by iteration 10999 (`sprint.log`). The evaluator log's "max 1.030" std
  (`analysis/battery/course_11000.log:24`; the same for 7299/9799) is the raw stored parameter of a capped dimension, as
  the cfg comment explains ([rl_cfg.py:136-145](../../xterra_loco/mjlab/tasks/velocity/config/dhav1w/rl_cfg.py)). It is
  not a bug. Observation noise caps (gyro ±0.2, gravity ±0.05, joint pos ±0.01, joint vel ±0.5) are in
  `runs/p3_s5f/params/env.yaml:565-760`.
- **Gate rewrite loop**: `_sprint_rewards` rewrites `_v0/_v1`, `speed_v0/v1` and `v0/v1` on every term that has them
  ([phase3_env_cfg.py:856-859](../../xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase3_env_cfg.py)). In the trained
  env.yaml only speed-gate parameters carry those keys, so I found no collateral rewrite. This is verified for p3_s5f
  only; a future term with an unrelated `v0` param would be silently changed.
- **Doc and log inconsistencies**:
  - The reward audit's line references predate the `wheel_brake` insertion: it cites sprint_speed at "R:2749"
    ([analysis/reward_audit_stage5.md:69](../../analysis/reward_audit_stage5.md)); it is now at
    [rewards.py:2780-2794](../../xterra_loco/mjlab/tasks/velocity/mdp/rewards.py).
  - CHANGES gives "stance_retraction 0.14 -> 0.15 -> 0.14" and "sprint_speed 0.36 -> 0.45 -> 0.39"
    ([CHANGES.md:1112](../../CHANGES.md)); the console-log 200-iteration means are 0.11/0.13/0.14 and 0.28/0.39/0.38.
    The order of magnitude agrees; the exact values are not reproducible from `sprint.log`.
  - CHANGES says "the gain is leg push, not flight" ([CHANGES.md:1113](../../CHANGES.md)), yet the evaluator's
    all-four-airborne fraction doubled (11000 0.18-0.19 vs 9799 0.09; CSVs cited in Q1).
- **Exam metric symmetry**: band error is |cmd - v| ([commands.py:783](../../xterra_loco/mjlab/tasks/velocity/mdp/commands.py)).
  Overshoot and undershoot count alike. Logged `atcap_abs_err` means 0.49 / 0.41 / 0.35 (`sprint.log`).
- **TG teacher contact**: built on the FULL_COLLISION stage-5 env
  ([phase3_env_cfg.py:674](../../xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase3_env_cfg.py)); its relative speed
  gate was calibrated on that contact ([CHANGES.md:884-898](../../CHANGES.md)).
- **Untested assumptions in the docs**:
  - That a structured gait would beat the skate ([spec:503-505](../../docs/superpowers/specs/2026-11-07-tg-teacher-design.md)):
    tested and refuted.
  - That stairs need only 1.0 m/s ([phase3_env_cfg.py:87-88](../../xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase3_env_cfg.py)),
    while the course commands the test speed through stairs.
  - That keying the gate on the command (not body speed) is right ([rewards.py:2580-2581](../../xterra_loco/mjlab/tasks/velocity/mdp/rewards.py)):
    this is also what makes 3.0-3.5 m/s commands relax posture penalties on blocks.

### Inferences
- With the symmetric exam metric and the flat-out incentive, every rise of the cap past 3.5 puts more of the band
  (|cmd| > 0.75·cap) into the overshoot regime. That raises abs err and triggers demotion, which would explain why the
  cap cycled 3.2-4.0 with its mode at 3.6. Sprint2's hysteresis treats the symptom; the cause is the sprint_speed form.
  This is a plausible mechanism, not verified: I have no signed error split.
- The hips sit at the std cap while hip deviation costs about 3 % of the speed carrot. That is consistent with an
  under-priced degree of freedom whose entropy bonus (0.003) wins over its reward gradient.

### Gaps
- I could not verify whether xTerra's official scorer clamps commands to `deploy.yaml` twist ranges (scripts/eval_* were
  out of scope beyond the course operator).
- No signed (over vs under) at-cap error is logged, so the exam-cycling mechanism is inferred.

## Q5. Ranked top 8 open issues (evidence, likely cause, proposed fix, risk to speed)

### Takeaway
In priority order: train turning at speed; make speed pay respect the command; price stance width only where it matters
(turns, pushes) and A/B it; harden checkpoint selection with terrain at intermediate speeds; fix deploy.yaml; repair the
evaluation method; decouple the exam from sprint behaviour and tighten exploration; and pin the stage of the Sprint tasks.

### Cited Findings
1. **Turning at speed is never trained above 4 m/s (straight-line specialist).**
   - Evidence: sprint vy = wz = 0 ([commands.py:617-619](../../xterra_loco/mjlab/tasks/velocity/mdp/commands.py)); exam
     x_max 4.0 (env.yaml:3045); cap ≥ 3.9 in only ~16 % of iterations (`sprint.log`); course at 5 m/s: push peak lateral
     2.02 m, corridor fall (`course_runs.csv:5`); suite turn test only at 2 m/s
     ([test_suite_dhav1w.py:55](../../scripts/test_suite_dhav1w.py)).
   - Cause: the sprint lane was built to escape the exam and get 4-6 m/s commands, so it was made straight
     ([commands.py:601-607](../../xterra_loco/mjlab/tasks/velocity/mdp/commands.py)).
   - Fix: give 30-40 % of sprint envs a yaw command scaled to a lateral-acceleration budget, wz ~ U(-a/vx, a/vx) with
     a ~ U(0, 2.5) m/s², plus some within-episode decelerate-then-turn segments. Add a 3-5 m/s turning scenario to the suite.
   - Risk to speed: low to moderate. Fewer pure-straight samples, and the policy may widen its stance at speed.
2. **sprint_speed is command-independent: flat-out above 3.5 m/s.**
   - Evidence: [rewards.py:2792-2794](../../xterra_loco/mjlab/tasks/velocity/mdp/rewards.py); cmd 4 -> 4.90 (user
     measurement); suite flat cmd 3 -> 3.44 vs 3.20 (suite summaries:5); reward arithmetic in Q1; exam abs err 0.35-0.55
     with the cap cycling (`sprint.log`).
   - Cause: weight 2.0 times (v - 3), ceiling 6.0, gated only by cmd ≥ 3.5.
   - Fix: pay `clamp(min(v, cmd + 0.2) - 3, 0, 3)`, or multiply by the tracking kernel; keep the sprint lane top at 6.0 so
     flat-out is still trained at cmd 6. Alternatively sample commands near the achieved speed
     ([CHANGES.md:596-598, 1082-1083](../../CHANGES.md)).
   - Risk to speed: low for the dash if the dash command can be 6 (11000 runs 5.28 at cmd 6). Moderate if the dash is
     fixed at cmd 5 and the policy learns to stop at 5.2.
3. **Stance width (hip adduction) is effectively unpriced at speed, and grew during Sprint.**
   - Evidence: track 0.42 -> 0.17 m (user measurement); joint_deviation_hip -0.1 L1 unrelaxed, joint_pos_penalty x0.1
     (env.yaml:1967, 2025-2040); ≈ -0.15/s against +4.2/s sprint pay (Q1); joint_deviation_hip -0.041 -> -0.060 and
     joint_pos_penalty -0.17 -> -0.26 over the Sprint run (`sprint.log`); self-collision appears on stairs for 11000
     (suite_11000:17-20).
   - Cause: the gate relaxes joint_pos_penalty 90 %; no width term exists; the bound on ~1.4 wheels favours a narrow
     support line (inference).
   - Fix: do not force a wide track globally. Add a speed- and turn-conditioned width floor on the base-frame wheel y
     positions, e.g. `relu(w_min - w_pair)^2` with w_min tied to the commanded lateral acceleration |vx·wz| and to push
     events, or un-relax only the hip rows of joint_pos_penalty. A/B it against track width on the dash.
   - Risk to speed: moderate and unknown. The narrow stance may be part of how 11000 gets 5.1 m/s.
4. **Intermediate-speed terrain regressions, and stairs/obstacles never trained at speed.**
   - Evidence: stairs_8cm 0 kg fall; course 3 m/s fell at blocks; 2 m/s lateral RMS 1.07 vs 0.19 m and stairs/drop
     bypassed; blocks roll 38-53° (Q2); stairs capped 1.0 m/s ([phase3_env_cfg.py:126-127, 348-349](../../xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase3_env_cfg.py)).
   - Cause: gate at 3.0 plus flat-out pay leaking into the 2-4 m/s band, contact/body-friction change, dash-only
     checkpoint selection (inference).
   - Fix: select checkpoints on a Pareto set (dash + suite + course at 1/2/3 m/s); raise the stairs cap with terrain level
     (1.0 -> 2.5 m/s); add obstacles to `sprint_terrains` at a reduced range (e.g. 3.0-4.5).
   - Risk to speed: low.
5. **deploy.yaml carries the starting command range.**
   - Evidence: `runs/p3_s5f/params/deploy.yaml:328-331` (vx ±0.5) against the writer's clamp contract
     ([mjlab_writer.py:241-247](../../xterra_loco/deploy/mjlab_writer.py)).
   - Cause: the writer records `cfg.ranges` at run start, before the curriculum widens it.
   - Fix: write the range from the checkpointed curriculum state plus `sprint_range` at export, and assert vx_max ≥ the
     dash command.
   - Risk to speed: none. If the scorer clamps, the cost of not fixing it is catastrophic (unverified).
6. **The evaluation method cannot resolve differences.**
   - Evidence: n = 1 per suite/course cell; best-of-20 checkpoint pick with ~2.3 s neighbour swings
     (`dash_sprint/*/summary.csv`); the 5-heading spread is yaw sensitivity only (`dash_9799_x5/summary.csv`); the
     corridor is infeasible at ≥ 2 m/s under its operator (Q2).
   - Cause: tooling built for a single number.
   - Fix: run each battery cell with ≥ 3 perturbations (push timing, friction, spawn yaw) and report medians; run the
     course with `--turn curve` or `--corridor-speed`; add 3/4/5 m/s turn and push scenarios.
   - Risk to speed: none.
7. **Exam and exploration settings in the fine-tune.**
   - Evidence: raise == lower threshold in Sprint (env.yaml:3058-3059); at-cap fall fraction 0.13-0.22 against the 0.20
     demotion line; flat falls 16-22 % (`sprint.log`); hips and wheels at the 0.5 std cap with entropy 0.003
     ([CHANGES.md:1114-1115](../../CHANGES.md)).
   - Cause: exam thresholds inherited from the rolling regime; entropy kept at stage-2 values during a fine-tune.
   - Fix: Sprint2's 0.70 band and std 0.4 are a start. Also exclude cmd ≥ 3.5 from the exam band, or score it with a signed
     shortfall only, and log falls per lane (sprint, at-cap, other).
   - Risk to speed: moderate. Lower exploration may freeze the current gait; a lower std could cut the noise-induced falls.
8. **XT_STAGE footgun on the Sprint tasks.**
   - Evidence: default stage 8 ([phase3_env_cfg.py:118](../../xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase3_env_cfg.py))
     vs documented 5 ([CHANGES.md:276](../../CHANGES.md)); Sprint/Sprint2 registered with `_P3_STAGE`
     ([__init__.py:89-105](../../xterra_loco/mjlab/tasks/velocity/config/dhav1w/__init__.py)); stage 7 adds the wheel
     feed-forward ([rl_cfg.py:264-270](../../xterra_loco/mjlab/tasks/velocity/config/dhav1w/rl_cfg.py)).
   - Cause: stage selection by environment variable at import.
   - Fix: register Sprint/Sprint2 with `stage=5` hard-coded, or assert `_P3_STAGE == 5` for them.
   - Risk to speed: none. It prevents a silently different reward and actor on resume.

### Inferences
- Issues 1-3 interact. Training yaw commands at speed (1) will itself price the stance width the turns need (3), more
  directly than a hand-tuned width floor. Capping sprint pay at the command (2) lets turning envs slow down. I would do 2
  and 1 first, then measure track width before adding any width term.
- The TG / clock-teacher line is closed by its own measurements. It should not be revived unless a cadence above 3 Hz
  passes the pre-flight gate ([CHANGES.md:697-702](../../CHANGES.md) shows that 1 ms physics without ZOH tracks well,
  so the 50 Hz / 5 ms discretisation is the limiter there).

### Gaps
- No Sprint2 results; no track-width data for 9799; no turning-at-speed data for either model; no confirmation of how
  xTerra's scorer uses deploy.yaml ranges or which dash command it sends.
