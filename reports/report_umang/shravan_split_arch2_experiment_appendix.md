# `shravan_split_arch2`: experiment and evidence appendix

Companion to `shravan_split_arch2_technical_report.md`. Audit dates: 30 Nov 2026. No team member is named, per the competition's anonymity rule.

## A. Refs, tip and history

| Item | Value |
| --- | --- |
| Local branch `shravan_split_arch2` | does not exist (only the remote-tracking ref) |
| `refs/remotes/origin/shravan_split_arch2` | `1dca70b46d3289b93739f1e59206b2ba1ad6bf94` (2026-11-28 17:55 IST, "add slurm job scripts …"); last fetched 2026-11-28 18:15 IST per the reflog. A fresh fetch failed (no credentials), so later commits, if any, are not covered |
| Previously inspected tip `1dca70b` | confirmed identical |
| Shared history | `git merge-base` with `origin/deva-split-arch`, `origin/shravan-split-arch` and `origin/shravan-split-arch-new` is `7c34011` (2026-11-20 14:26, "tweak phase 2 for split vpies"), confirmed |
| Branch-only commits | 26 (`7c34011..1dca70b`), all by one author, no merges; 96 files, +14,018 / −22 lines |
| Baseline lineage before the fork | `main` `21d2684` → `deva` (wheel feed-forward VPIES) → `deva-split-arch` (split-head VPIES, stage 1 `model_4500`, stage 2 `model_1500`) → `7c34011` |
| Checkout | The working tree stayed on `rith-run` with its uncommitted edits; nothing was checked out |

### A.1 Commit ledger (branch-only)

| Commit | Date (IST) | Subject |
| --- | --- | --- |
| `a8ae2cf` | 2026-11-21 00:29 | add split vpies stroke stage (Exp A) and step 0 diagnostics |
| `e4c8e07` | 2026-11-22 22:38 | add split vpies stroke 2 stage (Exp A2) |
| `e4777d0` | 2026-11-23 14:58 | add split vpies sweep stage (Exp A3) |
| `0d20190` | 2026-11-23 18:36 | add split vpies launch stage (Exp A4) |
| `0bedfa6` | 2026-11-24 14:06 | add split vpies cadence stage (Exp A5) |
| `7a50b6e` | 2026-11-24 14:07 | add mechanics diagnostics: footfall, energy by joint group, hips in stance, push battery |
| `093175a` | 2026-11-24 17:41 | eval_policy: wheel torque balance, axle stats, optional training sensor noise |
| `f0ce862` | 2026-11-24 17:41 | add split vpies legwork stage (Exp A6): swing negative-work penalty, soft rear knee guard |
| `b01663b` | 2026-11-25 00:14 | add split vpies wheel room stage (Exp A7): wheel target soft limit 40/42, curriculum from model_1100 |
| `e24e250` | 2026-11-25 21:51 | add split vpies landing stage (Exp A8): front braking, knee timing, guards; per-leg joint plots in mechanics |
| `52ebe15` | 2026-11-25 22:54 | add split vpies landing settle stage (Exp A8b): speed cap judged on steady running (settle 2.5 s), flat start cap 5.8 |
| `77a7337` | 2026-11-26 04:53 | add split vpies stride stage (Exp A9) and landing hold (A8c): wider stroke window, 15 cm landing cap, 7.0 flat ceiling, per-column cap floor, demote above rel_err 0.12 |
| `5dd0594` | 2026-11-26 16:26 | add split vpies sprint stage (Exp A10): sprint_speed above 5 m/s, effort penalties halved on sprint commands, 15 cm landing cap, flat start 5.8 with cap floor |
| `cc7da86` | 2026-11-26 19:50 | add split vpies rear stroke stage (Exp A11): rear sweep window 3 cm further back, wheel_retouch and diagonal_stance_match, front thigh stop at A8b range, landing penalties in full |
| `3b56882` | 2026-11-27 00:35 | add split vpies terrain stage (Exp B1): per-tile speed cap, potholes column, terrain_fall, stride-averaged overspeed, slow lane, front swing abduction, flat cap 5.0-6.5 |
| `a9a0cd7` | 2026-11-27 15:43 | add split vpies terrain relaxed stage (Exp B1b): forward pay halved on terrain and in turns, survival promotion, start rows, obstacles at 10 cm over the whole run, flat ceiling 6.4, std cap 0.4 |
| `d61c3c9` | 2026-11-27 16:11 | add split vpies terrain safe stage (Exp B1c): per-row fall limit on terrain promotion (up <= 5 %, down above 15 %) |
| `ffb8db9` | 2026-11-27 19:44 | add split vpies terrain smooth stage (Exp B2): roll_attitude, track_bias yaw/lateral, front_hip_splay, 2x leg smoothing and ang_vel_xy on terrain only, terrain forward pay x0.3, start rows from B1c |
| `879db68` | 2026-11-27 22:36 | add split vpies terrain clean stage (Exp B3): B2 recipe warm-started from A10 model_200, forward pay x0.3 and terrain smoothing inside the rough zone only (flat decks at full pay), turn relax from 0.2 rad/s, start rows 0 |
| `a10c9cb` | 2026-11-27 22:58 | add split vpies terrain lean stage (Exp B3b): B3 with flat column 0.25 -> 0.15 of envs, uneven 0.30, blocks / hurdles 0.175 |
| `ec59952` | 2026-11-28 02:40 | add split vpies terrain yaw stage (Exp B3c): turn cap 6 m/s^2, heading envs 30 %, forward pay x clip(2//vx wz/, 0.25, 1) in turns, track_ang_vel_z_fast 2.0 ramped 2->4 m/s, overspeed_avg -4, start rows from B3 at 500 |
| `398cd2d` | 2026-11-28 03:30 | add split vpies terrain turn ladder stage (Exp B3d): turn-ladder lane 25 % (hard turns, forward command up to a ladder speed 2.5 -> 6 m/s raised while yaw is tracked), no sprint / launch bonus in hard turns, start rows from B3c at 100 |
| `001b35b` | 2026-11-28 04:29 | add split vpies terrain yaw gate stage (Exp B3e): forward pay in hard turns x exp(-(wz err / 0.3/cmd wz/)^2), turn ladder 15 % from 3.0 m/s with 40 / 60 % yaw bar, B3c start rows |
| `59455f0` | 2026-11-28 15:05 | add fixed-weight merge script for dhav1w TorchScript policies (model soups) |
| `ba902fc` | 2026-11-28 15:42 | add split vpies terrain steady stage (Exp B3g): self-contact charged from 1 N (weight -2), rough-ground forward pay x max(0.3, trunk steadiness from tilt and roll/pitch rate), flat cap floor 6.0 |
| `1dca70b` | 2026-11-28 17:55 | add slurm job scripts for training, scenario sweeps, generic commands and tensorboard |

## B. Run and checkpoint lineage

Taken from each stage's configuration docstring at `1dca70b` (`xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase2_env_cfg_split_vpies_<stage>.py`) and the team progress note (`logs/teammates/umang3/phase2_split_vpies_progress.md`). Run IDs are training start times (IST). "—" means no run ID was recorded.

| Stage | Task suffix / commit | Run ID | Parent checkpoint | Evidence that it ran | Evidence of evaluation |
| --- | --- | --- | --- | --- | --- |
| P2 base | `…SplitVpies-…-Phase2` / `deva-split-arch` | `phase2/2026-11-18_13-34-29` | Phase 1 `2026-11-17_03-52-53/model_4500` | progress note, docstrings | `model_1500` (reported) |
| A stroke | `a8ae2cf` | `2026-11-21_13-51-47_stroke` + `2026-11-22_13-27-24_stroke_resume` | P2 `model_1500` | A2 docstring | `model_2100` stride diagnostic (reported) |
| A2 | `e4c8e07` | `2026-11-22_17-09-08_stroke2` | A `model_2400` | progress note | training cap only |
| A3 | `e4777d0` | `2026-11-23_09-43-41_a3_sweep` | P2 `model_1500` | progress note | `model_800` (reported) |
| A4 | `0d20190` | `2026-11-23_13-09-55_a4_launch` | P2 `model_1500` | progress note | `model_300` (reported) |
| A5 | `0bedfa6` | `2026-11-24_10-07-29_a5_cadence` | A4 `model_300` | progress note | `model_300` (reported) |
| A6 | `f0ce862` | `2026-11-24_12-12-48_a6_legwork`; resume `2026-11-24_16-48-44_a6_legwork_resume` | A4 `model_300` | progress note; A7 docstring | `model_300/600/900` (reported) |
| A7 | `b01663b` | `2026-11-24_18-49-18_a7_wheelroom` | A6-resume `model_1100` | A8 docstring | `model_200` (reported) |
| A8 | `e24e250` | — | A7 `model_200` | A8b docstring (training curve) | none found |
| A8b | `52ebe15` | `2026-11-25_17-25-33_a8b_settle` | A7 `model_200` | A8c / A9 / A10 docstrings | `model_300/500/599` (reported) |
| A8c | `77a7337` | — | A8b `model_500` | none found | none found |
| A9 | `77a7337` | — | A8b `model_500` | A10 docstring ("A9 ran … for 800 iterations") | qualitative (reported) |
| A10 | `5dd0594` | `2026-11-26_10-58-24_a10_sprint` | A8b `model_500` | package `a10_200` (`agent.yaml`: experiment `mjlab/dhav1w_split_vpies_sprint`, run `a10_sprint`, max_iterations 600) | team sweep (raw output available); P-J (this audit) |
| A11 | `cc7da86` | — | A10 `model_200` | none found | none found |
| B1 | `3b56882` | `2026-11-26_20-50-30_b1_terrain` | A10 `model_200` | B1b docstring | `model_300…999` (reported) |
| B1b | `a9a0cd7` | `2026-11-27_10-16-03_b1b_relaxed` | B1 `model_300` | B1c docstring (it 0–105) | none |
| B1c | `d61c3c9` | `2026-11-27_10-46-05_b1c_safe` | B1 `model_300` | B2 docstring | `model_600` (reported) |
| B2 | `ffb8db9` | — | B1c `model_600` | B3 docstring | `model_100/200/300` (reported) |
| B3 | `879db68` | `2026-11-27_17-48-19_b3_clean_v2` | A10 `model_200` | B3c docstring | `model_100–599`; `model_500` sweep (reported) |
| B3b | `a10c9cb` | — | A10 `model_200` | none found | none found |
| B3c | `ec59952` | `2026-11-27_21-14-13_b3c_yaw` | B3 `model_500` | B3d / B3e / B3g docstrings | `model_50/100/149`; `model_100` full sweep 82/93 (reported) |
| B3d | `398cd2d` | — | B3c `model_100` | B3e docstring | `model_50–149` (reported) |
| B3e | `001b35b` | — | B3c `model_100` | B3g docstring ("let straight speed slide") | flat dash (reported) |
| B3f | — | — | — | no commit exists | — |
| B3g | `ba902fc` | — | B3c `model_100` | none found (branch tip) | none found |
| Weight-merge tool | `59455f0` | — | — | no `merge.yaml` found anywhere in the workspace | none |

**Order of runs.** Taken from run IDs where recorded. Otherwise inferred from the parent named in the next stage's docstring, which proves that the parent existed before that stage was written. Commit order differs from run order in places:
- A8c and A9 are committed together (`77a7337`, 26 Nov 04:53), but A9's results were already cited by A10 (`5dd0594`, 16:26 the same day).
- B3b (`a10c9cb`) was committed after B3 but warm-starts from A10, not B3.

**Later work on other branches using A10** (lineage only; not part of this branch):
- A10-seeded MoE-CTS distillation, on-policy BC from A10's 50-frame history (another branch, 27 Nov): `model_2500` 74/93, 5.48 m/s held, 1 fall; fine-tune FT2 78/93, 5.47 held (team worklog `docs/worklog_2026-11-26_to_28.md` §5.2).
- A10-anchor stage P (`rith-a10` worktree at `5dd0594` plus local changes, `CHANGES.md` §57): run `a10anchor_p1/phase2/2026-11-28_15-09-54`, 600 iterations, checkpoints saved. **No evaluation located.**
- Run `split_vpies_kick/phase2/2026-11-29_20-55-58_kick_v1`, on the server, dated after the branch tip. Its code is not in `1dca70b`, so it is excluded.

## C. Artifacts

| Artifact | Location | Hash (md5) |
| --- | --- | --- |
| A10 `model_200_jit.pt` | `logs/teammates/split_arch_2/a10_200/a10_200/` (PC) and `~/teachers/a10_200/` (team server) | `6c69b31a945af4f2c9a9bac036a24d43` (identical copies) |
| A10 `model_200.pt` | same | `2d3a762bc258cee9a7ad7094b2ebc078` |
| A10 configs | `params/agent.yaml`, `env.yaml`, `deploy.yaml` (vx cap 5.8), `deploy_vx6.5.yaml` (vx cap 6.5) | — |
| Unlabelled 50-frame split-VPIES `model_500` | `logs/teammates/umang23/model_500.pt` | `de7761297386a444e9936b8ff889a123`. Same architecture as A10 (576,871 floating values); relative L2 weight distance to A10 is 0.154. **Not identifiable as A8b `model_500`** from the evidence available |
| Team sweep of A10 | `analysis/scenario_sweep_dhav1w/split_arch_2/a10_200/` and `a10_200_vx6.5/` (`cases.tsv`, per-case `metrics.json`, written 26 Nov 20:57 / 21:15) | — |
| P-J re-evaluation of A10 | `analysis/report_eval/a10/a10.json`, `run.sh` | — |
| Training logs, TensorBoard, run folders A–B3g | **not available**: trained on a Slurm cluster (`scripts/slurm/train.sbatch`); the progress note lists them under the trainer's server home | — |

**A10 training settings** (from its `agent.yaml` and `env.yaml`):
- `SplitVpiesActor` with `history_long` 50 and `history_short` 5, mirror on (bias 0), `split_cap` 32 rad/s, wheel target soft limit 40 / 42 rad/s, wheels unlocked.
- `SplitVpiesPPO` (no CaT): learning rate 1e-3, entropy 0.002, initial std 0.5.
- Episodes 8 s; `band_settle_s` 2.5; `v_ceiling` 7.0; `demote_err` 0.12; `max_turn_accel` 3.0 m/s²; `min_cap_by_column` set.
- Leg actuators linear DC motor (velocity limits 19.03 / 9.52 rad/s, effort 40 / 80 N·m), delay 1–4 physics steps.

## D. Verification of the reported A10 sweep

The pass rule is the team sweep's: the run completed (distance or duration reached), did not fall, and had no self-collision. Recomputed from `cases.tsv` and every case's `metrics.json`. Sweep settings, from the recorded args: `--leg-curve linear`, observation noise 0, encoder bias 0, heading hold off, latency 0 except in latency cases, one seed per case (three on some).

**a10_200** (cap 5.8, native deploy.yaml):

| Group | Pass | Failing cases (end reason) |
| --- | --- | --- |
| A | 4/4 | — |
| B | 11/11 | — |
| C | 4/7 | m10_y+7_s0 (stuck); m10_y-7_s0 (stuck); m10_corner_s0 (stuck) |
| D | 23/23 | — |
| E | 7/18 | uneven_8cm_s2 (distance, self-coll.); bars_10cm_s0 (stuck, self-coll.); bars_10cm_s1 (stuck, self-coll.); bars_10cm_s2 (stuck, self-coll.); blocks_10cm_s0 (distance, self-coll.); step_10cm_s0 (fell, fell, self-coll.); step_10cm_s1 (fell, fell, self-coll.); step_10cm_s2 (fell, fell, self-coll.); mixed_s0 (fell, fell); mixed_s1 (distance, self-coll.); mixed_s2 (distance, self-coll.) |
| F | 10/10 | — |
| G | 10/11 | latency_30ms_s0 (distance, self-coll.) |
| H | 0/9 | stack_flat_s0 (stuck); stack_flat_s1 (stuck); stack_flat_s2 (stuck, self-coll.); stack_uneven_s0 (stuck); stack_uneven_s1 (stuck); stack_uneven_s2 (stuck); stack_bars_s0 (fell, fell, self-coll.); stack_bars_s1 (fell, fell, self-coll.); stack_bars_s2 (fell, fell, self-coll.) |

**a10_200_vx6.5** (cap 6.5, override deploy_vx6.5.yaml):

| Group | Pass | Failing cases (end reason) |
| --- | --- | --- |
| A | 4/4 | — |
| B | 11/11 | — |
| C | 4/7 | m10_y+7_s0 (stuck); m10_y-7_s0 (stuck); m10_corner_s0 (stuck) |
| D | 23/23 | — |
| E | 8/18 | uneven_8cm_s2 (fell, fell); bars_10cm_s0 (distance, self-coll.); bars_10cm_s1 (distance, self-coll.); bars_10cm_s2 (distance, self-coll.); blocks_10cm_s1 (fell, fell); blocks_10cm_s2 (distance, self-coll.); step_10cm_s0 (distance, self-coll.); step_10cm_s1 (distance, self-coll.); step_10cm_s2 (distance, self-coll.); mixed_s1 (distance, self-coll.) |
| F | 10/10 | — |
| G | 9/11 | latency_20ms_s0 (distance, self-coll.); latency_30ms_s0 (distance, self-coll.) |
| H | 0/9 | stack_flat_s0 (stuck, self-coll.); stack_flat_s1 (stuck, self-coll.); stack_flat_s2 (stuck, self-coll.); stack_uneven_s0 (stuck, self-coll.); stack_uneven_s1 (stuck, self-coll.); stack_uneven_s2 (stuck, self-coll.); stack_bars_s0 (fell, fell, self-coll.); stack_bars_s1 (fell, fell, self-coll.); stack_bars_s2 (fell, fell, self-coll.) |

Totals: cap 5.8 = 69/93, 7 falls, 15 self-collision runs, 3 body-contact runs, 19 not completed (12 stuck). Cap 6.5 = 69/93, 5 falls, 19 self-collision runs, 5 body-contact runs, 14 not completed (9 stuck). Flat dash: cap 5.8 held 6.080 m/s, peak 6.225, 100 m 17.382 s; cap 6.5 held 6.200, peak 6.341, 100 m 17.204 s. All reported figures match.

**Discrepancy.** The notes state that A10 "fails latency 20/30 ms". At cap 5.8 only `latency_30ms` fails (self-collision); `latency_20ms` fails only at cap 6.5.

## E. P-J re-evaluation of A10 (verified command, this audit)

Evaluator: the team's `scripts/eval_scenario_dhav1w.py`, server copy, not under version control: md5 `49914adb56519e2ecf71231e9a2fefb9`, `_actuator.py` md5 `ac9223e9a82db5474f0538abf8a4d1c8`.

```bash
python scripts/eval_scenario_dhav1w.py --policy <a10>/model_200_jit.pt \
  --deploy-cfg <a10>/params/deploy.yaml            # cap 5.8; deploy_vx6.5.yaml for cap 6.5
  <law> --heading-hold off --no-plot --no-timeseries --obs-noise 1 --encoder-bias 0.015 --seed <0|1|2> \
  <case> --out <dir>
# law: --leg-curve linear | --leg-curve measured --leg-brake plateau | --leg-curve measured --leg-brake mirror
# case: dash = --cmd-vel <cap> 0 0 --distance 100 ; stop50 = --cmd-schedule 0:5.0,0,0 8:0,0,0 --duration 12 ;
#       uneven10 = --cmd-vel 6.5 0 0 --distance 100 --terrain uneven --terrain-height 0.10 ; steady60 = --cmd-vel 6.0 0 0 --duration 12
```

"Knee ratio" is the evaluator's `leg_speed_peak_frac`: peak leg joint speed ÷ that joint's zero-torque speed under the law in use. That is 9.52 rad/s for the knee under the linear law and 12.15 rad/s under the measured curve.

| Run (law_cap_case_seed) | End | 100 m (s) | Held (m/s) | Peak (m/s) | Fell | Self-coll. | Body contact | Min joint margin (rad) | Knee ratio | Steady CoT |
|---|---|---|---|---|---|---|---|---|---|---|
| lin_c58_dash_s0 | distance | 17.36 | 6.08 | 6.24 | False | False | False | -0.053 | 1.16 | 0.66 |
| lin_c58_dash_s1 | distance | 17.50 | 6.08 | 6.24 | False | False | False | -0.054 | 1.15 | 0.66 |
| lin_c58_dash_s2 | distance | 17.42 | 6.08 | 6.23 | False | False | False | -0.036 | 1.15 | 0.66 |
| lin_c65_dash_s0 | distance | 17.20 | 6.19 | 6.34 | False | False | False | -0.038 | 1.17 | 0.67 |
| lin_c65_dash_s1 | distance | 17.25 | 6.17 | 6.32 | False | False | False | -0.047 | 1.17 | 0.68 |
| lin_c65_dash_s2 | distance | 17.18 | 6.19 | 6.36 | False | False | False | -0.038 | 1.16 | 0.67 |
| lin_c65_steady60_s0 | duration | – | 6.07 | 6.24 | False | False | False | -0.049 | 1.16 | 0.67 |
| lin_c65_stop50_s0 | duration | – | 5.26 | 5.38 | False | False | False | -0.049 | 1.03 | 0.64 |
| lin_c65_uneven10_s0 | distance | 21.52 | 6.17 | 6.32 | False | False | True | -0.072 | 1.19 | 0.72 |
| meas_flip_c58_dash_s0 | distance | 17.12 | 6.22 | 6.38 | False | False | False | -0.112 | 1.42 | 0.75 |
| meas_flip_c58_dash_s1 | distance | 17.12 | 6.25 | 6.40 | False | False | False | -0.116 | 1.36 | 0.76 |
| meas_flip_c58_dash_s2 | distance | 17.08 | 6.25 | 6.40 | False | False | False | -0.114 | 1.37 | 0.76 |
| meas_flip_c65_dash_s0 | distance | 16.95 | 6.31 | 6.45 | False | False | False | -0.116 | 1.37 | 0.75 |
| meas_flip_c65_dash_s1 | distance | 16.90 | 6.34 | 6.47 | False | False | False | -0.114 | 1.43 | 0.76 |
| meas_flip_c65_dash_s2 | distance | 16.90 | 6.32 | 6.45 | False | False | False | -0.115 | 1.41 | 0.75 |
| meas_flip_c65_steady60_s0 | duration | – | 6.24 | 6.38 | False | False | False | -0.111 | 1.40 | 0.76 |
| meas_flip_c65_stop50_s0 | duration | – | 5.40 | 5.52 | False | False | False | -0.063 | 1.00 | 0.71 |
| meas_flip_c65_uneven10_s0 | distance | 19.84 | 6.33 | 6.48 | False | False | False | -0.139 | 1.77 | 0.79 |
| meas_full_c58_dash_s0 | distance | 17.26 | 6.14 | 6.30 | False | False | False | -0.072 | 1.23 | 0.76 |
| meas_full_c58_dash_s1 | distance | 17.25 | 6.16 | 6.30 | False | False | False | -0.082 | 1.22 | 0.77 |
| meas_full_c58_dash_s2 | distance | 17.27 | 6.14 | 6.28 | False | False | False | -0.090 | 1.22 | 0.76 |
| meas_full_c65_dash_s0 | distance | 17.10 | 6.24 | 6.36 | False | False | False | -0.102 | 1.25 | 0.76 |
| meas_full_c65_dash_s1 | distance | 17.03 | 6.28 | 6.41 | False | False | False | -0.094 | 1.25 | 0.77 |
| meas_full_c65_dash_s2 | distance | 17.04 | 6.27 | 6.41 | False | False | False | -0.092 | 1.25 | 0.76 |
| meas_full_c65_steady60_s0 | duration | – | 6.18 | 6.34 | False | False | False | -0.083 | 1.23 | 0.76 |
| meas_full_c65_stop50_s0 | duration | – | 5.39 | 5.51 | False | False | False | -0.063 | 0.99 | 0.71 |
| meas_full_c65_uneven10_s0 | distance | 19.57 | 6.27 | 6.40 | False | False | False | -0.129 | 1.38 | 0.82 |

Mean ± sample SD of the 100 m times over seeds 0–2 (Python `statistics`):

| Law | Cap 5.8 | Cap 6.5 |
| --- | --- | --- |
| linear | 17.42 ± 0.07 | 17.21 ± 0.04 |
| measured, full braking | 17.26 ± 0.01 | 17.06 ± 0.04 |
| measured, flipped braking | 17.11 ± 0.02 | 16.92 ± 0.03 |

## F. Training commands (recorded, not re-run)

The branch's Slurm launcher (`scripts/slurm/train.sbatch` @ `1dca70b`) passes every argument to `scripts/mjlab/train.py`. For A10, from the stage docstring and the package's `agent.yaml`:

```bash
sbatch --job-name=a10 scripts/slurm/train.sbatch \
  --task xTerra-Mjlab-Velocity-HighSpeedSplitVpiesSprint-Dhav1w-Phase2 \
  --experiment_name mjlab/dhav1w_split_vpies_sprint --run_name a10_sprint \
  --warm_start <A8b run 2026-11-25_17-25-33_a8b_settle>/model_500.pt --max_iterations 600 --logger tensorboard
# full scenario sweep of a checkpoint (CPU):
sbatch scripts/slurm/sweep.sbatch '<run>/model_200_jit.pt' analysis/scenario_sweep_dhav1w/<tag> [deploy.yaml]
```

The exact command lines of the original runs were not recovered; the run logs are on the inaccessible cluster. Environment used for the P-J re-evaluation: Python 3.12.16, torch 2.14.1+cu130, MuJoCo 3.10.0, mjlab 1.5.3, rsl-rl-lib 5.4.0.

## G. Paper verification

| Reference in code / notes | Verified record | Where it is used on this branch | First appearance |
| --- | --- | --- | --- |
| Ma et al., RA-L 2026 (VPIES) | "VPIES: Variational Privileged Information Encoder as Scaffold for Legged Locomotion Learning", RA-L 11(4):5119–5126, doi:10.1109/LRA.2026.3666686 | Actor encoders (inherited) | `main` `0fff851` |
| Zhou, Liu & Wang, IROS 2025 | doi:10.1109/IROS60139.2025.11247698 | Velocity estimators (inherited) | `main` `4939e99` |
| Yang et al., arXiv 2601.10723 | IROS 2025, doi:10.1109/IROS60139.2025.11246912 | Wheel feed-forward (inherited) | `deva` `8b7da45` |
| Chane-Sane et al., IROS 2024 | "CaT: Constraints as Terminations for Legged Locomotion RL", arXiv:2403.18765, doi:10.1109/IROS58592.2024.10802334 | `rl/split_vpies_cat_ppo.py`; stages A, A2, A3, A5 | `a8ae2cf` |
| arXiv 2312.17507 | Y.-H. Shin, T.-G. Song, G. Ji, H.-W. Park, "Actuator-Constrained Reinforcement Learning for High-Speed Quadrupedal Locomotion", 2023 (journal version in IEEE RA Magazine, 2025) | `motor_operating_region` penalty (A8) | `e24e250` |
| "Jin et al., arXiv 2609.13290, 2026" | "Breaking speed scaling in quadrupedal robots via Huygens' coupled-pendulum dynamics", arXiv:2609.13290. Title verified; the full author list could not be confirmed (code under a GitHub account named WoodenJin) | Negative-power framing in stage A's `leg_negative_power` | `a8ae2cf` |
| Rame et al., NeurIPS 2023 | A. Ramé et al., "Rewarded soups: …", NeurIPS 2023, arXiv:2306.04488 | `scripts/merge_policies_dhav1w.py` | `59455f0` |
| AER, ICRA 2025 | B. Liang et al., arXiv:2403.20001 | Energy bonus (inherited) | `main` `5c89af2` |

## H. Missing evidence and its effect

| Gap | Effect |
| --- | --- |
| Training logs, TensorBoard and checkpoints for A–B3g (Slurm cluster, not accessible) | Every training-curve number and every per-stage evaluation except A10 is reported, not verified. Seeds, evaluator versions and settings behind those numbers are mostly unknown |
| Raw output of the branch sweep behind B3c's 82/93 | Cannot be checked or compared; protocol differs (heading hold line, payloads up to 25 kg) |
| No run evidence for A8c, A11, B3b, B3g; A8 never evaluated | Implemented ideas without observed outcomes |
| P2 baseline checkpoint not available | The 22.1 s → 17.38 s comparison rests on a reported baseline value |
| A10 not timed on the Pi | A same-architecture checkpoint was (13.7 ms mean); A10's timing is inferred |
| No hardware tests; hidden evaluation unknown | No claim about the real 100 m dash |
| Single seed per sweep case | No variability on pass counts; dash variability only from the P-J re-run (3 seeds) |
