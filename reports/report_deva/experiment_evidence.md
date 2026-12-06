# Experiment evidence appendix

Companion to `competition_report.md`. It records what was audited, where each number comes from, and what is missing. Audit dates: 29–30 Nov 2026.

## A. Audit method and repository state

- **Repository and checkout.** Local clone of the team fork. The checkout stayed on `rith-run` (HEAD `0dffd1415629a7565bb3e967792c785c3dd0e40a`) and its uncommitted edits were left untouched. Branches were read through `git show`, `git log` and `git diff` against `origin/*` refs; no branch was checked out.
- **Fetch.** A fresh `git fetch` failed (no GitHub credentials in this shell). The refs below are the local `origin/*` refs as of their last fetch, 28 Nov 2026 18:15 IST per the reflog.
- **Run artifacts.** TensorBoard logs, checkpoints, `params/*.yaml` and launch logs of the `shravan-*` runs were read on the team's training server, in the worktrees `shravan-hsl` (on `shravan-split-arch`) and `shravan-hsl-new` (on `shravan-split-arch-new`). Paths below are given relative to the worktree root.
- **New measurements.** All results labelled *recomputed* were produced for this report on 29–30 Nov with the commands in Section F. Nothing else was re-run.

## B. Git refs, SHAs and ancestry

| Branch | Ref | Tip SHA | Tip date (IST) | Commits ahead of `main` (`21d2684`) | New over previous branch | Lines (new only) |
| --- | --- | --- | --- | --- | --- | --- |
| deva | `refs/remotes/origin/deva` | `904fcfa3aa120990d11c19817dd86c330fdc1f90` | 2026-11-16 04:54 | 42 | 42 commits, 30 files | +5,171 / −134 |
| deva-split-arch | `refs/remotes/origin/deva-split-arch` | `2fddbd577553591be194031af761d2fe4d721bd9` | 2026-11-23 14:43 | 63 | 21 commits, 31 files | +6,951 / −46 |
| shravan-split-arch | `refs/remotes/origin/shravan-split-arch` | `edda53bc76c87b3f0d8b80105968425ec10dafb1` | 2026-11-26 03:50 | 82 | 19 commits, 27 files | +2,153 / −631 |
| shravan-split-arch-new | `refs/remotes/origin/shravan-split-arch-new` | `4e037a4ec31533058609bfb399a23f97cb6139ed` | 2026-11-28 16:37 | 90 | 8 commits, 14 files | +1,159 / −474 |
| (base) main | `refs/remotes/origin/main` | `21d26840c5eeb72a4f2ad6f7b85f23cc9eadacd9` | 2026-11-06 05:03 | — | — | — |

- **Ancestry.** Each branch is a strict ancestor of the next (`git merge-base --is-ancestor`), all with merge base `21d2684`. There are no merge commits, and every commit is authored by Shravan Deva. Shared work is therefore counted once, in the branch that first contains it; the "new" columns above are `prev..next`.
- **Inherited from `main`.**

  | Commit | Date | Author | Change |
  | --- | --- | --- | --- |
  | `7f3f6fb` | 1 Nov | Shravan Deva | xTerra starter code |
  | `0fff851` | 5 Nov | Umang Goyal | VPIES actor, PR #5 |
  | `4939e99` | 5 Nov | Soumil Mittal | Velocity estimator, PR #6 |
  | `5c89af2` | 6 Nov | Shravan Deva | Soumil's env changes, PR #7 |
  | `ff76dc5` | 6 Nov | Umang Goyal | Box-blocks terrain, PR #8 |
  | `21d2684` | 6 Nov | Shravan Deva | Observation guard, PR #9 |

- **History rewrites** (evidence that later revisions removed history):
  - `deva-split-arch`: commit `914c70f64c3095a9ec6c29117809195d701bcb1b` (18 Nov 18:31, "tweak phase 2 for split vpies") sits on top of `ac6bf72` but is on no branch now. The branch continues instead with `a78f316` (19 Nov, same subject; `git cherry` shows the patches differ). The team's notes of 18 Nov (`docs/doc.md` §59.8 on `rith-run`) cite `914c70f` as the branch tip.
  - `shravan-split-arch-new`: the reflog records a forced update from `d9e8b36` to `4e037a4`. `log.md` lists the removed commits as `1229b5c`, `5892e22`, `c360ef7`, `d9e8b36`, `a9cb097`, `d758526`, `d8e6fa9`, `8e0bf28` and `190713f`. The first four are still in the local object store (27 Nov 01:38–01:48); the other five are not, and are known only from `log.md`.

## C. Run ledger (training runs on disk)

TensorBoard tags:
- Cap: `Curriculum/speed_terrain_levels/cap/flat`, and the `cap/uneven` equivalent.
- Relative tracking error on flat terrain: `.../rel_err/flat`.
- Terminations: `Episode_Termination/<term>`. mjlab logs this as the count of environments ended by that term per reset call, averaged by the runner. It is a raw count out of 4096 environments, **not** a per-episode rate, and is comparable only within a run.

Extracted by `/tmp/xtr.py` (server; reproduced in Section F) into `analysis/report_eval/split_vpies_runs.json`.

| Branch (cluster worktree) | Run | Last iteration | Warm start | Flat cap first / peak (it) / last (m/s) | Uneven cap last | rel_err flat, mean of last 100 logs | fell_over / self_collision, mean of last 100 logs |
|---|---|---|---|---|---|---|---|
| shravan-split-arch | `phase1/2026-11-23_22-34-19` | 5999 | scratch | 0.5 / 3.5 (2450) / 3.1 | 2.9 | 0.1557 | 0.07 / 0.5256 |
| shravan-split-arch | `phase2/2026-11-24_16-42-07` | 5886 | phase1/2026-11-23_22-34-19 model_3000 (log.md, `755b058`) | 0.5 / 3.1 (1661) / 2.9 | 2.6 | 0.1417 | 0.0583 / 0.4188 |
| shravan-split-arch | `phase2/2026-11-24_23-40-10` | 2146 | phase1/2026-11-23_22-34-19 model_3000 (log.md, `3947710`) | 0.5 / 3.3 (1475) / 3.0 | 2.8 | 0.1602 | 0.1271 / 0.5138 |
| shravan-split-arch | `phase2b/2026-11-25_14-37-27` | 1499 | phase2/2026-11-24_23-40-10 model_1600 (log.md, `8190318`) | 3.2 / 3.5 (525) / 3.1 | 2.9 | 0.1452 | 0.1133 / 0.4025 |
| shravan-split-arch | `phase3/2026-11-25_21-56-54` | 1499 | phase2b/2026-11-25_14-37-27 model_1000 (log.md, `23809b3`) | 3.3 / 3.3 (0) / 3.1 | 2.9 | 0.1623 | 0.0521 / 0.5088 |
| shravan-split-arch-new | `phase1/2026-11-26_04-59-15` | 5999 | scratch | 0.5 / 3.4 (2263) / 3.1 | 2.9 | 0.1574 | 0.0896 / 0.5092 |
| shravan-split-arch-new | `phase2/2026-11-26_16-45-42` | 1999 | phase1/2026-11-26_04-59-15/model_5999.pt | 3.1 / 3.4 (1707) / 2.9 | 2.8 | 0.1707 | 0.0608 / 0.5413 |
| shravan-split-arch-new | `phase3/2026-11-27_17-52-23` | 1999 | phase2/2026-11-26_16-45-42/model_1700.pt | 0.5 / 5.4 (1245) / 5.1 | 4.5 | 0.1611 | 0.0663 / 0.4764 |
| shravan-split-arch-new | `phase3/2026-11-27_20-02-51` | 2919 | resume of 2026-11-27_17-52-23 (log shows iteration 1700 onward) | 5.4 / 5.4 (1700) / 4.9 | 4.4 | 0.1607 | 0.0658 / 0.4821 |
| shravan-split-arch-new | `phase3/2026-11-27_22-01-34` | 717 | phase3/2026-11-27_20-02-51/model_1800.pt | 5.4 / 6.1 (131) / 5.2 | 4.9 | 0.1704 | 0.043 / 0.4764 |
| shravan-split-arch-new | `phase3/2026-11-27_23-01-57` | 2999 | phase3/2026-11-27_22-01-34/model_200.pt | 6.1 / 6.1 (0) / 2.7 | 2.7 | 0.166 | 0.0367 / 0.1513 |
| shravan-split-arch-new | `phase3/2026-11-28_04-11-48` | 3999 | phase2/2026-11-26_16-45-42/model_1700.pt | 0.5 / 6.5 (1253) / 3.2 | 3.0 | 0.1632 | 0.0242 / 0.245 |

All runs used `scripts/mjlab/train.py --experiment_name mjlab/dhav1w_split_vpies --num_envs 4096 --num_mini_batches 4 --logger tensorboard` with the task named in Section F, on an NVIDIA RTX A6000 (shown by `nvidia-smi` in the launch logs).

**Runs not on disk** (known only from notes; checkpoints and logs unavailable):

| Branch | Run | Source of the reported result |
| --- | --- | --- |
| deva | Phase 2 runs 2026-11-11_15-24-31, 19-24-48, 22-17-06; Phase 3 runs 1–7 (IDs not recorded) | `xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase2_env_cfg_wff_vpies.py` and `phase3_env_cfg_wff_vpies.py` docstrings, `phase4_env_cfg_wff_vpies.py` (model_600 robustness table) @ `904fcfa` |
| deva-split-arch | `phase1/2026-11-17_03-52-53` (model_4500); `phase2/2026-11-17_22-12-58`; `phase2/2026-11-18_13-34-29` (model_1500) | `docs/split_vpies_architecture.md` §5–7 @ `2fddbd5`; trained on a contributor's machine (`~/Desktop/deva-split-arch/...` in §9) |
| deva-split-arch | run 2026-11-23_00-54-10 (`326ab8b`) | `log.md` @ `4e037a4`, entry `d8e6fa9` |
| shravan-split-arch-new | `phase3/2026-11-27_03-10-04` (raw vx, to it 6899); `phase3a/2026-11-27_17-01-35` (to it 2383) | Launch logs `train_logs/2026-11-27_03-09.out` and `2026-11-27_17-01.out` exist; run folders deleted. Results only in `log.md` (entries `a9cb097`, `d758526`) |

**Run-to-commit mapping.** For the surviving 27 Nov runs this is *inferred*. The commits were removed, so the mapping rests on `log.md`'s iteration counts and warm-start checkpoints:
- the v_wheels run (`d758526`) "held 4.9–5.2 to iteration 2919" matches `2026-11-27_20-02-51`, whose last iteration is 2918;
- the settle-2.5 s run (`d8e6fa9`) warm-starts from `model_1800`, matching `2026-11-27_22-01-34`;
- the wheel-std run (`8e0bf28`) warm-starts from `model_200`, matching `2026-11-27_23-01-57`.

For the restart run `2026-11-28_04-11-48` the mapping is *verified*:
- the worktree HEAD was `b7efd9c` with only untracked files;
- its `params/env.yaml` contains `atcap_hold: true` and `band_settle_accel: 1.4`, which `b7efd9c` introduced;
- `params/agent.yaml` has `split_cap: 32.0`, `wheel_target_knee: 40.0` and `wheel_target_max: 45.0`.

## D. Best checkpoint: provenance

| Field | Value |
| --- | --- |
| Checkpoint | `shravan-hsl-new/logs/him_rsl_rl/mjlab/dhav1w/split_vpies/phase3/2026-11-28_04-11-48/model_1300.pt`, md5 `5819f9ea87a43a60cc4a03638e3268ea` |
| Export | `model_1300_jit.pt`, md5 `c16fe39dc164f06c2dd0242768af1121` |
| Config | `params/agent.yaml`, `params/env.yaml`, `params/deploy.yaml` in the same folder (history 20 frames, `num_one_step_obs` 60) |
| Code | `shravan-split-arch-new` @ `b7efd9c4` (task `xTerra-Mjlab-Velocity-HighSpeedSplitVpies-Dhav1w-Phase3`) |
| Warm start | `phase2/2026-11-26_16-45-42/model_1700.pt` ← `phase1/2026-11-26_04-59-15/model_5999.pt` (launch logs `train_logs/2026-11-28_04-11.out`, `2026-11-26_16-45.out`) |

## E. Metric sources (every headline number)

| Claim in the report | Value | Type | Source |
| --- | --- | --- | --- |
| 100 m dash of the best checkpoint | 20.41 ± 0.13 s (seeds 0/1/2: 20.49, 20.48, 20.26 s) | recomputed | `analysis/report_eval/n3r.json` keys `N3r_1300_dash65_s{0,1,2}.dash_time_s`; mean and sample SD computed with Python `statistics` |
| Uneven 10 cm dash | 24.4 s, n = 1 | recomputed | `n3r.json` `N3r_1300_uneven10_s0` |
| Knee ratio 1.33; margin −0.121 rad | — | recomputed | `n3r.json`, `leg_speed_peak_frac` and `joint_margin_min_rad` (max / min over the 5 runs) |
| 22.29 → 20.41 s (−1.88 s, −8.5% of 22.29) | — | recomputed | `n3r.json` iteration 1000 vs 1300 |
| it 1200 steady held 5.20 m/s, CoT 0.61 | n = 1 | recomputed | `analysis/report_eval/summary.json` `N3r_1200.steady65_s0` |
| Stage-2 caps 5.4 / 6.1 / 6.1 / 6.5 m/s and slides | — | recomputed from logs | `analysis/report_eval/caps.json`; Figure 2 |
| Rolling limit 3.07 m/s | — | reported | `phase1_env_cfg_wff_vpies.py` docstring @ `904fcfa` |
| `deva` Phase 3: 4.58, 4.86, 5.03, ~4.77 m/s | — | reported | `phase3_env_cfg_wff_vpies.py` docstring @ `904fcfa` |
| model_600 ~4.86 m/s; payload falls | — | reported | `phase4_env_cfg_wff_vpies.py` docstring @ `904fcfa` |
| model_4500 2.9–3.4 m/s; model_1500 4.96 m/s; speed decomposition | — | reported | `docs/split_vpies_architecture.md` §5–7 @ `2fddbd5` |
| Landing −0.1 speed loss (2.14–2.81 vs 2.94) | — | reported | `log.md` entry `3947710` @ `4e037a4` |
| Rear knee at 92–96% of zero-torque speed | — | reported | `log.md` entry `23809b3` |
| Lateral drift +2.9/−2.6° vs +4.5/−6.5° | — | reported | `log.md` entry `e49af29` |
| Pi 4B: 13.21 ms mean, 14.34 ms max (paced) | — | reported | `docs/doc.md` §69 on `rith-run` @ `0dffd14`, row "Deva split-VPIES 1700" |
| `log.md` estimate 5–7 ms on the Pi | — | reported | `log.md` entry `62d29fe` |
| Submitted policy Robust3 model_1000; leaderboard 7.66 m/s at 7.5 limit | — | reported | `rith-run` commit `412d884`; `docs/judge_discord.md` (leaderboard of 21 Nov) |
| Competition weights and constraints | — | primary | `xTerra Robotics.pdf` (repository root) |
| Judge's motor-law ruling (29 Nov) | — | reported | `docs/judge_discord.md`, section "Final ruling on the motor law" (`rith-run` working tree) |

**Conflicts and how they are resolved.**
1. *Pi latency.* `log.md` (`62d29fe`) estimated 5–7 ms on a Pi 4B from a laptop low-power core. A later on-device measurement of a 20-frame split-VPIES export gave 13.2 ms mean. The report uses the measurement. Note that the measured file (`logs/teammates/deva3/model_1700_jit.pt`, md5 `f0fdf8f3…`) does not hash-match the server's Phase 2 `model_1700_jit.pt` (md5 `ff43cc6e…`). It is the same architecture and input size (1200 = 20 × 60), but we cannot confirm it is the same export.
2. *v_wheels run, model_1800.* `log.md` calls it "healthy in clean MuJoCo (4.08 / 5.12 m/s at 4 / 5, no falls)". Under P-J it holds 5.34 m/s at a 5 m/s command but falls in every 6.5 m/s dash. These are different protocols (noise-free versus noise and bias, and 4–5 m/s versus 6.5 m/s commands), so both can be true. The report states the P-J result.
3. *Branch summaries in `docs/doc.md` §59.8* cite `deva-split-arch` @ `914c70f`, which is now orphaned (Section B). The numbers quoted there (model_1500 4.96 m/s) match `docs/split_vpies_architecture.md` at the current tip.

## F. Commands

**Evaluation, verified** (executed for this report). The evaluator files on the server were not under version control:
- `eval_scenario_dhav1w.py` md5 `49914adb56519e2ecf71231e9a2fefb9`;
- `_actuator.py` md5 `ac9223e9a82db5474f0538abf8a4d1c8`. This is identical to the uncommitted `scripts/_actuator.py` in the `rith-run` working tree.

```bash
# per checkpoint P and case (from analysis/report_eval/run.sh and run2.sh)
python scripts/eval_scenario_dhav1w.py --policy $P/model_<it>_jit.pt --deploy-cfg $P/params/deploy.yaml \
  --leg-curve measured --leg-brake mirror --heading-hold off --no-plot --no-timeseries \
  --obs-noise 1 --encoder-bias 0.015 --seed <s> --name <tag> <case args> --out <dir>
# case args
#   steady50 : --cmd-vel 5.0 0 0 --duration 12
#   steady65 : --cmd-vel 6.5 0 0 --duration 12
#   dash65   : --cmd-vel 6.5 0 0 --distance 100            (seeds 0, 1, 2)
#   stop50   : --cmd-schedule 0:5.0,0,0 8:0,0,0 --duration 12
#   uneven10 : --cmd-vel 6.5 0 0 --distance 100 --terrain uneven --terrain-height 0.10
```

**Training, recorded but untested by the auditor.** Taken from the server launch scripts `train_phase{1,2,2b,3}.sh`; the launch logs show they ran:

```bash
python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeedSplitVpies-Dhav1w-Phase1 \
  --experiment_name mjlab/dhav1w_split_vpies --num_envs 4096 --num_mini_batches 4 --max_iterations 6000 --logger tensorboard
python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeedSplitVpies-Dhav1w-Phase2 \
  --experiment_name mjlab/dhav1w_split_vpies --num_envs 4096 --num_mini_batches 4 --max_iterations 2000 --logger tensorboard \
  --warm_start logs/him_rsl_rl/mjlab/dhav1w/split_vpies/phase1/2026-11-26_04-59-15/model_5999.pt
python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeedSplitVpies-Dhav1w-Phase3 \
  --experiment_name mjlab/dhav1w_split_vpies --num_envs 4096 --num_mini_batches 4 --max_iterations 4000 --logger tensorboard \
  --warm_start logs/him_rsl_rl/mjlab/dhav1w/split_vpies/phase2/2026-11-26_16-45-42/model_1700.pt
```

The `--warm_start` paths come from the launch logs. `train_phase3.sh` on disk sets `--max_iterations 6000`, while the restart's launch log shows 4000; the log is authoritative. `docs/split_vpies_architecture.md` §9 records the `deva-split-arch` commands; they were not run by the auditor.

**Dependencies** (server environment `dhav`): Python 3.12.16, torch 2.14.1+cu130, MuJoCo 3.10.0, mujoco-warp 3.10.0.3, mjlab 1.5.3, rsl-rl-lib 5.4.0, TensorBoard 2.21.0.

## G. Full recomputed results (protocol P-J)

Tags:
- **O*** (`shravan-split-arch`, `shravan-hsl`): O1 = `phase1/2026-11-23_22-34-19` it 3000, O2 = `phase2/2026-11-24_23-40-10` it 1600, O2b = `phase2b/2026-11-25_14-37-27` it 1000, O3 = `phase3/2026-11-25_21-56-54` it 1499.
- **N*** (`shravan-split-arch-new`, `shravan-hsl-new`): N1 = `phase1/2026-11-26_04-59-15` it 5999, N2 = `phase2/2026-11-26_16-45-42` it 1700, N3a = `phase3/2026-11-27_17-52-23` it 1800 (v_wheels run), N3s = `phase3/2026-11-27_22-01-34` it 200 (settle 2.5 s), N3r = `phase3/2026-11-28_04-11-48` (restart).

O1, O2, O2b, O3, N1 and N2 are stage-1 checkpoints trained with locked wheels up to about 3.5 m/s. P-J runs them with free wheels, so their speeds do not represent the stage-2 task. In P-J, `steady` and `stop` cases with the same seed share their first 8 s, so peaks and margins that occur before the stop are identical. Margins are the minimum over the whole run.

| Checkpoint | case | seed | end | 100 m time (s) | held vx (m/s) | peak (m/s) | fell | self-coll. | body contact | min joint margin (rad) | knee speed ratio | CoT steady |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| N1_5999 | dash65 | 0 | stuck | – | – | 0.17 | False | False | False | 0.069 | 0.32 | – |
| N1_5999 | dash65 | 1 | stuck | – | – | 0.13 | False | False | False | 0.029 | 0.50 | – |
| N1_5999 | dash65 | 2 | stuck | – | – | 0.15 | False | False | False | 0.010 | 0.54 | – |
| N1_5999 | steady50 | 0 | duration | – | 0.40 | 0.49 | False | False | False | -0.026 | 0.81 | 1.16 |
| N1_5999 | steady65 | 0 | duration | – | -0.00 | 0.17 | False | False | False | 0.069 | 0.32 | – |
| N1_5999 | stop50 | 0 | duration | – | – | 0.49 | False | False | False | -0.026 | 0.81 | – |
| N1_5999 | uneven10 | 0 | stuck | – | – | 0.17 | False | False | False | 0.069 | 0.32 | – |
| N2_1700 | dash65 | 0 | stuck | – | – | 0.13 | False | False | False | 0.073 | 0.54 | – |
| N2_1700 | dash65 | 1 | stuck | – | – | 0.21 | False | False | False | 0.074 | 0.76 | – |
| N2_1700 | dash65 | 2 | stuck | – | – | 0.12 | False | False | False | 0.104 | 0.35 | – |
| N2_1700 | steady50 | 0 | duration | – | 2.72 | 2.90 | False | False | False | -0.073 | 0.94 | 0.99 |
| N2_1700 | steady65 | 0 | duration | – | 0.01 | 0.13 | False | False | False | 0.073 | 0.54 | – |
| N2_1700 | stop50 | 0 | duration | – | – | 2.87 | False | False | False | -0.073 | 0.97 | – |
| N2_1700 | uneven10 | 0 | stuck | – | – | 0.13 | False | False | False | 0.073 | 0.54 | – |
| N3a_1800 | dash65 | 0 | fell | – | – | 5.07 | True | True | True | -0.121 | 1.65 | – |
| N3a_1800 | dash65 | 1 | fell | – | – | 5.08 | True | True | True | -0.153 | 1.85 | – |
| N3a_1800 | dash65 | 2 | fell | – | – | 5.09 | True | True | True | -0.158 | 1.87 | – |
| N3a_1800 | steady50 | 0 | duration | – | 5.34 | 5.46 | False | False | False | -0.106 | 1.32 | 0.69 |
| N3a_1800 | steady65 | 0 | fell | – | 4.86 | 5.07 | True | True | True | -0.121 | 1.65 | 0.79 |
| N3a_1800 | stop50 | 0 | duration | – | – | 5.46 | False | False | False | -0.106 | 1.32 | – |
| N3a_1800 | uneven10 | 0 | fell | – | – | 4.54 | True | True | True | -0.118 | 1.47 | – |
| N3r_1000 | dash65 | 0 | distance | 21.94 | – | 4.94 | False | False | False | -0.074 | 1.00 | – |
| N3r_1000 | dash65 | 1 | distance | 22.79 | – | 4.93 | False | False | False | -0.079 | 0.98 | – |
| N3r_1000 | dash65 | 2 | distance | 22.16 | – | 4.95 | False | False | False | -0.078 | 1.02 | – |
| N3r_1000 | stop50 | 0 | duration | – | – | 5.10 | False | False | False | -0.066 | 0.98 | – |
| N3r_1000 | uneven10 | 0 | distance | 23.63 | – | 4.94 | False | False | True | -0.119 | 1.31 | – |
| N3r_1100 | dash65 | 0 | distance | 21.34 | – | 5.11 | False | False | False | -0.085 | 1.01 | – |
| N3r_1100 | dash65 | 1 | distance | 21.53 | – | 5.11 | False | False | False | -0.088 | 1.04 | – |
| N3r_1100 | dash65 | 2 | distance | 21.27 | – | 5.12 | False | False | False | -0.089 | 1.01 | – |
| N3r_1100 | stop50 | 0 | duration | – | – | 5.21 | False | False | False | -0.056 | 0.99 | – |
| N3r_1100 | uneven10 | 0 | distance | 22.70 | – | 5.15 | False | False | True | -0.134 | 1.52 | – |
| N3r_1200 | dash65 | 0 | distance | 20.69 | – | 5.31 | False | False | False | -0.094 | 1.04 | – |
| N3r_1200 | dash65 | 1 | distance | 20.99 | – | 5.30 | False | False | False | -0.090 | 1.07 | – |
| N3r_1200 | dash65 | 2 | distance | 20.68 | – | 5.33 | False | False | False | -0.091 | 1.06 | – |
| N3r_1200 | steady50 | 0 | duration | – | 5.09 | 5.20 | False | False | False | -0.053 | 0.94 | 0.61 |
| N3r_1200 | steady65 | 0 | duration | – | 5.20 | 5.29 | False | False | False | -0.094 | 1.04 | 0.61 |
| N3r_1200 | stop50 | 0 | duration | – | – | 5.20 | False | False | False | -0.053 | 0.97 | – |
| N3r_1200 | uneven10 | 0 | distance | 25.19 | – | 5.31 | False | False | False | -0.115 | 1.27 | – |
| N3r_1300 | dash65 | 0 | distance | 20.49 | – | 5.51 | False | False | False | -0.094 | 1.07 | – |
| N3r_1300 | dash65 | 1 | distance | 20.47 | – | 5.50 | False | False | False | -0.096 | 1.09 | – |
| N3r_1300 | dash65 | 2 | distance | 20.26 | – | 5.54 | False | False | False | -0.096 | 1.15 | – |
| N3r_1300 | stop50 | 0 | duration | – | – | 5.23 | False | False | False | -0.081 | 0.99 | – |
| N3r_1300 | uneven10 | 0 | distance | 24.43 | – | 5.41 | False | False | False | -0.121 | 1.33 | – |
| N3r_1400 | dash65 | 0 | distance | 20.53 | – | 5.48 | False | False | False | -0.093 | 1.13 | – |
| N3r_1400 | dash65 | 1 | distance | 20.66 | – | 5.49 | False | False | False | -0.094 | 1.12 | – |
| N3r_1400 | dash65 | 2 | distance | 20.32 | – | 5.57 | False | False | False | -0.095 | 1.14 | – |
| N3r_1400 | stop50 | 0 | duration | – | – | 5.31 | False | False | False | -0.064 | 1.01 | – |
| N3r_1400 | uneven10 | 0 | distance | 23.08 | – | 5.46 | False | False | True | -0.119 | 1.73 | – |
| N3r_1500 | dash65 | 0 | distance | 20.57 | – | 5.40 | False | False | False | -0.064 | 0.99 | – |
| N3r_1500 | dash65 | 1 | distance | 20.93 | – | 5.39 | False | False | False | -0.093 | 1.09 | – |
| N3r_1500 | dash65 | 2 | distance | 20.57 | – | 5.42 | False | False | False | -0.092 | 1.05 | – |
| N3r_1500 | stop50 | 0 | duration | – | – | 5.31 | False | False | False | -0.065 | 1.00 | – |
| N3r_1500 | uneven10 | 0 | distance | 23.25 | – | 5.40 | False | False | True | -0.101 | 1.67 | – |
| N3r_3999 | dash65 | 0 | duration | – | – | 2.10 | False | False | False | 0.007 | 0.98 | – |
| N3r_3999 | dash65 | 1 | duration | – | – | 1.53 | False | False | False | 0.018 | 0.97 | – |
| N3r_3999 | dash65 | 2 | duration | – | – | 1.66 | False | False | False | -0.007 | 0.96 | – |
| N3r_3999 | steady50 | 0 | duration | – | -0.17 | 0.97 | False | False | False | -0.040 | 0.88 | 0.84 |
| N3r_3999 | steady65 | 0 | duration | – | 1.73 | 1.82 | False | False | False | 0.007 | 0.98 | 0.84 |
| N3r_3999 | stop50 | 0 | duration | – | – | 0.96 | False | False | False | -0.040 | 0.86 | – |
| N3r_3999 | uneven10 | 0 | duration | – | – | 2.12 | False | False | True | -0.094 | 1.03 | – |
| N3s_200 | dash65 | 0 | fell | – | – | 5.00 | True | True | True | -0.127 | 1.35 | – |
| N3s_200 | dash65 | 1 | fell | – | – | 5.20 | True | True | True | -0.136 | 1.41 | – |
| N3s_200 | dash65 | 2 | fell | – | – | 5.00 | True | True | True | -0.131 | 1.49 | – |
| N3s_200 | steady50 | 0 | fell | – | 5.19 | 5.33 | True | True | True | -0.121 | 1.42 | 0.77 |
| N3s_200 | steady65 | 0 | fell | – | 4.88 | 5.00 | True | True | True | -0.127 | 1.35 | 0.79 |
| N3s_200 | stop50 | 0 | fell | – | – | 5.33 | True | True | True | -0.121 | 1.42 | – |
| N3s_200 | uneven10 | 0 | fell | – | – | 3.94 | True | True | True | -0.145 | 1.64 | – |
| O1_3000 | dash65 | 0 | stuck | – | – | 0.05 | False | False | False | 0.207 | 0.25 | – |
| O1_3000 | dash65 | 1 | stuck | – | – | 0.05 | False | False | False | 0.211 | 0.32 | – |
| O1_3000 | dash65 | 2 | stuck | – | – | 0.05 | False | False | False | 0.226 | 0.28 | – |
| O1_3000 | steady50 | 0 | duration | – | 3.30 | 3.50 | False | False | False | -0.097 | 1.14 | 0.95 |
| O1_3000 | steady65 | 0 | duration | – | -0.00 | 0.05 | False | False | False | 0.207 | 0.25 | – |
| O1_3000 | stop50 | 0 | duration | – | – | 3.44 | False | False | False | -0.096 | 1.14 | – |
| O1_3000 | uneven10 | 0 | stuck | – | – | 0.05 | False | False | False | 0.207 | 0.25 | – |
| O2_1600 | dash65 | 0 | stuck | – | – | 0.17 | False | False | False | 0.216 | 0.48 | – |
| O2_1600 | dash65 | 1 | stuck | – | – | 0.11 | False | False | False | 0.291 | 0.24 | – |
| O2_1600 | dash65 | 2 | stuck | – | – | 0.13 | False | False | False | 0.325 | 0.23 | – |
| O2_1600 | steady50 | 0 | duration | – | 3.12 | 3.27 | False | False | False | -0.096 | 1.06 | 0.95 |
| O2_1600 | steady65 | 0 | duration | – | 0.01 | 0.17 | False | False | False | 0.216 | 0.48 | – |
| O2_1600 | stop50 | 0 | duration | – | – | 3.21 | False | False | False | -0.096 | 1.06 | – |
| O2_1600 | uneven10 | 0 | stuck | – | – | 0.17 | False | False | False | 0.216 | 0.48 | – |
| O2b_1000 | dash65 | 0 | distance | 55.07 | – | 2.03 | False | False | False | 0.060 | 0.95 | – |
| O2b_1000 | dash65 | 1 | duration | – | – | 1.95 | False | False | False | 0.094 | 0.92 | – |
| O2b_1000 | dash65 | 2 | duration | – | – | 1.97 | False | False | False | 0.091 | 0.93 | – |
| O2b_1000 | steady50 | 0 | duration | – | 2.74 | 2.85 | False | False | False | -0.093 | 1.04 | 0.92 |
| O2b_1000 | steady65 | 0 | duration | – | 1.87 | 2.01 | False | False | False | 0.060 | 0.95 | 1.00 |
| O2b_1000 | stop50 | 0 | duration | – | – | 2.84 | False | False | False | -0.093 | 1.04 | – |
| O2b_1000 | uneven10 | 0 | duration | – | – | 2.03 | False | False | True | -0.084 | 0.98 | – |
| O3_1499 | dash65 | 0 | stuck | – | – | 0.53 | False | False | False | 0.288 | 0.43 | – |
| O3_1499 | dash65 | 1 | stuck | – | – | 0.53 | False | False | False | 0.298 | 0.39 | – |
| O3_1499 | dash65 | 2 | stuck | – | – | 0.55 | False | False | False | 0.324 | 0.37 | – |
| O3_1499 | steady50 | 0 | duration | – | 0.54 | 0.70 | False | False | False | 0.246 | 0.66 | 1.24 |
| O3_1499 | steady65 | 0 | duration | – | 0.02 | 0.53 | False | False | False | 0.288 | 0.43 | – |
| O3_1499 | stop50 | 0 | duration | – | – | 0.30 | False | False | False | 0.273 | 0.74 | – |
| O3_1499 | uneven10 | 0 | stuck | – | – | 0.53 | False | False | False | 0.288 | 0.43 | – |

## H. Paper verification

All checked against arXiv abstract records, Crossref DOI records or official proceedings pages on 29–30 Nov 2026. Equation numbers and method details cited in code comments were not re-checked against full texts.

| Cited in repo as | Verified | Notes |
| --- | --- | --- |
| Ma et al., RA-L 2026 (VPIES) | "VPIES: Variational Privileged Information Encoder as Scaffold for Legged Locomotion Learning", Y. Ma, H. Yu, K. Guo, B. Xing, X. Ren, D. Zheng, IEEE RA-L 11(4):5119–5126, 2026, doi:10.1109/LRA.2026.3666686 | No arXiv version found |
| Zhou, Liu & Wang, IROS 2025 | Title as cited; S. Zhou, S. Liu, R. Wang; IROS 2025, pp. 2376–2383; doi:10.1109/IROS60139.2025.11247698 | Matches |
| Yang et al., arXiv 2601.10723 | "Energy-Efficient Omnidirectional Locomotion for Wheeled Quadrupeds via Predictive Energy-Aware Nominal Gait Selection", X. Yang et al., IROS 2025; doi:10.1109/IROS60139.2025.11246912 | The repo cites only arXiv; the paper is published |
| Liang et al. (AER, ICRA 2025) | "Adaptive Energy Regularization for Autonomous Gait Transition and Energy-Efficient Quadruped Locomotion", ICRA 2025, arXiv:2403.20001 | The repo gives no identifier |
| MARG, arXiv 2509.20036 | "MARG: MAstering Risky Gap Terrains for Legged Robots with Elevation Mapping", Y. Dong et al., 2025 | Matches |
| ULC, arXiv 2507.06905 | "ULC: A Unified and Fine-Grained Controller for Humanoid Loco-Manipulation", W. Sun et al., 2025 | A humanoid paper |
| CTBC, arXiv 2509.02986 | "CTBC: Contact-Triggered Blind Climbing for Wheeled Bipedal Robots with Instruction Learning and Reinforcement Learning", R. Li et al., 2025 | A wheeled-biped paper |
| Wang et al., arXiv 2506.05516 (starter reading list) | "Learning to Recover: Dynamic Reward Shaping with Wheel-Leg Coordination for Fallen Robots", **B. Deng** et al., 2025 | **First author is Deng, not Wang** |
| Liu et al., "FLORES: Learning Reconfigurable Wheel-Legged Locomotion", arXiv 2507.22345 (starter reading list) | "A Reconfigured Wheel-Legged Robot for Enhanced Steering and Adaptability" (v1 titled "FLORES: A Reconfigured…"), **Z. Song** et al., IEEE RA-L 2026, doi:10.1109/LRA.2026.3688384 | **Title and author wrong in the repo** |
| Chamorro et al., ICRA 2024, arXiv 2402.06143 | Matches; doi:10.1109/ICRA57147.2024.10610069 | Not implemented in these branches |
| Bjelonic et al., IROS 2021, arXiv 2010.06322 | Matches; doi:10.1109/IROS51168.2021.9636371 | Not implemented in these branches |
| (related, not cited) CaT | Chane-Sane et al., IROS 2024, arXiv:2403.18765, doi:10.1109/IROS58592.2024.10802334 | Discovered while writing |
| PPO | Schulman et al., arXiv:1707.06347, 2017 | Algorithm used |

Commits that connect each paper to the code: VPIES `0fff851` (`main`, then `1af2689` mirror, `8b7da45` wheel feed-forward, `4147ca7` split); velocity estimator `4939e99`; Yang `8b7da45`; AER, MARG, ULC and CTBC `5c89af2`. The reading list `docs/wheel_legged_rl_research.md` arrived with xTerra's starter code in `7f3f6fb`, so it is not evidence of team influence.

## I. Missing evidence and its effect

| Gap | Effect on conclusions |
| --- | --- |
| `deva` and `deva-split-arch` checkpoints and logs (trained on a contributor's machine) | Their results are reported only, with no seeds, protocol details or re-evaluation. The single-head versus split-head comparison stays cross-protocol |
| Removed commits `a9cb097`, `d758526`, `d8e6fa9`, `8e0bf28`, `190713f`; deleted runs `phase3/2026-11-27_03-10-04` and `phase3a/2026-11-27_17-01-35` | The attempts on 27 Nov rest on `log.md`; the run-to-commit mapping is inferred |
| No hardware runs of any checkpoint from these branches | Nothing can be said about the real test (60% of the score) |
| Hidden xTerra evaluation unknown; P-J is a stand-in | P-J results rank checkpoints within this line only |
| Most P-J cases are single-seed; dashes use 3 seeds | Variability is shown only for the 100 m dash; no confidence intervals are claimed |
| Payload, pushes, turning, low-speed tracking and CoT not evaluated for the best checkpoint | Compliance with those brief criteria is unknown |
| Evaluator files on the server not under version control | Reproduction relies on the recorded md5 hashes; `_actuator.py` matches the `rith-run` working tree, while `eval_scenario_dhav1w.py` matches no committed version |
| No controlled ablation of the split-head design against a single head under one protocol | The contribution's value is shown only by reported results across protocols |
