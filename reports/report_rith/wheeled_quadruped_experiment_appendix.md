# Evidence Appendix: DHAV-Hy High-Speed Locomotion

Companion to `wheeled_quadruped_technical_report.md`. It gives every headline number a commit, a file and a protocol.

**Evidence tiers.**
- **PROP**: proposed (plan or doc text).
- **IMPL**: implemented (config, task registration or launcher in a commit).
- **TRAIN**: logs or checkpoints exist.
- **EVAL**: evaluation output or recorded table.
- **SEL**: selected internally.
- **SUB**: committed to `submission/`.
- **ORG**: organizer-scored.

**"Doc-recorded".** The number appears in a commit-pinned log (`docs/doc.md`, `CHANGES.md`), but the raw output folder
stayed on the training cluster and was not re-verified here. **"Raw-verified"** means checked against an output file in
the workspace.

---

## 1. Audited refs

All refs were resolved on 29 Nov 2026 with `git rev-parse`. The working tree, including uncommitted changes on
`rith-run`, was left untouched. All reads used `git show` / `git log` / `git diff`, plus read-only `git show stash@{n}:…`.

| Ref | Commit (full SHA) | Date | Notes |
|---|---|---|---|
| xTerra starter | `7f3f6fb3157abc7d79d1e02201054ec7c106b76f` | 1 Nov | root of all four branches |
| `rith` = `origin/rith` = `main` | `ff76dc55bbf7113882c603026aeb1aff4bf0066c` | 6 Nov | 9 commits on the starter |
| `rith-run` = `origin/rith-run` | `0dffd1415629a7565bb3e967792c785c3dd0e40a` | 22 Nov | merge base with `rith` is `0fff851f4b36…`, so it lacks `4939e99`, `5c89af2` and `ff76dc5` as commits |
| `deva-ft` = `origin/deva-ft` | `f2f31fa2987acb6f067406f431998ec06dfc21b7` | 24 Nov | forks from the `rith` tip `ff76dc5`; 65 commits |
| `hw-clean` (local) | `b2df37656e48b4bd5310b51873d057c513db2dea` | 23 Nov | = `rith-run` tip + 13 commits (rebased: author dates 22–23 Nov sit on top of `0dffd14`) |
| `origin/hw-clean` | `5a1a2b4cbc287c6f9d6561a10682d6aac704799a` | 23 Nov | 4 commits behind local (`d0dfbf5`, `f1c9baf`, `df740bd`, `b2df376`; doc-only), 0 ahead |
| Submission commit | `412d88487d41c3636c3c7fbf0a474c1870d8879b` | 20 Nov | on `rith-run` |
| Leaderboard transcription | `318d31084e122e9a58b2508a8b44fd36221fa2a0` | 21 Nov | `docs/judge_discord.md` |

All four tips match the last-inspected SHAs given in the request.

**Imported and shared work.**
- `rith-run`'s `5893ac4` has `xterra_loco/` content identical to `rith`'s `4939e99` (velocity-estimator actor); the
  `git diff` is empty.
- `027e393` + `06332e8` + `eba1e80` reproduce `5c89af2` (environment config) apart from 2 lines.
- `ff76dc5` (scattered-blocks terrain) is absent from `rith-run`: `git grep ScatteredBlocks 0dffd14` is empty. It is used
  on `deva-ft`.

**Workspace material that postdates the tips** (uncommitted; provenance labelled where used).
- Working-copy `docs/doc.md` §69: Raspberry Pi 4B timing, dated 28 Nov.
- Working-copy `docs/judge_discord.md`: to 29 Nov, including the flipped-braking ruling.
- `scripts/_actuator.py` with `--leg-brake mirror`.
- `submission/deploy.yaml`: `lin_vel_x` max **7.7**, against 7.5 committed.
- Untracked notes in `docs/*_2026-11-2x.md`.
- `stash@{0}` ("On hw-clean: hw-clean wip", 27 Nov), whose `docs/doc.md` §70 records the `deva-ft` arm runs.

---

## 2. Checkpoint, configuration and output mapping

| Name in report | Task / run | Checkpoint | Commit (config) | Deploy limits used | Raw output |
|---|---|---|---|---|---|
| Run2 2800 | `HighSpeedRunTrot…Phase3`, run `2026-11-06_04-34-59` | `model_2800` | `a7173d5` | 4.0 (course) | `analysis/hs_dhav1w_course/run2/` |
| Stride 2000 | `HighSpeedStrideWarm`, run `2026-11-06_08-30-17` | `model_2000` | `f5ea671` | 5.5 | `analysis/hs_dhav1w_course/stride_warm/model_2000_jit/course_runs.csv`; `analysis/leaderboard/stridewarm_2000_v5.5/` |
| Mirror 1999 / Aug 1999 | `…Stride3GaitMirror` / `…Stride3Gait`, runs `2026-11-07_03-07-23/24` | `model_1999` | `d0dd004` | `--vmax 5.5` | `analysis/leaderboard/2026-11-07_03-07-23__model_1999_jit/` |
| gait_eval 1900 | `…Stride3GaitEval`, run `2026-11-07_18-48-54` | `model_1900` | `9ca6832` | 5.5 | `analysis/leaderboard/gait_eval__model_1900_jit/scenarios.csv` |
| Sprint 700 | `…GaitSprint`, run `2026-11-08_02-44-08` | `model_700` | `73b8814` | `--vmax 5.5` (run's own `deploy.yaml` stored 4.6) | `analysis/leaderboard/gait_sprint__model_700_jit/`; `analysis/course100/sprint700_flat/`; ckpt `logs/cluster_trot/gait_sprint/` |
| Sprint2 1400 | `…GaitSprint2` (run folder not recorded) | `model_1400` | `0a3ec1a` | 5.5 | `analysis/leaderboard/gait_sprint2__model_1400_jit/`; `analysis/progress_gait_sprint2.txt` |
| Soups A/B/C | `scripts/model_soup.py` | `logs/soups/{A,B,C}/soup_jit.pt` | `2b23562` | 5.5 | `analysis/leaderboard/{A,B,C}__soup_jit/` |
| Sprint3 1100/1500, Sprint4 300 | `…GaitSprint3` run `2026-11-09_23-38-15`; Sprint4 (run folder not recorded) | as named | `21dad93`, `f67a1c6` | 6.0 / 7.0 | `analysis/leaderboard/gait_sprint{3,4}__…/` |
| Sprint6 1999 | `…GaitSprint6` A, run `2026-11-11_23-00-56` | `model_1999` | `760150a` | 7.0 | `logs/console/sprint6_eval_summary.txt`; `analysis/hidden_gate/gait_sprint6__model_1999_jit` |
| Sprint9 2700 / 2999 | `…Sprint9`, run `2026-11-14_20-15-29` | as named | `90bdc3c` | SI 5.5/6.0 | doc-recorded (doc §37) |
| Speed2 700, Speed3 500, Speed4 1900 | Sprint10Speed2 / Speed3 / Speed4 | as named | `fd55d29`, `e1630f6`, `b34b9f5` | SI 8.0 | doc-recorded (doc §38–§43) |
| Speed5 500/1499, Speed6 1000 | runs `2026-11-15_15-25-06`, `2026-11-15_18-48-29` | as named | `1043e18`, `5fa12c1` | MU / LB 8.5 | doc-recorded (doc §45–§48) |
| Q1 Robust7.7 400/1300, Q2, Q3 Knee70, Q4 Tall | run `2026-11-16_02-48-15` (Q1) | as named | `024b267`, `23f6c1f` | MU 8.5; DV 7.5 | doc-recorded (doc §51–§52, §56) |
| **Robust3 1000** | `…Sprint10Robust3…Phase3`, run `2026-11-17_19-10-54`, warm start from Q1 `model_1300` | `model_1000` | `cf94981` (config), **`412d884`** (submission) | committed `deploy.yaml`: vx [−1, 7.5], wz ±0.5, history 12 | `submission/final.pt` SHA-256 `3ef5de455c48c8ec8053cff8a427939472e83d0134b659e077638b068ddd4a04` (raw-verified, matches the model card and the working copy); DV/HW doc-recorded (doc §59); FL raw in `analysis/report_rith_r3/` |
| Robust4 / Robust5 E, Y, EY, EYS | as named | various | `17647f6`, `39e450c` | DV 7.5 | doc-recorded (doc §58–§59) |
| HwGait Roll 1999 | `HwGaitRoll…Phase1`, run `roll_fix` (`2026-11-23_14-44-27`, clock zone unclear) | `model_1999` | `d834199` | vx 2.5 | `analysis/compare/m1999/`, `analysis/m1999_videos/` (raw-verified, `leg_curve: linear`) |
| Split-VPIES 2999 | split VPIES Phase 2 (run folder not recorded; lineage inferred from soft-lock Phase 1 `2026-11-22_00-43-26/model_4700`) | `model_2999` | `326ab8b` config | vx 5.0 (its shipped `deploy.yaml` said 0.5) | `analysis/compare/deva5.0/`, `analysis/latency/deva5.0_lat{0,30}` (raw-verified); DV/JG doc-recorded (hw-clean doc §64). Checkpoint loaded: iteration 2999, caps [4.9, 4.4, 2.0, 2.5] |
| Teammate MoE-line 36700 / 35900 | a teammate MoE-actor branch | as named | — | vx 5.0 / 5.5 | `analysis/compare/arpit{36700,35900}/`, `analysis/latency/` (raw-verified); DV/JG doc-recorded (hw-clean doc §66, §68) |
| deva-ft E0 / Speed / Yaw | `SplitVpiesFt{,Speed,Yaw}-Dhav1w-Phase3`, queue `RUNS="E0 Speed Yaw"`, 24 Nov | `model_799` each | `f2f31fa` + uncommitted payload/push patch | vx 4.0–6.0 | doc-recorded in `stash@{0}:docs/doc.md` §70 only; no local checkpoints |

Name segments in the teammate workspace paths (`logs/teammates/<teammate>/…`) are left out of this report for
anonymity.

---

## 3. Experiment ledger

Dates are commit or run-folder dates in November 2026. "It" means PPO iterations. One training seed per row unless
stated.

| # | Date | Commit | Stage | Parent | Its | Tier | Result (protocol) |
|---|---|---|---|---|---|---|---|
| 1 | 6 | a0e0ca7 | highspeed_run Trot, Run 1 | scratch | ~1100 | TRAIN | command cap stuck at 0.5; stopped (bugs) |
| 2 | 6 | a7173d5 | highspeed_run Trot, Run 2 | scratch | 6000 | TRAIN/EVAL | rolls at ~3.4 m/s; cap 3.8; 33.3 s at 4.0 (course) |
| 3 | 6 | a0e0ca7 | highspeed_run Bound | — | — | IMPL | never trained |
| 4 | 6 | f5ea671 | Stride (scratch) / StrideWarm | — / run2 2800 | ~4300 / 4000 | TRAIN/EVAL | warm 2000: 21.76 s course; P1 4.84 m/s, 22.0 s, 182 self-contacts (FAIL) |
| 5 | 6 | 72759a4 | Stride2 | stride 2000 | 3500 | EVAL | P1 5.20 m/s, 20.8 s, 180 self-contacts (FAIL) |
| 6 | 6–7 | 1e25c12 | Stride3 Phase A (B, C, NoMirror IMPL only) | stride2 3500 | ~1550 | EVAL | 0 self-contacts; calf 41–48 mrad past stop |
| 7 | 7 | d0dd004 | GaitMirror vs Gait (augmentation) | stride3 1500 | 2000 each | EVAL | 4.88 / 21.6 s vs 4.62 / 23.0 s; both 23/23 |
| 8 | 7 | 0d2c7a2 | condim sim-gap sweep (no training) | — | — | EVAL | 4.65 → 5.79 m/s with condim 3; our check 4.86 vs 5.75 (`analysis/condim6/`) |
| 9 | 7–8 | 9ca6832 | GaitEval (CaT incl. MOR / calf speed) | mirror 1999 | ~2100 | EVAL | stall band 2–3.5 m/s (raw-verified) |
| 10 | 8 | 73b8814 | Sprint | mirror 1999 | ~2400 | EVAL/SEL | 700: 5.79 / 18.7 s / 23/23; stall from 1200 |
| 11 | 8–9 | 0a3ec1a | Sprint2 (no CaT) | S700 | 1500 | EVAL/SEL | 1400: 5.66 / 19.0 s; stall guard passes 14/14 |
| 12 | 9 | 2b23562 | Soups A/B/C | S, S2 ckpts | 0 | EVAL | none beats S700 |
| 13 | 9–10 | 21dad93 | Sprint3 | S2 1400 | 2000 | EVAL | 6.00 m/s plateau = reward ceiling |
| 14 | 10 | f67a1c6 | Sprint4 (phases A and B) | S3 1500 | 2500 | EVAL | 300: 6.50 / 17.10 s; phase B −0.8 m/s |
| 15 | 11 | a727829 | Sprint5 | S4 300 | 2000 | EVAL | 1900: 16.54 s but self-contact (P3) |
| 16 | 11–12 | 760150a | Sprint6 A (B, C IMPL only) | S5 1900 | 2000 | EVAL/SEL | 1999: 17.6 s, 54/54, 7/70 sprint test |
| 17 | 12 | e8aae99 | Sprint7 A | S6 1999 | 2000 | EVAL | 10–15/70 failures; worse |
| 18 | 13 | 3ee49df | Sprint8 A / Hist12 B | S6 1999 | 1500 each | EVAL | trot recovered; launch slower; no pick |
| 19 | 14 | 190927b | Sprint9 first launch (+Tall, Hist16) | S8 B 1200 | ~310 | TRAIN | speed collapse; restart |
| 20 | 14 | 90bdc3c | Sprint9 restart (base / Hist16 / Tall) | S8 B 1200 | 3000 / 3000 / ~2800 | EVAL | 2700: SI 35/42, 0 falls; Tall and Hist16 dropped |
| 21 | 14 | 90bdc3c | Sprint10 H / Gap / Spread | — | — | IMPL (no result recorded) | — |
| 22 | 15 | f201241 | Speed probe | S9 2999 | ~1000 | EVAL | 7.07–7.11 held; 16.0 s |
| 23 | 15 | fd55d29 | Speed2 | probe 1000 | ~1130 | EVAL | 700: 7.38 held; 16.13 s mean (SI ×10) |
| 24 | 15 | e1630f6 | Speed3 (Speed3b IMPL only) | S2 700 | 800 | EVAL/SEL | 500: 7.61 held; 15.91 s (SI ×10); 14.82 s (MU) |
| 25 | 15 | b34b9f5 | Speed4 | S3 500 | ~1900 | EVAL | 1900: 15.80 s (SI ×10) |
| 26 | 16 | 1043e18 | Speed5 | S3 500 | 1500 | EVAL | no gain; front touchdown 39 → 22 rad/s |
| 27 | 16 | 5fa12c1 | Speed6 | S5 1499 | 1500 | EVAL/SEL | 1000: 7.81 best 1 s, 14.6 s, LB 56/57 |
| 28 | 16 | 024b267 / 23f6c1f | Q1 Robust7.7 + anchor, Q2 no anchor, Q3 Knee70, Q4 Tall | S6 1000 | 1500 / 1500 / 1000 / 1000 | EVAL | anchor +0.20 m/s; Q1 400 14.28 s; lanes never hardened |
| 29 | 17 | cf94981 | Robust2 (config only), **Robust3**, SpeedX / Kd1 / Tall | Q1 1300; S6 1000 | 1500 each | EVAL | R3 mean held 7.69; SpeedX no gain |
| 30 | 17–18 | 17647f6 | Robust4 s1 / s2 (2 seeds) | R3 1499 | 1500 each | EVAL | no checkpoint beats R3 |
| 31 | 18 | 39e450c | Robust5 E / Y / EY / EYS | R3 1499 | 1500 each | EVAL | payload turn unchanged |
| 32 | 18 | 447d5e4 | HW / HWStrong / HWScratch tasks | — | — | IMPL | never trained |
| 33 | 18 | 7317dab | Dense DV sweep, HW ladder | — | — | EVAL/SEL | R3 1000: 81/93; HW 7/96 falls |
| 34 | 20 | 412d884 | Submission R3 1000 | — | — | SUB | 21 Nov board: 7.66 m/s, 5th (ORG, transcribed) |
| 35 | 20 | 3a3a1de–b6e9160 | Estimator probe (offline regressors) | R3 1000 | — | EVAL | mass R² 0.94; COM y 0.99; COM z 0.50 |
| 36 | 22 | 0dffd14 | Measured leg curve in evaluators; payload head (IMPL only) | — | — | EVAL | R3: 14.84 s measured (plateau braking) vs 15.85 s linear at 6.5 (1 dash) |
| 37 | 6–23 | deva-ft 7b15ec3…326ab8b | Split-VPIES Phases 1, 1b, no-mirror, 2, soft lock | scratch | various | TRAIN/EVAL | Phase 2 1500: 4.96 m/s at 5.0; donor 2999 |
| 38 | 22–23 | hw-clean 7faf418–d834199 | HwGait Roll (`roll_fix`); Trot and Skim IMPL only | scratch | 2000 | EVAL/SEL | 1999: DV 76/93 at 2.5; Roll donor |
| 39 | 23 | f62718e–b2df376 | DV 114-run default, JG gate, comparison videos, latency pair | — | — | EVAL/SEL | split-VPIES 2999 chosen as base (doc §68) |
| 40 | 24 | f2f31fa | deva-ft E0 / Speed / Yaw (`RUNS="E0 Speed Yaw"`, override of default `"Speed Yaw"`); an unpatched Speed run of ~78 its was discarded | split-VPIES 2999 | 800 each | EVAL (doc-recorded in stash) | E0 best; Speed and Yaw failed |
| 41 | 29 | workspace | FL rerun of `412d884` (this report) | — | — | EVAL (raw-verified) | falls at 7.5; §5 |

---

## 4. Verification notes for the headline numbers

### 4.1 Early stride trot, "~4.8 m/s and 21.8 s"
- **21.76 s** is from `course_runs.csv`: 100 m flat from standing at a 5.5 command, single seed, official MJCF (condim 6),
  legacy law.
- **~4.8 m/s** is a cruise speed read off the plot; the CSV mean vx including the launch is 4.58.
- The same policy fails the P1 stability gate (182 self-contacts).

### 4.2 Sprint `model_700`, "5.79 m/s, 18.7 s, 23/23"
- **5.79** is the best 1 s window, not held speed. The dash mean was 5.66 and the 100 m average 5.34.
- **18.7 s** comes from a yaw-only pure-pursuit line follower with heading correction on, no payload, noise or latency,
  and the legacy linear clip. One deterministic rollout.
- **23/23** means no 70° tilt and zero self-contacts across the 23 gated scenarios. MC 8/8 is reported separately.

### 4.3 Sprint2 `model_1400`
- "Yaw 0.87" is P1's yaw-at-speed *score*, measured at 2.7 m/s, not at top speed.
- Its trade against Sprint 700:
  - −0.13 m/s best 1 s and +0.3 s per 100 m;
  - calf margin −0.007 → −0.062 rad;
  - better 10 kg time (19.6 vs 20.1 s), stall-free at every checkpoint;
  - fell on 10 cm blocks at 4 m/s.
- Its P1 "sim score" reads 83.4 in the raw scorecard but 81.4 in `CHANGES.md` §12 (discrepancy).

### 4.4 Speed6 `model_1000`
- LB at an 8.5 stick, legacy law, nominal world, one dash for top speed and 100 m time.
- The one gate failure is `terrain_curbs_v1` at 1 m/s: it cleared 5 of 6 curbs and stalled. A stall, not a fall.
- On stricter suites: SI at 7.5 failed 9 of 42; DV at 7.5 gave 78/93 with 3 brushes; HW had 9/96 falls.

### 4.5 Robust3 `model_1000` and the 7.66 m/s board result
- The only source for 7.66 is the team's table "Leaderboard on 21 Nov" in `318d310:docs/judge_discord.md`.
- The organizers' definition of "max vx" was asked about and never answered.
- No LB-proxy run on this checkpoint is recorded, so the proxy-to-board calibration for it is missing.
- Model-card inaccuracies:
  - the "Lineage" list names Robust2 as a trained stage, but Robust2 is a configuration base that was never trained;
  - the stated randomisation ranges are lane maxima. Robust3's own lane-severity curves are not reported.
- Parameter count: 736,403. Team notes say "~0.6 M"; the count was verified from `final.pt`.

### 4.6 deva-ft arms
- The queue's default is `RUNS="Speed Yaw"`. The record in `stash@{0}` §70 shows E0 ran first through an override.
- All three arms carried an uncommitted cluster patch: payload and push curricula removed, full payload and 50–250 N
  pushes from iteration 0.
- The donor's yaw gap was reproduced from raw timeseries in `analysis/compare/deva5.0`:
  - 0.261 of commanded yaw at vx 5 / wz 0.5;
  - 0.938 in a 1.5 rad/s spin;
  - conditions: flat, μ 0.8, legacy law, no latency or noise, single run.
- "E0 beats donor" (73 vs 68 out of 93) mixes 800 more iterations, the patch, and a lower limit (4.9 vs 5.0 m/s).

### 4.7 hw-clean comparison
- Every hw-clean evaluation used the legacy linear leg law; this is raw-verified (`"leg_curve": "linear"`).
- `hw_ladder_dhav1w.sh` was **not** run on the four compared models. The "hardware-like" evidence is DV group G, the JG
  torque, pitch and heading checks, and one 0 / 30 ms dash pair.
- Doc 68 says the MoE checkpoint at 30 ms was "stuck at ~70 m". Raw: 65.5 m of path, but only 18.4 m along the line.
- Doc 66/68 say four of 36700's videos were lost, but all 16 are present locally.
- Roll 1999's JG counts were graded before `3538bc4` and are not comparable with the others.

---

## 5. Final-law rerun of the submission (this report, raw-verified)

**Setup.**
- Inputs: `git show 412d884:submission/final.pt` (SHA-256 prefix `3ef5de455c48c8ec`) and
  `git show 412d884:submission/deploy.yaml`.
- Evaluator: `scripts/eval_scenario_dhav1w.py` from the working tree (uncommitted; it adds `--leg-brake mirror`).
- Outputs: `analysis/report_rith_r3/<case>/metrics.json` (17 runs; `timeseries.npz` kept).

**Command run (verified):**
```bash
python scripts/eval_scenario_dhav1w.py -p final_412d884.pt --deploy-cfg deploy_412d884.yaml \
  --leg-curve measured --leg-brake mirror --heading-hold off --cmd-vel 7.5 0 0 --distance 100 --duration 40 \
  --seed 0 [--obs-noise 1 --encoder-bias 0.015] --out analysis/report_rith_r3/<case>
```

Without sensor noise the seed changes nothing (flat ground, no randomness), so `dash75_*_s{0,1,2}` are one sample
each. The noisy cases `pj_*` are three independent samples.

| Case | End | Time (s) | Held | Peak | Distance (m) | Knee peak (rad/s) | Joint margin min (rad) | Self-contact |
|---|---|---|---|---|---|---|---|---|
| dash75_linear | 100 m | 15.10 | 7.36 | 7.76 | 100.0 | 11.4 | −0.050 | no |
| dash75_measured_mirror | **fell 3.18 s, base contact** | — | 5.62 | 6.50 | 12.9 | 32.6 | −0.202 | yes |
| pj_dash75 s0 / s1 / s2 | 100 m / **fell 3.20 s (pitch)** / 100 m | 16.71 / — / 16.55 | 7.13 / 5.55 / 7.04 | 7.72 / 6.07 / 7.53 | 100 / 13.0 / 100 | 28.3 / 23.5 / 27.3 | −0.170 / −0.112 / −0.201 | yes / yes / yes |
| dash70_measured_mirror | 100 m | 15.95 | 7.06 | 7.54 | 100.1 | 24.7 | −0.166 | yes |
| dash65_measured_mirror | 100 m | 15.45 | 7.04 | 7.51 | 100.1 | 22.2 | −0.104 | no |
| dash60_measured_mirror | 100 m | 16.04 | 6.95 | 7.32 | 100.0 | 18.2 | −0.109 | no |
| pj_dash60 s0 / s1 / s2 | 100 m ×3 | 15.88 / 16.13 / 16.31 | 7.01 / 6.74 / 6.65 | 7.37 / 7.10 / 7.01 | 100 | 21.9–22.3 | −0.110 to −0.124 | no |
| dash55_measured_mirror | 100 m | 17.56 | 6.03 | 6.34 | 100.1 | 20.6 | −0.108 | no |
| dash50_measured_mirror | 100 m | 20.26 | 5.05 | 5.37 | 100.1 | 18.8 | −0.088 | no |

The measured knee curve gives zero torque at about 12.17 rad/s, so every measured-law row operates the knee above its
motoring envelope. A negative joint margin means the knee is past its stop.

---

## 6. Organizer statements used

All are from `docs/judge_discord.md`: committed at `318d310`, plus the working copy to 29 Nov.

- **1 Nov:** the public leaderboard is "unrelated to the final eval scoring", a stability aid.
- **10 Nov:** self-collision is an instant fail. Sim has low weight; focus on hardware.
- **16–18 Nov:**
  - no heading controller in the hidden sim;
  - the 10 kg payload cap and whole-robot COM shift;
  - the online eval is "still very naive" (8 scenarios), while the judge's own checks use 150+;
  - hardware derates joints near their limits.
- **21 Nov:** the measured leg torque-speed curve; a 20 ms per-step compute limit; a warning about privileged
  observations; the leaderboard table.
- **29 Nov (working copy):** the final evaluation uses the measured curve, with braking equal to the flipped motoring
  curve.

---

## 7. Literature usage and citation corrections

The usage table with code locations is summarised in report §2; the full list is below.

| Paper | Where it enters | Correction found |
|---|---|---|
| HOUND [1] | `0dffd14:xterra_loco/mjlab/tasks/velocity/mdp/rewards.py` `motor_operating_region`, `diag_pair_state`, `touchdown_vz`, `base_motion_run`; `domain_randomization.py` restart event | HOUND **clips** to the MOR and has no penalty term. Our docstring calls it "Hound's MOR as a penalty"; the penalty is our addition. Two versions exist: arXiv 2023 and IEEE RAM 2025 |
| CaT [2] | `rl/cat_ppo.py`, `mdp/observations.py cat_constraint_delta` | — |
| Mittal et al. [3] | `rl/symmetry.py`, `rl/symmetric_ppo.py` | — |
| Zhou et al. [4] | `rl/velocity_estimator.py` | — |
| VPIES [5] | `rith:rl/vpies.py`; `deva-ft:rl/split_vpies.py` | the scaffold is removed |
| Yang et al. [6] | `rl/velocity_estimator.py` (`wheel_ff`), `deva-ft:rl/wheel_ff_vpies.py`, `hw-clean:rl/wheel_feedforward.py` | also published at IROS 2025 |
| Wołczyk et al. [7] | `rl/anchor_ppo.py`, `mdp/observations.py anchor_mask` | — |
| Chamorro [8], Deng [9], CTBC [10], MARG [11], ULC [12], AER [13], Lan [14], HORIZON [15] | `mdp/rewards.py` `stall`, `action_rate_l2_term`, `riser_state`, `wheel_stumble`, `cot_efficiency`; Sprint10Spread config; plan text | the starter reading list attributes [9] to "Wang et al." (the first author is Deng); "FLORES" [21] is the robot's name, and the paper title is different |
| Model soups [16] | `scripts/model_soup.py` | — |

The `hw-clean` file `docs/research/brief_hw_ready_blind_rl_locomotion.md` is a generated survey with about 40 links. It is
reading material only: none of its papers beyond [1]–[21] is used in code.

---

## 8. Dependencies and reproduction

**Environment** (local evaluation machine, verified 29 Nov):
- Python with mujoco 3.10.0, torch 2.15.0, mjlab 1.5.3, rsl-rl-lib 5.4.0.
- Training ran on a GPU cluster at 4096 environments.
- The robot model is the official `dhav1w.xml` (wheel `condim="6"`).

**Commands.** "Verified" means re-run for this report. "Recorded" means taken from commit-pinned docs or a model card
and not re-run.

| Purpose | Command | Status |
|---|---|---|
| Export / check the submission | `python scripts/export_final.py --check submission/final.pt` | recorded (model card) |
| Final-law dash | the command in §5 | **verified** (17 runs) |
| Legacy-law dash | the same with `--leg-curve linear` | **verified** |
| Wrapper-free single scenario | `python scripts/eval_scenario_dhav1w.py -p <jit.pt> --deploy-cfg <deploy.yaml> --cmd-vel V 0 0 --duration 12` | **verified** (also used for the Stage 3 probes on 29 Nov) |
| DV scenario sweep | `scripts/eval_scenario_dhav1w.sh <ckpt.pt> --seeds 3 [--groups A,E]` | recorded |
| HW ladder | `scripts/hw_ladder_dhav1w.sh <jit.pt> --limits "5.5 6.0 6.5 7.0" --seeds 3 [--leg-curve measured]` | recorded |
| Judge-style gate (hw-clean) | `scripts/eval_judge_dhav1w.sh <ckpt.pt>` @ `3538bc4` | recorded |
| Leaderboard proxy | `python scripts/leaderboard_eval_dhav1w.py --policy <jit.pt> --vmax 8.5 --mc 8` | recorded |
| Motor usage | `python scripts/motor_usage_dhav1w.py --policy <jit.pt> --v 8.5 [--payload 10]` | recorded |
| Training (example) | `python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10Robust3-Dhav1w-Phase3 --warm_start <Q1 model_1300.pt>` | recorded (doc pattern; 1500 iterations) |
| deva-ft arms | `RUNS="E0 Speed Yaw" DONOR=<model_2999.pt> scripts/queue_deva_ft.sh` @ `f2f31fa` | recorded; the payload/push patch is not committed |

---

## 9. Evidence gaps that affect the submission

1. **Final motor law.**
   - The submission falls at its own 7.5 m/s limit under the judges' final law (§5).
   - No checkpoint on these branches has been retrained or re-selected under that law.
   - The `submission/deploy.yaml` working copy raises the limit to 7.7 m/s (uncommitted), in the unsafe direction.
2. **Raw outputs missing locally.** Raw outputs for 14–24 Nov (SI, LB, MU, DV, HW, JG, and the deva-ft arms) are on the
   training cluster. Those numbers are doc-recorded only.
3. **Leaderboard source.** The 7.66 m/s figure is a team transcription, with no screenshot and an undisclosed metric
   definition.
4. **No isolated ablations** for the stroke reward, the MOR penalty, touchdown rim matching, the estimator, VPIES, the
   wheel feed-forward or the command split. Novelty claims rest on before/after results.
5. **Single training seeds** throughout; most speeds are single dashes.
6. **Untrained stages.** hw-clean Trot and Skim, the HW tasks, the payload head and Sprint10 H/Gap/Spread were never
   trained or never reported.
7. **Pi timing.** Robust3 1000 was not timed on the Pi (the estimate is about 5.7 ms).
8. **No real hardware run** of any policy exists.
9. **Anonymity.** Branch names (`rith`, `rith-run`, `deva-ft`) and some workspace paths (for example the `analysis/compare/` and `analysis/latency/` folder names) contain team members' first
   names. The organizers have warned against revealing team identity. The report prose avoids names, but the branch
   names are required as references. The team should decide whether to rename branches before sharing.
10. **Unclear clocks.** Run-folder timestamps (cluster clock) and commit dates do not always line up. No training
    wall-clock times are quoted.
