# Experiment Appendix: `own-fast` Training Line

Companion to `own_fast_technical_report.md`. This file holds:
- the pinned revisions;
- the full run ledger;
- checkpoint and export identities;
- effective training configurations;
- evaluation definitions;
- the literature-use table;
- discrepancies found during the audit;
- reproduction commands, each marked **verified** (re-run during this audit) or **recorded** (as written in the branch, not re-run).

Motor-law labels as in the report:
- **L0:** legacy linear law.
- **L1:** measured motoring curve with full plateau braking.
- **L2:** measured motoring curve with flipped braking (the judges' final law).

Evidence tiers:
- PROPOSED
- IMPLEMENTED (code or config committed)
- TRAINED (checkpoint or log)
- EVALUATED (result file or table)
- SELECTED
- SUBMITTED (in `submission/`)
- ORGANIZER-SCORED

**Anonymisation note.** Three repository folders and several logs carry the name of the team's remote training host. Here those folder names are written with the placeholder `[host]`: `runs/[host]_lineage/`, `runs/[host]_results/` and `scripts/[host]_lineage/`. Names of team members, machines and accounts are omitted. Some branch names in the repository also contain personal identifiers; they are referred to by role.

---

## 1. Pinned revisions and scope

| Reference | Commit | Date | Role in this audit |
|---|---|---|---|
| `origin/own-fast` (no local branch) | `3511f68014449c2f4c9149972e3f897c77031c5f` | 29 Nov 2026 22:26 IST | **Audited revision.** 41 commits from the xTerra starter. |
| xTerra starter | `7f3f6fb` (1 Nov), sync `091b9df` (2 Nov) | 1–2 Nov | Baseline code. The sync changed only the wheel inertia in the MJCF/URDF. |
| Shared history with a sibling team line | `9e8d313` … `2918df8` | 2–4 Nov | This line's own work, also inherited by the sibling line. Counted once. |
| Stage 5d trajectory-generator teacher (working branch) | `9d0e83f` … `f4047cd` | 7 Nov | Not in own-fast history. Its run folder `runs/p3_s5d/` was committed to own-fast on 28 Nov. |
| Follow-up branch (L2 retraining) | `3098bcc` … `554c220` (base = own-fast `7d472c6`) | 29–30 Nov | Follow-up evidence only. Different authors. |
| Teammate line (working tree, uncommitted) | — | 29–30 Nov | Independent re-evaluations of s3d @2270 and the evaluator with `--leg-brake`. |

**Commit groups on own-fast:**

| Phase | Commits | Dates |
|---|---|---|
| Tooling | `9e8d313` | 2 Nov |
| Phase 2 | `acb50e1`, `a2559bc`, `fbf830f` | 3 Nov |
| Phase 3 Stages 1–5b | `74b304e`, `9e5ce5d`, `4f67679`, `2918df8`, `8de7874`, `410a0d1`, `7b6ec48`, `a282371`, `88d2367` | 3–6 Nov |
| Stage 5c and its revert | `3efa830`, `95daa8c`, `a5c8799`, `6d1f29e`, `973bc17`, `eedc81d`, `ee98dd9`, `128cd85`; revert `922874e` | 6 Nov |
| Course / Turn / soup | `733c293`, `e87fb74`, `f97068d` | 10–12 Nov |
| Track and Track2 | `906aab4`, `9590496` | 13–14 Nov |
| Phase 4 | `bdef888`, `cbb5fd8`, `0e244e8`, `6f68300`, `43e577c`, `d2345c7`, `6f8c917`, `31683ea` | 25–29 Nov |
| Sprint transfer and final | `7d472c6`, `b43c897`, `00abc4f`, `3511f68` | 29 Nov |

The README is unchanged from the starter. The run history lives in `CHANGES.md` (243 kB), `KNOWN_LIMITATIONS.md`, `plans/`, `docs/` and the run folders under `runs/`.

---

## 2. Submission history (`submission/final.pt` on own-fast)

| Commit (date) | Policy | `final.pt` identity | Deploy `lin_vel_x` | Organiser result |
|---|---|---|---|---|
| `7f3f6fb` … `74b304e` | xTerra starter example | blob `e49044d` | [−1.0, 0.5] | — |
| `9e5ce5d` (4 Nov 19:23) | model_4299 (Phase 3 Stage 1) | blob `31b3bfce79` = `runs/p3_s1d/model_4299_jit.pt` | [−1.0, 4.0] | none recorded |
| `4f67679` (4 Nov 21:46) … `733c293` | model_7299 (Stage 3 stair climber) | blob `b9650302aa` | [−1.0, 4.0] | Practice leaderboard 2nd, 3.7 m/s (1st 5.15; xTerra baseline 5.54). Team transcription in the code and change log; no organiser artefact. |
| `e87fb74` (12 Nov) … `7d472c6` | 3-checkpoint soup (13500 + 14799 + 17000) | sha256 `3339e295…`; weights sha256 `6faaaa24…` | [−1.0, 5.0] (trained to 6.0) | 13 Nov: **"Not ranked"**: a fall and a self-collision in a hidden scenario, max vx 6.07 m/s (team transcription) |
| `b43c897` / `00abc4f` / `3511f68` (29 Nov) | **s3d @2270** | see §3 | [−1.0, 7.0] | **none** |

- Model 9799, p2 @2160 and m1 were never in `submission/` on any branch (checked with `git log --all --find-object`).
- The 21 Nov practice-leaderboard entry for the team (5th, 7.66 m/s) was a different team line's model, not an own-fast policy.
- **Stale text.** `CHANGES.md` §8 still says the submission is model_4299. Several 28–29 Nov notes call p2 @2160 "the shipped policy". That refers to the `runs/all_obj` package, not to `submission/`.

---

## 3. Checkpoint and export identities (verified sha256)

| Artefact | Path(s) | sha256 |
|---|---|---|
| Submitted TorchScript, s3d @2270 | `submission/final.pt` = `runs/s3d_2270/model_2270_jit.pt` | `b74a3d62b881b61d886a13dedbdcf73f59fd6f798af1be5ded6854c8fb0abcac` |
| Submitted raw checkpoint | `submission/final_weights.pt` = `runs/s3d_2270/model_2270.pt` | `021435a56c350c3edf0a0a14cc4108d42ecea9bf118fe8c8eebd0d86d99358ab` |
| Submitted deploy contract | `submission/deploy.yaml` = `runs/s3d_2270/params/deploy.yaml` = `runs/all_obj/params/deploy.yaml` (LF line endings) | `d039fa4b58240d32e46a317b8a875bebd036fe202fed7f76bf22f1904753c1e9` |
| Submitted runner config | `submission/agent.yaml` | `8a1e261cd7f858cb4d2fefc935f3284c652b6f42b97b12b9ad9d0042d18b3491` |
| p2 @2160 TorchScript | `runs/all_obj/model_2160_jit.pt` = `runs/p2_2160_c70/…` = `runs/[host]_lineage/2026-11-28_16-07-14_p2/model_2160_jit.pt` = `runs/p2_2160_track_c70/model_2160_plain_jit.pt` | `bce2a290d8108b1af4093fe212b51c4ab61d403c1170a03c8e1b77f2a7fb63e7` |
| p2 @2160 checkpoint | `runs/all_obj/model_2160.pt` (same in lineage folder) | `c049c91b331002aee34e96c5f5bc00cdba839db9f77d02a705f1325181b5082d` |
| p2 + command-map wrapper (dropped) | `runs/p2_2160_track_c70/model_2160_track_jit.pt` | `31521f86…2cce` |
| p3 @2319 (rejected) | `runs/p3_2319_c70/…_jit.pt` | `32529397…7e58` |
| Track2 model_5500 (Phase 4 root) | `runs/p4_track2/model_5500.pt` | `f81d0494…` (matches the donor hash in `docs/phase4_deploy_runs.md`) |
| m1 teacher (hand-over wrapper; never to ship) | `runs/teacher_m1_handover/model_jit.pt` (3.8 MB, two networks) | spec: `mixwrap p2_2160 + tqwa_750(gate=5:6,fh=0.03,rh=0.03), gate=5:6, st=0.2:0.6` |

**Integrity checks:**
- The model card's four hashes match the files.
- The card's claim that the actor's seven weight matrices appear bit-identical inside `final.pt` was not re-checked.
- `python scripts/export_final.py --check submission/final.pt` loads 360 → 16 (recorded in the card).

---

## 4. Full run ledger

Columns: date · run → checkpoint (warm-start parent) [hold target] · law · tier · key result with conditions · source.

### 4.1 Phase 2–3 (L0 throughout)

| Date | Run → ckpt (parent) | Tier | Key result (conditions) | Source |
|---|---|---|---|---|
| 3 Nov | p2_run1…run4 (starter recipe) | TRAINED (claimed) | Not committed; fixes noted in the Phase 2 docstring | `acb50e1` phase2 cfg |
| 3 Nov | p2_run5 → model_3500 (run4) | TRAINED, EVALUATED | Cap 4.0 first reached at iteration 2232. At-cap error 0.56 m/s absolute (recomputed from TensorBoard, mean of 3400–3500). Mean speed after 2 s settle (sim2sim, 12 s): cmd 4 → 3.55 m/s (10 kg: 3.64), cmd 2 → 2.32. Falls on 10 cm stairs. | `runs/p2_run5/test_suite/*/summary.md`, tfevents |
| 3 Nov | p3_s1 … p3_s1d → model_4299 (3500) | TRAINED, EVALUATED, SUBMITTED | cmd 3 → 2.95 / 2.92 m/s (0 / 10 kg), CoT 0.45 / 0.35; stalls on 8–10 cm stairs | `runs/p3_s1d/test_suite/summary.md` |
| 4 Nov | p3_s2b/c → model_5000 (4299) | TRAINED | Lost the curb climb, top speed ≈ 3.0. Per-terrain friction and wheel delay reverted. | `CHANGES.md` only |
| 4 Nov | p3_s2 → model_5800 (4299) | TRAINED, EVALUATED | Hops stairs; 12.7 steps of 8 cm / 35 cm | `reports/Stair gait analysis.md` |
| 4 Nov | p3_s3 → model_7299 (5800), 1500 it, 2048 envs | TRAINED, EVALUATED, SUBMITTED, ORG (2nd, 3.7) | 20-step stairs at 1.5 m/s cmd (0 / 10 kg). Distances are consistent with all steps climbed; step counts are not recorded. Flat cmd 3 → 3.09 m/s; yaw drift +0.09 rad/s. Course: leaves sideways after the 60 cm drop. | `runs/p3_s3/tests/*.md` |
| 4–5 Nov | p3_s4 → 7898 (7299) | TRAINED, EVALUATED (log only) | Drift sign flips by checkpoint; 10 kg stairs lost | `CHANGES.md` Stage 4 |
| 5 Nov | 7299 + post-hoc mirror wrapper | EVALUATED | Drift 14.6 → 0.4 m (3 m/s, 12 s); course finished; stairs 7 / 8 | `CHANGES.md` Stage 4 |
| 5 Nov | p3_s4m → model_7800 (7299) | TRAINED, EVALUATED | Drift −0.1 / +0.4 m; stairs 8 / 8; top speed at cmd 4: 3.68 (7299: 3.77) | `CHANGES.md` |
| 5 Nov | Stage 5 run 1 (7800) | TRAINED (no artefacts) | Never saw cmd > 4.2; rolled at 3.59 m/s | code comment in `a282371` |
| 6 Nov | p3_s5bb → model_9799 (7800), 2000 it, 4096 envs | TRAINED, EVALUATED | 100 m at cmd 5: 22.44 s (10 kg: 22.68), 4.55–4.65 m/s steady, wheel rim ≈ 3.3 m/s. The README says 2048 envs; env.yaml says 4096. | `runs/p3_s5b/README.md` |
| 6 Nov | Stage 5c teacher run 1 (widened 9799), 3500 it | TRAINED, EVALUATED | Phase lock 0.492 → 0.513 (recomputed); probe cmd 5 trot: 4.88 m/s, 5/32 falls | `runs/p3_s5c/teacher_run1_summary.txt`, `probe_last.log` |
| 6 Nov | Stage 5c teacher run 2, stopped at 546 | TRAINED (log not committed) | Lock 0.504 | `128cd85:CHANGES.md` |
| 6 Nov | Stage 5c teacher run 3 | none | ≤ 64 min before the revert | `922874e` message |
| 7 Nov | Stage 5d trajectory-generator teacher → 3250 (9799) | TRAINED, EVALUATED | Lock 0.73–0.85; best 4.99 m/s (training sim); 4.16–4.36 m/s on evaluator contact vs 9799's 4.65; gate not met | `runs/p3_s5d/probe_3250*.txt`, `tg_teacher.log` |
| 7 Nov | p3_s5e EvalContact → 11798 (9799) | TRAINED | Dash 22.37–24.34 s; no gain | `CHANGES.md` |
| 7 Nov | p3_s5f Sprint → 10600 / 11000 (9799) | TRAINED, EVALUATED | 20.83 / 20.60 s; suite 20 / 19 of 22 | `runs/p3_s5f/`, `CHANGES.md` |
| 8 Nov | p3_s5g Sprint2 → 11800 (10600) | TRAINED, EVALUATED | 20.13 s (5.27 m/s) | `runs/p3_s5g/` |
| 8 Nov | p3_s5h Course Run 1 (11800) | TRAINED (no checkpoint) | Caps never moved; stair falls 0.07 → 0.37 | `CHANGES.md` |
| 8 Nov | p3_s5i Course2 → 13500, 13900, 14799 (11800) | TRAINED, EVALUATED | 19.58 / 19.98 / 19.46 s; stair falls 5 / 0 / 0 of 18 | `runs/p3_s5i_full/` (30 checkpoints) |
| 8–9 Nov | p3_s5j Turn → 15800, 17000, 17200 (14799) | TRAINED, EVALUATED | 19.59 / 19.44 / 19.89 s; no checkpoint passes the gate | `runs/p3_s5j_full/` |
| 9 Nov | Robust task (Run 4), Safe task (Run 5) | IMPLEMENTED | Never trained | `CHANGES.md` |
| 9–10 Nov | 20 soups (`runs/soups/`) | EVALUATED | 18.25–19.98 s; best 13500 + 14799 + 17000 = 18.25 ± 0.04 s | `CHANGES.md`, `runs/p3_soup/README.md` |
| 13 Nov | p4_track → 3000 / 3999 (soup, weights only) | TRAINED, EVALUATED | 100 m 21.7 s; tracks to ≈ 4 m/s (cmd 6 → 4.87); cap 6.0 never raised (at-cap error 1.27 m/s, recomputed) | `runs/p4_track/` |
| 14 Nov | p4_track2 → 5500 / 6998 (Track 3999) | TRAINED | 5500: 100 m at cmd 5 = 21.34 s (reported 22–23 Nov); cap still 6.0 (at-cap error 1.74 / 1.46) | `runs/p4_track2/` |

The dash numbers in this section (9799 onward) use the xTerra MuJoCo driver, flat, 0 kg, cmd 5, mean of 5 start headings. Except where marked recomputed, they are transcribed from `CHANGES.md`. None of their raw files (`analysis/…`, `runs.csv`) are committed. `runs/[host]_results/` holds Phase 3 per-run dash summaries (for example 10100: mean_v 4.93, t_100m 21.32–21.44 s).

### 4.2 Phase 4 (L1 unless noted; scenario evaluator with noise; heading line-hold)

The first table covers runs before the measured-law lineage selection.

| Date | Run → ckpt (parent) [hold] | Algorithm | Tier | Key result | Source |
|---|---|---|---|---|---|
| 15–22 Nov | Imitation-relaxation step from Track2 5500 → critic warm-up | — | TRAINED (off-branch) | 100 m at cmd 5: 21.34 → 18.80 s (law unstated, likely L0) | `CHANGES.md` (work recorded on another branch) |
| 22 Nov | Phase4-Deploy / DeploySpeed (5500) | PPO | TRAINED | Rolled at ≈ 3.2 m/s; abandoned | `CHANGES.md`, `docs/phase4_deploy_runs.md` |
| 23 Nov | FastV65 @200 | PPO | TRAINED, EVALUATED, packaged | 18.04 s L0 / 17.42 s L1; battery 45 / 46 (L0) | `runs/own_fast_200_cap6/SOURCE.txt` |
| 23 Nov | Stab2 @250 (FastV65 line) | PPO | TRAINED, EVALUATED, packaged | Battery 46 / 46 (L0); 18.58 s L0 / 17.84 s L1 | `runs/stab2_250_cap6/` |
| 23 Nov | Stab3–Stab7, Polish1/2, 10 Stab2 soups | PPO / averaging | EVALUATED | All slower or not better; soups McNemar p 0.109–0.549 | `CHANGES.md` |
| 23–24 Nov | MeasFast / MeasStab2 / MeasFastV70 controls | PPO, nothing changed | EVALUATED | 17.82 → 18.50 s over 150 updates; drift in the actor | `CHANGES.md` |
| 24 Nov | Critic warm-up 25 vs 100 updates | PPO | EVALUATED | 17.78 / 17.96 / 17.88 vs 17.74 / 17.86 / 18.08 s at 1 / 26 / 50 live updates: no difference | `CHANGES.md` |
| 24 Nov | Gait, launch, cruise, Night56 template rewards; arms 1–17 | PPO | EVALUATED | No effect, or slower; arm 12 @50 best of the day (76 / 93) | `CHANGES.md` |
| 24 Nov | Arms 20a…20g → **Arm20g @395** (16b @349 → 20d @370) | PPO + anchors | TRAINED, EVALUATED, SELECTED | Overshoot ≈ 20 % (cmd 4 → 4.93); battery 82.0 (cap 5.5); 100 m 17.7 s | `config/dhav1w/phase4_arm20*_env_cfg.py`, `CHANGES.md` |

The second table is the measured-law lineage from W2A to the final candidates.

| Date | Run → ckpt (parent) [hold] | Algorithm | Tier | Key result | Source |
|---|---|---|---|---|---|
| 25 Nov | **W2A** → @469 (Arm20g @395) | `RelabelBCPPO` (BC + DAgger, no PPO), 75 updates | TRAINED, EVALUATED, SELECTED | See report §4.2 | `bdef888:xterra_loco/mjlab/rl/relabel_bc.py` |
| 25–26 Nov | **W3A** → @528 (W2A @469) | `PostureBCPPO`, 60 updates | TRAINED, EVALUATED | Launch dip 10.9 → 6.5° | `cbb5fd8`, `runs/w3a_528/README.md` |
| 26 Nov | W3B → @587 (W3A) | posture step | TRAINED | No README | `runs/w3b_587/` |
| 26 Nov | **YS3** → @620 / @630 (W3B) | `StepTurnBCPPO` | TRAINED, EVALUATED | Yaw held 70 → 94–95 % | `runs/ys3_6*/README.md` |
| 26 Nov | SX / S-RL0-3 / S2 (YS3) | PPO | EVALUATED | Held ceiling ≈ 5.9–6.0 | `CHANGES.md` |
| 26 Nov | R3D0b @718 → TQWA @750 → TQF @769 / RTPD @960 | `R3SprintBCPPO`, `WheelProjBCPPO` | TRAINED, EVALUATED | R3D0b peak 7.06; TQWA see report §4.3 | `runs/tqwa_750_c70/`, `CHANGES.md` |
| 27 Nov | a1d → @850 (YS3-620); a1e → **@919** (a1d) | `KneeGuardBCPPO`, 300 / 70 updates | TRAINED, EVALUATED | Peak 6.170 / 6.209 (0 / 30 ms) | `runs/results_29nov/old_dash.txt` |
| 27 Nov | b1a @958 → b1c @1027 → **b1d @1076** [b1a @958 on 0 ms episodes] | PPO, then TrackBCPPO λ 50 / 100 | TRAINED, EVALUATED | Peak 6.146; 30 ms self-contact 0 / 12; battery 86 / 85 / 87 | `runs/b1d_1076_c70/README.md` |
| 27–28 Nov | d2a @1175 → d2b **@1240** → d2f @1399 → **d2g @1528** [b1d @1076; turns: a1e] | TrackBCPPO | TRAINED, EVALUATED | d2g: battery 87 / 85 / 85; sprint → reverse falls 0 / 24 | `runs/d2*_c70/README.txt`, TensorBoard in `runs/[host]_lineage/` |
| 28 Nov | d6a / d6b (d2g) | TrackBCPPO | TRAINED | Stepping turn while driving failed; parked | launchers |
| 28 Nov | e1 (d2g) | TrackBCPPO + dual multipliers | TRAINED | No package | launchers |
| 28 Nov | e2 @1687 → e3 @1846 → e5 @1940 → **e6 @2000** [d2g @1528] | TrackBCPPO + wheel bound / trims | TRAINED, EVALUATED, SELECTED | e6: peak 6.033 / 6.105; battery 86 / 87 / 83; duty (wheel / knee / thigh) 6.2 / 30.2 / 18.8 % | `runs/e2_1687_c70/`, `runs/e6_2000_c70/README.txt` |
| 28 Nov | **p1** → @2080 (e6 @2000) [e6] | TrackBCPPO + posture teacher `em3w` on cx > 5 | TRAINED, EVALUATED | Pitch −6.2 → −1.8°; battery 86 / 86 / 86 | `runs/p1_2080_c70/README.txt` |
| 28 Nov | **p2** → @2160 (p1 @2080) [p1] | TrackBCPPO + posture teacher `m3` on 0.5 < cx < 5.5 | TRAINED, EVALUATED, SELECTED (`runs/all_obj`) | See report §4.3 | `runs/all_obj/README.txt`, `KNOWN_LIMITATIONS.md` |
| 28 Nov | p3 → @2319 (p2) | TrackBCPPO + command-map teacher | TRAINED, EVALUATED | Rejected (obstacle gap 174.7 mm) | `runs/p3_2319_c70/README.txt` |
| 29 Nov | Wrapper probes 1a–1g on p2; hand-built gait | no training | EVALUATED | Only 1f (rear-knee fold) helps; hand-built gait falls at 1.4–2.1 s | `plans/speed_final_plan.md` |
| 29 Nov | **s3a** → @2240 (p2) [p2] | TrackBCPPO λ 100, teacher b4 | TRAINED, EVALUATED | 6.097 / 6.170 | `runs/s3a_2240_c70/`, `ps_n36a.txt` |
| 29 Nov | **s3b** → @2260 (p2) [p2] | λ 1000, teacher rc2 | TRAINED, EVALUATED | 6.165 / 6.146 | `ps_n36b60.txt` |
| 29 Nov | **s3c** → @2260 (p2) [p2] | λ 1000, teacher b, all straight band rows | TRAINED, EVALUATED | 6.110 / 6.144 | `ps_n36c60.txt` |
| 29 Nov | **s3d** → **@2270** (s3b @2260) [p2] | λ 1000, teacher c, flat-row labels | TRAINED, EVALUATED, SUBMITTED | See report §4.3–4.4 | `runs/s3d_2270/`, `s3d_screen.txt`, `egj_s3e.txt` |
| 29 Nov | Blends s3t, s3v | no training | EVALUATED | Obstacles 42–53 / 54 | `egj_s3t.txt`, `egj_s3v.txt` |
| 29 Nov | Hand-over wrappers mx / my / mz / mq / mp | no training | EVALUATED | mz_1: 6.482 / 6.521; obstacles 39–45 / 54 | `mz_screen.txt`, `egj_mq.txt`, `egj_mp.txt` |
| 29 Nov | **m1** → @2340, @2460 (p2) [p2 on non-sprint rows] | TrackBCPPO, 300 updates, teacher mz_1 | TRAINED, EVALUATED | See report §4.3 | `m1_copy.txt`, `m1_screen.txt`, `ps_n36m34/m46/m46m.txt`, `night_d12_m1_*.txt`, `egj_m46b/m46m.txt` |
| 29 Nov | m2a / m2b | — | PROPOSED | Not trained | `CHANGES.md` "Next" |
| 28–29 Nov | L2 retraining fix (75 % flipped / 25 % plateau) | — | PROPOSED | Not trained on own-fast | `plans/braking_tracking_fix_plan.md` |
| 29–30 Nov | Follow-up r1, r1b, r2a, r2a2, r3 (arms A / B), r4s (p2) | L2 training | IMPLEMENTED; trained per plan text | Base gate under L2 chose p2; r1 @50 cut delayed contacts 3 / 6 → 0 / 6 but the 10 kg corner group fell 9 → 4 / 17. No checkpoints or result files committed. | follow-up branch `plans/…/04–11` |

All `ps_*`, `egj_*`, `night_*`, `*_screen.txt` and `*_copy.txt` files are under `runs/results_29nov/`.

---

## 5. Effective training configuration of the headline runs

### 5.1 How launches were made (Phase 4)

The launch chain was:
1. A local `d5_run_<stage>.sh` sets `XT_D2_*` environment variables.
2. `d5_launch.sh` hands off to the remote `d5_go.sh`.
3. `d5_go.sh` **patches the remote source tree before training**, in this order: `patch_objb1`, `objb1b`, `objb1c`, `objb3`, `objc1`, `objc2`, `objm1`, `objd1`, `objd2`.
4. `b1_run.sh` runs:

```
python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2 \
  --resume_from <parent ckpt> --num_envs 4096 --num_steps_per_env 48 --seed 42
# env: XT_B_TASK=ObjD2 XT_Y_BC=100 XT_STD_KEEP=1 XT_FORCE_LR_AFTER_LOAD=1
#      XT_B_LAGS=0,2,4,6 XT_B_LAGP=0.2,0.2,0.3,0.3 XT_S_FRAC=<f> XT_S_VLO=5.0 XT_S_VHI=7.2
```

**Where the launchers live.** The copies in `scripts/[host]_lineage/` produced p1, p2 and p3. The same-named files in `scripts/collab_tools/` carry 29 Nov additions (`XT_FG`, `XT_D2_LAM`, `XT_D2_S3_ALL`, `XT_D2_BAND_W`) used for s3a–s3d and m1.

**Effective algorithm.** The `TrackBCPPO` class committed in `6f68300:xterra_loco/mjlab/rl/joint_bc.py` is identical to the patch block `scripts/[host]_lineage/patch_objd2_alg.txt`. So the "code not in this branch" notes in `CHANGES.md` and the lineage README are stale.

**Not verified.** Whether the committed `phase4_arm21s_env_cfg.py` equals the patched remote tree byte for byte; no snapshot of the remote tree exists.

**Package params are not the run's.** Every packaged `params/agent.yaml` and `params/env.yaml` (w3a_528, w3b_587, ys3, b1d, all_obj, p2_2160_c70, …) is a copy of Stab2's. Only `deploy.yaml` is meaningful. The true run parameters are in `runs/[host]_lineage/<run>/params/` (d2b … p3 only).

### 5.2 TrackBCPPO settings (p1, p2, s3a–s3d, m1)

| Setting | Value |
|---|---|
| Algorithm | `xterra_loco.mjlab.rl.joint_bc:TrackBCPPO` |
| LR | 2 × 10⁻⁵, fixed |
| Epochs × minibatches | 5 × 8 |
| γ / λ | 0.99 / 0.95 |
| Clip | 0.2 |
| Entropy | 0.001 |
| Critic warm-up | 10 updates (`actor_freeze_updates`) |
| Estimator | Frozen (`estimator_learning_rate 0.0`) |
| Action std | Frozen as loaded (`XT_STD_KEEP=1`) |
| Mirror-equivariant actor | `mirror: true` |
| BC weight λ | 100 (p1, p2, s3a), 1000 (s3b–s3d, m1) |
| Row sets (newest command frame) | Stand (all \|c\| < 0.05) → parent, w 1.0; straight sprint (cx ≥ 5.5) → parent, w 1.0; gentle turn → turn teacher or parent; "free" → PPO only (w 0 or 0.2); rest → parent, w 0.01 |
| Posture-teacher band | p1: cx > 5.0; p2: 0.5 < cx < 5.5; s3*: cx > 5 on flat, unloaded, straight rows (`anchor_mask_key: e_flat_mask`); m1: cx > 5, every terrain (`anchor_mask_key: null`) |
| Teacher ramp | Blended from the parent over 30 actor updates |
| Configured length | 10 + 150 updates (p1/p2/p3); 10 + 100 (s3*); 300 (m1) |
| Selected checkpoint | p1, p2: +80 (70 actor updates); s3a +80; s3b, s3c +100; s3d +10 (first after the actor was released); m1 +180 / +300 |
| Environment | Arm21S1 (YS3 environment + sprint cohort U(5.0, 7.2) m/s), plus: whole-episode action delay 0 / 10 / 20 / 30 ms (p = 0.2 / 0.2 / 0.3 / 0.3); first leg–leg contact ends the episode on flat tiles; D-cohort commands (reverse / creep / low / mid / turn / hard turn); 250 N × 0.1 s pushes every 5–10 s except on sprint rehearsals; payload and COM cases |
| Training motor law | `measured_leg_law` with `measured_frac 1.0`, `exact_frac 1.0`, `brake_range (0.7, 1.0)`, `offset_nm 3.0`, `derate_frac 0.25`. That is L1 with **plateau braking** on exact envs. **Never L2.** |
| Stack (model card) | mjlab 1.5.3, MuJoCo 3.10.0, MuJoCo-Warp 3.10.0.3, Warp 1.15.0, rsl-rl-lib 5.4.0, PyTorch 2.13.0, NumPy 2.4.6, Python 3.12.7 |
| Hardware | s3*/m1: one RTX 6000 Ada GPU (≈ 7 s/update, ≈ 13 min/stage); earlier Phase 4: one RTX 4070 SUPER |

### 5.3 W2A and W3A (approach A)

**W2A** (`bdef888:xterra_loco/mjlab/rl/relabel_bc.py`, `RelabelBCPPO`):
- **Teacher.** A frozen copy of Arm20g @395. In each of the 6 history frames, the forward-command column is replaced by f⁻¹ of its own value, a piecewise-linear inverse of the measured command → speed map:
  - commanded: 0, 0.5, 1, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6 m/s;
  - measured: 0, 0.5, 0.94, 1.74, 2.16, 2.61, 3.01, 3.35, 3.65, 4.06, 4.48, 5.24 m/s.

  Commands below 0.5 m/s pass through unchanged; commands ≥ 6 saturate.
- **Student.** The same weights, fed the raw observation.
- **Loss and optimiser.** Loss = MSE on the 16 action means. Fresh Adam on the actor MLP only, LR 3 × 10⁻⁵, 3 epochs, minibatch 8192.
- **DAgger.** Per-episode β: 1.0 × 15, 0.5 × 15, 0.25 × 15, 0 × 30 updates. The teacher acts stochastically when driving.
- **No PPO step.** Critic, estimator, std and normalisation are frozen.

**W3A** (`cbb5fd8`, `PostureBCPPO`):
- **Teacher.** W2A @469 plus action-side layers:
  - a hip-adduction correction, gated on speed > 3 m/s, straight command and roll < 12°;
  - a launch layer: pitch feedback on leg length for 2 s after a command ≥ 4.5 m/s, with an 80 ms low-pass.
- **Labels.** Recorded at act time.
- **Schedule.** β 1.0 × 10, 0.5 × 10, 0.25 × 10, 0 × 30; LR 10⁻⁵.
- **Gap.** The teacher gains used in the run are not recorded. The selected values in the change log (front hip 0.25, rear 0.5, launch 0.7) differ from the code default (rear 0.75).

### 5.4 Phase 2–3 configuration (from saved params)

**model_9799** (`runs/p3_s5b/params/env.yaml`, `agent.yaml`):

| Setting | Value |
|---|---|
| Envs | 4096 |
| `rel_sprint_envs` | 0.7 |
| `sprint_range` | (3.5, 6.0) |
| Exam `x_max` | 4.0 |
| `sprint_speed` | 1.0 (floor 3.0, ceiling 6.0) |
| `stance_retraction` | 0.5 |
| `wheel_air_time` | 0.3 |
| `bound_gait` | 0.25 |
| `wheel_overspeed` | −0.005 |
| Gate | 3.2 → 4.2 m/s |
| Seed | 42 |
| Entropy | 0.003 |
| `mirror` | true |
| Iterations | 2000 |

**Soup** (`scripts/soup_checkpoints.py`):
- Equal-weight mean of every float tensor in `actor_state_dict` (including the estimator) and in `critic_state_dict`.
- The optimizer, curriculum state and `iter` (13500) are copied from the first member.

---

## 6. Evaluation definitions

| Item | Definition | Code |
|---|---|---|
| Command sweep (model card) | xTerra `eval_policy_dhav1w.py`, flat ground, 8 s per command, transient 2.5 s; "measured" = mean vx over 2.5–8 s; err = \|measured − command\| | own-fast `scripts/eval_policy_dhav1w.py`; motor law in `scripts/_actuator.py` (default L2 from `00abc4f`) |
| Dash | `eval_scenario_dhav1w.py`, flat, 100 m, `--cmd-vel max 0 0` (deploy maximum, 7.0), 1 s standing start, `--heading-hold line`, `--obs-noise 1`, per-seed noise | Teammate's evaluator; **not on own-fast**. Committed on the teammate line 18 Nov without `--leg-brake`; the L2 switch was applied with a `patch_brake.py` block (`XT_LEG_BRAKE=mirror`). |
| peak | Largest single trunk-vx sample of the run (policy rate); the card's "top speed" = mean over seeds | evaluator lines ≈ 86–115, 630–680 |
| held | Highest speed vx stays above for 0.5 s (`HELD_WINDOW_S`) | same |
| 100 m time | Interpolated time at which the trunk passes 100 m, from standing | same |
| Wheel gap | Closest same-side wheel-to-wheel distance; touching ≈ 172 mm | `_contacts.py` |
| Battery /93 | Team's 114-case sweep minus 21 heavy-payload (15–25 kg) cases; pass = no fall (70°), no self-collision, finished, push recovered within 4 s, ≤ 2 m off line; 3 noise seeds | `_sweep_summary.py` |
| Obstacle group E | 18 cases (10 cm bars, 10 cm blocks, 10 cm step, 8 cm uneven, mixed) × 3 seeds at the top command | same |
| Duty "≥ 95 %" | Per physics substep and joint: u = τ_req / τ_limit(ω), with τ_req the pre-clip PD torque from the delayed targets. A non-zero request against a zero limit gives u = 10 (saturated); a zero request gives 0. The table value is the max over legs of the share of substeps with u ≥ 0.95 over the whole run. Team rule ≤ 35 %, **not an organiser rule.** | `scripts/collab_tools/patch_duty.py`, `patch_duty2.py`, `duty_table.py` |
| Wheel ≤ 40 rad/s | Judged on **measured** wheel joint speed. The training-side bound and the wrapper cap act on the **commanded** side. | same |
| Tracking (p1–p3) | Median of "running" samples (t > 3 s and vx ≥ 0.8 × run median), 10 s runs, 3 seeds, line hold. No transient overshoot is measured; p3's "overshoot" is held minus command. | `scripts/collab_tools/posture_audit.py` |
| Tracking (D stage to e6) | 12 s runs: steady = mean of the last 4 s; overshoot = max of the 0.2 s-smoothed speed above the command; t90 | `scripts/collab_tools/d3_sweep.py` (outputs not committed) |
| Tracking (W2A, W3A) | Mean of the last 4 s of 8 s segments; IND / ASC / DESC command orders | `CHANGES.md` |
| Phase 3 dash | xTerra MuJoCo driver unmodified, flat, 0 kg, cmd 5, five start headings (0, ±0.05, ±0.10 rad), mean ± spread | `scripts/sim_gap_sweep.py` |

---

## 7. Literature: use status

**Tier key:**
- **U:** used in code and trained.
- **R:** reviewed only.
- **P:** proposed and not run.

| Source | Idea | First implementation on own-fast | Tier | Measured effect |
|---|---|---|---|---|
| Zhou, Liu & Wang, IROS 2025; Ji et al., RA-L 2022 | Concurrent velocity estimator | `acb50e1` `rl/estimator.py` | U | No with/without ablation. A swap test put the fine-tune drift in the actor. |
| Liang et al. (AER), ICRA 2025 | Bounded energy reward | `9e5ce5d` `cot_efficiency` | U | Not isolated. Here it is multiplicative with tracking; AER adds it. |
| Li et al. (CTBC), 2025; MARG; ULC | Contact-triggered stepping; stumble ratio | `9e5ce5d` riser state | U | model_7299 climbs 20-step stairs (single run) |
| Yang et al., IROS 2025 | Wheel feed-forward (Eq. 3) | `74b304e` | U | Not isolated. The full gait-selection method was not done; Stage 5c was reverted for departing from it. |
| Mirror equivariance (NET 2019; Su et al. 2024 as prior art) | Exact symmetry in the actor | `8de7874` | U | Drift 14.6 → 0.4 m (controlled, same weights) |
| Margolis et al., RSS 2022 | Tracking-gated speed curriculum | `acb50e1` | U (credited from 22 Nov) | The cap never rose in Track / Track2 |
| Rudin et al., CoRL 2021; Lee et al. 2020; ADR | Terrain promotion; severity curricula | `acb50e1`; Stab5 | U | Stab5: falls down, 100 m 18.88 → 25.84 s; not kept |
| HOUND (Shin et al.) | Motor operating region | `bdef888` `motor_operating_region` (soft penalty; HOUND clips) | U | Bundled; not isolated |
| HOUND gait terms, episode continuation | Diagonal pair, pre-contact, restart | — | P | — |
| Tao et al., arXiv 2609.13289 (adaptive command scheduling) | Command near body speed | — | P | — |
| Wortsman et al. (model soups), ICML 2022; WiSE-FT; SWA | Weight averaging | `733c293` `soup_checkpoints.py` | U, SUBMITTED | −1.19 s on the dash (L0); organiser "Not ranked"; later soups not significant |
| Ross et al. (DAgger), AISTATS 2011 | Learner drives, expert labels | `bdef888` `RelabelBCPPO` | U | W2A, W3A, YS3, a1d/a1e |
| Schmitt et al. (Kickstarting), 2018; Wołczyk et al., ICML 2024 | RL + teacher loss; forgetting | Masked anchor (arm 9); `TrackBCPPO` | U | Produced p1, p2, s3*, m1 |
| Rusu et al. (Policy Distillation), ICLR 2016 | Supervised teacher → student | W2A credit | U | — |
| PIRLNav (Ramrakhya et al.), 2023 | Critic warm-up before RL fine-tuning | `bdef888` `--actor_freeze_updates` | U | 25 vs 100 updates: no difference. Attribution unchecked in the paper body. |
| Silver et al. 2018; Johannink et al. 2018 | Residual policy learning | — (inverse direction used) | R | — |
| McNemar 1947; Henderson 2018; Agarwal 2021 | Paired tests; distributions | `dist_gate.sh`, McNemar tables | U (method) | — |
| DreamWaQ; Walk These Ways; Siekmann 2021; CPG-RL; PMTG; Bjelonic; others in `plans/` | Background | — | R / P | — |

**Additional verified entries** (beyond the report's reference list):
- S. Ross, G. J. Gordon, J. A. Bagnell, AISTATS 2011, arXiv:1011.0686.
- R. Ramrakhya, D. Batra, E. Wijmans, A. Das, "PIRLNav: Pretraining with Imitation and RL Finetuning for ObjectNav," arXiv:2301.07302.
- Y. Tao, S. Cheng, G. Lan, Y. Yuan, Y. Jin, H. Wang, "Extending the Speed Limit of Quadrupedal Locomotion via Refined Actuator Modeling and Adaptive Command Scheduling," IEEE RA-L 2026, arXiv:2609.13289.
- M. Wortsman et al., "Robust fine-tuning of zero-shot models" (WiSE-FT), CVPR 2022, arXiv:2109.01903.
- P. Izmailov et al., "Averaging Weights Leads to Wider Optima and Better Generalization," UAI 2018, arXiv:1803.05407.
- C. Yang, K. Yuan, Q. Zhu, W. Yu, Z. Li, "Multi-expert learning of adaptive legged locomotion," Science Robotics 5(49), 2020.
- A. Ramé et al., "Rewarded soups," arXiv:2306.04488.
- M. Kelly et al., "HG-DAgger," arXiv:1810.02890.
- M. Wołczyk et al., "Fine-tuning Reinforcement Learning Models is Secretly a Forgetting Mitigation Problem," ICML 2024, arXiv:2402.02868.

**Attribution cautions:**
- Planning text on the branch calls arXiv 2609.13289 "the team lead's paper". This is an artefact of name removal: no team member is an author.
- The branch describes arXiv 2609.13290 as an "imitation-relaxation" method. That does not match its abstract (coupled-pendulum dynamics and co-design), so it is not cited in the report.

**Techniques from teammates:**
- From a teammate line: the measured leg-curve fit (`_actuator.py`), the scenario evaluator, `_contacts.py`, the `touchdown_rim_match` term, and the Robust3 sprint policy, which is the donor behind TQWA and m1.
- The observation NaN guard came from another teammate.
- In the other direction, the mirror-equivariant actor, the estimator, the AER-style energy term and the CTBC-style riser logic originated on this line and were reused by sibling lines.

**AI assistance.** Development from 22 Nov onward was carried out with AI coding assistants, as recorded in the branch's change log and commit trailers.

---

## 8. Final-law checks run during this audit

| Check | Command (abbreviated) | Result | Status |
|---|---|---|---|
| Model-card sweep under L2 | `python scripts/eval_policy_dhav1w.py --policy submission/final.pt --terrain flat --axes forward lateral yaw --vx -1 -0.5 0 0.5 1 2 3 4 5 6 7 --vy -0.5 0.5 --wz -1 -0.5 0.5 1 --duration 8 --transient 2.5` (own-fast `3511f68` tree; L2 default) | vx 5 / 6 / 7 → 4.756 / 5.709 / 5.874 (card: 4.750 / 5.703 / 5.888); vx_err_rms 0.2666, yaw 0.0695, track_lin_exp 0.674; 17 / 17 without a fall | **verified** |
| L2 dash, 0 ms | `python scripts/eval_scenario_dhav1w.py --policy submission/final.pt --deploy-cfg submission/deploy.yaml --cmd-vel max 0 0 --distance 100 --heading-hold line --obs-noise 1 --latency-ms 0 --seed {0..5} --leg-curve measured --leg-brake mirror` (teammate evaluator, workspace copy) | Peak 6.189 / 6.181 / 6.188 / 6.199 / 6.187 / 6.178 → mean **6.187**; held **6.094**; **17.66 s**; 0 falls, 0 self-contacts | **verified** (6 seeds; card: 36) |
| L2 dash, 30 ms | same with `--latency-ms 30` | Peak 6.068, held 5.924, 18.78 s; wheel contact on seeds 1 and 5 (2 / 6) | **verified** |
| L1 36-seed dashes, p2 / s3a–s3c / m1 / TQWA | Parsed `runs/results_29nov/ps_n36*.txt` | Means match the reported values to ≤ 0.0002 m/s | **verified (from files)** |
| L2 obstacles, p2 / s3b / s3c | Parsed `egj_s3m.txt` | 8 / 12 / 9, 6 / 14 / 9, 4 / 10 / 12 of 18 | **verified (from files)** |
| L2 dash and obstacles, m1 @2460 | Parsed `ps_n36m46m.txt`, `egj_m46m.txt` | 34 / 36 delayed dashes with contact, 2 falls; obstacles 6 / 4 / 4 | **verified (from files)** |
| p2 duty at cmd 7 | Parsed `runs/torque_study_p2_braking/plateau_joint_summary.csv` | Wheel / knee / thigh 17.8 / 26.3 / 3.3 %; rear knee max 14.17 rad/s (L1) and 18.10 (L2) | **verified (from files)** |
| s3d L2 obstacles 22 / 54; L2 duty 18.8 / 51.0 / 11.5 %; battery 87 / 86 / 86 (L1) | — | No raw files on the branch | **recorded only** |
| Soup = mean of members | Tensor comparison | Max abs difference 1.9 × 10⁻⁶ | **verified** |
| Stage 5c phase lock | `runs/p3_s5c/teacher_run1_summary.txt` | 0.492 → 0.513 | **verified (from file)** |
| Track / Track2 cap state | Checkpoint curriculum fields | Cap 6.0, never changed | **verified** |

---

## 9. Reproduction commands

**Environment.** Python 3.12 with the stack in §5.2 (`requirements.txt` on the branch). Headless MuJoCo rendering needs `MUJOCO_GL=egl` on Linux. Training used one CUDA GPU per run (RTX 4070 SUPER for earlier Phase 4 stages, RTX 6000 Ada for s3*/m1) with 4096 environments.

```bash
# Check the submitted export (recorded in the card)
python scripts/export_final.py --check submission/final.pt

# Command sweep under the judges' law (verified, see §8)
python scripts/eval_policy_dhav1w.py --policy submission/final.pt --terrain flat \
  --axes forward lateral yaw --vx -1 -0.5 0 0.5 1 2 3 4 5 6 7 --vy -0.5 0.5 --wz -1 -0.5 0.5 1 \
  --duration 8 --transient 2.5
#   add --leg-curve linear / --leg-brake plateau for L0 / L1

# 100 m dash under L2 (verified with the teammate evaluator, not on this branch)
for s in 0 1 2 3 4 5; do for d in 0 30; do
python scripts/eval_scenario_dhav1w.py --policy submission/final.pt --deploy-cfg submission/deploy.yaml \
  --cmd-vel max 0 0 --distance 100 --heading-hold line --obs-noise 1 --latency-ms $d --seed $s \
  --leg-curve measured --leg-brake mirror --out out/dash_s${s}_l${d}
done; done

# Training a distillation stage (recorded, not re-run): see §5.1 for the environment variables
python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2 \
  --resume_from runs/all_obj/model_2160.pt --num_envs 4096 --num_steps_per_env 48 --seed 42

# Phase 3 soup (recorded)
python scripts/soup_checkpoints.py soup.pt runs/p3_s5i_full/model_13500.pt runs/p3_s5i_full/model_14799.pt \
  runs/p3_s5j_full/model_17000.pt
```

**Known blockers to full reproduction:**
- The dash, battery and obstacle evaluator, with its duty and brake patches, is not on own-fast.
- The off-repository result folders for 22–28 Nov are not committed.
- Run parameters for a1*, b1*, d2a and e2–e5 are only in the launchers.
- The W3A teacher gains are not recorded.

---

## 10. Discrepancies found

| # | Claim | Evidence | Resolution |
|---|---|---|---|
| 1 | `906aab4` title: "cap 6 → 9 m/s earned" | Checkpoint caps stayed at 6.0 (Track, Track2 5500 and 6998) | The claim is wrong |
| 2 | `922874e`: "three cluster runs"; tag `stage5c-attempt1` | Run 1 artefacts only; run 3 ≤ 64 min; the tag does not exist | Treat run 3 as unverified |
| 3 | `922874e`: the method change was "never put as a decision" | The 5c spec header says "Status: approved design" | Conflicting process records |
| 4 | `CHANGES.md` §8: submission = model_4299 | 7299 from `4f67679`; soup from `e87fb74`; s3d from `b43c897` | Stale |
| 5 | p2 @2160 called "the shipped policy" | Never in `submission/` | It is the `runs/all_obj` package |
| 6 | `CHANGES.md`: e6 parent = d2g @1528 | Warm start was e5 @1940; d2g is the hold target | Corrected in the ledger |
| 7 | p1 / p2 "10 warm-up + 150 updates" | Selected at 70 actor updates (@2080, @2160) | Configured length vs selected checkpoint |
| 8 | Package params "of the run" | Packaged agent / env yaml are Stab2's | Use `runs/[host]_lineage/*/params` |
| 9 | Lineage README: TrackBCPPO "not in this branch" | Committed in `6f68300`, identical to the patch | Stale |
| 10 | `00abc4f`: "every number re-measured under the new law" | The card marks battery, posture, turning and braking as old-law | Internal inconsistency |
| 11 | s3d card battery / posture / turning / braking | Listed as "not measured" two hours earlier; no raw files | Recorded only |
| 12 | s3d L2 30 ms contacts 11 / 36 (card) | Follow-up tie-break 10 / 18; our re-run 2 / 6 | Rate 31–56 % depending on copy and seeds |
| 13 | s3d card knee duty 51 % | Exceeds the team's 35 % rule; not flagged | Reported in the report §4.4 |
| 14 | 9799 README: 2048 envs, parent "8400-era" | env.yaml 4096; parent 7800 by iteration arithmetic | Use env.yaml and arithmetic |
| 15 | `9590496`: "97 of 262 endings" | That is the pushes + payload half of a 2048-episode probe | Clarified |
| 16 | Track / Track2 `deploy.yaml` `lin_vel_x` 9.0 | Trained cap 6.0 | Later packages lowered it to 6.0 / 7.0 |
| 17 | `CHANGES.md` dates the submission entries "30 Nov" | Commits dated 29 Nov 21:53 / 22:25 IST | Date label error |
| 18 | `CHANGES.md` omits Stage 5d | `runs/p3_s5d/` is committed on own-fast | Reconstructed from the working branch |
| 19 | README_29nov / CHANGES omit m1's L2 result | `ps_n36m46m.txt`, `egj_m46m.txt` present | Added in the report |

---

## 11. Evidence gaps that affect the submission

1. **No organiser score** exists for s3d @2270, p2 or m1. The last organiser verdict on an own-fast submission was "Not ranked" (13 Nov soup).
2. **s3d L2 card numbers without raw files:** the 36-seed dash, 30 ms contact count, obstacles 22 / 54 and duty. Our 6-seed re-run confirms the dash; the obstacle and duty values were not re-run.
3. **No network on this line was trained under L2.** Selection used L1. Obstacle and delayed-dash failures under L2 are untreated on this branch.
4. **Knee over-speed.** Knee duty is 51 %, and under a strict no-over-speed reading s3d holds only ≈ 5.2 m/s (single runs on a teammate line). Whether the organisers penalise over-speed is not known.
5. **Heading assistance on** in every dash; only one assistance-off run of s3d exists.
6. **Single training seed** per stage. Checkpoints were selected on the battery that reports them; 3-seed obstacle scores cannot rank close checkpoints.
7. **Evaluator not on the branch**, and most 22–28 Nov raw outputs are off the repository.
8. **No hardware trials** and no onboard inference timing for any policy.
9. **Anonymity:**
   - Repository folder names and result files contain the training host's name and home paths.
   - Some branch names contain personal identifiers.
   - Commit metadata names authors.

   Check these before sharing the repository with the organisers.
