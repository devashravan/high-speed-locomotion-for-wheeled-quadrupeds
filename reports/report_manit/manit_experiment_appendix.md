# Experiment Appendix: the `manit` Branch

Companion to `manit_technical_report.md`.

**Evidence tiers.**
- **IMPL**: implemented (config or commit).
- **TRAIN**: a checkpoint or its metadata exists.
- **EVAL**: a raw CSV or metrics file exists.
- **DOC**: the claim exists only in a card or doc.
- **SEL**: selected.
- **SUB**: committed to `submission/`.
- **ORG**: organizer-scored.

The audit was read-only. Historical files were extracted with `git show` into a scratch directory. The checkout and local
edits were not touched.

---

## 1. Pinned revision and history

| Item | Value |
|---|---|
| Audited ref | `origin/manit` = `6e996821aafc701ee697b419bb12005fba59629f` (25 Nov 2026 02:35 +0530). There is no local `manit` branch. The previously inspected tip `6e99682` is confirmed |
| Root | xTerra starter `7f3f6fb3157abc7d79d1e02201054ec7c106b76f` (1 Nov). 21 commits on top of it |
| Shared base with other team branches | `091b9df968b4e0819a8b82ffe463560ed5f05ccc` (xTerra sync, 2 Nov) |
| Inherited teammate work (also on other team branches) | `9e8d313`, `acb50e1`, `a2559bc`, `fbf830f`, `74b304e`, `9e5ce5d`, `4f67679`, `2918df8` (2–4 Nov): Phases 2–3 and the `model_4299` / `model_7299` submissions |
| Branch author's own commits (only on this branch) | `0cf2df6`, `5e2fa7a`, `2dcdfce`, `ba30f8c`, `0d1edca`, `e01e851`, `f247ed7`, `39f9f5b`, `e08acad`, `9cc3bb3`, `6e99682` (5–25 Nov) |
| Git gaps | no commits between 7 and 13 Nov (Phases 7, 7b, 8, 10 trained) or between 13 and 22 Nov (Phases 11, 12). Training code for Phases 7–16 is **not committed**; only run artifacts are |

| Commit | Date | Content |
|---|---|---|
| `acb50e1…` / `a2559bc…` | 3 Nov | Phase 2 task; `runs/p2_run5` (model_3500) |
| `9e5ce5da…` | 4 Nov | Phase 3 stage 3 (stair stepping); TorchScript submission of model_4299 |
| `4f676790…` | 4 Nov | submits model_7299 |
| `2918df8f…` | 4 Nov | Phase 3 stage 4 (yaw robustness), implemented only |
| `0cf2df6b…` | 5 Nov | Phase 4 teacher–student + symmetry (`rl/teacher_student.py`, `rl/symmetry.py`) |
| `5e2fa7ad…` | 5 Nov | Phase 5 high-speed tasks |
| `2dcdfce3…` | 6 Nov | submits the Phase 5 student fine-tune model_3999 |
| `ba30f8c9…` | 6 Nov | overview doc `docs/baseline_to_teacher_student.md` |
| `0d1edca3…` | 7 Nov | Phase 6 / 6b code and docs |
| `e01e851f…` | 13 Nov | `runs/p8_4400`, `runs/p8_4400_mirror`, `runs/p10_400` with `tests/sprint_70.csv` |
| `f247ed79…`, `39f9f5b4…` | 16 Nov | card rewrite; adds `model_4400_mirror.pt` |
| `e08acad3…` | 22 Nov | `runs/p13_3500` + sweep CSVs (including the p8_mirror v9 / v6 reference sweeps) |
| `9cc3bb35…` | 23 Nov | `runs/p14_1500` |
| `6e996821…` | 25 Nov | `runs/p15_1500`, `runs/p16_1000` + older and latest sweep CSVs |

---

## 2. Experiment ledger

There is one training seed (42) per run throughout. "From" is the warm-start parent.

| # | Run / checkpoint | From | Iterations | Tier | Key result | Source |
|---|---|---|---|---|---|---|
| 1 | P2 `p2_run5/model_3500` (teammate) | scratch | 3500 | TRAIN/EVAL | 3.55 m/s at a 4.0 command (3.64 with 10 kg); 8/10 cm stairs fail | `runs/p2_run5/test_suite/*/summary.csv` |
| 2 | P3 `p3_s1d/model_4299` (teammate) | model_3500 | 4299 | TRAIN/EVAL/SUB | 2.95 m/s at 3.0; 10 cm step crossed | `runs/p3_s1d/test_suite/summary.csv` |
| 3 | P3 stage 2 `model_5800` (teammate) | model_4299 | to 5800 | DOC | hop gait, 12 steps of 8 cm | CHANGES.md |
| 4 | P3 `p3_s3/model_7299` (teammate) | model_5800 | to 7299 | TRAIN/EVAL/SUB/ORG | 20-step stairs (sim-to-sim); **3.7 m/s on the 6 Nov board** (team transcription) | `runs/p3_s3/tests/*.md`; leaderboard note in another team branch's log |
| 5 | P4 teacher `2026-11-05_04-04-20_p4_teacher` | model_7299 | 3000 | DOC (no run folder) | — | path recorded in the P4 fine-tune checkpoint |
| 6 | P4 student (distillation) | P4 teacher 2999 | 2500 | DOC | BC loss 0.025 → 0.009 | docs/phase4 |
| 7 | P4 fine-tune `2026-11-05_12-57-48_p4_student_ft/model_3999` | P4 student | 3999 | TRAIN/EVAL | team proxy: 3.32 m/s best 1 s, 30.88 s | workspace checkpoint; team proxy CSV |
| 8 | P5 teacher `2026-11-05_19-19-43_p5_teacher/model_5998` | P4 teacher 2999 (resumed) | 3000 → 5998 | TRAIN | training cap 5.8; ≈4.26 m/s near the cap | workspace checkpoint (recomputed from curriculum windows) |
| 9 | P5 student `2026-11-05_22-30-53_p5_student/model_2499` | P5 teacher | 2499 | TRAIN/EVAL | proxy 4.08 m/s, 25.32 s; 100 m course at 6.0: 24.60 s | workspace |
| 10 | **P5 fine-tune `2026-11-06_00-24-51_p5_student_ft/model_3999`** | P5 student | 3999 | TRAIN/EVAL/**SUB** | proxy 3.92 m/s, 26.36 s; final law 3.85 m/s, 26.8 s | `submission/final.pt` (SHA-256 `01a07c86…`) = the workspace JIT |
| 11 | P6 teacher (5998 → 11997); P6b student 3999; P6b fine-tune 7999 | P5 teacher | — | DOC only | P6b 4.34 m/s at a 4.3 cap | `docs/phase6_*.md` |
| 12 | P7, P7b (`model_9999` claimed) | ? | — | IMPL by reference / DOC | "5.0 m/s, yaw drift 6.5°/s" | module names in the p8 YAML; p8 Changes.md |
| 13 | **P8 `2026-11-11_17-46-59_p8/model_4400`** | unknown (scratch or P7b) | 4400 of 8000 | TRAIN/EVAL | S70: 4 falls, 4.48 m/s flat | `runs/p8_4400/` |
| 14 | **`p8_4400_mirror`** | p8_4400 (same weights) | 0 | EVAL/SEL | S70: 0 falls, 0–1° flat drift | `runs/p8_4400_mirror/` |
| 15 | P10 run `2026-11-12_18-50-35_p10` | p8_4400 | — | DOC (discarded: exam bug) | — | p10 Changes.md |
| 16 | **P10 `2026-11-12_20-54-15_p10/model_400`** | p8_4400 | 400 of 4000 | TRAIN/EVAL | S70: flat 4.73 m/s, 3 falls | `runs/p10_400/` |
| 17 | P11, P12 | ? | — | IMPL by reference / DOC | P12 from scratch stalled at about 3.5–4 m/s | workspace env.yaml; p13 Changes.md |
| 18 | **P13 `model_3500`** | p8_4400_mirror | 3500 of 6000 | TRAIN/EVAL | SW114 102 · 5.80 · 18.29 s | `runs/p13_3500/` |
| 19 | **P14 `model_1500`** | p13_3500 | 1500 of 2500 | TRAIN/EVAL | SW114 105 · 5.75 · 18.49 s | `runs/p14_1500/` |
| 20 | **P15 `model_1500`** (and `model_1000`, not packaged) | p14_1500 | 1500 of 2000 | TRAIN/EVAL | SW114 107 · 5.43 · 19.86 s; latest 96/107 | `runs/p15_1500/` |
| 21 | **P16 `model_1000`** | **p15_1000** | 1000 of 5000 | TRAIN/EVAL | SW107 100 · 5.54 · 19.01 s; latest 95/107 · 5.67 · 18.58 s | `runs/p16_1000/` |
| 22 | P16 checkpoints 2500 / 2600 / 3800 | same run | — | DOC | 71 / 93 / 97 of 107 (rejected) | p16 card |
| 23 | P16d `model_1600` (measured-curve training, cap 7 m/s) | unknown | — | TRAIN (workspace) / EVAL | final law: 4.94 m/s held, 21.22 s | workspace teammate copy; team eval folder `analysis/manit1600_eval/` |
| 24 | P16g / P16h | — | — | teammate PDF only | p16h_1400 137/150 on a 150-run suite | workspace PDF (not audited) |
| 25 | Final-law re-check (this report) | — | — | EVAL | §6 | `analysis/report_manit_fl/` |

---

## 3. Checkpoints, exports and deploy mapping

The SHA-256 values in every run card were recomputed and match the committed files.

| Run | Checkpoint (.pt) | Deployed JIT | Deploy `lin_vel_x` / `ang_vel_z` | Inputs | Actor |
|---|---|---|---|---|---|
| p8_4400 | `ab5c08d5…`, iter 4400 | `a75859eb…` (`_ExportPhaseModel`) | [−1, 9.0] / ±1.0 | 24 × 60 = 1,440 | PhaseAdaptiveModel |
| p8_4400_mirror | `ab5c08d5…` (byte-identical to p8) | `4fe9b279…` (`_ExportMirrorPhaseModel`) | same | 1,440 | p8 + test-time mirror |
| p10_400 | `63c29f56…`, iter 400 | `580a46a8…` | same | 1,440 | MirrorPhaseAdaptiveModel |
| p13_3500 | iter 3500 | `f5b6b3bc…` | [−1, 9.5] / ±1.0 (identical deploy.yaml for p13–p16) | 1,440 | MirrorPhaseAdaptiveModel |
| p14_1500 | iter 1500 | `2d95623c…` | same | | |
| p15_1500 | iter 1500 | `13782b33…` | same | | |
| p16_1000 | iter 1000 | `265f55a9…` | same | | |
| `submission/final.pt` @ tip | P5 fine-tune model_3999 | `01a07c86…` | [−1, 4.0] / ±1.0 | 1,440 | Phase 4 StudentModel |

**Deploy caps vs attained speed.** The p8–p16 deploy caps (9.0 and 9.5 m/s) are training envelopes. Attained speeds are
4.5–6.4 m/s.

**Mirror wrapper check.** Recomputed from the JITs:
- max |mirror JIT − ½[p8(s, φ) + M_a p8(M_s s, φ+π)]| = 4.8 × 10⁻⁷;
- equivariance error is 3.6 × 10⁻⁷ for the mirror JIT and 6.28 for the plain p8 JIT.

**Gait clock.** Internal buffer advanced at clip(1.6 + 0.4|vx_cmd|, 2, 4) Hz, later up to 5.2 Hz in p13, with a
`reset()` method.

Lineage evidence for Phases 13–16, beyond cards and change notes:
- relative actor-weight distances: p8m–p13 0.506; p13–p14 0.229; p14–p15_1500 0.242; p15_1500–p16 0.145 (the smallest);
- per-checkpoint curriculum state matches the cards.

`agent.yaml` has `resume: false` in every run, so the warm starts are recorded only in the cards.

---

## 4. What the blind student can infer (Phase 4/5 teacher inputs vs student observations)

| Teacher privileged input | Student (24 frames of proprioception + velocity estimate) |
|---|---|
| true base velocity | mostly: concurrent estimator; degrades with slip or flight |
| wheel contact / air time | partly: wheel-speed and joint-velocity transients |
| contact forces | weakly: PD tracking error only |
| payload mass, COM, inertia | partly: steady joint offsets and pitch bias over 0.48 s; mass and COM confounded |
| wheel friction (per episode) | weakly: only during slip |
| push force / constant yaw moment | push after the fact; yaw moment slowly via persistent yaw error |
| height scan, terrain patches | no (blind); reactive only |

---

## 5. Scenario sweeps: definitions, versions and recomputation

**Older sweep (SW114 / SW107).**
- Scripts: a teammate's `eval_scenario_dhav1w.{sh,py}` as first committed on the split-architecture branches (`143ee7e`,
  identical to `2fddbd5`), with the starter `_actuator.py`.
  - **Motor law L0**: legacy linear, full braking.
  - **Pass**: no fall (70° or trunk contact), no self-collision, distance completed.
- The 12-column CSV aggregator is not committed.

**Latest sweep (SW107-latest).**
- The same teammate's evaluator from `290a42e` onward (23 Nov, another team branch).
- **Motor law L1**: measured motoring curve, full plateau braking ("no braking data yet").
- Uses the 27-column `_sweep_summary.py` format, which adds two rules:
  - push recovered within 4 s (|v error| under 0.2 m/s held for 0.5 s);
  - never left the track.

**Both sweeps.**
- Command = deploy max (9.5 m/s); `--heading-hold line` on dashes, payload, G and pushes.
- One run per deterministic case and 3 seeds for random cases.
- Neither uses the judges' final flipped-braking law.
- Neither evaluator script is committed on `origin/manit`, although the cards' reproduction commands call them.

**"Held" and 100 m time.**
- **Held** = the highest speed sustained for 0.5 s: the maximum over 0.5 s windows of each window's minimum.
- **100 m time** = `A:dash_flat` seed 0, a single run.

**107 vs 114.** The seven removed runs are `C:m25_{none, x+7, x−7, y+7, y−7, z+14, corner}`: 25 kg payload, one seed
each. The reason is a team decision on 24 Nov to train and score payloads only up to 20 kg. This differs from another
team branch's rule, which removes everything above 10 kg and leaves 93 runs.

**Per-group passes, recomputed (out of 114).**

| Group (n) | p13 | p14 | p15_1500 | p16_1000 | p15 latest | p16 latest |
|---|---|---|---|---|---|---|
| A dash (4) | 4 | 4 | 4 | 4 | 4 | 4 |
| B control (11) | 11 | 11 | 11 | 11 | 11 | 11 |
| C payload (28) | 26 | 27 | **28** | 26 | 27 | 27 |
| D pushes (23) | 23 | 23 | 23 | 23 | **19** | **19** |
| E terrain (18) | 14 | 16 | 17 | 17 | **18** | 16 |
| F friction (10) | 10 | 10 | 10 | 10 | 10 | 10 |
| G sim-to-real (11) | 11 | 11 | 11 | 11 | 11 | 11 |
| H stacked (9) | 3 | 3 | 3 | 3 | 2 | 3 |
| **Total** | **102** | **105** | **107** | **105** | **102** | **101** |

**Selected per-case results** (mean held m/s; passed/n).
- **10 cm step:** p13 0/3 → p14 3/3 → p15 and p16 3/3.
- **10 cm blocks:** 2/3 in each older sweep. Latest: p15 3/3, p16 1/3 (two left the track).
- **25 kg corner:** p13 too slow; p14 fell; p15 passes; p16 fell. This case is excluded from SW107.
- **30 ms latency** (held m/s): p13 5.88, p14 6.02, p15 5.01, p16 5.82. All pass.
- **μ = 0.3 friction** (held m/s): p13 5.56, p14 5.47, p15 4.75, p16 5.32. All pass.

**Failure modes, out of 114.**

| | p13 | p14 | p15 | p16 | p15 latest | p16 latest |
|---|---|---|---|---|---|---|
| falls | 8 | 9 | 7 | 7 | 5 | 7 |
| self-collision | 6 | 6 | 3 | 3 | 3 | 3 |
| push not recovered | n/a | n/a | n/a | n/a | 5 | 6 |
| left the track | n/a | n/a | n/a | n/a | 4 | 4 |

**Card discrepancies.**
- Payload-group speeds in the p16 card mix 28-run and 21-run averages: 4.77 vs 4.94 m/s for the same CSV.
- The p16 change notes quote flat dashes of 5.85 / 5.81 / 5.28 m/s, which do not match the CSVs (5.80 / 5.75 / 5.26 m/s).

### 70-run sprint (S70)

**Tool and settings.**
- The tool is a teammate bundle `scripts/sprint_eval/` from another team branch (`e8aae99`, 12 Nov). It is not committed
  on `origin/manit`.
- Motor law L0. Evaluation wheels use condim 6 with rolling friction, while training wheels were condim 3, μ 0.6.
- No heading help, payload, noise or latency.
- The time limit is min(75, 100/(0.35·v) + 6) s, which is **53.6 s at 6 m/s**, not the 75 s the cards state.
- The harness never calls the policy's `reset()`, so the gait-clock phase carries over between runs in a worker.

All 70 rows of all three CSVs are in scope (0 error rows). Every card figure recomputes exactly. Under the stricter
"clean" definition used by another team branch (fell, trunk contact or not finished), the failure counts are 12 / 8 / 11.

---

## 6. Final-law re-check (this report; raw-verified)

**Setup.**
- Policies and deploy files were extracted with `git show origin/manit:runs/<run>/…`.
- Evaluator: the working-tree `scripts/eval_scenario_dhav1w.py` (uncommitted; it adds `--leg-curve` and `--leg-brake`).
- Each run is a fresh process, so the gait clock starts at phase 0.
- Outputs: `analysis/report_manit_fl/<run>/<case>/metrics.json`. There are 36 runs for Phases 8–16 and 5 for the
  submission (`submission_3999/`).

**Case keys.**
- `lin60`: L0 at 6 m/s.
- `fl60`, `fl70`: L2 at 6 and 7 m/s.
- `pj60_s{0,1,2}`: L2 + obs noise 1 + encoder bias 0.015, seeds 0–2.
- Submission: `lin40`, `fl40`, `pj40_s*` at 4 m/s.

Flat ground, 100 m from standing, heading hold off. All 41 runs finished, with no fall, self-collision or body contact.
Full values are in report §4.3.

---

## 7. Influences: where each first appears

| Idea | First appears (origin/manit) | Author | Controlled evidence |
|---|---|---|---|
| Concurrent velocity estimator [4] | `acb50e1` `rl/estimator.py:3` | teammate | none |
| AER-style energy [13] | `9e5ce5d` `mdp/rewards.py` `cot_efficiency` (≈ l. 500–518) | teammate | none |
| CTBC-style riser trigger [10] | `9e5ce5d` `rewards.py` `riser_state` (≈ l. 567–600) and the related terms | teammate | none (bundled before/after) |
| Nominal wheel-speed feed-forward [6] | `74b304e` `rl/estimator.py:32` | teammate | none |
| Teacher–student + DAgger [23, 5] | `0cf2df6` `rl/teacher_student.py` | branch author | none |
| Mirror augmentation [3] | `0cf2df6` `rl/symmetry.py` | branch author | none |
| Fall-adaptive BC weight ("in the spirit of" TGRL [26]) | `0d1edca` `rl/phase6_guidance.py:34` | branch author | none |
| CaT [2], extrinsics regression [25], gait clock, imitation→relaxation [24] | p8 configs (`e01e851`); code not committed | branch author | none |
| Test-time mirror averaging with clock phase + π | `e01e851` `runs/p8_4400_mirror` (JIT) | branch author (formula from a teammate) | **yes**: same weights on S70 |
| Speed-scheduled propulsion (`beyond_roll_speed`, relative-error exam) | `5e2fa7a` `mdp/phase5_rewards.py:49` | branch author | none; adopted by another team branch |
| Stance stroke, retraction, wheel brake / air-time terms | p10 / p13 configs | other team branches → this branch | none |

**Citation corrections.**
- **AER:** AER adds its energy term to the motion reward. A teammate's notes call it multiplicative. The branch multiplies
  it by a tracking kernel, which is the team's own variation.
- **CTBC:** CTBC triggers on xy force above 30 N for 3 frames and drives a feedforward lift. The branch version is
  reward-only, uses an xy/z force ratio with a stall gate, and pairs leader and follower legs per axle.
- **TGRL:** the branch's adaptive weight is not TGRL's mechanism.

---

## 8. Environment and reproduction

**Environment.**
- Python 3.12, mjlab 1.5.3, MuJoCo 3.10, rsl-rl-lib 5.4.0, PyTorch (per the cards).
- 4096 parallel environments on a GPU.
- Re-checks were run on CPU.

**Commands.** "Verified" means re-run for this report.

| Purpose | Command | Status |
|---|---|---|
| Final-law dash | `python scripts/eval_scenario_dhav1w.py -p <policy_jit.pt> --deploy-cfg <deploy.yaml> --leg-curve measured --leg-brake mirror --heading-hold off --cmd-vel 6.0 0 0 --distance 100 --duration 40 --seed 0 [--obs-noise 1 --encoder-bias 0.015] --out <dir>` | **verified** (41 runs; evaluator from the working tree of another branch) |
| Legacy-law dash | same with `--leg-curve linear` | **verified** |
| Recount of every CSV figure (S70, SW114, SW107, latest) | pandas / `csv` over `runs/*/tests/*.csv` | **verified** |
| Mirror-wrapper equivalence | load both JITs, compare outputs with mirrored inputs and phase + π | **verified** |
| Scenario sweep (per card) | `scripts/eval_scenario_dhav1w.sh runs/p16_1000/model_1000_jit.pt` | recorded; **script not on the branch** |
| Single sweep case (per card) | `python scripts/eval_scenario_dhav1w.py --policy runs/p16_1000/model_1000_jit.pt --cmd-vel max 0 0 --distance 100 --heading-hold line` | recorded |
| 70-run sprint | `python scripts/sprint_eval_dhav1w.py --policy <jit> --vmax 6.0` (teammate bundle) | recorded; **tool not on the branch** |
| Training | `scripts/train_phase16.sh` (`--num_envs 4096`, warm start `p15_1000`); equivalents for Phases 8–15 | recorded; **scripts and Phase 7–16 code not committed** |
| Phase 4/5 training | the tasks registered in `0cf2df6` / `5e2fa7a` via `scripts/mjlab/train.py --task … --warm_start …` | recorded |

---

## 9. Evidence gaps that affect the submission

1. **Phases 7–16 cannot be reproduced from the branch.**
   - The training modules (`phase7_adaptive.py`, `phase7b_model.py`, `phase8.py` … `phase16.py`, `phase10_model.py`), the
     training scripts and both evaluators are absent.
   - The committed `rl/symmetry.py` would raise an error on the `gait_phase` term, so the training-time clock mirroring is
     unverified.
2. **The Phase 16 parent `p15_1000` is not packaged.** Its numbers exist only in cards, and the lineage cannot be checked
   by weights.
3. **Motor law.**
   - All training used the legacy linear law.
   - The sweeps used L0, or L1 with full braking.
   - Only this report's flat dashes use the judges' final law. Under it, the Phase 13–16 knees exceed the zero-torque
     speed by 2–6 rad/s.
   - No robustness sweep exists under the final law.
4. **Heading hold.** It was on in every sweep, but the hidden simulation has no heading controller. The effect on pass
   counts is unmeasured.
5. **Statistics.** Single seeds and single-run sweeps; checkpoints are selected on the reported suite. Phase 14
   checkpoints spanned 57–105 of 114.
6. **Submission.** The branch's `submission/` holds the 6 Nov Phase 5 model. No Phase 8–16 model was ever submitted or
   officially scored. The only organizer number, 3.7 m/s, is for an inherited model and comes from the team's own
   transcription.
7. **Phase 9.** No evidence that it exists. Phase 8's initialisation, from scratch or from 7b, is undetermined.
8. **Later work outside git.** P16d, P16g and P16h exist only in workspace copies and a teammate PDF, and are not audited.
9. **No hardware runs and no onboard timing** for any model on this branch.
10. **Anonymity.** The branch name, some workspace folder names and a TensorBoard filename in `runs/p2_run5` contain
    personal identifiers or a machine name. The report text avoids them. The team should check the fork before sharing.
