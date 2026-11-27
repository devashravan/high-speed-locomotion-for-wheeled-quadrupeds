# Plan: distil A10's speed into our MoE policy without losing its robustness

Date: 2026-11-27. Branch `Arpit_MoE`. Nothing in this plan is built or trained yet.

**Data used:**
- `analysis/scenario_sweep_dhav1w/stages_measured/` (93-case measured-curve sweeps, ≤ 10 kg).
- `runs/a10_200/a10_200/` (`model_200.pt`, `_jit.pt`, `params/`).
- `MOE_IMPLEMENTATION_REPORT.md` up to M.34 (from `origin/Arpit_MoE`, 10 commits ahead of this checkout).

---

## 1. The two teachers

### 1.1 Which of our checkpoints: `csw_sprint_10800`

Measured motor curve, 93 cases. Ranked by self-collisions, then falls, then E+H passes, then flat dash. Knee overspeed is dropped from the ranking (M.33: every checkpoint passes 12.15 rad/s on all E/H runs, so it can't separate them).

| checkpoint | pass | self-coll. | falls | E | H | flat dash s | held / peak m/s | uneven dash s0/s1/s2 | wheel / leg at torque limit (dash) |
|---|---|---|---|---|---|---|---|---|---|
| **csw_sprint_10800** | **85** | 8 | **0** | 15 | 4 | 19.02 | 5.47 / 5.60 | 22.9 / 23.2 / 23.3 | 27 % / 19 % |
| csw_sprint_10000 | 83 | 8 | 2 | 12 | 5 | **18.96** | **5.49 / 5.64** | 23.8 / 23.4 / 23.1 | 18 % / 11 % |
| only_stride_9299 | **89** | **4** | 3 | **18** | 5 | 20.38 | 5.09 / 5.24 | 23.8 / 24.2 / 24.4 | **99 %** / 6 % |
| clear_6800 | 80 | 13 | 3 | 11 | 3 | 19.12 | 5.38 / 5.55 | 22.8 / 23.5 / 22.8 | 99 % / 22 % |

**Per-case failures** (from each case's `metrics.json`, `scratchpad/cand_compare.py`):

- **csw_sprint_10800 never falls.** Each of its 8 failures is a brief same-side front–rear wheel touch: `FL|RL` or `FR|RR`, 6–89 ms.
  - Cases: `mixed` ×3, `stack_bars` ×3, `stack_uneven` s0/s1.
  - On `stack_uneven_s0` (plot) the trunk stays within ±15° the whole run. It fails only on a 0.089 s wheel touch at 2.0 s.
- **csw_sprint_10000** has two terminal failures:
  - `blocks_10cm_s0`: unfinished at 12.2 s.
  - `stack_bars_s0`: pitch fall at 37.9 s.
  - Plus three wheel touches on blocks.
- **only_stride_9299** is the only checkpoint with E 18/18. But:
  - It falls by pitch within about 2 s on all three `stack_bars` seeds.
  - Its wheels are torque-limited 99 % of the dash. Under xTerra's thermal derating that saturation is the worst case (M.34).
  - It is 1.36 s slower on the dash.
- **clear_6800** falls by roll on `stack_bars`, with the thigh touching the trunk, and its wheels are saturated as well.

**Why 10800 is our teacher:**
1. It has the most passes among checkpoints that keep the wheel rules.
2. It has no falls at all.
3. All of its failures are one fault, the same-side wheel touch, which is a geometry problem the distillation must not make worse (section 4.4).
4. Its flat dash is only 0.06 s slower than 10000's.
5. It is the last ancestor with the same network as the student. It resumes strictly onto any task that keeps the actor and critic inputs, so the student can start from it.

**Not chosen:**
- **only_stride_9299**, as a second "terrain" teacher: its wheel labels are saturated and its gait is slower. Mixing per-column gaits is the risk Barkour avoids with clean per-context data. It is kept as an optional ablation in section 7.

**What 10800's dash plot shows** (`stages_measured/csw_sprint_10800/A/dash_flat_s0/timeseries.png`):
- With the command at 6.0, the robot reaches ~5.5 m/s by 2.5 s and stays there.
- Roll and pitch stay within ±2°.
- Power is 750–1100 W.

This is the steady-state shortfall of M.30: 0.5 m/s below the command, with the motors not saturated. The limit is the gait, not the actuators. That is exactly what A10 has and 10800 lacks.

### 1.2 A10 (`runs/a10_200/a10_200`)

**Origin:** the teammates' split-VPIES ladder, stage A10 ("sprint", commit `5dd0594` on `origin/shravan_split_arch2`), run `a10_sprint`, `model_200` of 600. M.30/M.31 quote the ladder's own measurement: A8b held 5.91 m/s and A10 held **6.09–6.18 m/s**.
- **Unverified here:** that figure cites `phase2_split_vpies_progress.md` §7, but the committed copy of that doc stops at A6.
- **How the ladder measured:** plain MuJoCo runs, 8 s per command (doc §1).
- **Turning at speed, from the same doc** (§4.7, A6): yaw held 0.04 rad/s for a 1.0 command at 4.5 m/s. This is why turns stay with 10800 in the routing. The cost, from the same ladder: pitch sd 0.28 → 0.64°, roll sd 0.69 → 1.06°, and the front thigh moving back (peak 57.5 → 60.9°), which closes the same-side wheel gap from 11.8 to 10.6 cm.

**Interface check** (`params/deploy.yaml`, against our `runs/stage_cands/*/deploy.yaml`):

| item | A10 | ours | consequence |
|---|---|---|---|
| per-frame obs (7 terms, 60 values) | twist, ang vel ×0.25, gravity, joint pos (no wheels, biased), joint vel ×0.05, last action, pose | identical (names, scales, noise, order) | A10 can label our states |
| history | **50** frames, term-major, oldest first | 12 | A10 needs its own 50-frame obs group; our 12 frames are the last 12 of it |
| actions | 16, same order, scales 0.125 / 0.25 / 0.25 / 5.0, wheel clip ±45, raw clip 100 | identical | labels are directly comparable |
| network | `SplitVpiesActor`: CNN on the long history, separate wheel and leg paths, internal wheel feed-forward, `wheel_target_max` 42 | `MoeActor` (2 experts, 512-256-128) | the student stays ours, and A10 is only a frozen JIT. Checked: `model_200_jit.pt` maps (1, 3000) → (1, 16), so the teammates' code isn't needed |
| obs normalisation | off | off | raw obs into both |
| **leg motor in training** | DC line from `deploy.yaml` (hip/thigh 19.03 rad/s, knee 9.52), no measured curve | xTerra's measured curve | **A10 has never run on the motor the judge uses.** It must be measured on it first (Phase 0) |
| leg latency | 1–4 steps | 1–3 steps + 5–15 ms | similar |
| episode, terrain | 8 s; 4 sub-terrains (0.3 / 0.3 / 0.2 / 0.2) | 20 s, 40 m tiles, 6 columns incl. judge bars/potholes | A10 has seen less terrain. Expect weak labels off the flat |
| payload | 0–15 kg, COM ±7/±7/+14 cm | 10–15 kg, 25 % none | similar |
| deploy limits | vx −1..5.8, vy ±0.8, wz ±1.5 | vx 6.0 sweep file | |

---

## 2. What the literature says, and what we take from it

Sources were checked by a research pass. **[V]** = read in the paper, **[M]** = from memory, to re-check.

| Paper | What it shows | What we take |
|---|---|---|
| Czarnecki et al., *Distilling Policy Distillation*, AISTATS 2019, arXiv:1902.02186 [V] | Student-driven data recovers the teacher's return ~3× faster than teacher-driven data. With an imperfect teacher, gate the distillation loss to states where the teacher is better (Prop. 2), or add the teacher's value as reward shaping. | The student drives the rollouts. A10's labels are used only where A10 is measured to be better. |
| Ross et al., *DAgger*, AISTATS 2011 [M] | Student-driven rollouts labelled by the teacher bound compounding error by O(Tε). β = 1 on the first iteration only is enough for the guarantee. | A short teacher-driven start (section 3.4), then student-driven. |
| Lee et al. 2020 (arXiv:2010.11251); Miki et al. 2022 (arXiv:2201.08117); Agarwal et al. 2022 (arXiv:2211.07638); Cheng et al., *Extreme Parkour*, 2023 (arXiv:2309.14341) [V] | Action-MSE DAgger on student rollouts, the student initialised from the teacher. Miki: switching noise or terrain on abruptly spikes the loss, so ramp it. Extreme Parkour: feeding raw student predictions caused "catastrophic distribution drift". | Start from 10800's weights. Ramp A10's share in; no step changes. |
| Caluwaerts et al., *Barkour*, 2023 (arXiv:2305.14654) [V]; Zhuang et al., *Robot Parkour Learning*, CoRL 2023 (arXiv:2309.05665) [V] | Several specialists into one generalist. Each state is labelled by **one** teacher, chosen by context (terrain or obstacle type), never an average. The generalist scored slightly below the specialists (0.73 vs 0.77) but switched between skills more smoothly. Barkour: 10 % of the data was as good as 100 %. | **Hard routing by context:** commanded speed + terrain column + disturbance state. A10's trot and ours are not averaged. |
| Schmitt et al., *Kickstarting*, 2018 (arXiv:1803.03835) [V] | PPO/IMPALA loss + λ·H(π_T‖π_S) on the student's own trajectories. One λ per teacher. A constant λ plateaus at the teacher's level; a fast linear decay to 0 was best. Pure distillation without the RL loss was worse, and the gap grew. | **The core of the plan:** PPO on our reward plus a per-teacher BC term that decays. |
| Wołczyk et al., *Fine-tuning RL is secretly a forgetting mitigation problem*, ICML 2024 (arXiv:2402.02868) [V] | Fine-tuning forgets skills in states it stops visiting. A kickstarting KL to the pre-trained policy on the current states (weight 0.5, slow decay) keeps them. BC on stored states is better when coverage is missing. | A small **retention** term toward frozen 10800 on every non-sprint state, so terrain, push and turn skills survive while the sprint changes. |
| Weihs et al., *ADVISOR*, 2021 (arXiv:2007.12173) [V]; Shenfeld et al., *TGRL*, ICML 2023 (arXiv:2307.03186) [V] | Down-weight imitation where the student cannot follow the teacher (ADVISOR: w = exp(−α·KL)), or adapt the teacher weight so reward return never drops below a reward-only policy (TGRL). | Per-state down-weighting when A10's label is far from anything the 12-frame student can do (section 4.3). TGRL's adaptive λ is the fallback if the fixed decay fails. |
| Uchendu et al., *Jump-Start RL*, ICML 2023 (arXiv:2204.02372) [M] | A guide policy drives the first h steps, then the learner takes over, and h shrinks as the learner improves. | 10800 never reaches 6 m/s, so the student never sees those states. A10 drives the run-up in some sprint episodes (section 3.4). |
| Shin et al., *HOUND*, 2023 (arXiv:2312.17507) [V]; Tao et al., *BlackPanther2*, 2026 (arXiv:2609.13289) [V] (already in M.30) | Speed is set by the motor model plus a gait that tracking dominates. | Phase 0 runs A10 on the measured curve before anything learns from it. |
| Huang et al., *MoE-Loco*, 2025 (arXiv:2503.08564) [V]; Yang et al., *MELA*, Sci. Robot. 2020 (arXiv:2012.05810) [A] | Experts specialise by gait. New skills can be added by gating experts. | Our 2-expert MoE already routes by speed band. The fast expert is the natural home of A10's sprint (logged: share of BC loss per expert). |

**Decisions that follow:**
1. **Kickstarted PPO, not pure distillation.**
   - A10 was trained on weaker motors, shorter episodes and other terrain, so its labels are only approximately right in our env.
   - PPO on our reward keeps the judge's rules in force: self-collision termination, wheel rules, knee rule.
2. **The student starts from 10800 and keeps its architecture.** No deploy-contract change, and the critic is already trained.
3. **Hard routing:** each state is labelled by A10, by 10800, or by neither.
4. **Decaying weights:** A10's term decays to 0, and 10800's retention term decays to a small floor.

---

## 3. Method

### 3.1 Student and losses

The student is a copy of `csw_sprint_10800`: MoE actor, H12, its own critic, std-schedule stage 3. It is trained with the csw_sprint reward set and env, plus the two observation groups of 3.2. Per minibatch:

```
L = L_PPO(+ mirror 0.3, + std schedule)                      # unchanged MoeStdSchedulePPO loss
  + λ_B(t) · mean_s[ w_B(s) · ‖ W ⊙ (μ_S(s) − ā_B(s)) ‖² ]   # A10, speed
  + λ_A(t) · mean_s[ w_A(s) · ‖ W ⊙ (μ_S(s) − a_A(s)) ‖² ]   # frozen 10800, retention
```

- `μ_S` is the student's Gaussian mean. The std is not distilled: it stays under the existing std schedule, since the papers train means only.
- `a_A` is the frozen 10800 mean on the same 12-frame obs.
- `ā_B` is A10's output on the 50-frame group, with the wheel dims clipped to ±8 (40 rad/s) to match our wheel rules (M.25, M.34 derating).
- `W` = 1 / action scale range per joint type, so a wheel unit doesn't outweigh 9 leg units. The leg dims carry the gait, so W ≈ 1 on legs and 1/9 on wheels. Check this against the measured per-dim label variance before the run.
- Routing weights `w_B`, `w_A` ∈ [0, 1] per state (3.3).
- Schedules:
  - λ_B: 1.0 for 300 iterations, then linear to 0 by 1500.
  - λ_A: 0.5 → 0.1 floor over 1000.

  Both are provisional. Phase 1 calibrates them from the logged gradient norms (the same procedure as M.21's wheel-mean coefficient): a BC term's gradient should start at about the PPO surrogate's.
- Warm-up: both coefficients ramp from 0 over the first 100 updates, as in WheelMean (M.21, where a step change gave KL 1.08).

### 3.2 Observations (critic and actor unchanged)

- `teacher_a10`: the 7 actor terms, `history_length` 50, the same noise and clip as `actor`. It feeds only the A10 teacher.
- `route`: privileged, not in actor or critic. Per env:
  - commanded vx, vy, wz
  - flat-column flag and terrain row
  - payload mass
  - steps since the last push
  - same-side wheel x-z gap (min of FL–RL and FR–RR)
  - tilt

Because `obs_groups` for actor and critic don't change, `model_10800.pt` resumes strictly, the same test as `tests/test_report_stages.py`.

### 3.3 Routing (hard labels, by context)

| Context | Label | Why |
|---|---|---|
| Flat column, commanded vx ≥ 5.0, \|vy\| ≤ 0.2, \|wz\| ≤ 0.3, payload ≤ 10 kg, no push in the last 1 s, tilt < 15°, same-side wheel gap ≥ 0.19 m | **A10** (`w_B` ramps 0 → 1 from vx 4.6 to 5.0) | A10's measured region (Phase 0 decides the exact bounds) |
| Same as above, but the wheel gap < 0.19 m or tilt ≥ 15° | neither (PPO only) | A10's known fault is the closing wheel gap. Never imitate into our main failure |
| Everything else (vx < 4.6, turns, lateral, terrain, pushes, payload > 10 kg) | **10800** (retention) | the robust teacher's region |
| Standing, zero command | 10800 | |

**Value gate (Czarnecki Prop. 2), applied offline:** Phase 0 measures A10 and 10800 in each (column × vx bin × payload) cell. Cells where A10 falls or self-collides more than 10800 get `w_B = 0`. A10's critic is in another reward scale, so it can't be used online.

### 3.4 A10-driven run-ups (Jump-Start)

- **The problem:** student-driven sprints sit at 5.5 m/s, so A10's labels are seen only on 10800's slow-gait states. The 6+ m/s states are never visited.
- **The run-up:** in a share p of flat-sprint episodes, A10 drives the first h seconds (it accelerates to its own gait), then the student takes over at speed.
  - p: 0.3 → 0 over 600 iterations.
  - h: 3 s, shrinking to 1 s.
- **Masking:**
  - Teacher-driven steps are masked out of the PPO surrogate and the entropy term: they are off-policy.
  - They are kept for the A10 BC term. This is DAgger with a decaying β.
  - The critic does not learn from them (masked), to avoid learning A10's state values under a policy it isn't.
- **Related:** this is the Jump-Start version of the RSI idea (M.6). RSI from the TO did not hold, because the TO stride isn't sustainable in the sim (M.12). A10's stride is a sim policy that holds 6.1 m/s, so the handover state is a feasible one.

### 3.5 Training length and LR

- 2500 iterations, resumed from 10800 with `--learning_rate 1e-5` (adaptive, KL 0.01).
- Checkpoints every 100, so the sweep can pick before the regression seen in every line (M.23 / M.33: later is worse again).

---

## 4. Phases and gates

### Phase 0: measure A10 in our evaluator and our env (no training)

1. **Scenario sweep of A10:** `eval_scenario_dhav1w.sh` with `--actuator-model measured` and a deploy file at vx 6.0 (`make_sweep_deploy.py` on A10's `deploy.yaml`), plus a second sweep at vx 6.5.
   - The evaluator reads `history_size: 50` from the deploy file. First confirm on one case that it stacks 50 frames: the run must not error and must match the dash time the ladder reports, about 6.1 m/s.
   - Also sweep A10 on the DC model (`auto`), since that is the model it was trained on.
2. **Same-states probe** (new `teacher_probe.py`, CPU): roll the student-to-be (10800) in the csw_sprint env and record both teachers' outputs.
   - Per (column × vx bin × payload) cell: survival, self-collision, held speed, wheel peak, same-side wheel gap, and ‖W(a_B − a_A)‖.
   - The same cells with A10 driving.
   - This gives the routing table of 3.3.
3. **History check:** our `actor` group equals the last 12 frames of `teacher_a10` (exact tensor equality). A10's JIT on `teacher_a10` reproduces the evaluator's actions on one recorded case.

**Gate to Phase 1:**
- A10, on the measured curve, holds ≥ 5.9 m/s on the flat dash.
- It has no self-collision on the flat dash or on flat C (≤ 10 kg) cases.

If A10 self-collides on flat ground at speed, its labels would teach our main failure. Stop and report instead of training.

### Phase 1: build and verify (CPU, per the working rules)

New files only, at the paths CLAUDE.md §4 gives:

| File | Content |
|---|---|
| `xterra_loco/mjlab/rl/multi_teacher_ppo.py` | `MoeKickstartPPO(MoeStdSchedulePPO)`: frozen teachers (A10 JIT, 10800 actor copy), routed BC terms, λ schedules + warm-up, teacher-driven run-up masks; logs `kick/bc_a10`, `kick/bc_ret`, `kick/share_a10`, `kick/share_teacher_driven`, `kick/gap_a10_bin*`, `kick/bc_grad_norm_*`, per-expert BC share |
| `xterra_loco/mjlab/rl/config.py` | `MoeKickstartPpoCfg` (teacher paths, λ schedules, routing thresholds, run-up p/h) |
| `xterra_loco/mjlab/tasks/velocity/mdp/observations.py` | `route_info` term (3.2); the wheel-gap term reuses `leg_pair_clearance_xz`'s geometry |
| `config/dhav1w/…_clear_stack_wheel_speed_sprint_kick_a10_h12_env_cfg.py` | csw_sprint env + `teacher_a10` + `route` groups; A10 run-up hook |
| `config/dhav1w/moe_fly_trot_kick_a10_rl_cfg.py` | Settle RL cfg with the new algorithm |
| `__init__.py` | task `…ClearStackWheelSpeedSprintKickA10H12BlendXml-Dhav1w-Phase1`, experiment `mjlab/dhav1w_moe_speed_unlock_scratch` (same log folder as its parent) |
| `tests/test_kick_a10.py` | see below |

**Tests:**
- The history slice equals the actor group.
- A10's JIT reproduces the evaluator's actions.
- Routing: each table row is hit by a synthetic state.
- λ = 0 gives the parent's loss exactly.
- Warm-up.
- Masked steps contribute nothing to the surrogate or the value loss.
- Strict resume of `model_10800.pt`.
- The deploy contract is unchanged (`_assert_dhav1w_deploy_contract`, `deploy.yaml` diff against csw_sprint's is empty).
- `--learning_rate 1e-5` gives a first-update KL < 0.05 (as M.21).

**Smoke run:** 20 iterations, 256 envs. Calibrate λ_B and λ_A from `bc_grad_norm` against the surrogate's.

**Prerequisite:** this checkout is 10 commits behind `origin/Arpit_MoE` (M.23–M.34 code). Bring it up to date before building; the local uncommitted changes in `scripts/` and `submission/` need to be kept.

### Phase 2: train (GPU)

One run, resumed from csw_sprint `model_10800`, 2500 iterations.

**Watch in TensorBoard:**
- `kick/bc_a10` falling in the vx ≥ 5 bins.
- The fleet cap above 6.4 with at-cap error < 0.63.
- `Episode_Termination/self_collision` no higher than csw_sprint's 0.51–0.80.
- `front_thigh_back_stop` ≈ 0 (A10 moves the front thigh back).
- `kick/bc_ret` flat (retention works).
- Fast-expert share.

**Stop condition:** self-collision terminations above 1.0 for 200 iterations.

### Phase 3: select by sweep (the training curves have never predicted the sweep: M.10, M.20, M.23)

Sweep every 200 iterations from 9000 on: measured curve, 93 cases, deploy vx 6.0, plus vx 6.5 for the top two. Rank with `rank_sweeps.py --max-payload 10 --max-knee 99`.

**Keep a checkpoint only if all of these hold:**

| Gate | Bar (10800's value) |
|---|---|
| flat dash held vx | **≥ 5.9 m/s** (5.47) |
| passes | ≥ 85 (85) |
| falls | ≤ 1 (0) |
| self-collision runs | ≤ 8 (8) |
| E / H | ≥ 15 / ≥ 4 (15 / 4) |
| B yaw / lateral rms | turn wz ≤ 0.37, lateral vy ≤ 0.09 (M.33 baselines) |
| derating proxy | wheel and leg at torque limit on the dash ≤ 30 % / 25 % (27 / 19 %) |
| uneven dash | ≤ 23.5 s (22.9–23.3) |

**If no checkpoint passes:**
- Keep 10800.
- Report whether speed or robustness failed.
- Use the fallbacks in section 7.

---

## 5. Risks and what checks each

| Risk | Evidence | Check |
|---|---|---|
| A10 behaves differently on the measured curve (trained on the DC line) | M.30: the measured curve made our dashes 0.15–0.25 s faster and changed torque saturation 64 → 21 % | Phase 0 sweep on both models |
| A10's labels close the same-side wheel gap (our only failure in 10800) | ladder: gap 11.8 → 10.6 cm; A10 front thigh 60.9° vs our stop at 62.2° | routing excludes gap < 0.19 m; `front_thigh_back_stop` and the self-collision termination stay in the reward; gate on self-collision runs |
| The 12-frame student cannot represent a 50-frame policy (A10's wheel feed-forward uses 25 frames) | Barkour and Parkour: memory-less students underfit; M.9: H30 phase estimator ignored | `kick/gap_a10` per vx bin after 500 iterations. If the residual stays above the 10800-vs-A10 gap at the start, widen the history to H30 (`history_widen.py`). That is an architecture change: commit with its checkpoint |
| PPO pulls the gait back to 10800's 5.5 m/s optimum once λ_B → 0 | Kickstarting: a constant λ plateaus at the teacher, a decayed one can regress; M.30: effort penalties outweigh +0.1 m/s 17:1 at 6 m/s | csw_sprint's sprint pay and halved effort terms are already in the env; sweep the checkpoint at λ_B ≈ 0.5 as well as later ones |
| Retention term blocks needed changes off-flat | Wołczyk: KS retention can over-constrain | λ_A floor 0.1, only on non-sprint states; ablation λ_A = 0 if speed transfers but terrain doesn't change |
| Teacher-driven steps corrupt PPO | off-policy data in an on-policy surrogate | masks tested in Phase 1; `kick/share_teacher_driven` → 0 by 600 |
| Wheel labels above our 40 rad/s rule | A10 `wheel_target_max` 42 | labels clipped at ±8 action units |

---

## 6. Deliverables and contract

- **Deploy contract unchanged:** same actor, H12, same obs, scales and PD. After selection, set `deploy.yaml`'s vx to the trained envelope (6.0–6.5) per README §1, with `agent.yaml` from the same run.
- **Report:** append M.35 (Phase 0) and M.36 (run + sweep) to `MOE_IMPLEMENTATION_REPORT.md`.

## 7. Fallbacks and options (not in the main run)

1. **Pure DAgger first, then PPO:** the Barkour / Parkour order. Distil both teachers with routed labels for ~500 iterations, then critic warm-up and PPO with decaying anchors. Use it if the kickstart run shows A10's share falling before `bc_a10` does.
2. **Third teacher:** `only_stride_9299` on the E columns (leg dims only; its wheel labels are saturated). Only if the main run keeps speed but stays at E 15.
3. **TGRL-style adaptive λ_B** in place of the fixed decay, if the fixed decay either plateaus at A10 or forgets it.
4. **Student H30** (section 5), if the history gap shows.
