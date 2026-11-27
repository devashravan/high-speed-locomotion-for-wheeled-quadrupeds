# MoE for DHAV-Hy: implementation report

Branch `Arpit_MoE` (from `main` 21d2684). Paper: He et al., *Front. Robot. AI*
13:1788395 (2026). Design rationale and the audit behind it:
[MOE_PHASE0_AUDIT.md](MOE_PHASE0_AUDIT.md).

**Update 2026-11-28.** csw_sprint and the single-change stages trained (M.32) and swept on the measured motor curve
(M.33); attitude penalties, derating and the terrain checked (M.34):
- **Best balanced: csw_sprint_10800.** 85/93, 0 falls, 8 self-collisions, E 15/18, 19.01 s flat dash (5.47 m/s held),
  wheels never above 40 rad/s. It beats clear_6800 (80/93, 19.10 s) on every count.
- **Fastest: csw_sprint_10000.** 18.94 s, 5.49 held / 5.64 peak, 83/93.
- **Most robust: only_stride_9299.** 89/93, E 18/18, 4 self-collisions. But it is 1.3 s slower and its wheels sit at
  their torque limit 99 % of the dash (derating).
- **Every policy back-drives the knee past 12.15 rad/s on every obstacle landing.** The measured curve forces no
  braking there, unlike the deploy-file DC clip. The judge's knee rule and its above-zero-torque motor model need
  confirming with xTerra.
- **Pitch, roll and yaw penalties are not what limits speed:** ~0.06/s at sprint against ~4/s of speed income.
- **The terrain fix exposed the pothole column.** Uneven and bars caps fall to 1 m/s where the training terrain is
  50 % higher than the judge's ~10 cm.
- **The drive and robust stages lost speed;** drop the drive terms.

**Update 2026-11-27 (later).** only_drive swept, plus a speed analysis (M.30):
- **only_drive_7800:** 86/93, 5 self-collisions, E 17/18, 17 knee runs. As robust as the best, but its dash is 1 s slower (20.35 s). The drive terms made the legs push less (legs at torque limit 6 % of the dash).
- **Every sweep so far used the deploy file's motor model** (thigh zero torque at 19 rad/s), not the measured curve training and the judge use (24.3 rad/s). On the measured curve dashes are 0.15–0.25 s faster, and the legs are rarely at their torque limit (12–21 %). Future sweeps: `--actuator-model measured`.
- **What holds top speed at ~5.5 m/s is the gait, not the motors or the speed exam:**
  - The exam already scores only settled tracking (2 s after each command), the acceleration is 4.0 m/s² and the robot settles within 1.2 s. The shortfall at the cap is steady (~0.7 m/s).
  - The thighs use 40 % of their speed and are net brakes (−19 to −26 J/m), mostly on the return swing. The wheels still do 54–61 % of the positive work.
  - HOUND and BlackPanther2 point at limiting the legs by the actuator clip rather than penalties, and making tracking outweigh leg penalties at speed.

**Update 2026-11-27.** csw_gap and csw_speed are trained and swept (M.29):
- **csw_speed_8800 is the best checkpoint so far.**
  - 87/93 passes, 5 self-collision runs, 4 falls.
  - 19.34 s dash, about clear_6800's speed, with no wheel time above 40 rad/s on the flat dash.
  - Only its knee runs (22 against a limit of 16) keep it out of the constrained rule, which still picks clear_6800.
- **The clearance barrier alone (csw_gap) hurts:** more self-collisions and a shorter stride.
- **Later checkpoints are worse** in both runs. stack_bars still fails 3/3 everywhere.
- **Training now:** only_drive → csw_drive. These test the knee-limit fix.

**Update 2026-11-26 (evening).** Everything since the stage sweep resumes Clear `model_6800` (M.23: 85/93, 5
self-collision runs, 19.36 s dash):
- **Built** (commits 9786e99 → 302c11c):
  - M.25: a common base with the judge's bars and potholes, a stacked-disturbance curriculum, wheels kept out of their
    37–40 rad/s top band (the judges' derating rule) and one-sided tracking; on it the clearance, speed and combined
    stages.
  - M.26: one stage per change, against the `clear_cont` control.
  - M.27: drive posture (thigh-driven sweep, knee in a band, stance wheel push, load shared across the legs).
- **Swept** (M.28; 93-case set, heading hold only on uneven ground and obstacles): clear_cont, only_wheel,
  only_barrier and csw_both.
  - **csw_both_9200 is the most robust checkpoint so far:** 87/93, 1 fall, E 17/18, the first stacked gain (H 4/9),
    and the wheel above 40 rad/s 0 % of the flat dash (was 60 %).
  - **It costs speed** (dash 19.89 s vs 19.36) **and knee speed** (24 runs past 12.15 rad/s vs 8).
  - Clear trained on without changes degrades (85 → 74).
- **Fixed:** the runner put every env back on terrain row 0 when a resume changed the terrain columns. The first
  csw_gap / csw_speed / csw_both runs trained with that reset (M.27).
- **Training now:** csw_gap, csw_speed. **Queued:** only_drive → csw_drive (knee-overspeed limit ×3, front landing band
  0–5 cm), csw, csw_both_robust, only_stride, only_stack, only_terrain, only_track.
- **Checkpoints are picked** by `rank_sweeps.py --max-payload 10 --constrained`: the fastest dash among those within
  clear_6800's robustness plus a small allowance (M.28).

**Update 2026-11-25.** The newest line is the scratch Settle run (M.20): its `model_4400` passes 103/114 with a 19.90 s
flat dash (M.20.2) and is the base of the next five stages (M.21, M.22). An earlier std-schedule bug had switched the
adaptive learning rate off in that line (M.21). The statement below is from 2026-11-23 and still holds for the submission.

**Status (updated 2026-11-23).** The policy in `submission/` is **`model_35900`**
of task `xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearH12BlendXml-Dhav1w-Phase1`,
run `2026-11-16_18-54-10_m3bestv2conts6_sprinttrotstrideleglearh12blendxml`.
It is the 21st training stage on top of the MoE study below. The `submission/`
files are not committed yet.

Since then (Part VI), 35900 is still the **fastest** checkpoint, and HwSafe's
**`model_36899`** is the **most robust** one. On xTerra's measured leg-motor
curve, 36899 passes 105 of the 114-run scenario sweep with a 19.98 s flat
dash; 35900 passes 95 at 19.22 s. No stage after 36899 beat it on robustness
without losing speed.

**How this report is organised**

| Part | Sections | Content |
|---|---|---|
| I | A–G | The MoE actor and the original M0–M4 study, as built on 2026-11-07. The "pending" notes there are about that first study and are kept as written. |
| II | H | Stage-by-stage history from the commit log: what each stage changed (exact terms, weights, ranges), why, which checkpoint it resumed, and what it produced. |
| III | I | The submitted policy (`model_35900`): network, interface, lineage, config. |
| IV | J | Evaluation results of 35900 and of the stages before it, side by side. |
| V | K | What was tried after the submission (stages that did not beat 35900) and the open work. |
| VI | L–P | Stages from 2026-11-18 to 2026-11-23 (ToGait → SpeedUnlockAcs, the scratch line, the measured motor), every scenario sweep on disk, and which changes helped stability, which helped speed and which degraded the policy. |

---

# Part I: the MoE actor and the original study (2026-11-07)

## A. What was built

An actor whose mean comes from a gate plus N full-action experts, trained with
stock PPO plus the paper's load-balancing loss. Everything else is the existing
pipeline, unchanged:

- critic
- action distribution
- actor observation contract (`deploy.yaml`)
- environment, rewards and curriculum

**Paper details implemented as written:**
- gate [128, 64]
- top-1 routing, with weights renormalised over the kept experts (Eq. 9–11)
- L_aux (Eq. 8) on the minibatch-mean gate probabilities, added to the PPO
  loss (Eq. 7)
- experts and gate read the same proprioceptive input
- unchanged critic
- deterministic expert selection at deployment

**Where the paper is silent: our choices**, each recorded in `agent.yaml`:

| Item | Choice | Why |
|---|---|---|
| Expert width | [512, 256, 128] ELU, the stock actor | one expert is exactly today's actor |
| Gate activation | ELU | matches the experts |
| c_moe | 0.01 | small enough not to force balance; the paper's Fig 3D shows unequal use |
| Number of experts | 2 (3 as ablation M4) | audit §6 |
| How the gate learns with K = 1 | three modes, below | the paper does not say |

**The gate-gradient gap (audit §1.1).** With top-1 routing the renormalised
weight is the constant 1, so the PPO loss sends **no** gradient to the gate.
Three `routing` modes make that explicit:

| `routing` | Forward pass | What trains the gate | Status |
|---|---|---|---|
| `sparse` | top-k (top-1) | L_aux only | paper-literal |
| `sparse_st` | identical to `sparse` | PPO via a straight-through estimator `w + g − stopgrad(g)`, plus L_aux | ours, labelled |
| `dense` | Σ g_i E_i | PPO, plus L_aux | ablation |

**Bug found and fixed during the work.** Computing the top-1 weight as `v / v`
gives the right value but leaves a ~6e-7 rounding gradient on the gate. Adam
(eps 1e-8) turns that into real updates, so a "frozen" paper-literal gate would
have drifted at random.
- The weight is now a constant one-hot.
- `test_gate_gradient_per_routing` asserts exactly zero gate gradient.
- `test_gate_trains_only_when_it_has_a_gradient_source` asserts the gate
  parameters are bit-identical after a PPO update (M2 setting).

**Routing diagnostics**, logged every update as `Loss/moe/*`, from the rollout
batch with no grad:

| Tag | What it shows |
|---|---|
| `route_frac_i`, `gate_mean_i` | how often expert *i* is selected; its mean gate probability |
| `route_entropy`, `gate_entropy` | balance across the batch; per-sample confidence |
| `dead_experts` | experts selected for < 1% of samples |
| `aux` | L_aux (Eq. 8). Uniform use gives −ln N (−0.693 for N = 2) |
| `rerouted_frac` | share of rollout samples whose expert changed during this update. A re-routed sample's mean jumps to another expert, which inflates the PPO ratio, so watch this if training is unstable. |
| `act_leg_abs_i`, `act_wheel_abs_i` | mean \|action mean\| of expert *i* on its own samples: is one expert the leg user? |
| `band{b}_share`, `band{b}_route_frac_i` | routing by commanded \|vx\| band: < 1.0, 1.0–2.5, 2.5–3.44, > 3.44 m/s |
| `terrain_<col>_share`, `terrain_<col>_route_frac_i` | routing by terrain column (flat, rough, ±slope, obstacles, stairs) |

- The console prints only the core rows (section "Mixture of experts").
- Band, terrain and per-expert action tags are in TensorBoard only.

**Deviations from the paper's protocol, by design** (audit §5, §8):
- One environment, `dhav1w_new_env_cfg` unchanged, for every run.
- No two-phase terrain curriculum.
- A capacity-control baseline (M0L) is added, so "MoE helps" can't be explained
  by parameter count alone.

### A.1 Velocity-estimator rows (M0Est, M3Est, M3bEst)

These rows add the concurrent body-velocity estimator from the
VelocityEstimator task (`rl/velocity_estimator.py`, the version on
`soumil`/`soumil-clean`, which equals `main`'s).

**How it works:**
- An MLP of [256, 128] reads the actor history **with the command and
  pose-command terms removed** (324 of 360 columns) and regresses the
  body-frame (vx, vy, vz).
- The estimate is **detached** and appended to the input of the gate **and**
  of every expert: `x = [s, v_hat]`, 363-d.
- It is trained only by an MSE loss against a new `estimator_target` obs group
  (true IMU velocity, noise-free), with its own Adam (lr 1e-3).
- PPO never reaches it.

**Differences from `VelocityEstimatorPPO`:** the supervised pass runs **after**
the PPO epochs rather than before, so PPO re-evaluates exactly the rollout's
policy (the first-minibatch ratio is 1, which is tested). Wheel feed-forward
and mirroring are off, as in the tested VelocityEstimator task.

**What stays the same:**
- **Deployment:** the exported JIT takes the same 360-d actor vector; the
  estimator runs inside it.
- **Environment:** `velocity_estimator_new_env_cfg.py` is `new_env_cfg` plus
  only the label group, which no network takes as input.
- **Fair baseline:** M0Est is the existing VelocityEstimator actor on this env.
- **Warm start:** an M0Est checkpoint warm-starts M3Est/M3bEst exactly
  (MLP into every expert, estimator copied).

**Earlier rows untouched:** M0–M4 are unchanged, so the running M3b can still
be resumed. The one change to them is `load_checkpoint = model_\d+\.pt`, so a
`--resume` without `--checkpoint` never picks a `_jit.pt` file.

## B. Architecture

```
actor obs  s ∈ R^360  (6 frames × 60, term-major, newest frame last; deploy contract, unchanged)
 ├─ gate  G: 360 → 128 → 64 → N   (ELU)      g = softmax(G(s))
 └─ experts E_1..E_N: 360 → 512 → 256 → 128 → 16   (ELU)
 routing   sparse/sparse_st: i* = argmax g, μ = E_{i*}(s)      dense: μ = Σ g_i E_i(s)
 policy    a ~ N(μ, σ),  σ ∈ R^16 learned, state-independent (stock GaussianDistribution)
 critic    MLP 414 → 512 → 256 → 128 → 1 (unchanged, privileged obs)
 loss      L_clip + c1 L_value − c2 H + c_moe L_aux(mean_batch g)
 export    TorchScript: flat 360 → softmax → argmax (or dense mix) → μ    (no sampling, no critic)
```

Parameter counts, computed from the built modules:

| Actor | Total params | Active per step |
|---|---|---|
| M0 single MLP [512, 256, 128] | 351,136 | 351,136 |
| M0L single MLP [768, 384, 192] | 649,568 | 649,568 |
| MoE N = 2 (gate 54,594 + 2 × 351,120 + std) | 756,850 | 405,730 (gate + 1 expert) |
| MoE N = 3 | 1,108,035 | 405,795 |

- **What M0L controls for:** MoE N = 2 activates 406k parameters per step and
  holds 757k in total. M0L (650k) is the larger dense network.
- **What it doesn't:** total capacity is not exactly matched. Read the M0L
  vs MoE gap with that in mind.
- **Compute:** every expert runs on every step (sparse routing, dense compute).
  At this size the cost is negligible next to the simulator.

## C. Files

**New**

| File | Contents |
|---|---|
| `xterra_loco/mjlab/rl/moe.py` | `MoeActor` (an `MLPModel` subclass whose `mlp` is `MoeMeanHead`), `moe_aux_loss` (Eq. 8), `routing_weights`, the TorchScript `_JitMoeActor`, and `experts_from_single_mlp` (warm-start mapping) |
| `xterra_loco/mjlab/rl/moe_ppo.py` | `MoePPO(PPO)`: rsl-rl 5.4.0's `update()` plus c_moe·L_aux per minibatch, and the routing diagnostics. Raises on recurrent models, RND or symmetry. |
| `xterra_loco/mjlab/tasks/velocity/config/dhav1w/moe_rl_cfg.py` | `Dhav1wMoeRunner` (deploy-contract assert), `dhav1w_moe_ppo_runner_cfg`, `dhav1w_moe_baseline_ppo_runner_cfg` |
| `tests/test_moe.py` | 37 tests: module, incl. estimator |
| `tests/test_moe_ppo.py` | 18 tests: PPO integration, incl. estimator |
| `tests/test_moe_tasks.py` | 45 tests: registered tasks and contract |
| `xterra_loco/mjlab/tasks/velocity/config/dhav1w/velocity_estimator_new_env_cfg.py` | `new_env_cfg` + `estimator_target` label group |
| `MOE_PHASE0_AUDIT.md` | Phase 0 audit |
| `MOE_IMPLEMENTATION_REPORT.md` | this report |

**Edited (additive; existing behaviour unchanged)**

| File | Change |
|---|---|
| `xterra_loco/mjlab/rl/config.py` | `MoeActorCfg`, `MoePpoCfg` |
| `xterra_loco/mjlab/rl/runner.py` | new `XTerraMoeRunner` (see below). No existing class changed. |
| `xterra_loco/mjlab/rl/logging.py` | "Mixture of experts" console section for `moe/*` keys. Runs without them print exactly as before. |
| `xterra_loco/mjlab/tasks/velocity/config/dhav1w/__init__.py` | registers the 7 study tasks. Existing tasks untouched. |

`XTerraMoeRunner` adds four things:
- a startup layout check: the actor reads only the `actor` group, its width
  matches the env, and the speed column is the newest commanded vx
- per-terrain routing wiring
- `model_<N>_jit.pt` on every save
- a single-MLP → experts warm start

**Not changed:**
- actuators, PD gains, action scales and clips, `clip_actions` = 100
- joint order, actor observation terms, order and history, 50 Hz rate
- critic, rewards, curriculum, terminations, events
- every existing task and checkpoint

`test_moe_tasks.py` asserts these against the registered Phase1 task.

## D. Verification

Every item below was **run on this PC (CPU, Windows, `.venv`, rsl-rl-lib 5.4.0,
mjlab 1.5.3)** on 2026-11-07. Nothing here was run on a GPU.

| Check | Command | Result |
|---|---|---|
| Module tests | `pytest tests/test_moe.py` | 37 passed |
| PPO tests | `pytest tests/test_moe_ppo.py` | 18 passed |
| Task/contract tests | `pytest tests/test_moe_tasks.py` | 45 passed |
| Whole suite (incl. existing VPIES and terrain tests) | `pytest tests/` | **117 passed** |
| Training smoke, M3b | `train.py --task …MoeM3b… --num_envs 8 --max_iterations 2 --device cpu` | exit 0, details below |
| Training smoke, M0 | same, `…MoeM0…` | exit 0; LR also fell to 1e-5 in iteration 0 |
| Training smoke, M3bEst | same, `…MoeM3bEst…` | exit 0; printed `velocity estimator on (v_hat -> gate + experts)`; estimator loss 0.027 → 0.010; `model_1_jit.pt` passes `export_final.py --check` (obs 360 → 16) |
| Training smoke, M0Est | same, `…MoeM0Est…` | exit 0; estimator loss 0.027 → 0.009 |
| Warm start, M0 → M3b | `train.py --task …MoeM3b… --warm_start <M0>/model_1.pt --max_iterations 1 --device cpu` | exit 0; printed `warm start from single-MLP donor … MLP -> all 2 experts` and `experts + std + critic from donor, gate fresh`; 1 iteration trained |
| JIT export check | `python scripts/export_final.py --check <run>/model_1_jit.pt` | `[OK] TorchScript loads. obs 360 -> action (1, 16)` |
| JIT vs checkpoint | rebuild `MoeActor` from `agent.yaml`, load `model_1.pt`, compare with `model_1_jit.pt` on 256 random inputs | max \|diff\| 6.0e-8; both experts used (101 / 155) |
| sim2sim closed loop | `sim2sim_mujoco_dhav1w.py -m …/scene_flat.xml -p <run>/model_1_jit.pt --cmd-vel 1 0 0 --duration 3 --analyze` | ran 3 s, no errors; the robot stands at 0.41 m (untrained, as expected) |

**M3b training smoke, in detail:**
- Startup printed `MoE actor OK: input 360 (6 frames, term-major), 2 experts x
  351,120 params, gate 54,594 params, top_k=1, routing=sparse_st, speed column 15`.
- Run folder contents: `deploy.yaml`, `agent.yaml` (all MoE fields),
  `model_0.pt`, `model_0_jit.pt`, `model_1.pt`, `model_1_jit.pt`.
- All 43 `Loss/moe/*` tags were present in TensorBoard.
- No dead expert; route fractions 0.65 / 0.35.

**What the tests cover:**
- Shapes and finiteness for every routing mode, N ∈ {2, 3}, batch 1 and 64.
- Gate and experts see only the 360-d actor group; a critic obs set is refused.
- Top-1 output equals the argmax expert's output; straight-through forward
  equals sparse forward; dense is the probability-weighted mix.
- Gate gradient:
  - exactly zero for `sparse` K = 1
  - non-zero for `sparse_st`, `dense`, and `sparse` K = 2
  - only the selected expert receives gradient
- L_aux:
  - values: uniform gives −ln N; collapse gives 0.25
  - it pushes routing toward balance and never touches the experts or the critic
  - the critic's update is bit-identical with c_moe = 0 vs 0.05 (fixed LR)
- PPO:
  - ratio = 1 on the first minibatch
  - the optimiser holds gate, experts, std and critic
  - save/load round-trips to an identical next update
- TorchScript equals the eager deterministic forward pass, before and after
  training.
- Single-MLP donor:
  - copied into every expert, the MoE reproduces the donor's actions and std exactly
  - only gate keys are left missing
- Each study task:
  - its env equals `dhav1w_new_env_cfg` (train and play)
  - its actor obs contract, actions and robot (actuators, gains) equal the
    Phase1 task's
  - critic, PPO constants, rollout, iterations, `clip_actions` and `obs_groups`
    equal M0's
  - the speed column is (H − 1) × 3 = 15

**Notes from verification:**
1. **Learning rate in the smokes.** In both smokes (M0 and M3b) the adaptive LR
   fell to its 1e-5 floor in iteration 0. M0 has no MoE, so this is the
   8-env / 24-sample-minibatch smoke setting and says nothing about MoE. On the
   GPU (4096 envs) the minibatch is 12,288. Watch `Loss/learning_rate` and
   `Loss/moe/rerouted_frac` in the first iterations.
2. **Existing `sim2sim` bug (not from this branch's changes).** Without
   `--analyze` it crashes with
   `TypeError: _rollout() missing 2 required keyword-only arguments: 'contact_probe' and 'self_probe'`.
   The probes are only built inside the analytics branch. It affects every
   policy. Use `--analyze`, or fix it separately.
3. **`sim2sim` on Windows.** It sets `MUJOCO_GL=egl` when `DISPLAY` is unset; on
   Windows pass `MUJOCO_GL=glfw`. Linux (vitallab2) is unaffected.
4. **Existing probe-lane bug** (audit §5). Half of `new_env_cfg`'s forward probe
   commands are negative. It affects every row equally, so it stays unchanged
   for this comparison.

**Not verified (needs the GPU runs):**
- GPU (CUDA) execution of the MoE code path
- multi-GPU (`--distributed`)
- learning quality, routing specialisation, speed, robustness
- `eval_policy_dhav1w.py` on a MoE JIT (same loader path as `sim2sim`, but not run)
- `--resume` of a MoE run

## E. Commands (vitallab2, SSH + tmux)

All commands run from the repo root on the server, inside `conda activate dhav`.
Runs land in `logs/him_rsl_rl/mjlab/dhav1w/moe_hybrid/phase1/<TS>_<run_name>/`.

**Get the branch.** It must be committed and pushed from the PC first.

```bash
ssh vineet51005@192.168.104.73
cd ~/arpit-hsl   # was ~/high-speed-locomotion-for-wheeled-quadrupeds when the study started
git fetch origin
git switch Arpit_MoE
git pull --ff-only
conda activate dhav
python -m pytest tests/test_moe.py tests/test_moe_ppo.py tests/test_moe_tasks.py -q
nvidia-smi
```

**Train**, one tmux session per run. Pick a free GPU from `nvidia-smi`.
Detach with `Ctrl-b d`; reattach with `tmux attach -t moe_m3b`.

```bash
tmux new -s moe_m3b
python scripts/mjlab/train.py \
    --task xTerra-Mjlab-Velocity-HighSpeedMoeM3b-Dhav1w-Phase1 \
    --experiment_name mjlab/dhav1w_moe_hybrid \
    --run_name m3b_s42 --seed 42 \
    --device cuda:1 --logger tensorboard
```

For the other rows, swap the task tag and the run name:

| Row | `--task` | `--run_name` |
|---|---|---|
| M0 | `xTerra-Mjlab-Velocity-HighSpeedMoeM0-Dhav1w-Phase1` | `m0_s42` |
| M0L | `…HighSpeedMoeM0L…` | `m0l_s42` |
| M1 | `…HighSpeedMoeM1…` | `m1_s42` |
| M2 | `…HighSpeedMoeM2…` | `m2_s42` |
| M3 | `…HighSpeedMoeM3…` | `m3_s42` |
| M3b | `…HighSpeedMoeM3b…` | `m3b_s42` |
| M4 | `…HighSpeedMoeM4…` | `m4_s42` |
| M0Est | `…HighSpeedMoeM0Est…` | `m0est_s42` |
| M3Est | `…HighSpeedMoeM3Est…` | `m3est_s42` |
| M3bEst | `…HighSpeedMoeM3bEst…` | `m3best_s42` |

- Defaults: 4096 envs, 5000 iterations, save every 100.
- The paper used 6000 per phase. Add `--max_iterations 6000` to every row if
  you want that; keep it equal across rows.
- Repeat with `--seed 43 --run_name <row>_s43`.

**Resume** a stopped run (new folder; `--load_run` is the old folder's name):

```bash
python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeedMoeM3b-Dhav1w-Phase1 \
    --experiment_name mjlab/dhav1w_moe_hybrid --run_name m3b_s42_resume \
    --resume true --load_run <TS>_m3b_s42 --device cuda:1 --logger tensorboard
```

**Warm start** (labelled variant only; the paper trains from scratch). The donor
must be a single-MLP run on the same env, i.e. an **M0** run, because the critic
(414 inputs) loads strictly. The MLP is copied into every expert, so the
starting policy is the donor's, and the gate starts fresh. Don't use this
with M2: identical experts behind a gate that can't learn would never
specialise.

```bash
python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeedMoeM3b-Dhav1w-Phase1 \
    --experiment_name mjlab/dhav1w_moe_hybrid --run_name m3b_ws_m0_s42 \
    --warm_start logs/him_rsl_rl/mjlab/dhav1w/moe_hybrid/phase1/<TS>_m0_s42/model_5000.pt \
    --device cuda:1 --logger tensorboard
```

**TensorBoard.** Start it on the server, in tmux:

```bash
tmux new -s tb
tensorboard --logdir logs/him_rsl_rl/mjlab/dhav1w/moe_hybrid/phase1 --port 6006
```

Then forward the port from the PC, and open http://localhost:6006 there:

```bash
ssh -N -L 6006:localhost:6006 vineet51005@192.168.104.73
```

What to watch:
- `Loss/moe/route_frac_*`, `Loss/moe/dead_experts`, `Loss/moe/rerouted_frac`
- `Loss/moe/band*_route_frac_*` and `Loss/moe/terrain_*_route_frac_*` (specialisation)
- `Loss/moe/act_wheel_abs_*` vs `act_leg_abs_*`
- `Curriculum/*` (speed cap)
- `Episode_Reward/*`, `Train/mean_reward`
- `Policy/std/dim_03|07|11|15` (wheels), `Loss/learning_rate`

**Evaluate** (MuJoCo, CPU is fine). MoE rows use `model_<N>_jit.pt`; M0/M0L use
`model_<N>.pt`.

```bash
python scripts/eval_policy_dhav1w.py --policy <run>/model_5000_jit.pt --terrain all
python scripts/sim2sim_mujoco_dhav1w.py -m xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml \
    -p <run>/model_5000_jit.pt --cmd-vel 3.0 0 0 --duration 10 --analyze
```

**Export a MoE run to the submission.** The three files must come from the same
run (README §1).

```bash
cp <run>/model_5000_jit.pt submission/final.pt
cp <run>/params/deploy.yaml <run>/params/agent.yaml submission/
python scripts/export_final.py --check submission/final.pt
```

For M0/M0L, use `python scripts/export_final.py <run>/model_5000.pt` instead.

Then fix `deploy.yaml`'s velocity limits to the cap the run actually reached
(CLAUDE.md 4.1.4), and update `submission/MODEL_CARD.md`.

## F. Experiment configs

| ID | Task tag | Actor | Routing | c_moe | N | Runner |
|---|---|---|---|---|---|---|
| M0 | `HighSpeedMoeM0` | MLP [512, 256, 128] | n/a | n/a | n/a | `Dhav1wVelocityRunner` |
| M0L | `HighSpeedMoeM0L` | MLP [768, 384, 192] | n/a | n/a | n/a | `Dhav1wVelocityRunner` |
| M1 | `HighSpeedMoeM1` | MoE | dense | 0 | 2 | `Dhav1wMoeRunner` |
| M2 | `HighSpeedMoeM2` | MoE | sparse (gate frozen at init) | 0 | 2 | `Dhav1wMoeRunner` |
| M3 | `HighSpeedMoeM3` | MoE | sparse (paper) | 0.01 | 2 | `Dhav1wMoeRunner` |
| M3b | `HighSpeedMoeM3b` | MoE | sparse_st | 0.01 | 2 | `Dhav1wMoeRunner` |
| M4 | `HighSpeedMoeM4` | MoE | sparse_st | 0.01 | 3 | `Dhav1wMoeRunner` |
| M0Est | `HighSpeedMoeM0Est` | MLP [512, 256, 128] + estimator | n/a | n/a | n/a | `Dhav1wVelocityEstimatorRunner` |
| M3Est | `HighSpeedMoeM3Est` | MoE + estimator | sparse (paper) | 0.01 | 2 | `Dhav1wMoeRunner` |
| M3bEst | `HighSpeedMoeM3bEst` | MoE + estimator | sparse_st | 0.01 | 2 | `Dhav1wMoeRunner` |

**Shared by all rows:**
- env `dhav1w_new_env_cfg`: 37 rewards, speed cap to 4.0 m/s, mixed terrain
- critic [512, 256, 128] on 414 inputs
- PPO: lr 1e-3 adaptive, 5 epochs, 8 minibatches, entropy 0.01, γ 0.99, λ 0.95
- 24 steps/env, init std 1.0, `std_range` (1e-6, 4.0), `clip_actions` 100
- experiment `mjlab/dhav1w_moe_hybrid`

**M4's routing.** The audit said "best of M1–M3b with N = 3". Since that isn't
known yet, M4 is registered as `sparse_st`. If a different row wins, re-point
M4 in `__init__.py` before running it.

The Est rows use `dhav1w_velocity_estimator_new_env_cfg` (identical dynamics;
one extra label group). M0Est's runner also carries terrain levels through
`--resume`; the MoE runner, like M0's, does not.

## G. Recommendation

**With the estimator (added after the first wave started):** since the
estimator is known to help the single MLP, the main comparison becomes
**M0Est vs M3bEst** (and M3Est). Compare M3b with M3bEst for the estimator's
effect on the MoE.


1. **First wave** (seed 42, one GPU each): **M0, M3, M3b**, then **M0L**. Together
   these answer two questions:
   - Does the paper method beat the baseline?
   - Does the straight-through fix of the gate-gradient gap matter?
2. **Early check** (first ~200 iterations of M3/M3b):
   - `dead_experts` should stay 0
   - `route_frac` must not collapse to 1.0 / 0.0
   - `rerouted_frac` should fall over time
   - `Loss/learning_rate` must not sit at the 1e-5 floor

   If M3's routing collapses, that is the paper's gap showing (only L_aux trains
   the gate). Compare it with M3b before tuning c_moe.
3. **Second wave:** M1, M2, M4, then seed 43 for every row that matters.
4. **Claim that MoE helps only if** it beats **both** M0 and M0L on:
   - the reached speed cap and at-cap tracking
   - with no loss on low-speed rolling, turning, stairs, payload and pushes
     (`eval_policy_dhav1w.py`)
   - with routing that actually differs by speed band or terrain

   Otherwise keep the single MLP: it is simpler to deploy and to explain.
5. **Not in scope.** MoE does not address the wheel-speed ceiling (~3.4 m/s).
   Going past it is still a reward/exposure question (E6's CPG terms on
   `Arpit_RL`, the probe lane). MoE + CPG would be a later merge, once both
   have results.

---

# Part II: stage-by-stage history (commit log)

## H. Stages from the study to the submission

**Shared by every stage below.**
- The robot, actuators, PD gains, action scales and clips, `clip_actions` 100,
  joint order and the 50 Hz rate never change.
- Actor observation terms and their order never change. The only actor
  change is the history length, 6 → 12 frames, in H.20.
- Experiment `mjlab/dhav1w_moe_hybrid`. Logs go to
  `logs/him_rsl_rl/mjlab/dhav1w/moe_hybrid/phase1/<run>`.
- Every stage from H.4 on is an env or RL-config change on the same network,
  so it **resumes** the previous checkpoint with `--resume true --load_run
  <run> --checkpoint model_<N>.pt`. From H.16 on it also passes
  `--learning_rate 2e-5`, where the adaptive schedule sits for this policy.
- Task IDs all start with `xTerra-Mjlab-Velocity-HighSpeedMoe` and end with
  `-Dhav1w-Phase1`. The tables below give only the middle part, e.g.
  `M3bEstV2ContS6SprintTrotXml`.

**The lineage of `model_35900` at a glance.** Iteration numbers continue
across resumes.

| # | Commit | Task (middle part) | Starts from | Checkpoint kept | Outcome |
|---|---|---|---|---|---|
| H.1 | 1c259a0, f4fad81 | `M0` … `M4`, `M0Est`, `M3Est`, `M3bEst` | scratch | – | MoE actor + estimator built (Part I) |
| H.2 | 4f1ffe5 | `M3bEstV2`, `M3bEstV2Cont`, `*Xml` | – | – | stable LR, terrain resume, fall penalty, episode continuation, XML wheel |
| H.3 | ad7eb7b | `M3bEstV2ContS6` | scratch, seed 42 | `model_4999` | rolls to ~3.2 m/s, legs ≤ 8 % of the work |
| H.4 | 08c8018 | `…S6SprintXml` | 4999 | `model_7500` | first leg-propelled gait (4.59 m/s at a 4.5 command) |
| H.5 | 3704494 | (curriculum fix) | – | – | sprint falls no longer block the speed exam |
| H.6 | 3675447 | `…Sprint5Xml` | 7500 | `model_8100` | one gait at 4.3–4.8 m/s for every command |
| H.7 | 4147ed9 | `…Sprint5CapXml` | 8100 | `model_10000` | tracks within 0.08 m/s up to 4 m/s |
| H.8 | c237893 | `…SprintTurnXml` | 10000 | `model_12900` | turning sprints; bounds above 4 m/s |
| H.9 | 40315b0 | `…SprintTrotXml` | 12900 | `model_15800` | diagonal trot introduced |
| H.10 | 14b07d4 | `…SprintTrotWideXml` | 15800 | `model_16200` | wider stance, stance-wheel headroom |
| H.11 | 81f5a2d | `…SprintTrotBarrierXml` | 16200 | `model_19000` | 5.29 m/s at a 6 m/s command |
| H.12 | 4226857 | `…SprintTrotExamXml` | 19000 | `model_21999` | noise-free speed exam |
| H.13 | 54ee04d | `…SprintTrotSteadyXml` | 21999 | `model_24900` | side branch, not continued |
| H.14 | 3f67e37, 5aef428 | `…SprintTrotStableXml`, `…StableRelaxXml` | 21999 | `model_25699` | 5.38 m/s at 6 m/s; turns on straight commands |
| H.15 | db571bd | `…SprintTrotStraightXml` | 25699 | `model_27198` | persistent yaw / lateral offset charged |
| H.16 | 3ebbe11 | `…SprintTrotLeanXml` | 27198 | `model_30197` | speed-supervised gate, mirror loss, 7 rewards removed |
| H.17 | c966849, 589992e | `…SweepXml` / `…SweepBlendXml`, `…SweepWideXml` / `…SweepWideBlendXml` | 30197 | **`model_33196`** (dense) | custom eval 79.0; dense routing chosen |
| H.18 | 9f9f816 | `…SprintTrotSpecBlendXml` | 33196 | stopped at ~34000 | problem-statement envelope; caps rose on noise |
| H.19 | d064303 | `…SprintTrotSpecNoSlopeBlendXml` | 33196 | `model_36195` | robust but top speed 5.51 → 4.23 |
| H.20 | 3ed4d9c | `…SprintTrotSpecNoSlopeH12BlendXml` | (widening code) | – | 12-frame history, checkpoints widened at load |
| H.21 | ceb8336 | `…SprintTrotStrideH12BlendXml` | 33196 (widened) | `model_34800` | stride / torque terms; rear legs collide |
| H.22 | efef37c | `…SprintTrotStrideLegClearH12BlendXml` | 34800 → 35500 | **`model_35900`** | **submitted** |

---

### H.1 MoE actor and velocity estimator (1c259a0, f4fad81)

Part I describes both commits in full: the two-expert MoE actor with a gate,
the `sparse` / `sparse_st` / `dense` routing modes and the M0–M4 rows, plus
the concurrent velocity estimator (rows M0Est / M3Est / M3bEst). Every later
stage uses **M3bEst**:
- `sparse_st` routing, c_moe 0.01, 2 experts
- the estimator's detached (vx, vy, vz) estimate appended to the gate and
  expert input

### H.2 Round 2: training fixes (4f1ffe5)

No new behaviour target. Each change fixes a problem seen in the first wave:

| Change | Detail |
|---|---|
| `MoePPO.kl_on_kept_routes` | The adaptive LR steps on the KL of states that kept their rollout expert. Re-routed states had pinned the LR at 1e-5. Logs `moe/kl_all`, `moe/kl_kept`, `moe/kept_frac`. |
| `moe_stable_lr_rl_cfg` | `kl_on_kept_routes` on, `entropy_coef` 0.01 → 0.005 |
| `TerrainCurriculumMixin` | Per-env terrain levels and columns are saved in the checkpoint and restored on `--resume`. |
| `fall_penalty_env_cfg` | `is_terminated` penalty −200 × dt = −4 per failure. Before this, falling early paid when the per-step total was negative. |
| `EpisodeContinuationCommand` (HOUND, arXiv 2312.17507) | 25 % of clean flat-column time-outs carry their exact state (qpos/qvel, obs history, last actions) into the next episode, with \|Δcmd\| ≤ 2 m/s. Other episodes ramp the command over 1 s. |
| `xml_wheel_contact_env_cfg` | Wheel condim / friction / solimp / solref read from `dhav1w.xml`, the evaluator's wheel, instead of `FULL_COLLISION`'s condim 3. |

Tasks added: `M3bEstV2` and `M3bEstV2Cont`, the same network as M3bEst.

### H.3 6 m/s speed curriculum (ad7eb7b), trained from scratch → `model_4999`

| Change | Detail |
|---|---|
| `speed_from_tracking` | Optional `max_abs_err_{up,down}_frac` scale the at-cap error bars with the cap: `max(bar, frac × cap)`. Below 3.5 m/s it is unchanged, with 0.10 / 0.15. |
| `XTerraVelocityCommandCfg.max_lat_acc` | Yaw command clipped to a / \|vx\| at resample and every step (Margolis et al., RSS 2022). |
| `tracking_weight_from_speed_cap` | Tracking weights × (1 + 0.5 p), with p = 0 at a 3.4 m/s cap and 1 at 6 m/s (HOUND) |
| `speed6_env_cfg.apply_speed6` | `x_max` 6.0; bars 10 % / 15 % of the cap; `max_lat_acc` 4.0 m/s² (rollover ~5.5 m/s² for the 0.396 m track and 0.354 m CoM); tracking kernels and `directional_progress` sized for 6 m/s; play x to 6 |

**Run:** `M3bEstV2ContS6`, seed 42, from scratch, to `model_4999`
(`runs/m3bestv2conts6_scratch_s42`).

**Result** (hybrid eval, flat, 12 s per command):

| Command (m/s) | 3.0 | 3.4 | 3.6 | 4.0 | 4.5 |
|---|---|---|---|---|---|
| Achieved (m/s) | 3.09 | 3.20 | 3.21 | 3.17 | 3.06 |
| Legs' share of positive work | 0.00 | 0.07 | 0.08 | 0.06 | 0.01 |

The wheels run out of torque near their rolling limit, and the cap stuck at
3.9 never commanded the speeds that would need the legs.

The custom eval at `--vmax 4.5` scored 0: all 31 gated scenarios failed. That
result was not investigated further; the stage was superseded by H.4.

### H.4 Sprint lane (08c8018) → `model_7500`

This ports the `soumil_old` Stage 5/5b sprint recipe onto the V2Cont S6 env.

| Change | Detail |
|---|---|
| Sprint lane in `XTerraVelocityCommand` | 70 % of eligible flat / rough envs get a straight-ahead command at U(3.5, 6) m/s. These are never certified by the exam. Rough is capped at 4.5 m/s. Metrics `twist/sprint_v_sum`, `sprint_cnt`. |
| New rewards | `sprint_speed`, `stance_retraction` (leg backward sweep while in stance), `wheel_air_time`, `bound_gait`, `wheel_overspeed` |
| Speed-faded terms | Stride penalties and `energy_eff` fade with the commanded speed (gate 3.2 → 4.2 m/s). |
| Wheel contact | XML (condim 6), as sim2sim and the evaluator use |
| RL cfg (`moe_sprint_rl_cfg`) | Action std cap 0.5, `entropy_coef` 0.003 |
| Eval tools | `scripts/eval_hybrid_dhav1w.py` (leg/wheel work split per speed), `mdp/cpg.py`, `_scene_load.py` |

**Result (7500):**
- At a 4.5 m/s command: 4.59 m/s with a leg share of 0.44. **This is the
  first leg-propelled gait.**
- At 3.5–4.0 m/s it only rolls (3.38–3.47 m/s, leg share 0.20).
- At 6.0 m/s it falls back to 3.06 m/s with a leg share of 0.01.

### H.5 Sprint-lane falls left out of the exam (3704494)

`speed_from_tracking` used to count a fall against the cap whenever the
episode had any at-cap step.
- **Problem:** the flat exam column also carries the sprint lane, and falls
  while exploring leg propulsion held the cap at 3.3 (`atcap_fall_frac`
  0.09–0.16, vs ~0.03 without the lane).
- **Fix:** a fall during a sprint segment is now left out of the gate and
  logged as `atcap_sprint_fall_frac`. Falls at the cap still block promotion.

### H.6 Sprint5: sprint range U(3.5, 5.0) (3675447) → `model_8100`

The 7500 policy propelled with its legs only at 4.5–5.0 m/s, while the exam
judged the cap at 3.5–4.2 m/s. Narrowing the sprint range to U(3.5, 5.0) put
a third of the sprint commands in that gap.

**Result (8100):** one leg-propelled gait for every command.

| Command (m/s) | 3.5 | 4.0 | 4.5 | 5.0 |
|---|---|---|---|---|
| Achieved (m/s) | 4.33 | 4.72 | 4.78 | 4.74 |

The policy overshoots the low commands.

### H.7 Sprint5Cap: no pay for overshoot (4147ed9) → `model_10000`

- **Cause:** `sprint_speed` paid v − 3.0 up to 6 m/s, so a 0.83 m/s overshoot
  earned more than it cost in tracking.
- **Fix:** new option `cap_at_command`, which pays min(v, cmd) − 3.0.

**Result (10000):**

| Command (m/s) | 3.0 | 3.5 | 4.0 | 4.5 | 5.0 |
|---|---|---|---|---|---|
| Achieved (m/s) | 3.05 | 3.58 | 4.03 | 4.34 | 4.54 |
| Leg share | 0.25 | 0.31 | 0.35 | 0.40 | 0.43 |

Straight-line tracking is within 0.08 m/s up to 4.0. Turning at speed is
poor: yaw RMS 0.40–0.49 rad/s.

### H.8 SprintTurn (c237893) → `model_12900`

| Change | Detail |
|---|---|
| `sprint_turn_frac` 0.5 | Half the sprint envs keep their sampled vy / wz, clipped by `max_lat_acc`. |
| `sprint_cap_margin` | Sprint range U(3.5, min(cap + 1, 6)): the top follows the cap. |
| `track_lin_vel_x_fine` | Fixed std 0.3 m/s, weight 1.0, scaled with the cap. The old `track_lin_vel_x` (std 0.4·\|cmd\|) still paid 92–95 % at a 0.45 m/s error at 4–5 m/s. |

**Result (12900):**
- Custom eval (`view` suite, vmax 5): 100 m in 21.2 s, top 5.00 m/s, no falls.
- Hybrid eval: 4.95 m/s at a 5.5 command.
- It **bounds** above 4 m/s: airborne 24–39 %, CoT up to 0.64.
- On 10 cm bumps and steps, one hit turns it 20–52°. It stays in the strip
  only 27–47 % of the time, with yaw RMS at speed 0.41–0.56 rad/s.

### H.9 SprintTrot: diagonal trot (40315b0) → `model_15800`

| Change | Detail |
|---|---|
| Removed | `bound_gait`, `wheel_air_time` |
| `trot_gait` +0.5 | Diagonal FL–RR / FR–RL kernel, speed-gated, std 0.05 |
| `flight_penalty` −1.0 | Charges more than two wheels up. |
| Speed fades | Flight and bounce penalties fade by half at speed, roll / pitch terms not at all, `energy_eff` by half. |
| `heading_hold` | −2.0 |
| Sprint lane | Obstacles join it (cap 4.0 m/s). |
| Pushes | 150–300 N |
| `MoePPO.project_std` | Clamps the std *parameter* into `std_range` after every step. rsl-rl clamps only in the forward pass, so the wheel dims had sat at 1.02–1.04 with no gradient once the 0.5 cap came in. |
| `entropy_coef` | 0.001 |

**Result (15800):**
- Hybrid eval: 4.60 m/s at a 5.5 command.
- Custom eval (`view`, vmax 5): 78.4, top 4.66 m/s.
- Above 4.2 m/s, 3–4 wheels are up 72 % of the time.
- The wheel track is 17–21 cm (default 39.5), with the hips 9–22° inward.
- Stance wheels turn at 33–35 rad/s, which leaves only 3.1–3.5 of 14 N·m to
  drive them.

### H.10 SprintTrotWide (14b07d4) → `model_16200`

| Change | Detail |
|---|---|
| `trot_gait` → `diagonal_swing` +1.0 | Per step, one diagonal pair is up (speed-gated). |
| `non_diagonal_lift` −1.0 | Two wheels up that are not a diagonal pair (bound, gallop, pace) |
| `flight_penalty` | −1 → −2 |
| `stance_width` −0.2 | Axle closer than 15 cm to the centre line |
| `stance_symmetry` | −0.2 |
| `stance_wheel_headroom` +1.0 | Stance wheels' (1 − \|ω\|/ω_nl) × grip, speed-gated |
| `stance_retraction` | 0.5 → 1.0 |
| `ang_vel_xy` | −0.05 → −0.2 |
| `MoePPO.wheel_std_max` 0.25 | `moe_sprint_wheel_std_rl_cfg` |

**Result (16200):**
- Hybrid eval: 4.92 m/s at a 5.5 command.
- Custom eval: `view` 85.3, top 4.82 m/s; `terrain` 76.3.
- 16400 was worse: terrain 63.2, stability 88.
- The speed cap held 4.7 until iteration ~16600, then slid to 3.7, because
  slowing down cost almost nothing.

### H.11 SprintTrotBarrier (81f5a2d) → `model_19000` (resumes 16200)

| Change | Detail |
|---|---|
| `track_lin_vel_x_barrier` −0.1 | Relaxed log barrier on the forward speed error, steeper behind the command than ahead; sprint lane exempt |
| `stance_wheel_headroom` | × clip(vx/cmd, 0, 1)²: no pay for lagging |
| `stance_symmetry` | Faded out between 3.2 and 4.2 m/s (it charged the trot). |
| `flight_penalty` | −2 → −1 |
| `max_drop_below_best` 0.2 m/s | Speed-cap floor under the best cap |
| `entropy_coef` | 0.001 → 0.002 (leg stds were collapsing) |

**Result (19000):**
- Hybrid eval: 5.23 m/s at 5.5, 5.29 at 6.0.
- Custom eval (full suite, 46 scenarios, vmax 5): 73.6, top 5.00 m/s (the
  vmax), 100 m in 21.2 s. At vmax 6: top 5.37.
- The cap sat at 5.0 for 1760 iterations: 178 of 196 exams failed on
  stochastic rollouts (0.49–0.68 m/s error), while the mean policy tracked
  5.0 within 0.06.

### H.12 SprintTrotExam (4226857) → `model_21999`

| Change | Detail |
|---|---|
| `exam_env_frac` 0.1 | A fixed group of flat-column envs acts with the policy **mean** (`MoePPO.set_mean_action_envs`, zero advantage), and only that group is examined. Fixed bars: 0.35 up / 0.5 down. |
| `track_vel_barrier` | On yaw rate (−0.1) and lateral speed (−0.05), every env |
| `off_direction` | −0.5 → −1.0 |
| `track_lin_vel_x_barrier` | Gated from 0.5 to 1.5 m/s |
| `stance_wheel_headroom` | ×2 |
| `MoePPO.leg_std_max` 0.30 | `entropy_coef` back to 0.001 (`moe_sprint_leg_std_rl_cfg`) |

**Result (21999):**
- Custom eval (full, vmax 5): 74.8, top 4.70 m/s, tracking 73, terrain 60.
- Hybrid eval: 4.79 m/s at 5.5.
- The cap stuck at 4.9: the mean policy's at-cap error was 1.30 m/s in the
  first second after a command change and 0.32 once settled.

### H.13 SprintTrotSteady (54ee04d) → `model_24900`, side branch

Settled exam:
- `band_settle_s` 1 → 2 s; steps within 1 s of a push are not scored.
- Bars up max(0.35, 0.08 cap) / down max(0.5, 0.14 cap).
- An acceleration floor: after a ≥ 1 m/s command step, mean acceleration must
  stay ≥ 75 % of its reference.

Env:
- Stairs removed; obstacles 4–20 cm; pushes 0.1–0.2 s.
- New rewards `push_recovery_lateral`, `speed_gap_closing` and
  `leg_power_low_speed`.

MoE: per-state gate entropy loss 0.01 (`moe_gate_sharp_rl_cfg`). The gate
entropy had sat at 0.691 of 0.693, with 35 % of states rerouted per update.

Eval tools: course builder, `eval_course` scripts (`--dash`, `--step-test`).

**Result:** at a 6 m/s command, 24900 stalled in the hybrid eval (mean vx −0.01 m/s). The branch was
dropped; H.14 restarts from 21999 with none of the Steady terms.

### H.14 SprintTrotStable + StableRelax (3f67e37, 5aef428) → `model_25699` (resumes 21999)

Stable:

| Change | Detail |
|---|---|
| `joint_limit_overrun` on the calves | −10, 0.05 rad inside the hard limit |
| `hip_symmetry_avg` −1 | 1 s mean left/right hip mismatch on straight commands |
| `stance_width` | Threshold 0.15 → 0.17 m half-width |
| `terrain_scaled` wrapper | Yaw-rate barrier ×2 on non-flat columns and ×(1 + \|cmd_x\|/3) |
| `track_lin_vel_x_transient` −0.5 | \|cmd_x − v_x\| for 2 s after a resample |
| Speed exam | Settled 2 s, unpushed, with the acceleration floor (Steady's settings) |

StableRelax: the exam's raise bar goes from max(0.35, **0.08** cap) to
max(0.35, **0.10** cap).
- **Evidence:** over iterations 21999–22672 the at-cap error was 0.43–0.63
  m/s (8.8–12.8 % of the cap) with no trend, and every other raise gate
  passed.
- At 0.10 × cap, 4 of those 9 windows would have raised the cap.

**Result (25699):**
- Hybrid eval: 5.29 m/s at 5.5, 5.38 at 6.0, leg share 0.50–0.51.
- Custom eval (full, vmax 5): 74.1, top 5.00; at vmax 5.5: 72.7, top 5.32.
- **On straight commands it turns and side-slips:**

  | Command vx (m/s) | 3 | 4 | 5 |
  |---|---|---|---|
  | wz (rad/s) | +0.106 | +0.066 | +0.028 |
  | vy (m/s) | −0.078 | −0.140 | −0.173 |

  A 3 m/s run turns 76° in 12 s.

### H.15 SprintTrotStraight (db571bd) → `model_27198`

`track_bias_yaw` and `track_bias_y` (−3 each) charge the 1 s mean of
`wz − cmd_wz` beyond 0.01 rad/s and of `vy − cmd_vy` beyond 0.02 m/s, from 1 s
after each resample. At 25699's offsets they cost 0.29 /s (yaw, 3 m/s) and
0.46 /s (lateral, 5 m/s), against ~10 /s of positive reward.

### H.16 SprintTrotLean (3ebbe11) → `model_30197`

**Env: seven rewards removed.** The evidence is `reward_slope_probe.py` on
`model_27198` (flat, mean policy, commands 1.5–6 m/s) plus the training
averages:

| Removed | Why |
|---|---|
| `riser_push`, `pair_double_lift`, `wheel_overspeed` | Never fire: 0.000 in the probe. The wheels peak at 42.5 of the 44 rad/s limit. |
| `base_height` | −0.001 to −0.004: the pose command's ranges are all 0. |
| `track_avg_lin_vel_xy` | The 1 s mean of what the per-step tracking terms already pay |
| `stance_symmetry` | The largest cost at 3 m/s (−1.33 /s). It charges the per-step left/right difference, which a trot has by construction. |
| `hip_symmetry_avg` | Replaced by the mirror loss |

**RL: `MoeRoutePPO`** (`rl/moe_route_ppo.py`, `moe_route_rl_cfg.py`). Evidence
from 25699 / 27198: the gate margin was 0.001–0.011, the mean policy ran
expert 0 on 98–100 % of steps, and 29–43 % of each rollout changed expert
within one update.
- `upcycle_from` 0: expert 0, the deployed policy, is copied into expert 1
  once at load.
- Routing label: sigmoid((|v_x| − 3.8) / 0.2) on the measured speed, just
  under the 3.87 m/s wheel rolling limit. Weight 0.5 → 0.05 over 1500
  updates. `moe_aux_coef` 0.
- `symmetry_coef` 0.1: mirror loss on the mean action (Yu et al.,
  arXiv:1801.08093).

**Result (30197):**
- Custom eval (full, vmax 5.5): 74.2, top 5.25 m/s, 100 m in 20.4 s.
- Hybrid eval: 5.23 at 5.5, 5.17 at 6.0.

### H.17 SprintTrotSweep / SweepWide, top-1 vs dense (c966849, 589992e) → **`model_33196`**

| Change | Detail |
|---|---|
| `stance_retraction.max_rate` 2.0 → 3.0 m/s | At 5.5–6 m/s commands, 22–95 % of 30197's stance samples already swept faster than 2.0 m/s, where the reward was clipped. Body speed = wheel rolling (~3.1 m/s, 36 rad/s) + leg sweep. The thigh's power peaks at a 3.47 m/s sweep. |
| `stance_width` | −0.2 → −0.4. 30197's rear wheel track fell to 15.8 cm at 6 m/s (default 39.5), with a smallest wheel gap of 8.9 cm. |
| Routing loss held at 0.5 (`moe_route_pin_rl_cfg`) | As in HANDOFF (arXiv:2606.06493). Annealed soft gates drift to uniform. |
| Two arms | Top-1 (`…SweepWideXml`) vs **dense** (`…SweepWideBlendXml`, `moe_blend_rl_cfg`: μ = p0 E0 + p1 E1). `blend_probe.py` on 30197: the gate follows the label (p1 0.31 → 0.86 from 3.5 to 5.5 m/s); experts differ by 1.1–1.9 action std; blending keeps the speed and lowers the per-step action change where top-1 flips. |

**Result (33196, run `2026-11-14_06-15-07_m3bestv2conts6_sprinttrotsweepwideblendxml`):**

| | Dense | Top-1 |
|---|---|---|
| Hybrid eval at 5.5 / 6.0 / 6.5 m/s | 5.53 / 5.57 / 5.45 | 5.25 / 5.24 / 4.97 |
| Leg share | 0.49–0.50 | – |

- Dense custom eval (full, 46 scenarios, vmax 5.5): **79.0**, top 5.52 m/s,
  100 m in 19.4 s, terrain 72.
- **Dense routing was chosen.** The top-1 arm was discarded.

### H.18 SprintTrotSpecBlend (9f9f816), resumes 33196, stopped at ~34000

This stage trains on the problem statement's envelope (run
`2026-11-15_03-04-52`):

| Change | Detail |
|---|---|
| Terrain | Stairs removed; blocks and drop added (to 15 cm); uneven ground scaled with the row (1 → 10 cm); 25° slopes kept |
| Commands | Sprint range, cap ceiling, progress / sprint rewards and the forward tracking std reach **6.5 m/s**. Lateral ±0.6 and yaw ±1.1 kept up to 4.5 m/s (`max_lat_acc` 4.95). |
| Per-terrain speed caps | `terrain_speed_caps_from_tracking`, `tcap_*` metrics. Slopes / blocks / drop start at 3.0 m/s, then +0.25 per passed exam up to 5.0 (uneven / obstacles to 5.5). |
| `whole_body_payload` | 25 % none, 75 % 10–20 kg placed so the **whole robot's** COM moves ±7 / ±7 / +14 cm. Speed-exam envs carry none. |
| Pushes | 200–300 N for 0.1–0.2 s, 70 % within 30° of the body side. `push_recovery_lateral` −0.5. |
| `wheel_friction_mix` | At reset and every 4–8 s, 25 % per-wheel draws |
| `heading_hold` | × (1 + \|cmd_x\|/2) |
| `track_lin_vel_y` | std 0.5 → 0.3 |
| Mirror loss | 0.1 → 0.3 (`moe_blend_sym_rl_cfg`) |
| Custom eval | New `payload_wb_*` scenarios with the whole-robot COM shift, giving 52 scenarios |

**Result:** every hard column went from its start cap to its ceiling in ~780
iterations, while its fall rate (0.13–0.14) sat above the 0.10 bar. Each
decision judged one ~100-episode window on its point estimate, so a cap could
only rise. The run was stopped.

### H.19 SprintTrotSpecNoSlopeBlend (d064303) → `model_36195` (resumes 33196)

| Change | Detail |
|---|---|
| Slope columns removed | The other columns keep their relative shares. |
| `fall_conf_z` 1.645 | A cap rises only if the one-sided 95 % Wilson upper bound of the window fall rate is < 0.10 (≤ 13 falls in 200). It is cut if the lower bound is > 0.15 (≥ 39 in 200). |
| Window | 100 → 200 episodes |

**Result (36195, run `2026-11-15_05-18-45`):** robust but slow.
- Custom eval (52 scenarios, vmax 6.5): 71.1.
- Top speed **4.23 m/s** (33196: 5.51), 100 m in 24.6 s.
- No falls under the whole-body payload (33196 fell in all 5 `payload_wb`
  scenarios), and push 96.
- It had **lost the leg push**: thigh torque use at 5.5 m/s p90 89 % → 64 %.

### H.20 12-frame actor history (3ed4d9c)

**`rl/history_widen.py`** does Net2Net-style input widening of a MoE
checkpoint:
- The old first-layer columns of the gate, experts and estimator move to the
  newest frames. The added, older frames start at zero weight.
- Adam first moments follow the weights. Added columns take the second moment
  of the same component's oldest frame. With zero second moments, the added
  columns moved 10× as fast as the old ones on the first step.

**`XTerraMoeHistoryRunner`** widens inside `load()`. So `--resume` keeps the
iteration, optimizer, curricula and route state.

**Architecture change:** actor input 360 → **720**, and the gate speed column
15 → 33. `deploy.yaml` records `history_size: 12`, and the hardware controller
must stack 12 frames.

### H.21 SprintTrotStride (ceb8336) → `model_34800` (resumes 33196 through the widening)

Evidence: 33196 vs 36195, scored under the NoSlope reward set at 5.5 m/s.
- Without payload, 33196's gait earns **more** (9.77 vs 8.30 /s).
- With a 15 / 20 kg whole-body payload it earns less (2.88 vs 5.22, 0.74 vs
  4.35 /s). The loss is mostly `heading_hold` (−1.06 /s at 15 kg, −2.46 at
  20) after its speed scaling.
- So this stage restarts from 33196, not 36195.

| Change | Detail |
|---|---|
| `heading_hold` | Back to the unscaled SweepWide form |
| `stride_stroke_length` +2.0 | Per metre of stance stroke above 0.20 m (33196's median), capped at 0.35 m, speed-gated 3.2 → 4.2 m/s |
| `stride_frequency` +0.25 | Stride periods shorter than 0.32 s (33196's median) pay, with full pay at 0.21 s |
| `base_height_moving` +1.0 | Base 0.48 m above the terrain while moving, std 0.05 |
| `leg_torque_soft_limit` −4.0 | Thigh and calf torque use above **90 %** of the DC-motor torque-speed curve. 33196 ran them at p90 1.00. |
| Removed (`term_audit_probe.py`, 1024 envs × 550 steps) | `track_lin_vel_y_lin` (r 0.96 with `track_lin_vel_y`), `track_lin_vel_y_barrier` (r 0.93), `track_ang_vel_z_lin` (r 0.88), `track_lin_vel_x_lin` (no variance), `riser_lift` and `terrain_rise` (no stairs), `joint_torques` (no variance) |
| `track_lin_vel_y` | Weight 1.0 → 2.0 |
| Terrain | Flat 30, blocks 15, obstacles 15, drop 10, random rough 15, **uneven** 15 % (Perlin, 2 → 12 cm). Blocks / obstacles / drop 10 → 15 cm with the row. |
| Payload | 10–25 kg (25 % none), whole-robot COM shift as before |
| Friction | 0.6–1.0 on row 0 → 0.25–1.5 with 25 % split wheels on the last row |
| Pushes | 200 N / 0.1 s on row 0 → 200–300 N / 0.1–0.2 s on the last row |
| Runner | `Dhav1wMoeStrideRunner`: terrain levels restored only when column names match |

**Result** (run `2026-11-16_03-58-48`; custom eval, 52 scenarios, vmax 6.5):

| Checkpoint | Total | Top speed (m/s) | Payload | Terrain | Self-collision |
|---|---|---|---|---|---|
| 34800 | 73.2 | 5.16 | 46 | 54 | **92** |
| 35600 | 72.1 | 5.34 | 46 | 43 | 91 |
| 35800 | 71.7 | 5.36 | 47 | 39 | 94 |

- The payload is better than both 33196 (35) and 36195 (30).
- **The rear legs hit each other** on 0.4–3.3 % of steps at speed (wheels and
  calves, up to 617 N; 33196: none).
- The rear axles run 0.091 / 0.079 m from the centre line at 5.5 / 6.5 m/s
  (33196: 0.116 / 0.100).

### H.22 SprintTrotStrideLegClear (efef37c) → **`model_35900`, submitted**

**`leg_pair_clearance`** (weight −1.0) charges ((0.22 − gap) / 0.03)² per
left-right pair, where gap is the axle-to-axle lateral distance in the base
frame.
- The 0.22 m margin sits just above 33196's fastest gait. 33196's rear pair
  is 0.288 / 0.232 / 0.200 m apart at 4.5 / 5.5 / 6.5 m/s, so it pays only
  0.44 /s at 6.5 m/s.
- 34800's rear pair (0.240 / 0.182 / 0.158 m) pays ~1.9 /s at 5.5 m/s and
  ~4.3 /s at 6.5 m/s.
- Quadratic, so it is nearly free just under the margin and grows as the legs
  close in.
- `stance_width` (linear, −0.4) charged the same per cm at 15 cm as at 2 cm;
  `self_collision` fires on too few steps (0.1–0.4 %) to shape the gait.

**Runs:**
1. `2026-11-16_13-42-28_m3bestv2conts6_sprinttrotstrideleglearh12blendxml`,
   resumes 34800 → 35500.
2. `2026-11-16_18-54-10_m3bestv2conts6_sprinttrotstrideleglearh12blendxml`,
   resumes 35500 (`--learning_rate 2e-5`) → **35900**.

35900 was picked from that run because it had the lowest at-cap error, the
rear legs already apart, and the fastest custom eval. Self-collision is 97
(34800: 92), and the top speed is back to 5.53 m/s.

---

# Part III: the submitted policy

## I. `submission/` = `model_35900`

| Item | Value |
|---|---|
| Task | `xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearH12BlendXml-Dhav1w-Phase1` |
| Env cfg | `sprint_trot_stride_leg_clear_h12_env_cfg.py` (chain: … → `SweepWide` → `Spec` → `SpecNoSlope` → `…H12` → `Stride` → `LegClear`) |
| RL cfg / runner | `dhav1w_moe_stride_h12_ppo_runner_cfg(**M3bEst)` / `Dhav1wMoeStrideRunner` |
| Algorithm | `MoeRoutePPO`: route label at 3.8 m/s, coefficient 0.5 held; mirror loss 0.3; estimator Adam lr 1e-3; `project_std`, wheel std ≤ 0.25, leg std ≤ 0.30; `kl_on_kept_routes`; entropy 0.001 |
| Actor | 2 experts [512, 256, 128] ELU, **dense** routing through gate [128, 64]; velocity estimator [256, 128] |
| Actor input | 720 = 12 frames × 60, term-major, oldest first. The estimate is appended inside the JIT, so the gate and experts read 723. |
| Critic | MLP [512, 256, 128] on 414 privileged inputs |
| Files | `final.pt` (TorchScript, `model_35900_jit.pt`), `deploy.yaml`, `agent.yaml`, `MODEL_CARD.md`, all from run `2026-11-16_18-54-10_…` |
| `deploy.yaml` command limits | vx −1.0 to 5.5, vy ±0.5, ωz ±1.0 (trained to 6.5 / ±0.6 / ±1.1) |
| Curriculum state at 35900 | Fleet cap best 6.2, 6.1 at 35900. Per-terrain caps: blocks 2.0, drop 3.25, obstacles / rough / uneven 5.5. |

**Lineage of the weights:**

    scratch → 4999 → 7500 → 8100 → 10000 → 12900 → 15800 → 16200 → 19000 → 21999
            → 25699 → 27198 → 30197 → 33196 → (widen 6 → 12 frames) → 34800 → 35500 → 35900

---

# Part IV: evaluation results

## J. 35900 and the stages before it

**Custom eval** (`scripts/custom_eval_dhav1w.py`, MuJoCo CPU, the evaluator's
XML). The weighted total uses these category weights:

| Category | Weight |
|---|---|
| speed | 25 |
| stability | 12 |
| efficiency | 11 |
| control | 10 |
| terrain | 10 |
| tracking | 8 |
| payload | 8 |
| push | 7 |
| sim2real | 5 |
| self_collision | 4 |

The suite changed over time, so only rows with the same settings compare:
- 46 scenarios until H.17.
- 52 from H.18, which added the whole-body payload scenarios.
- `vmax` (the full-stick speed) was 5.0, 5.5, then 6.5.

### J.1 Final eval of `model_35900`

Settings: full suite, 52 scenarios, `--vmax 6.5 --ref-speed 4.0`
(`runs/legclear_cands/ceval_model_35900`).

**Total 72.4.** All gates passed.

| Category | Score |
|---|---|
| speed | 100 |
| efficiency | 21 |
| tracking | 81 |
| control | 44 |
| push | 92 |
| payload | 50 |
| terrain | 42 |
| sim2real | 76 |
| stability | 98 |
| self_collision | 97 |

**Headline numbers:**
- Top speed **5.53 m/s**.
- 100 m dash in **19.3 s** (average 5.17 m/s), CoT 0.64 at top speed.
- Dash from standing at full stick: max roll 3.5°, max pitch 12.9°.
- Torque saturation on 98 % of steps.
- Speed ladder tracks to 6 m/s. Payload dash 20.4 s (top 5.28); whole-body
  payload dash 20.9 s (top 5.22).
- One fall: `mixed_payload` at 10.7 s.

**Straight top-speed check** (`eval_hybrid_dhav1w.py`, flat, 12 s, settled
after 5 s; `runs/topspeed_check/L35900`):

| Command (m/s) | Mean vx (m/s) | Top vx, 0.5 s mean (m/s) | Leg share | Heading at end |
|---|---|---|---|---|
| 5.5 | 5.49 | 5.52 | 0.51 | −2° |
| 6.0 | 5.53 | 5.56 | 0.52 | +11° |

It does not go faster at 6.0 than at 5.5: the policy plateaus at ~5.5 m/s.

**`eval_policy_dhav1w.py`** (from `MODEL_CARD.md`; flat, 8 s per command):
- `vx_err_rms` 0.053 m/s, no falls in 16 runs.
- 5.437 m/s at a 5.5 command.
- Lateral ±0.5 m/s gives 0.36–0.39 m/s.

### J.2 Comparison, same settings (52 scenarios, vmax 6.5, ref 4.0)

| Checkpoint (stage) | Total | Speed | Effic. | Track. | Control | Push | Payload | Terrain | Sim2real | Stab. | Self-coll. | Top m/s | 100 m s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 33196 (SweepWideBlend) | 71.8 | 100 | 21 | 78 | 45 | 88 | 35 | 66 | 69 | 90 | 100 | 5.51 | 20.0 |
| 36195 (SpecNoSlope) | 71.1 | 100 | 23 | 78 | 35 | 96 | 30 | 55 | 69 | 100 | 98 | 4.23 | 24.6 |
| 34800 (Stride) | 73.2 | 100 | 22 | 82 | 45 | 94 | 46 | 54 | 68 | 100 | 92 | 5.16 | 20.8 |
| 35600 (Stride) | 72.1 | 100 | 21 | 83 | 45 | 93 | 46 | 43 | 68 | 100 | 91 | 5.34 | 20.2 |
| 35800 (Stride) | 71.7 | 100 | 21 | 83 | 46 | 95 | 47 | 39 | 72 | 96 | 94 | 5.36 | 20.1 |
| **35900 (LegClear)** | **72.4** | 100 | 21 | **81** | 44 | 92 | **50** | 42 | **76** | 98 | **97** | **5.53** | **19.3** |

**What changed from stage to stage:**
- **33196 → 36195** (Spec / NoSlope): payload falls gone and push 88 → 96, but
  the top speed dropped 5.51 → 4.23 and control fell 45 → 35.
- **33196 → 34800** (Stride from 33196):
  - Payload 35 → 46: no whole-body-payload falls (33196 fell in all 5).
  - Tracking 78 → 82.
  - Top speed 5.51 → 5.16.
  - Self-collision 100 → 92: the rear legs collide.
- **34800 → 35900** (LegClear):
  - Self-collision 92 → 97.
  - Top speed 5.16 → 5.53; 100 m 20.8 → 19.3 s.
  - Payload 46 → 50, sim2real 68 → 76, lateral tracking 53 → 71.
  - Lost: terrain 54 → 42 (`steps_fast` 62 → 20, `mixed_payload` fall),
    `push_top_speed` 92 → 81.

**Per-scenario scores** (F = fell):

| Scenario | 33196 | 36195 | 34800 | 35900 |
|---|---|---|---|---|
| lateral | 38 | 47 | 53 | **71** |
| yaw_in_place | 85 | 76 | 84 | 75 |
| stand_still | 98 | 94 | 100 | 88 |
| turn_at_speed | 4 | 21 | 4 | 3 |
| slalom_fast | 42 | 4 | 40 | 43 |
| lateral_at_speed | 70 | 39 | 71 | 69 |
| hard_stop | 8 | 9 | 8 | 5 |
| push_top_speed | 93 | 96 | 92 | 81 |
| push_payload_speed | 50 (no recovery) | 97 | 97 | 94 |
| payload_com_fl / fr / rl / rr | 45 / 41 / 43 / 41 | 20 / 21 / 6 / 11 | 54 / 55 / 47 / 47 | 55 / 55 / 48 / 47 |
| payload_15kg | 39 | 32 | 60 | 57 |
| payload_lateral_yaw | 42 | 52 | 52 | 63 |
| payload_wb_com_fl / fr / rl / rr | 0F / 0F / 0F / 0F | 6 / 10 / 14 / 13 | 21 / 26 / 4 / 7 | 34 / 29 / 23 / 15 |
| payload_wb_20kg | 0F | 7 | 21 | 24 |
| rough6_cruise | 99 | 95 | 56 | 79 |
| rough10_cruise | 95 | 49 | 39 | 39 |
| rough10_fast | 33 | 39 | 53 | 37 |
| steps_cruise | 84 | 62 | 91 | 90 |
| steps_fast | 51 | 54 | 62 | 20 |
| mixed_payload | 49 | 47 | 36 | 0F |
| rough_turning | 49 | 36 | 43 | 29 |
| friction_low_turn | 33 | 22 | 24 | 37 |
| obs_noise | 61 | 29 | 61 | 59 |
| latency_20ms / 40ms | 51 / 37 | 65 / 61 | 55 / 57 | 54 / 59 |
| combined_stress | 68 | 74 | 42 | **100** |
| lateral_beyond / yaw_beyond | 39 / 72 | 57 / 55 | 39 / 72 | 55 / 71 |

**Not listed above:**
- 88–100 for all four checkpoints: both dashes, `speed_ladder`, `payload_dash`,
  `payload_wb_dash`, the four `push_standing` / `push_cruise` scenarios,
  `push_turning`, `friction_low_dash`, `friction_high_dash`, `weak_motors`,
  `random_commands`.
- `slow_fwd_back`: 94–95. `combined`: 74 / 77 / 78 / 79.
- `cruise_1p5`: 43–45. `cruise_fast`: 0 for all four, the efficiency
  category's weak point.

### J.3 Earlier stages (46 scenarios; vmax 5.0 or 5.5)

| Checkpoint (stage) | vmax | Total | Speed | Effic. | Track. | Control | Push | Payload | Terrain | Sim2real | Stab. | Top m/s | 100 m s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 19000 (Barrier) | 5.0 | 73.6 | 100 | 20 | 49 | 69 | 88 | 54 | 58 | 65 | 100 | 5.00 | 21.2 |
| 21999 (Exam) | 5.0 | 74.8 | 96 | 21 | 73 | 63 | 96 | 56 | 60 | 70 | 98 | 4.70 | 22.3 |
| 24000 (StableRelax) | 5.0 | 73.3 | 99 | 23 | 67 | 67 | 87 | 53 | 45 | 69 | 98 | 4.93 | 21.6 |
| 25699 (StableRelax) | 5.0 | 74.1 | 100 | 21 | 69 | 69 | 95 | 59 | 40 | 68 | 98 | 5.00 | 21.0 |
| 25699 (StableRelax) | 5.5 | 72.7 | 100 | 21 | 69 | 63 | 91 | 56 | 33 | 68 | 100 | 5.32 | 20.2 |
| 30197 (Lean) | 5.5 | 74.2 | 100 | 22 | 75 | 67 | 88 | 63 | 36 | 67 | 100 | 5.25 | 20.4 |
| **33196 (SweepWideBlend)** | 5.5 | **79.0** | 100 | 21 | 79 | 71 | 94 | 61 | 72 | 70 | 100 | 5.52 | 19.4 |
| 36195 (SpecNoSlope) | 5.5 | 74.2 | 96 | 23 | 78 | 48 | 96 | 58 | 56 | 73 | 100 | 4.73 | 22.2 |

The 79.0 of 33196 is not comparable with J.2: that suite has no whole-body
payload scenarios, and vmax is 5.5. On the J.2 settings 33196 scores 71.8.

Partial suites before H.11 (`view` = speed / control / push / payload;
`terrain` = terrain / sim2real), vmax 5.0:

| Checkpoint | `view` total | Top m/s | `terrain` total |
|---|---|---|---|
| 12900 (SprintTurn) | 78.0 | 5.00 | 82.8 |
| 15800 (SprintTrot) | 78.4 | 4.66 | 81.6 |
| 16200 (Wide) | 85.3 | 4.82 | 76.3 |
| 16400 (Wide) | 84.3 | 4.76 | 63.2 |
| 19000 (Barrier) | 86.2 | 5.00 | 80.8 |
| 19199 (Barrier) | 80.3 | 4.87 | 80.1 |

### J.4 Speed and leg propulsion across all stages (hybrid eval, flat)

Each cell is achieved vx (m/s) / legs' share of positive work. No run fell.

| Checkpoint | 3.0 | 3.5 | 4.0 | 4.5 | 5.0 | 5.5 | 6.0 |
|---|---|---|---|---|---|---|---|
| 4999 (S6, scratch) | 3.09 / 0.00 | – | 3.17 / 0.06 | 3.06 / 0.01 | – | – | – |
| 7500 (Sprint) | 3.14 / 0.08 | 3.47 / 0.21 | 3.38 / 0.20 | 4.59 / 0.44 | 4.25 / 0.39 | – | 3.06 / 0.01 |
| 8100 (Sprint5) | – | 4.33 / 0.33 | 4.72 / 0.41 | 4.78 / 0.44 | 4.74 / 0.45 | – | – |
| 10000 (Sprint5Cap) | 3.05 / 0.25 | 3.58 / 0.31 | 4.03 / 0.35 | 4.34 / 0.40 | 4.54 / 0.43 | – | – |
| 12900 (SprintTurn) | 2.98 / 0.09 | 3.50 / 0.18 | 4.20 / 0.32 | – | 4.97 / 0.43 | 4.95 / 0.44 | – |
| 15800 (SprintTrot) | 3.01 / 0.01 | 3.57 / 0.12 | 4.05 / 0.26 | – | 4.63 / 0.39 | 4.60 / 0.37 | – |
| 16200 (Wide) | 2.89 / 0.00 | 3.47 / 0.12 | 4.00 / 0.23 | – | 4.81 / 0.40 | 4.92 / 0.41 | – |
| 19000 (Barrier) | 3.21 / 0.13 | 3.70 / 0.23 | 4.07 / 0.29 | – | 4.98 / 0.44 | 5.23 / 0.47 | 5.29 / 0.48 |
| 21999 (Exam) | 2.98 / 0.00 | 3.48 / 0.11 | 3.97 / 0.25 | – | 4.68 / 0.42 | 4.79 / 0.44 | 4.75 / 0.45 |
| 24900 (Steady) | 2.84 / 0.00 | 3.40 / 0.17 | 3.94 / 0.30 | – | 4.73 / 0.44 | 4.90 / 0.46 | −0.01 (stalled) |
| 25699 (StableRelax) | 3.06 / 0.07 | 3.58 / 0.19 | 4.10 / 0.31 | – | 4.99 / 0.46 | 5.29 / 0.50 | 5.38 / 0.51 |
| 30197 (Lean) | 3.07 / 0.04 | – | 4.01 / 0.38 | 4.56 / 0.41 | 5.01 / 0.44 | 5.23 / 0.47 | 5.17 / 0.47 |
| 33196 top-1 | 2.98 / 0.10 | – | 4.05 / 0.44 | 4.53 / 0.46 | 4.95 / 0.47 | 5.25 / 0.48 | 5.24 / 0.47 |
| **33196 dense** | 2.96 / 0.06 | – | 4.03 / 0.41 | 4.65 / 0.47 | 5.20 / 0.48 | 5.53 / 0.50 | 5.57 / 0.50 |
| **35900** | – | – | – | – | – | 5.49 / 0.51 | 5.53 / 0.52 |

33196 dense also reached 5.45 m/s at a 6.5 command.

From 7500 on, the legs do about half of the positive work above 5 m/s. The
best stages (33196, 35900) top out at 5.5–5.6 m/s whatever the command.

---

# Part V: after the submission

## K. Stages that did not beat 35900, and open work

All of these resume `model_35900` (or a later checkpoint, as noted) with
`--learning_rate 2e-5` and 1000 iterations. Evals use the J.2 settings.

| Commit | Stage | Change (summary) | Best checkpoint: total / top m/s | Verdict |
|---|---|---|---|---|
| (none) | LegClear continued | Same task as 35900 | 36700: 71.9 / 4.80 | Speed slid with the flat-column row (5.53 → 4.80). |
| 25dac16 | LegClearFloor | Cap floor at best − 0.4 (was 0.2) | not evaluated | Superseded by Speed |
| 25dac16 | LegClearSpeed | Speed exam on row-0 friction and pushes; terrain-cap bars 0.12 / 0.20; `stride_stroke_length` removed; stride paid to 0.15 s; patch-slip-gated sweep to 3.5 m/s; 97 % torque limit on the flat sprint; payload 10–15 kg | 37200: 72.2 / **4.54** (terrain 69) | Terrain up; leg-propulsion pay cut ~1.0 → 0.35 /s, so speed lost |
| 4db9ae8 | LegClearRobust | Floor's stride rewards + Speed's curriculum fixes; condition headroom on flat; flat-sprint push exemption; no cap floor; `track_yaw_at_speed` (3 m/s²) | 36300: 73.5 / 5.26; **36500: 72.0 / 5.27, no falls**; 36899: 73.2 / 5.27 | Push exemption cost `push_top_speed` (96 → 50); headroom gave no payload gain |
| 4db9ae8 | LegClearRobustCalf | Robust + `calf_speed_soft_limit` −2.0 above 85 % of 9.52 rad/s from 4.2 → 5.0 m/s; `lin_vel_z` relaxed from 5.0 m/s | 36899: 73.3 / 4.95 | Slowed the stride |
| ed241f3 | LegClearGait (resumes Robust 36500) | Push exemption and headroom removed; command lat-acc 3.0; flat sprint 4.5 → 5.5 m/s: `flight_penalty` off, stance calf → −1.2 rad, swing calf fold limit −1.6 rad, stride period 0.28 → 0.22 s | 36800: 73.0 / 5.06; 37200: 70.9 / 4.67; 37499: 71.4 / 4.77 | Knee reward stayed flat; front stance calf bent more (−1.58 vs −1.54 rad); +31 to +46° heading drift. Failed. |

**Straight top-speed check** at 5.5 / 6.0 m/s commands (mean vx, m/s):

| 35900 | Robust 36500 | Robust 36899 | Calf 36899 | Speed 37200 | LegClear 36700 |
|---|---|---|---|---|---|
| 5.49 / 5.53 | 5.33 / 5.33 | 5.36 / 5.34 | 5.17 / 5.08 | 4.90 / 4.76 | 4.99 / 4.93 |

No checkpoint goes faster at 6.0 than at 5.5. **35900 is still the fastest
policy, and stays the submission.**

**Open work:**
- **Feasibility of 6–7 m/s on this hardware** (`scripts/sprint_feasibility_to.py`,
  results in `analysis/feasibility/`). The model:
  - planar trajectory optimisation (CasADi + IPOPT, direct collocation) of
    one periodic flying-trot half-cycle with a diagonal swap
  - rolling wheel contact and a friction cone of μ 0.8
  - each motor held to its DC torque-speed curve, scaled by the torque
    fraction
  - mass from the XML (22.9 kg) plus the payload on the trunk
  - command `--gait trot --sweep 4.0 9.0 0.5 --n_stance 16 --n_flight 10`

  Highest speed with a feasible periodic gait:

  | Payload | Torque 100 % | Torque 90 % |
  |---|---|---|
  | 0 kg | 9.0 m/s (sweep top) | 8.6 m/s |
  | 15 kg | 8.0 m/s | 7.4 m/s |

  The optimal gait, no payload, 100 % torque:

  | Speed (m/s) | Period (s) | Duty | Flight (s) | Thigh peak, of no-load | Calf peak, of no-load | Calf at touchdown, front / rear (rad) | Peak Fz (N) |
  |---|---|---|---|---|---|---|---|
  | 5.5 | 0.58 | 0.23 | 0.155 | 0.51 | 0.94 | −1.18 / −1.38 | 357 |
  | 6.0 | 0.52 | 0.19 | 0.160 | 0.60 | 1.07 | −1.20 / −1.49 | 375 |
  | 6.5 | 0.48 | 0.16 | 0.162 | 0.69 | 1.05 | −1.27 / −1.56 | 447 |
  | 7.0 | 0.45 | 0.14 | 0.160 | 0.77 | 1.04 | −1.36 / −1.66 | 534 |

  With 15 kg at 90 % torque, 7.0 m/s needs a 0.32 s period, duty 0.16 and a
  0.11 s flight.

  **What it shows:**
  - 7 m/s is not ruled out by the motors or the friction.
  - The optimal gait is a **long flying stride**: ~0.16 s of flight, short
    stance (duty 0.14–0.19), and 0.45–0.52 s periods with no payload. The
    trained policy instead runs ~0.28 s strides with most wheels in the air.
  - The wheels sit at their 45 rad/s limit throughout.
  - The calf is the binding joint in every solution: it uses all its torque
    and swings slightly faster than its no-load speed, where the motor can
    only brake.

  **Limits of the study:**
  - planar, so no roll, yaw or lateral balance
  - one ideal periodic cycle, no disturbances
  - no actuator delay or PD tracking
  - rigid bodies and an exact contact model

  So these numbers are upper bounds, not targets the policy can be expected
  to reach as they stand.
- **`deploy.yaml`** declares 5.5 / ±0.5 / ±1.0, while training reached
  6.5 / ±0.6 / ±1.1. Decide the limits before the submission is committed.

---

# Part VI: stages from 2026-11-18 to 2026-11-23

## L. How these results were measured

**Scenario sweep** (`scripts/eval_scenario_dhav1w.sh` → `eval_scenario_dhav1w.py`,
MuJoCo CPU, 114 runs). Results are in `analysis/scenario_sweep_dhav1w/<set>/<ckpt>/summary.{md,csv}`.

| Group | Runs | What it tests |
|---|---|---|
| A | 4 | 100 m dash at full stick: flat, and uneven (6 cm, 3 seeds) |
| B | 11 | Commands: drift, spins, turns, backward, lateral, stop from max, random |
| C | 28 | 10 / 15 / 20 / 25 kg payload with whole-robot COM shifts (±7 cm x/y, +14 cm z, corner) |
| D | 23 | 250 N pushes: standing, half and full speed, braking, turning |
| E | 18 | Terrain at full stick: uneven 4 / 8 cm, 10 cm bars, blocks, steps, mixed (3 seeds) |
| F | 10 | Friction 0.3 / 0.5 / 1.2, patches, split ice, drop and brake |
| G | 11 | Sim2real: latency 10 / 20 / 30 ms, noise and bias, Kp / Kd ×0.8 / ×1.2, torque ×0.8 |
| H | 9 | Stacked: 10 kg at +7/+7/+14 cm, three 250 N pushes, random friction, 20 ms latency, noise, on flat / uneven / bars |

- **Pass/fail rules:** a run fails on a fall (pitch or roll past 70°, or trunk
  contact), on any self-collision, or on not finishing.
- **Self-collisions:** most are 0.01–0.06 s contacts. Each still fails the run.

**Settings.** Results only compare within the same settings:

| Setting | Deploy limit (vx) | Leg-motor model | Sets |
|---|---|---|---|
| Linear | 5.5 (`submission/deploy.yaml`, or the run's own limits set to 5.5) | mjlab's linear DC curve | `legclear_cands`, `hwsafe_cands`, `flytrot_cands`, `pitch_cands`, `jointref_cands`, `rsi_cands`, `rsiimit_cands`, `nearask_cands`, `scratch_cands`, `scratch_hipref` |
| Linear, 6.3 | 6.3 (`deploy_vx6p3.yaml`) | linear | `hipref_vs_39300_vx6p3`, `rsiimit_cands_vx6p3` (group A only) |
| **Measured** | 5.5 (`runs/deploy_su_vx5p5.yaml`) | **xTerra's dyno curve** (`--actuator-model measured`; see N.1), which the judge evaluates with | `speedunlock_measured`, `acs_measured` |

36899 passes 105/114 under both motor models, so the two settings score
robustness alike. Its flat dash is 20.09 s (linear) and 19.98 s (measured).

**Custom eval** (`scripts/custom_eval_dhav1w.py`, 52 scenarios, vmax 6.5,
ref 4.0, the J.2 settings). It was used for ToGait and HwSafe, before the
scenario sweep replaced it.

## M. Stages, in commit order

All of these resume a checkpoint of the same network, except the scratch line
(M.10) and the SpeedUnlock scratch tasks (M.14, M.16–M.18). The robot, actuators, PD gains,
action scales and clips, the actor observation terms and `deploy.yaml` stay
unchanged throughout. The one exception is the H30 phase tasks (M.9), which
change the history length.

| # | Commit | Stage (task middle part) | Resumes | Run | Main change |
|---|---|---|---|---|---|
| M.1 | b0edfb7 | `…LegClearToGait` | 35900 | 2026-11-18_21-56-06 | Stride period and flight paid toward the trajectory optimisation's (TO) flying trot; stance calf ≤ −1.2 rad |
| M.2 | 2fe015a | `…LegClearHwSafe` | 35900 | **2026-11-19_03-17-11 → `model_36899`** | `calf_limit_overrun` −10 → −80; new `joint_speed_over_no_load` on calves and wheels (−15) |
| M.3 | 101490e | `…FlyTrot` | 35900 | – | Flight no longer charged at sprint commands; fly-trot targets on four terrains; leg std cap 0.30 → 0.40, entropy 0.001 → 0.002 |
| M.4 | cc4684f | `…FlyTrotLongFlight`, `…LongFlightPitchHwSafe` | 36899 | 2026-11-19_09-19-43 (pitch run) | Only flights > 30 ms paid; `sprint_pitch` −20 toward the TO pitch; HwSafe terms |
| M.5 | 7451080 | `…FlyTrotJointRef` | 38600 | 2026-11-19_21-54-38 | `sprint_joint_ref` (weight 4, std 0.35 rad): thigh and calf follow the TO trajectory |
| M.6 | 5bbb7ca | `…FlyTrotRsi` | 38600 | 2026-11-20_23-09-17 | Reference-state init: half of the eligible flat resets start mid-stride on the TO trot at 5–7.5 m/s; speed paid to 7.5 |
| M.7 | a6d3dbc | `…FlyTrotRsiImit` | 39300 | – | `sprint_joint_ref` 4 → 12; new `sprint_trunk_ref` and `sprint_hip_ref` |
| M.8 | 3861c39, 271082b, b98104b | `RsiWide`, `RsiWideRowCaps(H12Phase)`, `…NearAsk` | 43200 | – | Wider reference (4.0–7.5 m/s, 0/10/15 kg); per-row-band terrain speed caps; over-asked commands; gait-phase estimator |
| M.9 | 3861c39, 271082b | `RsiImitH30Phase`, `RsiImitH12Phase`, `RsiWideH30Phase` | widened | – | Gait-phase estimator in the actor; 30-frame history (H30) or 12 (H12) |
| M.10 | 3861c39, 338b782, a6f0943, df45ed5, 1c23ed3 | `RefScratch` → `Explore` → `ExploreCapped` → `RowCapsSettle` → `HipRefRowCapsSettle` (all H30Phase) | scratch | experiment `mjlab/dhav1w_moe_ref_scratch`, last run 2026-11-23_01-24-01 | The RSI stage trained from scratch, with a privileged critic and exploration settings |
| M.11 | 1c23ed3 | `…RsiHipRefRowCaps` | 43200 | 2026-11-22_17-44-55 | Reference re-solved within the hip-abduction motor at μ 0.6, plus per-row-band caps |
| M.12 | 002d849, 6da53b1 | `…RsiStableFast`, `…NoRef`, `…RefLight` | 39300 / 36899 | NoRef: 2026-11-23_04-17-34 | Roll and accel-pitch penalties, wider stance, payload corners, latency ramp 20 → 35 ms; NoRef drops the TO imitation and RSI |
| M.13 | eff2559 | `…NoRefLat15`, `…NoRefLat15SpeedUnlock` | 36899 | SU: 2026-11-23_16-12-28 | 5/10/15 ms latency per episode; measured leg-motor curve; looser speed-cap bars; relaxed pitch, flight and stance terms; `touchdown_rim_match` |
| M.14 | 323685e | `…SpeedUnlockScratch` | scratch | 2026-11-23_17-20-18_scratch_explore | SpeedUnlock from scratch: std caps off, entropy 0.01 |
| M.15 | b88e31d | `…SpeedUnlockAcs` | 36899 | 2026-11-23_17-30-12 | Adaptive command scheduling on half the sprint lane |
| M.16 | 246d93d | `…SpeedUnlockTile40Scratch` | scratch | – | Falls charged to the tile they happen on; 40 m tiles, 20 s episodes |
| M.17 | 73df4ca | `…SpeedUnlockTile40PrivScratch` | scratch | – | Tile40 plus payload, wheel friction and push wrench in the critic (414 → 432 inputs) |
| M.18 | 73df4ca | `…SpeedUnlockTile40PrivLat1Scratch` | scratch (or M.17) | – | Tile40Priv with lateral commands to ±1 m/s, the ceiling growing 0.5 → 1.0 m/s with the terrain row |
| M.19 | 559c68e | `…Tile40PrivLat1LowCaps` | M.18 `model_1200` | 2026-11-24_03-48-05 | Per-terrain speed caps start at 2.0 m/s |
| M.20 | b6d31ad | `…Tile40PrivLat12AbsCapsSettleScratch` | M.19 `model_3200` | 2026-11-24_19-11-42 → `model_4400` (best, 103/114) | Lateral 1.2, absolute-error cap exams, self-collision −20, staged std caps (adaptive LR silently off: M.21) |
| M.21 | 934bd78, 305e01f | `…Tile40PrivLat12AbsCapsWheelMean` | M.20 `model_4400` | 2026-11-25 (smoke) | std-schedule shadow bug fixed; hinge on the wheel actor mean beyond ±9 with warm-up |
| M.22 | 9871dc0, bf976e7 | `…AbsCapsClear`, `Success`, `Robust`, `All` | M.20 `model_4400` | 2026-11-25_04-24-57_clear → `model_6800` (best, 85/93) | Report stages 2–5: self-collision termination; collision-aware exams; stacked disturbances + axis-gated standstill; all together (results M.23) |
| M.23 | 994638a | – | – | – | Results of stages 1–4 on the new 93-case sweep: Clear best (clear_6800 85/93, 19.36 s) |
| M.24 | 9786e99 | `…AbsCapsClearGap` | Clear `model_6800` | not trained (superseded by M.25 Gap) | Barrier on the same-side wheel-cylinder gap, checked against `mj_geomDistance` |
| M.25 | 9786e99, 100bb4d | `…AbsCapsClearStackWheel`, `…Gap`, `…Speed`, `…GapSpeed`, `…GapSpeedRobust` | Clear `model_6800` | 2026-11-26_05-51-41_csw_both → `model_9200` (87/93); csw_speed → `model_8800` (87/93), csw_gap → `model_8400` (85/93) (M.29) | Bars + potholes, stack curriculum, wheel headroom (target 39, band 37–40 rad/s, idle spin), one-sided tracking; clearance barriers; thigh-driven stride |
| M.26 | 5bcf095 | `…ClearWheel`, `…Stride`, `…Barrier`, `…Stack`, `…JudgeTerrain`, `…Track` | Clear `model_6800` | only_wheel, only_barrier, clear_cont swept (M.28); others queued | One stage per M.25 change, against the `clear_cont` control |
| M.27 | 29f1c69, 302c11c | `…ClearDrive`, `…ClearStackWheelGapSpeedDrive` | Clear `model_6800` | only_drive → `model_7800` (86/93, M.30); csw_drive queued | Thigh sweep, stance knee band [−1.45, −1.15], stance wheel push, leg load balance; knee overspeed ×3; front landing band 0–5 cm; terrain levels kept by column name on resume |
| M.28 | 302c11c | – | – | – | Sweep of 11 checkpoints (93-case set); constrained selection rule in `rank_sweeps.py` |
| M.29 | – | – | – | csw_gap → `model_8400` (85/93, constrained), csw_speed → `model_8800` (87/93, 19.34 s, knee runs 22) | Sweep of csw_gap and csw_speed: stride terms carry M.25; the barrier alone hurts |
| M.30 | – | – | – | only_drive → `model_7800` (86/93, 20.35 s) | only_drive sweep; sweeps used the deploy-file motor model, not the measured curve; speed held by the gait, not the exam (literature: HOUND, BP2) |
| M.31 | 5ef03a8 | `…ClearStackWheelSpeedSprint` | csw_speed `model_8800` | 2026-11-27_03-21-33_csw_sprint → `model_10800` (85/93, 19.01 s) and `model_10000` (83/93, 18.94 s), measured curve (M.33) | A10 sprint pay above 5 m/s, five effort penalties halved on sprint commands, front thigh stop at 62.2° |
| M.32 | – | – | – | – | Training of csw, only_stride / stack / terrain / track, csw_drive, csw_both_robust, csw_sprint: the uneven (pothole) and bars caps collapse to 1 m/s once rows are kept; drive and robust stages lose speed |
| M.33 | – | – | – | – | Sweep on the measured motor curve: csw_sprint_10800 best balanced, csw_sprint_10000 fastest, only_stride_9299 most robust (E 18/18); knee overspeed on every obstacle run is a motor-model property |
| M.34 | – | – | – | – | Attitude penalties do not cost speed; motor derating (back-EMF limit, thermal I²t foldback) and saturation per checkpoint; training terrain against the judge's |
| M.35 | – | `…ClearStackWheelSpeedSprintSix` | csw_sprint `model_10000` | not trained yet (`csw_sprint6`) | Bars / pothole columns at the judge's heights + 20–25 %, sprint lane from 5 m/s, `motor_heat` derating guard (sustained RMS use above 71 %), stack level kept on resume |

Training-side fixes in the same period:
- **239c9eb.** `--resume` and `--warm_start` restart at the checkpoint's own
  learning rate. They used to restart at 1e-3. `model_44000` resumed onto its
  own task gave a first-update KL of 138.6, against 0.025 at its own LR.
- **022d7e1.** A resumed run used to jump straight to the end of the latency
  curriculum (35 ms). It now starts at the curriculum's floor.
- **b98104b.** With `--distributed`, the velocity and phase estimators' Adam
  steps now average gradients across GPUs. Before, the copies drifted apart.

### M.1 ToGait (b0edfb7), resumes 35900

The flat-sprint gait was paid toward the TO's flying trot: period, flight time,
`stride_frequency` off on flat sprints, and stance calf targets ≤ −1.2 rad.

- **Custom eval:** 36200 scored 73.7 (top 5.35 m/s); 36300 scored 71.5 (top
  5.10). 35900 scored 72.4 (top 5.53). Source: `runs/togait_cands/ceval_*.log`.
- **Gait:** unchanged from 35900. Period 0.28 s, 20 ms flights, and the rear
  calf still past the knee's straight stop: −55 mrad (36200) and −37 mrad
  (36300) from `runs/topspeed_check/T36*`, against 35900's −74 mrad.
- **Verdict:** failed. Pay toward a target gait on about 30 % of envs (the flat
  ones) did not move the gait, and speed was lost.

### M.2 HwSafe (2fe015a), resumes 35900 → `model_36899`

Changes:
- `calf_limit_overrun` −10 → −80
- new `joint_speed_over_no_load` on calves and wheels (−15, scale 0.1), active
  only when the joint is back-driven past the motor's no-load speed

Results:
- **Knee stop:** at a 5.5 m/s command, the closest calf approach to its hard
  stop went from 74 mrad **past** it (35900) to 110 mrad short of it (36899),
  from `runs/topspeed_check/H36899`.
- **Linear sweep:** 92 → **105**/114. A 2/4 → 4/4, E 9 → 16/18, H 0 → 3/9,
  self-collision runs 21 → 7.
- **Cost:** flat dash 19.29 → 20.09 s; dash tilt 12.4° → 18.8°.
- **Custom eval:** 36899 scored 71.7 (top 5.09 m/s). Part of that drop comes
  from the `hard_stop` and `turn_at_speed` scenarios, which ask for vmax 6.5,
  above the policy's top speed.
- **Verdict:** **the largest robustness gain of the period.** Every later stage
  keeps these terms.

### M.3–M.4 FlyTrot, then LongFlightPitchHwSafe

- **FlyTrot (from 35900):** the policy farmed the flight reward with one-step
  hops (20 ms; 3.5–4.7 flights/s), and self-collisions came back without the
  HwSafe terms.
  - Linear sweep: 36400 scored 87 and 36500 scored 90 (E 3/18 and 7/18).
  - **Verdict:** degraded.
- **LongFlightPitchHwSafe (from 36899):**
  - Only flights longer than 30 ms pay.
  - `sprint_pitch` charges pitch more than 3° from the TO's mean pitch,
    phased in from 3.2 to 4.2 m/s.
  - The HwSafe terms are back.
- **Pitch-run results, linear sweep:**

| Checkpoint | Pass | Falls | Flat dash (s) | vx held | Dash tilt (°) |
|---|---|---|---|---|---|
| 36899 (ref) | 105 | 7 | 20.09 | 5.16 | 18.8 |
| 37400 | 99 | 6 | 19.96 | 5.18 | 17.5 |
| **38600** | **104** | **5** | 20.00 | 5.17 | **13.8** |
| 39000 | 101 | 6 | 20.15 | 5.15 | 11.0 |
| 40400 | 104 | 6 | 20.83 | 4.98 | 10.2 |

- **What `sprint_pitch` did:** tilt fell 18.8° → 13.8° at the same speed and
  about the same robustness. Posture improved, but speed didn't.
- **Gait:** unchanged per `runs/gait_to_probe_pitch38600.txt`: period 0.30 s,
  flight 20 ms, about 4.3 flights/s at 5.5–6.0 m/s.

### M.5 JointRef (7451080), resumes 38600

Linear sweep: 39400 scored **106** (6 falls, E 18/18, but the dash slowed to
21.11 s at 4.89 m/s). 39900 scored 102 (20.89 s); 40100 scored 105 (20.83 s).
`sprint_joint_ref` fell from 0.23 to 0.13 during training.
- **Verdict:** best pass count of any linear sweep, but **slower** (+0.8 to
  1.1 s on the dash). The gait didn't follow the reference.

### M.6–M.7 Rsi and RsiImit

**Rsi (from 38600), linear sweep:**

| Checkpoint | Pass | Falls | Flat dash (s) | vx held | Tilt (°) |
|---|---|---|---|---|---|
| 39000 | 101 | 6 | 20.11 | 5.17 | 10.8 |
| **39300** | 102 | 6 | **19.88** | 5.26 | 11.1 |
| 39400 | 100 | 6 | 19.87 | 5.24 | 10.7 |

- **Posture moved toward the TO**, per `runs/gait_to_probe_rsi39300.txt`. At a
  5.5–6 m/s command:
  - pitch went from +7.6–8.4° (38600) to +3.8–4.1°
  - base height went from 0.454 to 0.465–0.468 m
  - stride stayed 0.28 s, with 20 ms flights
- **Feasibility check:** a feasibility check on 2026-11-23 found that the TO trot cannot be held in the sim,
  even with its own torques fed forward plus joint PD. It lost 1.45 m/s per
  cycle at 6 m/s (`analysis/feasibility/`, and the NoRef cfg docstring).

**RsiImit (from 39300), linear sweep:**

| Checkpoint | Pass | Falls | Flat dash (s) | vx held | Tilt (°) | E |
|---|---|---|---|---|---|---|
| 40400 | 95 | 7 | 19.98 | 5.25 | 16.3 | 10/18 |
| 40900 | 102 | 6 | 20.50 | 5.06 | 20.6 | 17/18 |
| 42900 | 98 | 8 | 20.06 | 5.28 | 3.4 | 14/18 |
| **43200** | **103** | 6 | 20.01 | 5.25 | **3.6** | **18/18** |
| 44299 | 100 | 5 | **19.60** | **5.40** | 3.1 | 15/18 |

- **Tilt:** from 42900 on, the dash tilt drops from 11–21° to 3–4°. That's the
  best posture of any line.
- **At vx 6.3** (`rsiimit_cands_vx6p3`, group A only): no checkpoint got faster
  on the flat dash (19.91–20.90 s). The uneven dash got slower: 43200 went from
  26.17 to 29.01 s, and 42900 from 26.42 to 33.28 s.
- **Common failures:** every RsiImit checkpoint fails G at 20 and 30 ms
  latency and all nine H runs. That's all 11 of 43200's failures.

### M.8 RsiWide / RowCaps / NearAsk (from 43200)

- **RowCaps:** over-asked commands (the actor sees the uncut command) made the
  blind policy under-run on flat ground too.
  - The fleet cap fell from 6.1 to 5.2 m/s.
  - Mean sprint speed fell from 3.85 to 3.29 m/s.
  - The flat route to the fast expert fell from 47 % to 27 % (b98104b message).
- **NearAsk** (smaller over-ask):
  - The flat cap still fell from 6.0 to 4.5, and the fast-expert share from
    0.15 to 0.016 (TensorBoard).
  - The phase estimator moved actions by less than 1 %.
  - Linear sweep: 44000 scored 100 (flat dash 20.46 s, tilt 3.5°).
  - The gait didn't change (`runs/gait_to_probe_nearask44000.txt`: 0.28 s, 20 ms).
- **Verdict:** degraded. Over-asking and the phase estimator were dropped.

### M.9–M.11 Phase estimator, scratch line, HipRefRowCaps

- **Phase estimator (H12 and H30):** the policy ignored it. It moved actions
  by less than 1 %.
- **Scratch line** (RefScratch → Explore → Capped → Settle → HipRef, linear sweep):

| Checkpoint | Pass | Falls | Self-coll. | Flat dash (s) | vx held | Uneven dash (s) |
|---|---|---|---|---|---|---|
| Settle 8400 | 99 | 5 | 15 | 22.08 | 4.70 | 30.48 |
| Settle 10400 | 90 | 10 | 17 | 22.44 | 4.61 | 28.70 |
| Settle 14000 | 87 | 2 | 22 | 24.69 | 4.15 | 33.94 |
| HipRef 9600 | 100 | 4 | 9 | 24.72 | 4.75 | 42.95 |
| HipRef 10000 | 85 | 6 | 28 | 22.20 | 4.61 | 31.01 |

  - **Training metrics misled.** The training curves (band caps up, falls down)
    rose while the sim2sim sweep fell.
  - The best scratch checkpoints were 2–5 s slower than the resumed line.
  - RefScratch first stood still for 470 iterations; its costs outweighed the
    forward pay.
  - Explore learned up to 3.3 m/s. Then its uncapped std grew, and falls per
    window went from 0.44 to 10 (338b782, a6f0943 messages).
- **HipRefRowCaps (from 43200)**, swept at vx 6.3 against 39300:

| Checkpoint | Pass | Falls | Flat dash (s) | vx held | Uneven dash (s) |
|---|---|---|---|---|---|
| 39300 (ref) | 103 | 6 | 20.03 | 5.23 | 25.74 |
| 44300 | 101 | 6 | 21.73 | 4.80 | 27.64 |
| 45500 | 100 | 7 | 21.16 | 4.99 | 31.19 |
| 46300 | 98 | 8 | 20.83 | 5.09 | 32.72 |

  **Verdict:** degraded. It was slower everywhere, and 4–7 s slower on uneven
  ground.

### M.12 StableFast, NoRef, Lat15

- **RsiStableFast changes:**
  - `roll_attitude` −30·sin²(roll)
  - `accel_pitch` −100 for pitch above 5° while lagging the command
  - `stance_width` −0.8 at 0.18 m
  - payload at a corner of its COM box in 30 % of carrying resets
  - latency on every actuator, wheels included, ramped from 20 to 35 ms
- **NoRef:** StableFast without the TO imitation and RSI, resumed from 36899.
  As the latency ceiling rose 20 → 35 ms, the run slowed:
  - flat cap 5.9 → 5.0
  - held speed about 4.9 → 4.4 m/s
  - fast-expert share 0.16 → 0.05

  Source: the Lat15 cfg docstring, from TensorBoard. No sweep of NoRef or
  StableFast is on disk.
- **Lat15:** latency of 5, 10 or 15 ms per episode, with no ramp. This is the
  parent of SpeedUnlock; it wasn't trained on its own.

### M.13 SpeedUnlock (eff2559), resumes 36899 → 38898

Changes:
- **Measured leg motors.** Hip, thigh and knee use xTerra's dyno curve
  τ(ω) = min(38.71, 53.34 − 0.9759ω − 0.04997ω²). The knee gets ×2 torque at
  half the speed, so its limit is 12.15 rad/s. Each episode adds scatter:
  torque ±8 %, speed axis −5/+3 %, braking mix 0–1.
- **Speed-cap bars.** The cap rises while the at-cap error is below 0.7 m/s
  and falls above 1.0 m/s. It can drop at most 0.5 below its best. The old
  bars were 0.35 / 0.5, scaled by the cap, with a maximum drop of 0.2.
- **Relaxed terms:**
  - `accel_pitch` applies only in the first 2 s after a command is drawn
  - `flight_penalty` relaxes from 3.5 to 4.0 m/s
  - `stance_width` goes back to −0.4 at 0.17 m
- **New term:** `touchdown_rim_match` (−0.05).

**Training (TensorBoard):**
- The cap stuck at 5.8 from about +300 iterations, with an at-cap error of
  0.76–0.92.
- Leg propulsion rose against NoRef: stroke 0.10 → 0.22, `stance_retraction`
  0.34 → 0.53.
- `leg_pair_clearance` −0.002 → −0.022; `calf_over_no_load` −0.13 → −0.18.
- Entropy rose from 0.78 to 4.5, with the std pinned at its caps.

**Measured sweep:**

| Checkpoint | Pass | Falls | Self-coll. runs | Front–rear wheel hits | Flat dash (s) | vx held | Tilt (°) |
|---|---|---|---|---|---|---|---|
| 36899 (start) | **105** | 6 | **7** | **6** | 19.98 | 5.20 | 18.9 |
| SU 38400 | 97 | 6 | 17 | – | 20.66 | 5.05 | 9.7 |
| SU 38898 | 95 | 6 | 18 | 26 | 20.80 | 4.98 | 9.2 |

- **Degraded:** slower, and with 4× the front–rear wheel clashes.
- **Rear-payload stall:** with 15 / 20 / 25 kg shifted 7 cm back (`m*_x-7`),
  SU 38898 rolls at about 2.4 m/s and finishes in 41.5–45.5 s. 36899 takes
  22.8–24.5 s.
- **Gain:** dash tilt was halved.

### M.14 SpeedUnlockScratch (323685e)

This is SpeedUnlock from scratch with the std caps off (range up to 4.0) and
entropy 0.01. The run stopped by accident at 2200. TensorBoard at that point:
- The speed cap reached 3.3 m/s, and the mean sprint speed was 3.23.
- At-cap error 0.15, at-cap falls 0–1 %, terrain mean level 5.7.
- The high-speed expert untied at iteration 2026.
- Entropy rose from 18.6 to 23.2, and the wheel std from 1.95 to 2.65 (the
  action saturates at 9).
- The smoothness and action-rate costs grew by about 40 %.
- Yaw error rose from 1.08 to 1.36.

`model_2200.pt` is truncated on the server: 7.9 MB of a ~16.8 MB file, no zip
central directory, and its `_jit.pt` export is missing. The last intact
checkpoint is `model_2000` (`runs/scratch_su_cands/`).

No sweep yet.

### M.15 SpeedUnlockAcs (b88e31d), resumes 36899

Half of the sprint lane draws its next forward command within ±1 m/s of the
current speed, every 2 s. This follows Tao et al. 2026 (arXiv 2609.13289),
which reports 12.4 m/s with this scheduling against 11.0 m/s with uniform
sampling.

**Measured sweep:**

| Checkpoint | Pass | Falls | Self-coll. runs | Front–rear wheel hits | Knee peak > 1 | Flat dash (s) | Uneven dash (s) | Tilt (°) |
|---|---|---|---|---|---|---|---|---|
| ACS 37900 | 93 | 5 | 20 | 27 | 34 | **19.52** | **23.54** | 12.3 |
| ACS 38400 | 89 | 5 | 24 | 30 | 32 | 19.64 | 24.82 | 8.6 |
| **ACS 38898** | **99** | **3** | 15 | 19 | **28** | 20.14 | 24.67 | 9.6 |

`Knee peak > 1` counts runs where `leg_speed_peak_frac` (peak joint speed over
the measured no-load speed; knee 12.15 rad/s) passes 1. It doesn't fail a run.

**ACS against SpeedUnlock** (same start, 2000 iterations each). ACS 38898 is
better on every line:
- passes 99 against 95, with 3 falls against 6
- flat dash 20.14 s against 20.80
- uneven dash 24.7 s against 26.3
- 10 cm bars 32.1 s against 37.4
- **no rear-payload stall:** `m15/m20/m25_x-7` take 22.4–23.7 s, against 41.5–45.5

**ACS against 36899:**
- **Better:** fewer falls (3 against 6), half the dash tilt, and faster on
  rough ground (uneven 8 cm 26.5 against 29.8 s, bars 32.1 against 39.0).
- **Worse:** 99 against 105 passes, 19 front–rear wheel hits against 6, and a
  flat dash 0.16 s slower.

### M.16 SpeedUnlockTile40Scratch (246d93d)

**Problem.** The grid is 20 rows (difficulty, along x) by one column per
sub-terrain (along y) of 24 m tiles, and robots spawn at the tile centre with a
random heading. From rest at 2.5 m/s² a robot leaves its tile after about
2.4 s at 5 m/s, so a sprinter spends ~12 % of a 30 s episode on the tile it is
graded for. Yet every curriculum charged falls to the spawn tile:
- `terrain_levels` demoted the spawn row for a fall one row harder
- `terrain_speed_caps` counted it against the spawn column's cap
- the flat speed exam failed a robot that stumbled after running onto random_rough

No tile size or episode length fixes this alone: 60 m tiles with 10 s episodes
still keep no 6 m/s run on its tile.

**Changes:**
- **Fall grading by location** (`fall_at_location`, opt-in, on
  `terrain_levels_tracking`, `speed_from_tracking`,
  `terrain_speed_caps_from_tracking`, `terrain_band_speed_caps_from_tracking`).
  The base position at reset is where the episode ended.
  - A fall demotes only on the env's own column at or below its row.
  - It counts for a column's cap only on that column.
  - It fails the flat exam only on flat ground.
  - Tracking-ratio promotion and demotion are unchanged.
  - Logged: `Curriculum/terrain_levels/offtile_frac`, `offtile_fall_frac`, `fall_at/<terrain>`.
- **40 m tiles at the same density.** Obstacle and block counts scale with
  area (150 → 417, 8–50 → 22–139), and the Perlin `scale` with the side
  (8 → 13.3). random_rough, drop, stair hills and pyramid slopes don't depend
  on the tile size. A pyramid keeps its slope, so its peak grows (0.4 slope:
  ~4.4 → ~7.6 m).
- **20 s episodes** (from 30). A straight 5 m/s run now spends ~27 % of the
  episode on its tile.
- **`apply_tile40(cfg)`** applies all three to any task. It finds the curricula
  by function, not by term name. It raises on `terrain_levels_vel`, on
  sub-terrain types with no density rule, or when no curriculum supports the
  grading. It works on 72 of the 75 registered tasks; the 3 Phase1 /
  HighSpeed tasks are refused.

RL config: the scratch-explore one (M.14), so SpeedUnlockScratch checkpoints resume.

### M.17 SpeedUnlockTile40PrivScratch (73df4ca)

SpeedUnlock randomises payload (0 / 10–15 kg, ±7 cm COM), wheel friction
(0.25–1.5, also mid-episode), pushes (200–300 N) and a yaw moment (±1.5 N·m),
but its 414-input critic sees none of them. It has to average the returns of a
loaded robot on ice and an empty one on grip.

Added to the critic only, 414 → 432 inputs:

| Term | Size | Source |
|---|---|---|
| `payload` | 8 | base payload mass, system mass, base COM, principal moments, off the randomised model |
| `wheel_friction` | 4 | each wheel's live sliding friction |
| `external_wrench` | 6 | push force and yaw moment on the trunk, in its frame |

These are the terms of RefScratchExplore (M.10), which trained with them.
`gait_phase` is left out, because the critic already gets `foot_contact` and
`foot_air_time`. A new critic input can't be loaded from any checkpoint
(loading is strict), so this trains from scratch. The actor and `deploy.yaml`
are unchanged.

### M.18 SpeedUnlockTile40PrivLat1Scratch (73df4ca)

Tile40Priv with lateral commands up to ±1 m/s (from ±0.6). Each env's ceiling
follows its own terrain row: `0.5 + 0.5 × row / 19` m/s
(`XTerraVelocityCommandCfg.lateral_cap_by_row`, opt-in). Every lane that draws
a lateral command uses it: the uniform sample, turning sprints, at-cap, pure
sidesteps and probes (which ask up to min(1.2 × cap, cap + 0.5) on purpose).
Play, eval and `deploy.yaml` use ±1 m/s. The network is Tile40Priv's, so an
M.17 checkpoint resumes here.

Yaw is unchanged: commands are clipped to |ωz| ≤ 3 / |vx| (`max_lat_acc`
3 m/s², under the ~3.3 m/s² rollover bound with the payload up, and equal to
`track_yaw_at_speed`'s target).

M.16–M.17 have no training run yet. M.18 trained to iteration ~1337 (run
`2026-11-24_00-20-22_tile40_priv_lat1_scratch`) and was resumed from
`model_1200` as M.19.

### M.19 Tile40PrivLat1LowCaps (559c68e), resumes M.18 `model_1200`

**Problem.** M.18 started its per-terrain speed caps at 3.0 (blocks, drop), 4.0
(obstacles) and 4.5 (random_rough, uneven) while the fleet cap was 0.5 m/s. A
command is cut to the lower of the two and the cap exam only counts steps above
0.75 × the column's cap, so no command ever reached a band. `Metrics/twist/tcap_cnt`
stayed 0 for 1,337 iterations and every `terrain_speed_caps/fall_frac`, `fall_lo`,
`fall_hi` and `rel_err` was NaN.

**Change.**
- Every hard column starts at 2.0 m/s (floor 1.0, was 2.0); ceilings, step and
  bars are M.18's.
- New `clamp_to_start` option on `terrain_speed_caps_from_tracking` (off by
  default): a resumed checkpoint's saved caps are pulled to the new start once.
  The network is unchanged, so an M.18 checkpoint resumes.

**Run** `2026-11-24_03-48-05_tile40_priv_lat1_lowcaps` (experiment
`mjlab/dhav1w_moe_speed_unlock_scratch`, checkpoints every 200), iterations
1204 → ~7700, then evaluated at 3200, 6000 and 7600.

#### Training curves

| Iterations | What happened |
|---|---|
| 1200–3200 | Fleet cap 1.9 → 4.7 m/s, terrain row 3 → 12, flat at-cap falls 0 %, no dead experts after ~2000, fast-expert share 0.10. |
| 3450–3800 | `Episode_Termination/fell_over` 0.75 → 3.9, `time_out` 3.8 → 1.9. Flat-column fall rate 4.7 % (2800) → 13 % (3200) → 30 % (3500) → 68 % (3600+). The fleet exam's at-cap fall rate went to 24–37 %; terrain caps fell (rough 5.0 → ~1.5–2.0 by 4000). 3200 is the last checkpoint before it. |
| 4000–7700 | Recovered by ~5600. Fleet cap climbed 4.7 → 6.2 (flat at-cap falls 0.9 %, at-cap error 0.86 m/s), terrain row 12.4, `base_contact` 0. |

Problems in the log:
- **Blocks, drop and uneven stayed at the 1.0 floor** from ~2800 / ~4000 to the
  end. Their windows read `rel_err` 0.13–0.17 (about 0.14 m/s of noise, which is
  14 % of a 1.0 m/s command) with 2–8 % falls: between `promote_err` 0.12 and
  `demote_err` 0.20, so the cap neither rose nor fell. These terrains were
  trained at ≤ 1 m/s.
- **Action noise only grew.** `mean_std` 0.95 → 1.7; wheel stds on their 4.0 cap
  (about 20 rad/s of noise on a ±45 rad/s clip); leg stds 0.8–1.0; entropy ~27.
  The scratch-explore cfg has `entropy_coef` 0.01 and no per-group std caps.
- `mean_reward` is negative (about −14) and flat from 4000: not a guide, because
  the curriculum keeps raising the difficulty.

#### Sweep results (scenario sweep, 114 runs, measured motors, `deploy.yaml` vx 5.5, vy ±1.0, wz ±1.1)

| | 3200 | 6000 | 7600 | (36899 / 43200) |
|---|---|---|---|---|
| **Passed** | **93** | **93** | **92** | 105 / 103 |
| A dash (4) | 3 | 3 | 3 | |
| B control (11) | 11 | 11 | 11 | |
| C payload (28) | 28 | 28 | 28 | |
| D push (23) | 23 | 23 | 23 | |
| E terrain (18) | **4** | **4** | **4** | |
| F friction (10) | 10 | 10 | 10 | |
| G sim2real (11) | 11 | 11 | 10 | |
| H stacked (9) | **3** | **3** | **3** | |

Every failure is on a non-flat surface or in the one 30 ms latency run of 7600.
All failures are self-collisions or falls; the harness does not record which body
pair collides.

| Failed | 3200 | 6000 | 7600 |
|---|---|---|---|
| A `dash_uneven` | s0: self-collision 22 ms at 76 m | s2: 10 ms | s1: ≤ 5 ms |
| E `bars_10cm` (0/3) | 130 ms at the first bar | 100 ms | 150 ms |
| E `step_10cm` (0/3) | 19 ms at the first step | falls (roll), 250 ms | 150 ms |
| E `blocks_10cm` (0/3) | falls (pitch) at 58–72 m | self-collision, 1 fall | 2 self-collisions, 1 roll fall |
| E `mixed` (0/3) | 2 self-collisions, 1 pitch fall at 14.5 m | 3 pitch falls | 2 pitch falls, 1 self-collision |
| E `uneven_8cm` | s0, s2: 3–7 ms | s0, s1 | s0, s2 |
| E passes | `uneven_4cm` 3/3, `uneven_8cm_s1` | same | same |
| G | none | none | `latency_30ms`: 10 ms self-collision |
| H `stack_bars` (0/3) | falls within 6–8 m | falls within 6–8 m | falls within 6–8 m |
| H `stack_uneven` (0/3) | roll / pitch falls at 12–39 m | pitch falls | roll / pitch falls |
| H `stack_flat` | 3/3 | 3/3 | 3/3 |

- Bars and steps give the same result for every seed (the terrain is
  deterministic): one contact at the first obstacle at about 3.8 m, at 3.6–3.8 m/s
  while still accelerating to 5.5. The run finishes the 100 m afterwards
  (bars 41.6 s, step 28.6 s at 3200).
- Falls: E 4 / 7 / 3 of the 18 and H 6 / 6 / 6 of the 9 (3200 / 6000 / 7600).
  The other failures are self-collisions with no fall.
- Terrain did not improve after 3200: the same 14 of 18 group E cases fail at
  all three checkpoints.

#### Speed (dash from rest, 100 m, line hold)

| | 3200 | 6000 | 7600 | 36899 |
|---|---|---|---|---|
| Flat dash time [s] | 20.40 | 20.52 | **20.03** | 19.98 |
| Flat vx held / mean [m/s] | 5.05 / 5.08 | 4.98 / 5.04 | 5.11 / 5.14 | |
| Flat peak speed [m/s] | 5.21 | 5.17 | 5.27 | |
| Fastest case of the sweep, peak [m/s] | 5.71 | 5.64 | 5.73 | |
| Uneven 6 cm dash, 3 seeds [s] | 25.7–26.9 | 24.6–25.1 | 23.2–24.7 | |
| Uneven vx held / mean [m/s] | 4.4–4.5 / 3.8–4.0 | 4.3 / 4.1 | 4.4–4.6 / 4.1–4.4 | |
| Payload (C), 28 cases: dash [s] mean (range), held [m/s] | 22.6 (21.1–24.8), 4.56 | 22.4 (20.5–25.2), 4.57 | 21.5 (20.0–23.8), 4.77 | |
| Friction (F): dash [s] | 20.4–21.3 | 20.4–21.6 | 20.0–20.9 | |
| Latency 10 / 20 / 30 ms: dash [s] | 20.1 / 19.6 / 19.4 | 20.3 / 19.8 / 19.5 | 19.7 / 19.3 / 19.2 | |

Speed rose 3200 → 7600 on flat, under payload and on uneven ground, but the
longer-trained policies lean further forward (next table).

#### Yaw, off-direction, pitch and roll

Flat dash, seed 0 (angles in degrees; pitch negative = nose down):

| | 3200 | 6000 | 7600 |
|---|---|---|---|
| Pitch mean / peak | −2.2 / −4.0 | −4.1 / −4.9 | **−6.2 / −6.9** |
| Roll mean / peak | −0.9 / −2.5 | −0.6 / −3.1 | −0.1 / 1.9 |
| Tilt peak | 4.0 | 4.9 | 6.9 |
| Roll std / dominant frequency | 0.80° / 3.4 Hz | 0.93° / 3.2 Hz | 0.45° / 3.1 Hz |
| Yaw-rate error rms [rad/s] | 0.24 | 0.14 | 0.07 |
| Lateral error peak [m] | 0.06 | 0.06 | −0.04 |
| Heading error peak [°] | 3.0 | 1.7 | −1.5 |
| Off-track fraction | 0 | 0 | 0 |
| Drift with no heading hold, 100 m: sideways / final heading | 30.8 m / 42° | 72.9 m / 72° | −17.1 m / −20° |

Uneven 6 cm dash (3 seeds; peaks are magnitudes):

| | 3200 | 6000 | 7600 |
|---|---|---|---|
| Pitch peak [°] | 6.2–8.9 | 7.4–7.8 | 9.1–11.3 |
| Roll peak [°] | 8.5–9.4 | 7.3–9.7 | 7.4–8.9 |
| Heading error peak [°] | 7.3–8.9 | 9.6–10.3 | 12.0–15.0 |
| Lateral error peak [m] | 0.19–0.35 | 0.35–0.41 | 0.34–0.50 |
| Yaw-rate error rms [rad/s] | 0.25–0.27 | 0.30–0.32 | 0.31–0.36 |

Turning at speed (command max vx and max |wz|, 10 s; the yaw command is clipped to
3 / |vx| by `max_lat_acc`):

| | 3200 | 6000 | 7600 |
|---|---|---|---|
| Left: vx held / yaw rate held [rad/s] | 4.33 / 0.82 | 4.44 / 0.77 | 4.60 / 0.77 |
| Right: vx held / yaw rate held | 3.94 / −0.87 | 4.44 / −0.81 | 4.61 / −0.79 |
| vx error rms, left / right [m/s] | 1.26 / 1.56 | 1.03 / 1.02 | **0.84 / 0.80** |
| Yaw-rate error rms, left / right [rad/s] | 0.52 / 0.45 | 0.57 / 0.59 | 0.59 / 0.56 |
| Pitch peak, left / right [°] | −3.3 / 3.6 | −5.8 / −7.1 | −6.3 / −6.9 |
| Roll peak, left / right [°] | 2.5 / −3.3 | −4.1 / 2.6 | 2.7 / 2.8 |
| Roll std, left / right [°] | 0.98 / 0.86 | 1.02 / 1.06 | 1.00 / 1.28 |
| Distance covered in the 10 s [m] | −2.6 / 1.8 | −7.4 / −10.8 | −11.3 / −8.7 |

Other control cases (all pass at every checkpoint): spin in place ±1 rad/s with
yaw error 0.07–0.25 rad/s and pitch peak ≤ 3.3°; backward at −0.4 m/s tilt ≤ 4.5°;
stop from 5 m/s in 38.8–39.7 m with tilt ≤ 6.9°; random commands with vx / yaw /
vy error rms 0.09–0.22 / 0.10–0.15 / 0.06–0.10 and tilt ≤ 7.4°.

Push recovery (D): all 23 survive at every checkpoint. Peak tilt from the
250 N pushes grows with training: 1.6–6.8° (3200), 3.4–9.7° (6000), 1.2–12.1°
(7600). The slowest recoveries are at 7600: `max_three` 3.1 / 0.34 / 1.2 s,
`max_right_s1` 2.8 s, `max_left` 1.4 / 0.3 / 1.3 s. The same cases recover in
0.2 / 0.7 / 0.4 s, 1.0 s and 0.04–0.16 s at 3200, and in 0.08–0.2 s at 6000.
Backward max push: 1.4–1.8 s at all three.

#### What was seen in the viewer

- High-speed turning looks better than before: lower error and a better gait. The
  numbers agree on the forward-speed error (vx error rms 1.26 / 1.56 → 0.84 /
  0.80 m/s) but not on yaw rate: its error rises slightly (0.52 / 0.45 → 0.59 /
  0.56 rad/s).
- Uneven ground at about 5 m/s is handled better: held 4.4–4.6 m/s (mean 4.1–4.4)
  with brief contacts (3–10 ms) in the few failures.
- Pitch is a little larger. Measured: mean pitch −2.2° → −4.1° → −6.2° (nose down)
  on the flat dash, tilt peak 4.0° → 4.9° → 6.9°, push tilt up to 12° at 7600.
- Asymmetric gait while yawing at speed: the front-left leg lifts higher than the
  others and the rear-left leg swings wider. Not measured: the harness does not
  record joint trajectories per leg in a table. The wide rear leg may relate to
  the self-collisions, which are about same-side or crossing legs on obstacles.
- At 6000 and 7600 the roll seems to oscillate. The metrics do not show a clear
  roll oscillation on flat ground: roll std on the flat dash is 0.80° / 0.93° /
  0.45° at a stride-frequency 3.1–3.4 Hz at all three. The measured hints are the
  rising roll std in right turns (0.86° → 1.06° → 1.28°) and the slower push
  recovery at 7600.

#### Conclusion

- 3200 and the later checkpoints pass every flat-surface scenario; all of the 21–22
  failures are terrain (E and H) or one 30 ms latency self-collision.
- Neither 6000 nor 7600 improved terrain; they only sped up flat running and tilted
  further forward.
- Causes found: blocks, drop and uneven columns trained at ≤ 1 m/s (dead band
  between the promote and demote bars), action noise at 4× the wheel cap of the
  line that reached 105, and a fall-over escalation after iteration ~3450.
- None of the three beats 36899 (105/114) or 43200 (103/114). 36899 stays the
  robust base.
- Next: M.20 (Lat12AbsCapsSettle), resuming `model_3200`.

### M.20 SpeedUnlockTile40PrivLat12AbsCapsSettleScratch, resumes M.19 `model_3200`

Task `...SpeedUnlockTile40PrivLat12AbsCapsSettleScratchH12BlendXml-Dhav1w-Phase1`,
built on M.19's env config. New files only: `..._tile40_priv_lat12_abs_caps_h12_env_cfg.py`,
`moe_fly_trot_scratch_settle_rl_cfg.py`, `xterra_loco/mjlab/rl/moe_std_schedule_ppo.py`,
`tests/test_std_schedule.py`. The network, the critic input and `deploy.yaml`
contract are unchanged, so an M.19 checkpoint resumes. Trained 2026-11-24 to 25 (results in M.20.1-M.20.4). Why
`model_3200` and why a resume rather than a warm start: 3200 is the last
checkpoint before the fall-over escalation (M.19); a resume keeps the fleet cap
(4.7 m/s), the terrain caps, the optimizer and the learning rate, while a warm
start would restart the curricula at a 0.5 m/s cap and terrain row 0 (about 3,000
iterations of climbing).

Each change and the evidence for it:

| Change | Was → now | Why |
|---|---|---|
| Lateral command | ±1.0 → ±1.2 m/s; ceiling 0.5 → 1.2 linear with the row (0 to 19) | The user's request; `deploy.yaml` records ±1.2. |
| Terrain-cap exam | new `promote_abs_err` 0.25 m/s: a window also promotes on a small absolute error | Blocks, drop and uneven sat at the 1.0 m/s floor from iteration ~2800: `rel_err` 0.13–0.17 (0.14 m/s of noise on a 1.0 m/s command) lay between `promote_err` 0.12 and `demote_err` 0.20. These columns were trained at ≤ 1 m/s and 14 of 18 terrain cases failed. At 3 m/s a 0.25 m/s error is 8 %, so higher caps still need a tracked command. |
| Fleet speed-cap raise | at-cap error < 0.7 m/s → < `max(0.35, 0.10 × cap)` (0.47 at 4.7, 0.62 at 6.2) | The cap climbed to 6.2 m/s with 0.86 m/s of error. Lowering bar and best-cap drop unchanged. |
| `sprint_pitch` | −20 → −10 | The policy's mean pitch went −2.2° → −6.2° nose down while speeding up, and the penalty fights the lean the sprint needs. |
| `self_collision` | −1 → −20 | The weight acts per contact step on a 0.02 s step: a 0.13 s contact cost about −0.14 against ~0.08 per step of speed reward, and the judge fails any self-collision. At −20 it costs about −2.8 (~70 % of a fall). No termination on self-contact. |
| `leg_pair_clearance_xz` | new, −2 (ShortStance's term: same-side axles FL–RL, FR–RR closer than 0.19 m in the base x-z plane) | Front-rear same-side wheel clashes are the main sweep failure of the fast policies and `leg_pair_clearance` checks left-right gaps only. |
| `diagonal_swing`, `non_diagonal_lift` | +1 → +2, −1 → −2 | The trot pays a diagonal pair in the air and charges two wheels up that are not a diagonal pair. In the run they were +0.085 and −0.14 per second against ~4 per second of speed pay. Four earlier reward-only gait stages did not move the gait, so this is a first cheap step. |
| `zero_command_speed` | new, −2: `‖v_xy‖` while the linear command is zero, plus ½·`|wz|` when the yaw command is zero too (clamped at 1 m/s and 1 rad/s) | The sweep's standing cases drift (`stand_speed_rms` 0.11–0.14 m/s with the 250 N push, `stand_creep_m` 0.19–0.60 m) and spin in place has vx 0.05–0.10 m/s. `no_command_motion` squares the speed (a 0.1 m/s creep costs 0.01 × −0.005) and needs every command axis at zero. Here 0.1 m/s costs −0.2 per second. The 15 % share of zero-command envs is unchanged. |

**Staged action noise** (`MoeStdSchedulePPO`, config `MoeStdSchedulePpoCfg`).
- Why: M.19's stds only grew (mean 0.95 → 1.7, wheels on the 4.0 cap, entropy
  ~27) and the fall-over rate rose 0.75 → 3.9 after iteration 3450. The line that
  reached 105/114 trained at wheel 0.25 / leg 0.40 / entropy 0.002. One cap that
  low would change the wheel noise 8× on the first update, so the caps and the
  entropy coefficient move in stages.
- Each stage ramps linearly over 300 updates and starts after the previous ramp,
  once its iteration is reached or the batch's 95th-percentile true `|vx|`
  (smoothed) reaches its speed. The first ramp leaves from the current largest
  std, so nothing jumps at the resume.

| Stage | Start iteration | or speed | Wheel cap | Leg cap | `entropy_coef` |
|---|---|---|---|---|---|
| 0 | 3200 | none | 2.5 | 0.80 | 0.006 |
| 1 | 3800 | 5.0 m/s | 1.5 | 0.60 | 0.004 |
| 2 | 4400 | 5.3 m/s | 1.0 | 0.50 | 0.003 |
| 3 | 5000 | 5.6 m/s | 0.5 | 0.40 | 0.002 |

- A cap moves by at most ~0.005 per update (wheel) and ~0.0007 (leg). It only
  binds where the std is above it.
- The stage state is saved in the checkpoint, so a resume carries on mid-ramp;
  a checkpoint without it starts at stage 0 after its first update.
- Logged: `Loss/moe/std_stage`, `std_cap_wheel`, `std_cap_leg`, `entropy_coef`,
  `speed_ema`. The speed thresholds are untested guesses; the iteration fallback
  makes the stages run regardless.

Curriculum code: `terrain_speed_caps_from_tracking` gained `promote_abs_err` and
`clamp_to_start` (both off by default, so other tasks are unchanged;
`clamp_to_start` pulls a resumed checkpoint's saved caps to a new start, used by
M.19). Reward code: `zero_command_speed` in `mdp/rewards.py`.

**Tests**: `tests/test_std_schedule.py` (15) plus the 60 MoE-PPO tests and 154
curriculum / speed-cap tests pass. Nothing has run on the GPU.

**Open**: the cap exam uses guessed speed thresholds for the noise stages; the
trot terms may not change the gait (earlier attempts did not); the std caps at
3200 (drop 5.0, uneven 5.5, rough 5.0, obstacles 4.25) are the ones in force just
before M.19's collapse, so the run is watched for `fell_over` above ~2 and stopped
if it persists.

#### M.20.1 Run and training curves (2026-11-24 → 25)

Run `moe_speed_unlock_scratch/phase1/2026-11-24_19-11-42_tile40_lat12_abscaps_settle`, resumed from the M.19
(LowCaps) `model_3200`; read from TensorBoard up to iteration 6126 (the run continued past 7000).

- **Resume transient.** Reward fell from −1 to −35 by iteration 3320 and turned positive only at ~3600; fall-overs
  0.5–0.7 per iteration; `error_vel_xy` 0.03 → 2.4–2.9. What caused it is **not** the learning rate: see M.21 (the
  run's real LR was a frozen 1.139e-4, not the logged 1e-3).
- **Latest values (iteration 6126, last-50 mean).** Reward 74.9; episode length 971 of 1000; `fell_over` 0.281,
  `time_out` 4.04, `base_contact` 0.005; mean std 0.422 (wheel dims on their 0.50 cap); fleet speed cap 6.10 m/s
  (reached at ~4500, flat since); at-cap absolute error 0.714 m/s (0.2 at the start of the resume, 0.55 at 4000,
  0.80 at 4600); terrain level mean 13.7 (max 19); MoE route accuracy 0.981, fast-expert share 0.173, 0 dead experts.
- **Per-terrain caps** (m/s, start → 6126): blocks 1.0 → 3.31, drop 5.0 → 5.0, uneven 5.5 → 5.43, random_rough
  5.0 → 4.5, obstacles 4.5 → 4.25. Training fall fractions: obstacles 14.0 %, blocks 12.7 %, drop 9.0 %,
  random_rough 4.3 %, uneven 2.6 %, flat 2.7 %.
- **The three evaluated checkpoints** (100-iteration windows):

| Iter | Reward | `fell_over` | Mean std | `self_collision` penalty | `leg_pair_clearance_xz` | Std stage |
|---|---|---|---|---|---|---|
| 4400 | 37.6 | 0.467 | 0.81 | −0.0120 | −0.0016 | 1.5 |
| 4800 | 57.6 | 0.425 | 0.62 | −0.0267 | −0.0045 | 2 |
| 5400 | 73.0 | 0.388 | 0.42 | −0.0110 | −0.0021 | 3 |

- **The `self_collision` penalty did not predict the sweep.** 4400 (−0.012) scores 103/114 and 4800 (−0.027) 87/114,
  but 5400 (−0.011, the lowest of the three) scores 97 with more self-collision runs (16) than 4400 (9). Reward, fall
  rate and the penalty are not usable for checkpoint choice here, as in the scratch line (M.10).

#### M.20.2 Scenario sweeps of 4400, 4800 and 5400 (114 runs, server, `deploy_vx5p5.yaml` / `deploy_vx6.0.yaml`)

Same sweep as L / N (groups A–H, 3 seeds where random). The sweep scripts evaluated the legs on the plain DC model of
`deploy.yaml` (hip / thigh 40 N·m, 19.03 rad/s; calf 80 N·m, 9.52 rad/s), while the run trained on the measured leg
curve (M.13), so the legs are tested slightly harder than trained. Pass = no fall, finished, no self-collision
(`scripts/_sweep_summary.py`).

| | 4400 @5.5 | 4800 @5.5 | 5400 @5.5 | 5400 @6.0 |
|---|---|---|---|---|
| **Passed** | **103/114** | 87 | 97 | 94 |
| A (dash, 4) | 4/4 | 1/4 | 3/4 | 3/4 |
| B, C, D, F | all pass | all pass | all pass | all pass |
| E (terrain, 18) | 12/18 | 1/18 | 8/18 | 5/18 |
| G (sim2real, 11) | 11/11 | 10/11 | 11/11 | 11/11 |
| H (stacked, 9) | 4/9 | 3/9 | 3/9 | 3/9 |
| Runs with a self-collision | 9 | 25 | 16 | 19 |
| Runs with a fall / not finished | 5 | 7 | 6 | 6 |
| Runs with body contact | 11 | – | 10 | 8 |
| Flat dash (100 m, line hold) | 19.90 s, 5.16 m/s held | 19.99 s, 5.13 | 19.63 s, 5.19 | 19.62 s, 5.19 |
| Uneven dash s0 (6 cm) | 24.60 s, 4.44 | 24.00 s (fail) | 24.02 s, 4.51 | 24.32 s, 4.58 |
| `max_three` (3 pushes) | 20.08 s | 20.37 s | 19.82 s | 19.83 s |
| `m25_none` (25 kg) | 22.85 s, 4.52 | – | 23.73 s, 4.31 | 24.18 s, 4.23 |
| Latency 30 ms | 19.04 s | self-collision | 19.04 s | 19.00 s |
| `kp_1.2` | 18.38 s, 5.63 | – | 18.31 s, 5.60 | 18.22 s, 5.64 |
| `stack_flat` | 21.34 s, 4.87 | 20.77 s, 4.98 | 21.89 s, 4.66 | 22.11 s, 4.62 |

- **What fails.**
  - 4400: `blocks_10cm` ×3 and `mixed` ×3 (self-collision 0.00–0.03 s), `stack_bars` ×3 and `stack_uneven` ×2
    (falls by roll or pitch above 70° plus self-collision).
  - 5400 adds `step_10cm` ×3 (a deterministic 0.13 s self-collision at 2.43 s, min clearance −0.021 m),
    `uneven_8cm` s0, `dash_uneven` s2, and at 6.0 also `bars_10cm` ×3 and a fall by trunk contact on `blocks_10cm`
    s2 (body contact 0.73 s on s0).
  - 4800 fails 17 of 18 terrain cases, almost all by self-collision.
- **Body contact** sits in `blocks_10cm`, `mixed` and the stacked cases in every sweep; it is not the failure reason
  by itself (the reason is the self-collision or the fall).
- **Commanding 6.0 instead of 5.5 gave nothing** (flat 19.62 s vs 19.63 s, held 5.19 m/s both) and added `bars_10cm`.
  The flat held speed saturates at ~5.2 m/s, rolling carries ~3.3 m/s of it (wheels 38–40 rad/s × 0.086 m) and leg
  stroke the rest.
- **Payload cost** (4400, held vx): 10 kg 5.00, 15 kg 4.86, 20 kg 4.70, 25 kg 4.52; worst 25 kg shifted COM
  y+7 / y−7 / corner / x−7: 4.06 / 4.03 / 4.21 / 4.30 m/s.
- **Pushes** (250 N × 0.1 s): all 23 D cases pass for every checkpoint.

**Wheel speed above 45 rad/s.** The wheel target is clipped at ±45 rad/s (action 9 × scale 5), but the PHYSICAL wheel
passes it: runs with a wheel peak above 45 rad/s: 60 (4400), 49 (5400 @5.5), 48 (5400 @6.0); above 48: 19 / 24 / 27;
above 50: 4 / 9 / 12; maximum 52.2 / 51.2 / 50.9.

| Group | Share of time with a wheel > 45 rad/s (4400 / 5400) | Wheel peak (4400 / 5400) |
|---|---|---|
| C payload | 4.70 % / 2.49 % | 48.5 / 49.0 |
| H stacked | 1.63 % / 1.45 % | 51.7 / 50.2 |
| E terrain | 0.76 % / 1.46 % | 50.2 / 50.8 |
| A dash (uneven runs) | 1.39 % / 1.77 % | 49.8 / 50.2 |
| D pushes | 0.04 % / 0.10 % | 48.7 / 48.7 |
| F friction, G sim2real | 0 % | 42–44 |

- Worst payload cases (4400): `m25_z+14` 11.5 % of the time above 45 rad/s (peak 47.0), `m25_y−7` 10.0 %,
  `m25_x−7` 9.0 %, `m20_y+7` 8.4 % (peak 48.3). The flat dash never exceeds 45 (peak 42.1–42.8, above 40 for ~57 %).
- The policy's raw wheel action is **13–15** (a 66–75 rad/s target) against a clip of 9, so the executed target sits on
  the clip on 96–99 % of the steps (`target_clip_frac`, median 0.97–0.99), and wheel torque is saturated on 87–100 %.
  The excess above 45 is physical (ground or an unloaded wheel spinning up: total GRF 168 N vs 224 N average in the push
  run), not the target. The README treats 40 rad/s as the reachable maximum; whether the judge fails above 40 or 45 is
  unknown. M.21 addresses the saturated target; the physical overspeed is not addressed.

**Leg motors, per group** (peak torque N·m / peak joint speed rad/s, after 2 s; max over the cases of the group;
4400 / 5400):

| Group | Hip | Thigh | Calf |
|---|---|---|---|
| A | 24.6/6.1 · 26.4/6.5 | 40.0/13.9 · 40.0/15.3 | 50.9/11.1 · 53.8/12.3 |
| C payload | **40.0**/3.9 · **40.0**/3.3 | 40.0/15.0 · 38.0/12.3 | 65.4/9.2 · 70.9/9.8 |
| D pushes | 20.7/5.9 · 26.4/6.9 | 32.2/13.8 · 38.7/11.4 | 55.5/9.1 · 60.8/10.0 |
| E terrain | 31.8/10.8 · 32.8/10.2 | 40.0/21.2 · 40.0/19.4 | 77.5/13.6 · 64.6/13.1 |
| H stacked | **40.0**/14.5 · **40.0**/14.8 | 40.0/22.5 · 40.0/16.8 | 80.0/14.3 · 80.0/13.9 |

- **Hip (abduction)** is at its 40 N·m limit under payload with a lateral COM shift: `m25_y+7` holds FL and RL hips at
  40 N·m for 48 % of the time (mean |τ| 22.5 / 19.6 N·m against 8.7 / 9.0 on the other two). Those payload cases pass.
- **Thigh** uses ~50 % of its no-load speed on the flat dash (p99 9–10 of 19.03 rad/s; rear thighs p95 6.3–6.7, front
  9.0–9.2 at 4800) and reaches 21–22 rad/s and 40 N·m on terrain and stacked cases.
- **Calf** is speed-bound on the DC model (flat peak 8.7 rad/s at 4400, 9.8 at 5400, against 9.52): front calves above
  80 % of no-load for 12–14 % of the time, rear 24–26 % (4800 flat dash). Against the measured 12.15 rad/s the flat
  peak is 72 %. Runs with a leg joint above the judge's reported 12.15 rad/s: 13 / 21 / 18 of 114 (4400 / 5400@5.5 /
  5400@6.0; 8 for 4800), mostly bars, blocks, mixed, step and the uneven dash; runs above the DC no-load speed:
  35 / 74 / 79.
- **Wheel:** torque rms 2.2 N·m on the flat dash against ~2 N·m left at 39 rad/s; wheel speed above 80 % of no-load for
  ~80 % of the time. Extra speed has to come from the legs.

#### M.20.3 Single runs and the yaw drift (local, 2026-11-24 → 25)

Local commands used `runs/lowcaps_cands/` (the 4400 / 5400 files of this run; the folder name is historical) with an
explicit `--cmd-vel`, because that folder's `deploy.yaml` carries the training START limits (vx ±0.5). The sweeps on the
server used the correct `deploy_vx5p5.yaml` / `deploy_vx6.0.yaml`, so the sweep numbers do not depend on it.

- **5400, flat, 5 m/s, three 250 N pushes (`view_push`):** 20.34 s, held 5.02 m/s; accel to 90 % in 1.36 s over 3.71 m;
  roll peak −7.6°, CoT 0.680, power 761 W (peak 1091 W); wheel peak 48.8 rad/s (above 40 for 56.7 %, above 45 for ~0.1 %
  of wheel samples); legs torque-saturated 20.7 %, wheels 98.7 %; pushes at 4.0 / 12.0 / 15.9 s survived with lateral
  excursions 0.40 / 0.53 / 0.44 m.
- **5400, blocks 10 cm, 5.5 m/s (`view_blocks`):** mean 3.83 m/s, body contact 0.111 s at 8.2 s (x = 26.4 m): the trunk
  fell from 0.49 to 0.355 m above the terrain in 0.25 s while vx fell 3.6 → 3.0 m/s, pitch and roll stayed within ±3°
  (a vertical sag, not a tip-over), all four calves were moving at 6–8.7 rad/s and the FR calf peaked at 13.6 rad/s over
  the run. The cause is a hypothesis (a leg could not extend fast enough after a block edge); the geom that touched is
  not in the logs.
- **5400, uneven 8 cm, 5 m/s (`view_uneven`):** 25.37 s, tilt 20°, height min 0.317 m, self-collision 0.007 s (would fail
  the judge), calf speed 1.39 × the DC no-load.
- **Yaw drift without heading hold** (`--cmd-vel v 0 0`, 25 s, flat). The sweep's heading hold (`line`) hides it:
  with it `wz_mean` is −0.0004 rad/s at 5.2 m/s. Without it (mean yaw rate, rad/s):

| Command (m/s) | 1.5 | 2.5 | 3.0 | 3.4 | 3.8 | 4.2 | 4.6 | 5.5 |
|---|---|---|---|---|---|---|---|---|
| 4400 | −0.020 | +0.012 | +0.034 | **+0.090** | +0.039 | −0.006 | −0.007 | +0.035 |
| 5400 | – | – | −0.050 | −0.009 | +0.003 | – | +0.041 | +0.029 |

  4400 at 3.4 m/s turns 108° in 21 s (50 m lateral); it is also where the thigh motion goes from 0.002 rad (rolling,
  3.0 m/s) to 0.07 rad (stepping). 5400's pattern differs (largest at 3.0 and 4.6), so the peak at the gait change is
  specific to a checkpoint, not general. The bias is deterministic per checkpoint and speed: **the three seeds gave
  identical results** (`--seed` only matters with noise, random friction or random commands), so the replications carry no
  information. The robot is blind with 12 frames of history and cannot integrate heading; the judge's hidden sim reportedly
  has no heading controller. From 3.0 m/s the wheel speed pins at 38.3–38.4 rad/s, so the wheels have no differential
  authority and steering has to come from the legs (hypothesis; not proven).
- **Zero-command noise floor** (4400, sweep B/D, outside the pushes): mean |v| on a commanded-zero axis 0.006–0.040 m/s
  (95th percentile 0.02–0.16 with push recovery), mean |wz| 0.008–0.058 rad/s; stand wheel speed 0.09 rad/s. Used for the
  dead zone of M.22's standstill penalty.

#### M.20.4 Conclusion

- **4400 is the best verified checkpoint of the line (103/114)**, level with 43200 (103) and below 36899 (105); its flat
  dash (19.90 s) is as fast as any robust checkpoint. 5400 is ~1.4 % faster on flat ground and loses 6–9 sweep runs, all
  to terrain self-collisions. Nothing after 4400 is better on terrain; 4500 is the only unswept candidate with the same
  training penalties as 4400.
- Speeds are the same as the earlier lines: held ~5.2 m/s on flat, 3.6–4.6 on obstacles, 4.0–4.5 with heavy payload.
- The line's open problems: terrain self-collisions (E), stacked cases (H), the saturated wheel target and the wheel
  peaks above 45 rad/s, and the yaw bias. M.21 and M.22 build the next stages from these.

### M.21 Std-schedule bug, WheelMean (stage 1; 934bd78, 305e01f)

**The bug (fixed).** `MoeStdSchedulePPO` stored its `StdSchedule` on `self.schedule`, which is PPO's learning-rate
schedule string (`"adaptive"`), so `self.schedule == "adaptive"` was False in `moe_ppo.update`. The adaptive LR never
stepped, `Loss/moe/kl_all` / `kl_kept` were never logged, and `XTerraOnPolicyRunner._restore_learning_rate`
returned early. Every run of the Settle line had it (M.20). Evidence: TensorBoard `Loss/learning_rate` is exactly
1.0e-3 for iterations 3204–6962 (the cached config value) and the run has no `kl_*` tags, while the optimizer's LR in
`model_3200`, `4400`, `4800` and `5400` is the same 1.1390625e-4 (1e-5 × 1.5⁶; it never changed). The LowCaps run
(`MoeRoutePPO`) shows the LR moving between 1e-5 and 2.6e-4. So the real LR was a frozen 1.14e-4. The staged caps now live on
`self.std_schedule`; `tests/test_std_schedule.py::test_the_adaptive_learning_rate_schedule_is_not_shadowed_by_the_std_schedule`
covers it, and `scripts/audit_versions.py` checks it. (RSL-RL's own `PPO.load` does not sync the LR either, issue #221;
the repo's runner is the workaround and only runs while the schedule is `adaptive`.)

**WheelMean** (`xterra_loco/mjlab/rl/moe_wheel_mean_ppo.py`, `MoeWheelMeanPpoCfg`, `moe_fly_trot_wheel_mean_rl_cfg.py`,
task `…Tile40PrivLat12AbsCapsWheelMeanH12BlendXml…`, env = the Settle task's):

- Loss `wheel_mean_coef × mean(relu(|μ_wheel| − 9)²)` on the Gaussian mean of the wheel dims on the minibatch's own PPO
  pass (9 = the 45 rad/s clip over the 5 rad/s action scale). Zero inside the range; no new parameters, so checkpoints
  resume strictly. The mean is read before the parent's mirror loss re-runs the actor.
- `wheel_mean_coef` 0.05 is **provisional**. The run logs `wheel_mean_grad_norm` (gradient of the unweighted term on the
  actor) next to the actor's clip of 1.0, so the coefficient is calibrated from the first iterations.
- **Warm-up** (`wheel_mean_warmup_iters` 100, 305e01f): the first smoke resume of 4400 had a first-update KL of 1.08–1.11
  at LR 1e-5 with the term's gradient norm at 146 (0.05 × 146 = 7.3 against the clip of 1.0). With the coefficient ramped
  from 0 over the first 100 updates of the run (a counter that restarts on every resume, not saved), the first-update KL
  is 0.012: the penalty at full strength was the cause.
- Logs (`Loss/moe/`): `wheel_mean_abs`, `wheel_mean_abs_w0..3`, `wheel_mean_over_frac`, `wheel_sample_over_frac` (share of
  sampled raw actions beyond ±9, i.e. clipped), `wheel_mean_excess`, `wheel_mean_loss`, `wheel_mean_grad_norm`,
  `wheel_mean_coef`.

**Smoke runs** (server, 4400 → 4419, LR 1e-5):

| | No warm-up | Warm-up |
|---|---|---|
| First-update `kl_all` | 1.08 | **0.012** |
| `kl_all` afterwards | 0.012–0.014 | 0.010–0.017 |
| LR | 1e-5 → 1.5e-5 (adaptive) | 1e-5 → 2.25e-5 |
| Reward 4400 → 4419 | −0.27 → 16.0 | −0.27 → 18.4 |
| Fall-overs, self-collision | ~0 | 0, ~0 |
| `wheel_mean_excess` | 0.80 → ~0.05 (over-range share 14 % → 3–6 %) | 1.10 → 5.5 at 4410 (penalty still ~0.005) |

The warm-up run shows the policy's natural wheel mean (~12 at speed) coming back while the penalty is near zero; the full
coefficient was only observed in the no-warm-up run. 20 iterations show nothing about flat speed or the sweep.

**Tests:** `tests/test_wheel_mean.py` (hinge values, pull into range, coefficient 0 ≡ no term, mirror loss, warm-up,
cfg deltas, strict resume of 4400); `tests/test_std_schedule.py` (16). The 2500-iteration stage-1 run is queued by
`scripts/mjlab/queue_stages.sh wheel_mean`.

### M.22 Stages 2–5 of the report's plan (results in M.23)

Source: `DHAV_Hy_Current_Stage_Solutions_for_Claude_Code.md`. Each stage resumes `model_4400` of M.20 and trains 2500
iterations with `--learning_rate 1e-5`, so each differs from its base by one change and the last by all of them:

| # | Stage (task `…Tile40PrivLat12AbsCaps` + name) | Change on top of its base | RL config |
|---|---|---|---|
| 1 | `WheelMean` (M.21) | AbsCapsSettle + wheel actor-mean hinge beyond ±9, warm-up 100 updates (already training: keeps the Settle ceilings) | Settle + WheelMean PPO |
| – | `Ceil` | AbsCapsSettle with every per-terrain command-cap ceiling +0.5 m/s: rough / obstacles / uneven 5.5 → 6.0, blocks / drop 5.0 → 5.5 (the base of 2–5; `queue_stages.sh ceil` runs it alone) | Settle |
| 2 | `Clear` | Ceil + `terminations["self_collision"]`: any `self_contact` force above 1 N ends the episode (the judge fails any self-contact) | Settle |
| 3 | `Success` | Ceil + `fail_on_self_collision` in the terrain-cap and fleet-cap exams; fleet cap raise ceiling 6.5 m/s (the exam still gates every raise) | Settle |
| 4 | `Robust` | Ceil + payload-free share 0.25 → 0.10, push cooldown 5–10 → 3–6 s; `zero_command_speed` → `axis_gated_zero_command` | Settle |
| 5 | `All` | Ceil + stages 2 + 3 + 4 together | Settle + WheelMean PPO |

The higher ceilings let a column that keeps passing its exam (tracking error under the promotion bar and the one-sided Wilson bound on the failure share under 0.10) keep climbing: in the Settle run uneven stood at 5.43 of its 5.5 and drop at its 5.0. Only the ceilings move, never the starts, steps or bars, so a cap rises only where the exam still passes. Stage 1 has no ceiling change (it was already training), so stages 2–5 differ from it by the ceilings as well as by their own change; `Ceil` alone separates the two effects.

Files: `…_abs_caps_{clear,success,robust,all}_h12_env_cfg.py` (each has an `apply_*` helper that `All` reuses),
`mdp/curriculums.py` (`_self_collided`, `fail_on_self_collision` and `raise_ceiling`), `mdp/rewards.py`
(`axis_gated_zero_command`), `__init__.py` (four tasks), `tests/test_report_stages.py` (19).

- **Clear (2).** Evidence: the Settle env charges a self-contact only as a reward (−20 per contact step) and the sweeps
  fail 9 / 16 / 19 / 25 runs (4400 / 5400@5.5 / 5400@6.0 / 4800) on it. The termination is a failure (`time_out=False`) and the cap
  exams count it as a fall. Risk: ShortStance's probe (M.20-era CapRestoreAcs env) had a policy not trained with it fall on
  19–20 of 32 envs in 5.5 s, so the first iterations will show shorter episodes (`Episode_Termination/self_collision`,
  `Train/mean_episode_length`). The existing clearance terms (`leg_pair_clearance_xz`, `leg_pair_clearance`) are kept; the
  report's CaT-style stochastic termination and per-pair margins (needs a geometric clearance, unavailable for geoms in
  mjlab 1.5.3 here) are not implemented.
- **Success (3).** Evidence: the fleet cap sat at 6.1 m/s from ~4500 while the at-cap error rose to 0.71 m/s; blocks and
  obstacles kept 12.7 % / 14.0 % training falls; no cap exam saw a non-terminating self-contact. The exams read the
  `self_collision` reward's episode sum (the curriculum runs before the reward reset, `_reset_idx`). Not implemented: extra
  sampling at the current cap and the adjacent speed bin while a window is undecided, and per-terrain × speed-bin tables.
- **Robust (4).** The single factors of the judge's stack pass in the sweep and `stack_flat` passes 3/3, but `stack_uneven` /
  `stack_bars` fail (5 of 6 for 4400, by roll or pitch falls), so the failures need terrain together with load and pushes.
  Only the FREQUENCY of the combination is raised (ranges unchanged). A local one-factor-out attempt did not reproduce the
  server's `stack_uneven` fall (the local `full` run passed), so the factor is unknown: `scripts/stack_ablation.sh` runs the
  diagnosis (full stack, each factor removed, terrain alone; uneven and bars; seeds) and should be run on the server before
  a later stacked curriculum is designed. The standstill penalty is per axis with a 0.03 dead zone from the measured noise
  floor (M.20.3); weight −2 as the term it replaces.
- **All (5).** `apply_robust(apply_success(apply_clear(cfg)))` on the Settle env with the WheelMean algorithm.

**Report items and where they went**

| Report item | Status |
|---|---|
| 2.1 Resume LR | Repo already restores the checkpoint LR; the real cause was the std-schedule shadow bug (M.21), fixed. `scripts/audit_versions.py` records versions and checks both |
| 2.2 Warp parity | `audit_versions.py` finds the `_polytope4` → `_polytope3` fallback in the local mujoco-warp 3.10.0.3 (a marker, not the commit); the CPU↔Warp replay of failing states was not done (needs the server build) |
| 3 Self-collision | Stage 2 (termination, existing clearance kept); CaT and per-pair margins not done; body-contact geom classification not done (not in the logs) |
| 4 Wheel saturation | Stage 1; Beta/squashed distribution not done; physical overspeed above 45 not addressed |
| 5 Curriculum | Stage 3 (collision-aware exams, fleet cap raise ceiling 6.5); adaptive command scheduling kept as it is |
| 6 Actuators | The sweep's `--actuator-model measured` vs the default DC model are the two profiles; the knee-speed barrier `calf_over_no_load` already reads the measured curve; per-joint work logs not added |
| 7 Payload hip | Monitor only: 28/28 payload cases pass; no hip reward added |
| 8 Stacked | Stage 4 (frequency) and `scripts/stack_ablation.sh` (diagnosis) |
| 9 Symmetry / MoE / standstill | The mirror loss (`symmetry_coef` 0.3) and the MoE are unchanged; axis-gated standstill in stage 4 |
| 10 Checkpoint selection | `scripts/rank_sweeps.py` applies the lexicographic rule to sweep folders (4400 ranks first: 9 self-collision runs, 5 falls, 13 knee runs) |
| 6.4 / Phase E | Leg propulsion, gait clock / CPG: not started (separate from-scratch branches) |

**Sweep deploy file.** A run's `params/deploy.yaml` carries the STARTING command limits (vx ±0.5), and the sweep takes its
"max" commands from it, so every sweep needs a copy with the limits to test at: `python scripts/make_sweep_deploy.py
<run>/params/deploy.yaml` writes `deploy_vx6p0.yaml` (vx [−1.0, 6.0], vy ±1.2, wz ±1.5; only the `twist_command` block changes).
The M.20.2 sweeps used vx 5.5, vy ±0.5, wz ±1.0, so re-sweep `model_4400` with the new file before comparing; wz 1.5 is beyond
the trained ±1.1. The fleet cap raise ceiling of stages 3 and 5 (6.5 m/s) is a training setting, not a limit of the file.

**Running them.** `scripts/mjlab/queue_stages.sh` trains the five in order (`DRY_RUN=1` prints the commands; a smoke run is
`ITERS=20 NUM_ENVS=256 scripts/mjlab/queue_stages.sh clear`). Afterwards sweep each stage's checkpoints (same deploy yaml and
actuator model) and rank them with `scripts/rank_sweeps.py`. What to watch: stage 1 `kl_all` 0.005–0.02 and `wheel_mean_excess`
→ 0; stage 2 `Episode_Termination/self_collision` and episode length; stage 3 `Curriculum/speed_levels/speed_cap_x` (6.1 now, at most 6.5)
and the per-terrain caps; stage 4 `Episode_Reward/axis_zero_command`; all stages the flat dash and `target_clip_frac`.

**Tests:** `tests/test_report_stages.py` (19, including strict resume of 4400 onto each stage), `tests/test_wheel_mean.py`,
`tests/test_std_schedule.py`, plus the MoE PPO / route / task tests (96). Nothing has trained on the GPU.

### M.23 Results of stages 1–4 (WheelMean, Clear, Success, Robust), 2026-11-25 → 26

Full data, error analysis, motor / posture / stance tables and training curves:
[REPORT_stage_analysis.md](REPORT_stage_analysis.md). Literature review and the ranked next steps:
[Findings_and_suggestions.md](Findings_and_suggestions.md). This section copies the main numbers.

**Setup.** Each stage resumed `model_4400` (`--learning_rate 1e-5`, adaptive LR working: 2.3e-5 to 7.1e-5,
`kl_all` 0.012–0.014) and trained 2500 iterations (4403 → 6899). `All` was still training at the last read (iteration
4644) and has no sweep. `robust_6899` is left out because its sweep was incomplete.

**New sweep.** There are now 93 cases: the C payloads above 10 kg are removed, because the judge's cap is 10 kg. The
limits come from `deploy_vx6p0.yaml` (vx [−1, 6], vy ±1.2, wz ±1.5) and the legs use the DC motor model. These numbers
do **not** compare with the 114-case sweeps in L–M.20. `model_4400` re-swept on the new suite scores 84/93.

**Confounds.** Every stage run has a working adaptive LR, while the baseline's LR was frozen (M.21). Clear, Success and
Robust also carry the `Ceil` +0.5 m/s per-terrain ceilings, and WheelMean does not. No ceiling-only run exists, so the
gap between stages can't be pinned on the stage change alone.

**All checkpoints** (sorted by: self-collision runs, then falls, then knee runs, then E+H passes, then flat dash):

| Checkpoint | Pass /93 | Self-coll. runs | Falls | Knee > 12.15 runs | E+H | Flat dash s / vx held | Wheel > 45 runs |
|---|---|---|---|---|---|---|---|
| **clear 6800** | 85 | **5** | 6 | 8 | 19 | 19.36 / 5.32 | 38 |
| **clear 6000** | **87** | 6 | 4 | 21 | **21** | 20.46 / 5.00 | 36 |
| baseline 4400 | 84 | 8 | 6 | 11 | 18 | 19.96 / 5.15 | 42 |
| clear 6899 | 83 | 9 | 5 | 13 | 18 | 19.67 / 5.22 | 38 |
| success 6600 | 82 | 11 | 2 | 12 | 17 | 19.25 / 5.35 | 36 |
| clear 4800 / 5400 | 78 / 79 | 12 / 13 | 6 / 5 | 6 / 10 | 12 / 14 | 20.43 / 19.95 | 36 / 39 |
| wheel_mean 5400 / 5800 / 6400 | 75 / 74 / 75 | 14 / 15 / 15 | 7 / 5 / 6 | 9 / 6 / 2 | 9 / 10 / 11 | 19.51 / 19.28 / 19.39 | 33 / 42 / 27 |
| success 6899 / 5400 / 4800 | 78 / 78 / 72 | 15 / 15 / 15 | 6 / 7 / 12 | 11 / 7 / 9 | 12 / 14 / 7 | 19.41 / 19.46 / **18.86** | 41 / 36 / 44 |
| wheel_mean 4800 / 6899 | 74 / 72 | 18 / 20 | 4 / 4 | 3 / 6 | 10 / 9 | 19.87 / 19.44 | 31 / 37 |
| robust 5400 / 6000 / 6600 / 5800 | 74 / 74 / 71 / 70 | 19 / 19 / 22 / 23 | 3 / 4 / 4 / 3 | 9 / 10 / 2 / 12 | 9 / 8 / 6 / 7 | 19.03 / 19.39 / 19.52 / 19.86 | 38 / 36 / 35 / 27 |
| success 6000 | 70 | 23 | 4 | 18 | 7 | 19.98 | 38 |

Groups B, C (≤ 10 kg), D and F pass for almost every checkpoint. The differences come from E (terrain), H (stacked)
and the uneven dash.

**Stage means, checkpoints from 5400 on:**

| Stage | Pass /93 | Self-coll. runs | Falls | E+H | Flat dash s | Knee runs | Wheel > 45 runs |
|---|---|---|---|---|---|---|---|
| baseline (4400 only) | 84.0 | 8.0 | 6.0 | 18.0 | 19.96 | 11.0 | 42.0 |
| wheel_mean | 74.0 | 16.0 | 5.5 | 9.8 | 19.40 | 5.8 | 34.8 |
| **clear** | **83.5** | **8.2** | 5.0 | **18.0** | 19.86 | 13.0 | 37.8 |
| success | 77.0 | 16.0 | 4.8 | 12.5 | 19.52 | 12.0 | 37.8 |
| robust | 72.2 | 20.8 | **3.5** | 7.5 | 19.45 | 8.2 | 34.0 |

**Pass rate by case family** (from 5400 on): `stack_bars` is **0** for every stage. `stack_uneven` is 0–0.08. Clear
leads on blocks (0.50), mixed (0.67) and step (0.75), and keeps bars and uneven_8cm at 1.00. WheelMean drops
`latency_30ms` to 0.50 and blocks / step to 0.00. Robust drops bars to 0.25 and blocks / step / mixed to 0.00.

**Which bodies collide** (`metrics.json` contact pairs). In almost every run with a self-collision, the **same-side
front and rear wheels** touch: FL–RL or FR–RR, wheel on wheel. Across stages FL–RL appears in 33–67 runs and FR–RR in
18–64. Wheel on the other leg's lower calf (FL–RL_calf3, FR–RR_calf3) appears in 2–7 runs, and thigh on trunk in 1–2.
Contacts are brief (median 0.011–0.07 s). They start mostly in the first 10 m of an obstacle field, at 3.3–4.7 m/s.
In `stack_bars` the first self-contact is at x ≈ 3.8–4.0 m, the first bar, and the fall follows within ~2 s.

**What each change did** (candidate links, not isolated):
- **WheelMean** brought the fast expert's mean |wheel action| down to 8.4–8.5 (clear: 24–32) and knee-speed runs down
  to 5.8. It doubled self-collision runs (16.0) and lost terrain and `latency_30ms`.
- **Clear** (self-collision termination) cut the training `fell_over` to 0.11–0.12 (others 0.32–0.45) at the cost of
  0.6–0.7 self-collision terminations per iteration. It has the worst training terrain fall fractions and the best
  sweep terrain passes. Its sweep gain appears only from iteration 6000 on.
- **Success** (exams that count collisions, fleet raise ceiling 6.5) doesn't act on the policy directly. It raised
  the fleet cap earliest (6.40 at 4900) and produced the fastest checkpoint (4800: 18.86 s, 5.47 m/s) with 12 falls.
- **Robust** (more payload and pushes, per-axis standstill) had the fewest falls but the most self-collisions, and no
  gain on the stacked cases. `axis_zero_command` stays near −0.23 because it also charges sway and yaw while running.
- **Ceil**: only the drop column used the higher ceiling (5.5). Blocks, obstacles, rough and uneven never reached their
  old ceilings: their exams sit between the promote and demote bars.

**Training metrics again failed to predict the sweep.** At 6850 the rewards of wheel_mean, clear and success are
82.3 / 80.9 / 81.0, within one per-iteration sd, while their sweep means are 74.0 / 83.5 / 77.0. Passes are not
monotonic in iteration: clear 78, 79, 87, 85, 83 for 4800 → 6899.

**Speed.** Every checkpoint holds 5.0–5.5 m/s on flat ground. The wheel rim gives 3.22–3.30 m/s (37.5–38.3 rad/s) and
the legs 1.76–2.23 m/s. `kp_1.2` adds 0.3–0.5 m/s without retraining, which points to leg-tracking headroom.

**Conclusion.**
- **Clear is the best stage.** `clear_6800` is the best-balanced checkpoint: 85/93, 5 self-collision runs (the fewest
  of any checkpoint) and a 19.36 s dash.
- `clear_6000` has the most passes (87/93, E 17/18, H 4/9) but is slower (20.46 s) and has 21 knee runs.
- WheelMean, Success and Robust are not carried forward as they stand.
- Still open: the same-side wheel clash, `stack_bars` / `stack_uneven`, the 5.5 m/s ceiling, wheel peaks above
  45 rad/s, and the yaw drift without heading hold.
- The next stage (M.24) resumes `clear_6800` and targets the wheel clash first (Findings rank 1).

### M.24 ClearGap: a barrier on the same-side wheel gap, resumes Clear `model_6800` (not trained yet)

Task `…Tile40PrivLat12AbsCapsClearGapH12BlendXml-Dhav1w-Phase1`, env
`…_abs_caps_clear_gap_h12_env_cfg.py`, Settle RL config (the same as Clear's, so `model_6800` resumes strictly).
This is Findings rank 1, stage 1 of its queue.

**Why.** The Clear termination ends an episode at the touch, but nothing warns before it. The existing
`leg_pair_clearance_xz` (−2, axle gap in the base x–z plane under 0.19 m, scale 0.03) has three problems:
- It starts only 1.8 cm before two coplanar wheels touch (2 × 0.086 m).
- It costs at most 0.72 per second at the touch, and averaged −3.4e-4 per step in the Clear run.
- It ignores the lateral offset between the wheels, although the hips abduct up to ±0.84 rad.

**Change, and nothing else.** `leg_pair_clearance_xz` is replaced by `wheel_pair_clearance` (`mdp/rewards.py`) on
FL–RL and FR–RR. It works on the wheel collision cylinders of `dhav1w.xml` (radius 0.086, half-width 0.027):
- Each wheel's axis is its body's y axis, which wheel spin leaves unchanged and hip abduction tilts.
- The signed gap is exact for parallel axes (`cylinder_pair_clearance`): radial and axial gaps combined, negative when
  the cylinders overlap.
- The barrier is `(relu(0.05 − gap) / 0.05)²`, with the gap clamped at −0.02. It is 0 beyond 5 cm, 0.25 at 2.5 cm
  and 1 at the touch.
- Weight −5 (**provisional**) costs 5 per second at the touch, about the speed reward's ~4 per second.

In normal stance the same-side wheels are ~0.27 m apart radially, so the barrier should bind only near a clash. The
termination, `self_collision` −20, the left–right `leg_pair_clearance` and the Ceil ceilings all stay.

**Control.** `clear_cont` runs the Clear task itself from the same checkpoint for the same 2500 iterations. Without
it, the barrier's effect can't be told apart from more Clear training (Clear's sweep varied 83–87 between 6000 and
6899).

**Run.**
`CLEAR_RUN=<Clear run folder> DEVICE=cuda:N scripts/mjlab/queue_stages.sh clear_gap clear_cont`
(resume, `--learning_rate 1e-5`, 2500 iterations).

**Watch in training:**
- `Episode_Reward/wheel_pair_clearance` and `Episode_Termination/self_collision` (Clear: 0.6–0.7 per iteration)
- `Train/mean_episode_length`
- the fleet cap

**Sweep and keep criteria** (93-case suite, `deploy_vx6p0.yaml`, same as M.23), from Findings: fewer than 5
self-collision runs, at least 85/93, and a flat dash near 19.36 s. Compare against `clear_6800` and `clear_cont`.

**Gap accuracy.** The gap pads each wheel's reach for its tilt from the two wheels' mean axis, so it errs on the
safe side. It was compared with `mujoco.mj_geomDistance` on `dhav1w.xml` over random FL–RL poses, hips over their
full range:
- With the padding it missed **no** touch and read 0.8 cm low on average.
- Without it, it missed 66 of 1001 close poses, all side-by-side wheels with different hip tilts.

**Tests** (`tests/test_clear_gap.py`, 10, run on CPU 2026-11-26):
- the geometry cases
- only the clearance term changed against Clear
- the play config builds
- the RL config equals Clear's
- a live-env test: 64 envs in random leg poses, the term against the same barrier from `mj_geomDistance`
  (correlation 0.99, no under-charged pair, 0 at the default pose)

`tests/test_report_stages.py` still passes: 15 passed, 4 skipped because they need `model_4400`.

**CPU smoke run** (8 envs, 2 iterations):
- The env builds with the self-collision termination and `wheel_pair_clearance` at −5.
- `leg_pair_clearance_xz` is gone.
- The MoE actor builds (720 inputs, dense).
- `model_*.pt` and `model_*_jit.pt` are saved. The JIT maps the 720-wide input to 16 finite actions, and
  `deploy.yaml` has `history_size: 12`.

`export_final.py --check` tries only input widths 360, 270 and 60, so it fails every 12-frame policy (35900
included). That is a gap in the checker, not in the export.

### M.25 ClearStackWheel: judge obstacles, stacked disturbances, wheel headroom, tracking; three parallel stages from Clear `model_6800` (csw_both swept: M.28; csw_gap, csw_speed: M.29)

All tasks are `…Tile40PrivLat12AbsCaps<Stage>H12BlendXml-Dhav1w-Phase1` with the Settle RL config (Clear's), and all
resume Clear `model_6800`. The network is unchanged, so the resume is strict. M.25 supersedes M.24 as the next
step: its `Gap` stage is M.24's barrier on the new base.

**Plan**

| run | stage | task suffix | when |
|---|---|---|---|
| `csw_gap` | clearance | `ClearStackWheelGap` | parallel |
| `csw_speed` | speed | `ClearStackWheelSpeed` | parallel |
| `csw_both` | both | `ClearStackWheelGapSpeed` | parallel |
| `csw` | the base alone (control) | `ClearStackWheel` | queued |
| `csw_both_robust` | both + Robust's denser payload and pushes | `ClearStackWheelGapSpeedRobust` | queued |

Without `csw`, a gain in `csw_gap` can't be told apart from the base's own changes. Command:
`CLEAR_RUN=<Clear run folder> DEVICE=cuda:N scripts/mjlab/queue_stages.sh <run>` (2500 iterations,
`--learning_rate 1e-5`).

#### The base (`…_clear_stack_wheel_h12_env_cfg.py`): four changes on Clear, each in its own `apply_*`

**1. Judge obstacles in training.** The sweep's track builder (`scripts/_track_builder.py`, hw-clean) has:
- `uneven`: bumps on a deck **with potholes** (0.25–0.50 × 0.40–1.00 m, 50–100 % of the bump height deep, rows of
  2–3 every ~1.4 m). This is the default whenever `pothole_depth` is not given.
- `bars`: 5 cm thin, full width, every 2 m.

Training had neither. Changes:
- `uneven` → `HfPerlinPotholeTerrainCfg` (`terrains/pothole_terrains.py`): mjlab's Perlin bumps on a deck with pits.
  - The deck rises to 12 cm at the last row; each pit's floor sits 50–100 % of the deck below it.
  - ~15 % of the area is in pits at the last row; row 0 has no holes.
  - Grid 0.1 m (pit walls one cell wide). There is a 1.2 m ramp at the tile edges and a pit-free spawn square.
- New `bars` column (`BoxBarRingsTerrainCfg`, `terrains/bar_terrains.py`): concentric square rings.
  - Bars are 3 → 15 cm tall and 5–20 cm deep, 3 → 1.5 m apart, the gap jittered ±25 %.
  - The yaw at reset is random, and a ring is crossed square-on or at up to 45° whatever the heading.
- Proportions: flat 0.27, rough / obstacles / blocks / uneven 0.13 each, drop 0.09, bars 0.12.
- `bars` gets a terrain cap (2.0 → 5.5 m/s, as blocks), and every reward list or gain table that names `blocks` now
  names `bars` too (`sprint_pitch`, `leg_torque_soft_limit`, `track_ang_vel_z_barrier`).

**2. Stacked-disturbance curriculum** (Findings rank 2; `curriculums.stack_levels`).
- Evidence:
  - `stack_bars` fails for all 20 checkpoints (stack_uneven for nearly all), while every single factor passes.
  - Robust's 2× frequency everywhere didn't help.
  - Training latency tops out at 15 ms (3 lags; no latency curriculum in this line) against the stack's 20 ms.
  - In the one-factor-out re-run (stage report 12.5), dropping latency moved clear_6800's fall from 2.1 to 4.7 s.
- Mechanism:
  - At each reset, 30 % of the envs on bars / uneven / blocks / obstacles run a **stack episode** at intensity
    `s ~ U(0.6, 1) × level`.
  - At `s` = 1 the episode has the whole judge stack at once: payload always carried with the COM on the eval's
    corner, full-force pushes every 2–4 s, friction 0.3–1.0, and 20–25 ms of latency.
- Implementation: opt-in `stack` / `stack_range` / `stack_lag` hooks in `whole_body_payload`, `horizontal_push_impulse`,
  `wheel_friction_by_level` and `actuator_latency`. With the defaults, every other task and its random stream are
  unchanged.
- Level:
  - Starts at 0.3 and moves ±0.1 per 300 finished stack episodes.
  - Up when the one-sided Wilson lower bound on the judge pass rate is ≥ 0.75; down when the upper bound is < 0.5.
  - A pass needs no fall, no self-contact, and ≥ 60 % of the commanded distance.
  - The ceiling is 1.2, so the top draws exceed the eval stack.
- Stack episodes are left out of the terrain-row promotion and the column cap exams (`exclude_stack`).
- The level is not checkpointed; a resume restarts it at 0.3.

**3. Wheel drive headroom** (revised 2026-11-26: band from 37 rad/s, idle-spin cost, target 39).
- The judges' rule: a wheel driven for more speed at its top speed asks for torque the motor can't give, and derates.
  Keep the wheels under 40–41 rad/s and take the rest of the speed from the other motors.
- Evidence:
  - The policy asks for ~65 rad/s: raw action p50 13 against the 45 clip, clipped on 98 % of steps,
    torque-saturated 98.7 %. The wheels run above 40 rad/s 57 % of the time (12.2).
  - Even at a 3 m/s command the rim rolls at 3.29 m/s while the legs brake (12.2, 12.4).
- **Near its top speed a wheel pushes nothing.** Ground force = (motor torque − the wheel joint's damping and
  friction) / 0.086 m. The DcMotor gives 14·(1 − ω/45) N·m; damping is 0.034·ω, frictionloss 0.2.

  | wheel speed | net force per wheel |
  |---|---|
  | 38 rad/s | ~8 N |
  | 30 rad/s | ~40 N |
  | 20 rad/s | ~80 N |

  A6 measured the same: 33–34 rad/s, ~2 N·m of which ~1.85 is losses (phase2_split_vpies_progress.md 4.5).
- Four costs, ramped from 0 to full over the first 300 updates (`reward_weight_ramp`; resume-safe like
  `latency_levels`). The asked-target and speed terms read four explicitly selected wheel joints; an unresolved
  default selector read all 16 joints and was caught by the tests.
  - `wheel_command_excess` (−1): the target asked beyond 39 rad/s, read from the **raw** action. Beyond the clip
    every action gives the same target, so a term on the executed target would be flat there. Cost 5.8 per second
    at the current 65 rad/s. A 39 rad/s target holds an unloaded wheel at ~36.
  - `wheel_speed_band` (−4, the largest): `((|ω| − 37) / 3)²`, capped at 4, ground or air. 0 below 37, 0.25 at 38.5,
    1 at 40. Replaces the first version's `wheel_speed_excess` (from 41 rad/s), which never reached the band where
    the wheels actually run.
  - `wheel_idle_spin` (−2): a stance wheel above 32–38 rad/s whose net drive torque (motor minus damping and
    friction, from the compiled model) is under 2 N·m. This is "at the limit and not pushing".
  - `wheel_torque_at_speed` (−2): DcMotor torque use above 85 % while the wheel runs above 30–38 rad/s, the
    derating case itself.
- Expected cost: the rim drops from 3.29 to ~3.1 m/s, and the legs have to carry more.
- The deploy clip (45) is unchanged.

**4. Forward tracking.**
- `directional_progress` `cmd_cap_factor` 1.05 → 1.0: overshoot is no longer paid.
- `track_lin_vel_x_overshoot` (−3, per m/s above the command, dead zone 0.05): full up to a 4 m/s command, gone at
  5 m/s, starting 1 s after a resample.
- `track_lin_vel_x_shortfall` (−1, per m/s below the command, dead zone 0.1): commands of 3.5 → 5 m/s, 3 s after a
  resample, sprint lane exempt.
- Evidence: 4.30 / 4.78 m/s held on 4.2 / 4.6 commands (12.4), and 5.0–5.5 on a 6.0 command. The exp kernels'
  std of 0.4·|cmd| makes a 0.6 m/s shortfall at 6 m/s nearly free.

#### The stages

- **Gap** (clearance): two barriers, ×2 on every column but flat (`terrain_scaled`, by spawn column). Self-contacts
  start at the first obstacle of a field, in the basic E cases as well as the stacked ones (6.4).
  - M.24's `wheel_pair_clearance` (−5, from 5 cm), checked against `mj_geomDistance`.
  - New `wheel_calf_clearance` (−5, from 4 cm): the front wheel cylinder against the same side's rear lower calf
    cylinder, the next pair after the wheels (FL–RL_calf3, FR–RR_calf3). The calf axis is sampled at 7 points;
    against `mj_geomDistance` on random poses the correlation is above 0.99, and it never reads the calf further
    away than it is.
- **Speed** (revised 2026-11-26): a thigh-driven, longer stride, with the clearance barriers as a guard.
  - Evidence:
    - phase2_split_vpies_progress.md: every stage that capped the swing or the knee lost speed (A: calf-speed CaT
      and a duty floor; A5: flight caps and a −2 knee stop). A6 (5.34 → 5.72 m/s) came from a thigh-driven stance
      stroke, the front axle landing ahead of the hip (−3 → +6 cm) and a cost on swing braking work.
    - The 7.8 m/s comparison: front thigh through 60° at 13 rad/s, 2.4× our positive thigh work (ours mostly
      brakes: +7 / −18 J/m), landing 23 cm ahead of the hip, 28 % longer stride at a lower cadence.
    - Kinematics (`dhav1w.xml`, clear_6800 stance poses): the thigh sweeps the axle back 0.33–0.37 m per rad, the
      knee 0.15–0.21 m per rad while also holding the body up. A more bent knee shortens the thigh's lever
      (0.330 m/rad at −1.59 rad vs 0.366 at −1.36).
  - The first version's `calf_envelope` (knee torque-curve use capped at 0.75 at speed) is **dropped**: it charged
    the stance knee extension, part of the push.
  - `front_touchdown_reach` (+3): front axle ahead of its hip at touchdown, 0 at the hip to 1 at 12 cm, nothing
    more beyond. 12 cm is half the 7.8 m/s policy's 23 cm and twice A6's 6 cm. The cap is there because rith-run's
    S3 landed 7.5 cm ahead and the front wheel's load pitched it nose-up. Commanded 4 → 5 m/s on.
  - `swing_negative_work` (−0.002 per W, A6's): braking power of thighs and calves of legs in the air.
  - `touchdown_rim_match` −0.05 → −0.5: a wheel landing with its rim moving forward over the ground brakes the
    robot and is back-driven past 45 rad/s. Touchdown-only: charging the whole stance cost a teammate's run
    ~0.5 m/s.
  - `stance_wheel_headroom` 2 → 3: a slower stance wheel that keeps torque to push.
  - Clearance guard: Gap's two barriers at gain 1. The longer stroke sweeps the front wheel further back past the
    rear leg.
  - Kept from the first version:
    - `action_rate` / `smoothness` a further 30 % lighter from 5 to 6 m/s
    - Robust's `axis_zero_command` for straight running without heading hold. Robust's speed edge over Clear
      (19.45 vs 19.86 s) is shared by WheelMean and Success, so it is mostly Clear's caution; the term is here for
      the drift.
- **GapSpeed**: Gap + Speed. Gap's terrain-scaled barriers are applied first, and Speed's guard keeps them.
- **GapSpeedRobust** (queued): GapSpeed + Robust's payload-free share 0.10 and push cooldown 3–6 s. Robust had the
  most self-collisions (a payload compresses the stance and brings the same-side wheels closer); this tests whether
  the barriers and the stack curriculum absorb that.

#### Watch in training

- `Curriculum/stack_levels/level`, `pass_rate`, `stack_frac` (≈ 0.15 of all envs)
- `Curriculum/wheel_headroom_ramp/frac`
- `Episode_Reward/wheel_command_excess`, `wheel_speed_band`, `wheel_idle_spin`, `wheel_torque_at_speed`,
  `front_touchdown_reach`, `swing_negative_work`, `wheel_calf_clearance`, the fast expert's mean |wheel action|
  (Clear: 24–32), `track_lin_vel_x_overshoot` / `_shortfall`
- `Episode_Termination/self_collision`
- `terrain_speed_caps/cap/bars`, `cap/uneven`, and the per-column fall fractions. Findings warns that hard
  combinations can erode the basic terrains.
- Contact-overflow warnings at 4096 envs: the pothole column is a 0.1 m grid.

#### Keep criteria

On the 93-case sweep, against `clear_6800` and `csw`. The sweep's `uneven` cases have potholes only if its track
builder is the hw-clean version or newer.
- **All stages:** wheel target clip fraction near 0, share of time with a wheel above 40 rad/s far under 57 %,
  fewer runs with a wheel above 45 rad/s (clear_6800: 38),
  overshoot ≤ 0.05 m/s at 1–4 m/s commands, and smaller at-cap shortfall.
- **Gap:** fewer than 5 self-collision runs, E ≥ 16/18, `stack_bars` ≥ 2/3.
- **Speed:** flat vx held ≥ 5.32 m/s (dash ≤ 19.36 s) with the rim under the new limit, front touchdown ahead of
  the hip, less thigh negative work, and no more self-collision runs than `csw`.
- **Both:** Pareto against Gap and Speed.

#### Provisional values

All weights of the new terms, `STACK_ENV_FRAC` 0.3, the bars and pothole ranges, the 37–40 rad/s wheel band, and
the 12 cm reach cap.

#### Tests and CPU checks (2026-11-26)

`tests/test_m25_stages.py`, 17 tests:
- bar heights, spawn square and edge margin at three difficulties
- potholes: none on row 0; at row 1 a 10–20 % pit share, 50–100 % depth, a pit-free spawn and the edge ramp
- each stage's reward, curriculum and event deltas against Clear and the base; Clear's registered config unchanged;
  play configs build; RL config equals Clear's
- a live env of 64 envs:
  - stack episodes only on the four columns, at intensity 0.18–0.3
  - always loaded, with 20–25 ms latency (others ≤ 15 ms)
  - the level moves up and down on its window and holds between the bars
  - `wheel_command_excess` = (65 − 39) / 4.5 at a raw action of 13 and 0 at −7.6
  - `wheel_speed_band` 0 / 0.25 / 1 / 4 at 30 / 38.5 / 40 / 43 rad/s
  - `wheel_idle_spin` reads the XML's wheel damping and frictionloss
  - the wheel terms select exactly the four wheel joints
  - the wheel–calf gap against `mj_geomDistance`
  - every new term finite and ≥ 0

With `test_clear_gap.py` and `test_report_stages.py`: 42 passed, 4 skipped (`model_4400` not on this machine).

CPU training smoke run (GapSpeed, 32 envs, 3 iterations): exit 0.
- The `bars` cap and `stack_levels` (level 0.3, stack share 0.14–0.19) are logged, and the ramp advances.
- All new reward terms are logged.
- `model_2_jit.pt` maps 720 → 16 finite actions.

### M.26 Single-change stages: which M.25 change helps or hurts (only_wheel, only_barrier and clear_cont swept: M.28)

M.25's stages each bundle several changes: the base alone has four. A sweep difference of `csw_both` can't be
traced to any one of them, and two changes can cancel. M.26 adds **one stage per change**:
- Clear + that change only, resumed from Clear `model_6800` like everything in M.25.
- Each change is applied by the same `apply_*` function the combined stages use, so a single stage trains exactly
  what that part of `csw_both` does.
- `tests/test_m26_single_stages.py` checks that the six singles plus the straight-running term add up to
  `csw_both`'s reward set, term for term.

| queue name | task suffix | the one change | question it answers |
|---|---|---|---|
| `only_wheel` | `ClearWheel` | wheel costs: target 39, band 37–40 rad/s, idle stance spin, torque at speed | How much speed does keeping the wheels under 40 cost on its own, and do the legs make it up? |
| `only_stride` | `ClearStride` | front reach, swing braking work, rim match ×10, stance headroom 3, sprint smoothness | Does the thigh-driven stride add speed, and does it bring the wheels closer (no guard here)? |
| `only_barrier` | `ClearBarrier` | wheel-pair + wheel-calf barriers, ×2 off flat | Do the barriers cut self-contacts, and at what cost in dash time? |
| `only_stack` | `ClearStack` | stack curriculum on Clear's own columns (uneven, blocks, obstacles; no bars) | Does training the full stack fix `stack_uneven` without the new terrain? |
| `only_terrain` | `ClearJudgeTerrain` | potholes in `uneven` + the `bars` column | Do bars and potholes in training fix `bars_10cm`, `stack_bars` and the uneven cases? |
| `only_track` | `ClearTrack` | one-sided tracking, no progress pay past the command | Does overshoot at 1–4.6 m/s go away without hurting top speed? |

**Reading the results.**
- **Single change:** its effect is `only_X` − `clear_cont` on the same 93-case sweep. `clear_cont` is Clear itself,
  resumed from the same checkpoint for the same 2500 iterations; it separates the change from more training.
  Clear's own checkpoints vary 83–87/93, so treat a ±2-pass difference as noise.
- **Interactions:**
  - `csw` against the four base singles (`only_terrain`, `only_stack`, `only_wheel`, `only_track`): do they add up
    or clash?
  - `csw_gap` / `csw_speed` against `csw`: the clearance and the stride on top of the base.
  - `csw_both` against `csw_gap` and `csw_speed`: clearance and stride together.
- **Not separated:**
  - Speed's `axis_zero_command` (Robust's term; Robust ran it together with denser disturbances).
  - The barrier's gain of 1 (Speed's guard) against 2 (Gap).

**Order** (2500 iterations each, on top of M.25's three parallel runs):
1. `clear_cont`, `only_wheel`, `only_stride`, `only_barrier`: the changes with the largest expected effect on speed
   and collisions. `only_wheel` is a judges' requirement, so its cost is what the rest has to beat.
2. `only_stack`, `only_terrain`, `only_track`.

`CLEAR_RUN=<Clear run folder> DEVICE=cuda:N scripts/mjlab/queue_stages.sh clear_cont only_wheel only_stride only_barrier`

**Tests** (`tests/test_m26_single_stages.py`, 11, CPU 2026-11-26), with `tests/test_m25_stages.py` (28 passed
together):
- each single stage against Clear: exactly its own rewards, curricula, events and terrain; same terminations,
  observations and RL config; the play config builds
- the stack stage's columns are Clear's three; the barrier gains cover Clear's columns only
- the singles add up to GapSpeed
- live envs of `ClearStack` (stack episodes only on its columns) and `ClearBarrier` build and step

All suites together (`test_clear_gap`, `test_report_stages`, `test_m25_stages`, `test_m26_single_stages`): 53 passed,
4 skipped.

**MuJoCo caveat found here.** `mj_geomDistance` (MuJoCo 3.10) sometimes reports ~0 between two wheel cylinders that
cannot touch: 7 of 2718 random FL–RL poses with centres more than 38 cm apart. Each wheel fits in a 9 cm sphere, so
those zeros are impossible. This made the M.24 live test fail about once in six runs.
- The clearance tests now raise MuJoCo's reading to the bounding-sphere lower bound (centre distance minus the two
  spheres' radii).
- A 40 × 64-pose stress run found one real overestimate of our wheel-pair gap: 1 cm, at an 83° angle between the
  wheel axes, with the wheels 25 cm apart, far outside the 5 cm barrier.

To run alone on Clear's terrain, `apply_stack` takes the stack columns that exist and `apply_gap` the gains for them.
Speed's stride terms moved to `apply_stride`, which `apply_speed` calls; the combined stages' configs are unchanged
(`test_m25_stages.py`).

### M.27 Drive posture: thigh sweeps, knee in a moderate band in stance, wheel pushes, load shared (not trained yet)

Two stages, both resuming Clear `model_6800`:
- `only_drive` (`ClearDrive`): Clear + the four drive terms. Compare with `clear_cont`.
- `csw_drive` (`ClearStackWheelGapSpeedDrive`): `csw_both` + the same terms. Compare with `csw_both`.

The terms ramp in from 0 over 300 updates. In `csw_drive` they join the base's wheel ramp, because
`reward_weight_ramp` keeps one state per env.

**Mechanism** (each part from a measurement on this robot or a published result):
- **The wheel contact carries all horizontal force.** Force = (wheel motor torque − the wheel joint's damping and
  friction) / 0.086 m, so ~8 N at 38 rad/s, ~40 N at 30, ~80 N at 20. Near its top speed a wheel pushes nothing.
- **The legs are the gearbox.** Sweeping the axle back in stance lowers the wheel's ground speed, the wheel keeps
  torque, and it pushes. Body speed = rim speed + stance sweep (A6, phase2_split_vpies_progress.md). Bjelonic et al.
  (RA-L 2019, 2020) treat wheeled-legged driving and stepping as one motion.
- **The thigh should make the sweep.** It has the longest lever (0.33–0.37 m of axle per rad) and unused headroom
  (~0.31 of its speed range, 55–70 % of its torque at p99), while the knee runs at ~0.70 of its zero-torque speed.
  - Shin et al. 2023 (HOUND, 6.5 m/s) keep every motor inside its operating region and spread torque over the legs.
  - A6 (5.34 → 5.72 m/s) and the 7.8 m/s policy both drive the stride with the thigh.
- **The knee should be moderately extended, not stiff.**
  - A crouch shortens the thigh's lever (0.330 m/rad at −1.59 rad vs 0.366 at −1.36) and lowers the body 2.6 cm.
  - But the knee's late-stance extension also sweeps the axle back (0.15–0.21 m/rad) and lifts the body, and its
  flexion absorbs touchdown.
  - Park et al. 2017 (MIT Cheetah 2): speed comes from the stance impulse and its timing, not a fixed leg shape.

**Terms.** Each is worth up to about 1–2 per second against ~4 per second of speed reward, strong on purpose:

| term | weight | what it pays or charges |
|---|---|---|
| `stance_knee_band` | −6 | stance knee outside [−1.45, −1.15] rad, `((distance outside)/0.15)²`: 1 at −1.60 (model_4400's crouch) and at −1.00; commanded 4 → 5 m/s; flat and random_rough only, so obstacles keep the knee free. Too bent shortens the thigh's lever; too straight costs the leg its spring and push: from −1.36 to −0.95 the thigh's lever grows only 0.363 → 0.397 m/rad while the knee's stroke falls 0.123 → 0.040 m/rad, so landings go stiff and the gait erratic. clear_6800's stance knees: −1.36 / −1.37 front, −1.42 / −1.49 rear. |
| `stance_thigh_sweep` | +2 | the backward axle speed the thigh alone makes in stance, `(qd·a) × (p_axle − p_thigh)` along the heading, up to 3 m/s; commanded 3.5 → 4.5 m/s. `stance_retraction` keeps paying the net sweep, so a knee working against the thigh still costs. Checked against MuJoCo's `mj_jacSite`. |
| `stance_wheel_drive` | +2 | net drive torque of the stance wheels rolling forward (motor minus the compiled model's damping and frictionloss), up to 3 N·m (~35 N), with a grip factor so a skidding wheel scores ~0. The positive counterpart of `wheel_idle_spin`. |
| `leg_load_balance` | −2 | per motor type (4 hips, 4 thighs, 4 knees, 4 wheels): coefficient of variation across the legs of each motor's RMS torque use over ~0.5 s (2–3 strides), beyond a 0.2 dead zone, capped at 1 per type, while moving. |

Why `leg_load_balance`:
- A motor's heat goes with torque squared, and HOUND spreads torque so no motor is the bottleneck.
- Ours don't share. The rear thighs do 6 W of positive work against 24 W at the front (7.3). Under a corner payload two
  hips sat at 40 N·m 48 % of the time while the others averaged ~9 (12.1).
- The 0.5 s average leaves the trot's two-legs-at-a-time alternation free. The dead zone leaves room for the front /
  rear share the COM and a payload impose.

**Unchanged:** the torque soft limit. The thigh is given the work; the knee is not pushed past its motor.

**Revised after the sweep of 2026-11-26 (M.28) before either drive stage trained:**
- **Knee speed limit ×3 (both stages).** `calf_over_no_load` (knee past its 12.15 rad/s no-load speed, the judge's
  knee limit) goes −15 → −45.
  - `csw_both` had 22–26 sweep runs past 12.15 rad/s against clear_6800's 8, all on obstacles and stacked cases:
    landing and stepping impacts that back-drive the knee.
  - The term only doubled in training (−0.15 → −0.37), so the weight was too weak against the stride terms.
  - The threshold stays at the motor's real limit; a soft limit at 85 % had slowed the stride before.
- **Front landing band (`csw_drive` only; `only_drive` has no reach term).** `front_touchdown_reach` now pays 0 at the
  hip up to 1 at +5 cm (was +12 cm). The new `front_touchdown_overreach` (−3, the same function) charges landings from
  +7 cm, fully at +12 cm.
  - rith-run (same robot): a landing 7.5 cm ahead stalled the thigh's sweep and pitched the body nose-up; 7.5 → 5.8 cm
    gained 0.34 m/s.
  - A6 gained speed at +6 cm.
  - A landing at 5–7 cm now earns the full +3; one at 12 cm nets 0. Ramped in with the other new terms.

**Terrain levels on a resume across a terrain change (runner fix).** `TerrainCurriculumMixin._restore_terrain` put
every env back on row 0 whenever the column list changed. Adding `bars` did that to every M.25 stage with the new
terrain:
- `csw_both` restarted at mean level 0.4 instead of ~13.2 and reached only 10.9 by 9299.
- Its early low self-collision rate (0.46 vs 0.65) was easy terrain.

Now each env keeps its freshly sampled column. If that column's name existed in the checkpoint, the env gets a level
the checkpoint's envs held on it (drawn from them, so the spread is kept, clamped to the grid). Only new columns (bars)
start fresh. `csw_gap`, `csw_speed` and `csw_both` from 2026-11-26 trained before this fix; `csw`, `only_terrain`,
`csw_both_robust` and `csw_drive` started after it get it.

**Tests** (`tests/test_m27_drive.py`, 8, CPU 2026-11-26):
- both stages add only the four terms (weights, gates, terrains), ramped
- the remap keeps levels by name, starts `bars` fresh and clamps to the grid
- the thigh-sweep velocity equals `mj_jacSite`'s thigh column for all four legs
- the knee band is 0 inside [−1.45, −1.15] and 1 at −1.60 and at −1.00
- the knee and wheel terms select the right joints and read the XML's wheel losses
- the balance term is 0 for an even split and exactly its cap for one leg carrying a type's load

End-to-end on CPU: a 2-iteration Clear checkpoint (6 columns) resumed into `csw_drive` (7 columns) printed "levels
carried over by column name … new columns start fresh: ['bars']" and trained.

### M.28 Sweep of the first M.25 / M.26 runs (2026-11-26) and the selection rule

**Sweep setup:** 11 checkpoints of clear_cont, only_wheel, only_barrier and csw_both, plus clear_6800 re-swept the same
way (`analysis/scenario_sweep_dhav1w/stages_m25_hold/`).
- Heading hold (`line`) only on uneven ground and obstacles: A/dash_uneven, group E, H/stack_uneven, H/stack_bars.
- Hold off on the flat dashes and everything else.
- The server's evaluator ignores `SWEEP_PAYLOADS` and ran 10–25 kg. Counts below are on the judge's 93-case set
  (`rank_sweeps.py --max-payload 10`).

| checkpoint | pass /93 | self-coll. | falls | knee runs | E | H | flat dash s | vx held | wheel >40 rad/s (dash) | runs wheel >45 |
|---|---|---|---|---|---|---|---|---|---|---|
| clear_6800 | 85 | 5 | 6 | 8 | 16 | 3 | **19.36** | 5.32 | 60 % | 38 |
| clear_cont_7400 / 7600 / 9299 | 84 / 76 / 74 | 8 / 15 / 18 | 6 / 5 / 6 | 11 / 16 / 12 | 15 / 7 / 5 | 3 | 19.56 / 19.37 / 19.07 | 5.29–5.41 | 60–64 % | 36–38 |
| only_wheel_7800 / 8400 / 9299 | 85 / 84 / 83 | 8 / 9 / 10 | 0 / 3 / 4 | 8 / 20 / 14 | 16 / 15 / 14 | 3 | 20.99 / 20.40 / 19.75 | 4.91–5.18 | 0 % | 20 / 14 / 9 |
| only_barrier_9299 | 84 | 8 | 3 | 13 | 15 | 3 | 20.95 | 5.08 | 66 % | 50 |
| csw_both_8800 / **9200** / 9299 | 86 / **87** / 86 | 7 / 6 / 7 | 1 / **1** / 2 | 26 / 24 / 22 | 16 / **17** / 16 | **4** | 19.62 / 19.89 / 20.02 | 5.14–5.28 | **0 %** | 8 / **2** / 2 |

**Findings:**
1. **More Clear training alone degrades.** clear_cont went 85 → 74 passes and 5 → 18 self-collision runs, mostly
   FL–RL / FR–RR wheel pairs on bars, blocks, steps and mixed. Every change stopped that slide (at 9299:
   only_wheel 83, only_barrier 84, csw_both 86 against 74). Select checkpoints by sweep, not the last one.
2. **The wheel rule is solved.** Wheel time above 40 rad/s fell 60 % → 0 % and target clipping 99 % → 0 %. Runs with
   a wheel above 45 rad/s fell 38 → 2 (csw_both).
3. **csw_both_9200 is the most robust checkpoint so far:** 87/93, 1 fall, E 17/18, and the first stacked gain
   (H 4/9).
4. **The cost is speed and knee speed.**
   - Dash 19.36 → 19.6–20.0 s: the wheels stay out of their top band and the legs have not made it up.
   - Knee-overspeed runs went 8 → 22–26. These are obstacle landings, not the flat dash, where the knee peaks at
     1.03–1.05 of its DC no-load speed.
5. **The barrier alone is slow** (20.95 s) and does not lower self-collisions; it pays off only together with the
   other changes.
6. **stack_bars still fails 3/3 everywhere,** now mostly by wheel-on-wheel contact rather than falls.
7. **Top speeds** (93-case set):
   - The fastest flat dash is clear_cont_9299 (19.07 s, 5.40 held, 5.59 peak), at 74/93.
   - The highest instant is 5.85 m/s in G/kp_1.2 (PD ×1.2, not deployable).
   - In this line, success_4800 (M.23) still has the fastest dash, 18.86 s, at 72/93.

**Selection rule** (`scripts/rank_sweeps.py --max-payload 10 --constrained`): the fastest flat dash among sweeps with
passes ≥ 83, self-collision runs ≤ 8, falls ≤ 6 and knee runs ≤ 16. These are clear_6800's numbers (85 / 5 / 6 / 8)
with a small allowance: some robustness may go for speed, not much (Findings: "maximise speed only among checkpoints
meeting minimum safety/pass criteria").
- On this sweep the pick is clear_6800 (19.36 s), then clear_cont_7400.
- csw_both is excluded only by its knee runs, which the M.27 revision (knee speed limit ×3) targets.

### M.29 Sweep of csw_gap and csw_speed (2026-11-26 → 27)

**Runs:**
- `2026-11-26_14-24-10_csw_gap` (M.25 Gap)
- `2026-11-26_14-47-15_csw_speed` (M.25 Speed)

Both resume Clear `model_6800` and run to 9299. They started before the terrain-persistence fix (M.27), so, like
csw_both, they restarted at terrain row 0 and climbed back to level 10.7 and 10.9.

**Sweep setup:** the same 2-pass sweep as M.28 (`run_sweeps_m28.sh` on the server, into
`analysis/scenario_sweep_dhav1w/stages_m25_hold/`). The checkpoints were picked from TensorBoard: among those at
terrain level ≥ 8, the lowest self-collision and fall terminations (below level 8 the low rates only reflect easy
rows). `csw_speed_8500` was picked but has no sweep folder, so it still needs to be checked and swept.

**Training curves** (terminations per iteration, mean over ckpt−60 … ckpt+40):

| run | ckpt | self-coll. | fell | terrain level | stroke reward | `calf_over_no_load` |
|---|---|---|---|---|---|---|
| csw_both (reference) | 9200 | 0.56 | 0.07 | 10.8 | 0.31 | −0.36 |
| csw_gap | 8400 / 9000 / 9299 | 0.64 / 0.76 / 0.63 | 0.17 / 0.11 / 0.11 | 8.7 / 10.3 / 10.7 | 0.21 / 0.21 / 0.19 | −0.30 / −0.32 / −0.32 |
| csw_speed | 8500 / 8800 / 9299 | 0.53 / 0.67 / 0.77 | 0.12 / 0.14 / 0.14 | 9.0 / 10.0 / 10.9 | 0.29 / 0.28 / 0.24 | −0.34 / −0.36 / −0.35 |

**Patterns in all three M.25 runs:**
- The bars column's speed cap falls to its 1.0 m/s floor from about iteration 8700, once its rows reach 10–15 cm
  bars.
- The stack curriculum stalls: at 0.6 for csw_gap, 0.7 for csw_speed and csw_both.

**Sweep** (93-case set, `rank_sweeps.py --max-payload 10`; M.28 rows for reference):

| checkpoint | pass /93 | self-coll. | falls | knee runs | E | H | flat dash s | vx held | wheel >40 rad/s (dash) | runs wheel >45 |
|---|---|---|---|---|---|---|---|---|---|---|
| clear_6800 | 85 | 5 | 6 | **8** | 16 | 3 | 19.36 | 5.32 | 60 % | 38 |
| csw_both_9200 | 87 | 6 | **1** | 24 | 17 | 4 | 19.89 | 5.14–5.28 | 0 % | **2** |
| **csw_speed_8800** | **87** | **5** | 4 | 22 | **17** | **4** | **19.34** | **5.36** | **0 %** | 18 |
| csw_speed_9299 | 81 | 9 | 3 | 20 | 12 | 4 | 19.78 | 5.24 | 0 % | 11 |
| csw_gap_8400 | 85 | 8 | 3 | 14 | 15 | 4 | 19.61 | 5.30 | 0 % | 3 |
| csw_gap_9000 | 81 | 11 | 5 | 7 | 12 | 4 | 19.27 | 5.38 | 0 % | 1 |
| csw_gap_9299 | 82 | 11 | 4 | 7 | 13 | 3 | 20.25 | 5.09 | 0 % | 3 |

Every checkpoint passes all of groups B, C, D, F and G. The differences are in A, E and H:

| checkpoint | A | E | H | failed cases |
|---|---|---|---|---|
| clear_6800 | 4/4 | 16/18 | 3/9 | blocks_10cm ×2, stack_bars ×3, stack_uneven ×3 |
| csw_speed_8800 | 4/4 | 17/18 | 4/9 | mixed_s0, stack_bars ×3, stack_uneven ×2 |
| csw_speed_9299 | 3/4 | 12/18 | 4/9 | dash_uneven, blocks ×1, mixed ×3, uneven_8cm ×2, stack_bars ×3, stack_uneven ×2 |
| csw_gap_8400 | 4/4 | 15/18 | 4/9 | blocks ×2, mixed ×1, stack_bars ×3, stack_uneven ×2 |
| csw_gap_9000 / 9299 | 3–4/4 | 12–13/18 | 3–4/9 | blocks and mixed in most seeds, almost all by self-collision |

**Findings:**
1. **The stride terms carry M.25. csw_speed_8800 is the best checkpoint so far.**
   - It matches clear_6800's dash (19.34 against 19.36 s, 5.36 against 5.32 m/s held) with no wheel time above
     40 rad/s (was 60 %). The speed now comes from the legs instead of wheels at their limit.
   - It ties csw_both_9200 on passes (87), has the fewest self-collision runs (5) and fewer falls than clear_6800
     (4 against 6).
2. **Its flaw is knee speed: 22 runs past 12.15 rad/s against 8.** That alone keeps it out of the constrained rule
   (limit 16). TensorBoard agrees: csw_speed has the most negative `calf_over_no_load` of all stages. M.27 (knee
   limit ×3) targets exactly this.
3. **Its wheels pass 45 rad/s in 18 runs** (csw_both: 2). These are all on uneven ground and obstacles (dash_uneven,
   E/uneven, mixed, stack, max_left/three), not the flat dash: an unloaded wheel spins up in flight. Gap and
   csw_both, which carry the clearance barrier, keep this to 1–3 runs.
4. **The clearance barrier alone hurts.**
   - csw_gap has 8–11 self-collision runs against 5 for clear_6800, and E falls to 12–13/18 by 9000–9299.
   - In training its stride shortened (stroke reward 0.30 → 0.19) without keeping the legs apart.
   - Self-collisions fell only when the stride terms were present too (csw_speed, csw_both). Don't use Gap as a
     stage on its own.
5. **Later is worse in both runs.** E fell 17 → 12 for csw_speed and 15 → 12–13 for csw_gap, while the training
   terrain kept rising after the row-0 reset. For these stages the best checkpoint sits near 8400–8800, not the
   last one.
6. **stack_bars still fails 3/3 in every checkpoint.** No stage has fixed it, and the training stack level stalls at
   0.6–0.7.

**Selection** (`--constrained`, unchanged; csw_gap_8400 is the only new checkpoint that qualifies):

| order | checkpoint | dash s | passes | self-coll. | falls | knee runs |
|---|---|---|---|---|---|---|
| 1 | clear_6800 | 19.36 | 85 | 5 | 6 | 8 |
| 2 | clear_cont_7400 | 19.56 | 84 | 8 | 6 | 11 |
| 3 | csw_gap_8400 | 19.61 | 85 | 8 | 3 | 14 |
| 4 | only_barrier_9299 | 20.95 | 84 | 8 | 3 | 13 |
| 5 | only_wheel_7800 | 20.99 | 85 | 8 | 0 | 8 |

csw_speed_8800 beats clear_6800 on every count but knee runs. It becomes the pick if the knee limit is relaxed or
if a drive stage fixes the knee.

**Next:**
- Sweep csw_speed 8500 (check that it exists first), 8600, 8700 and 8900, to see how wide the peak around 8800 is.
- Sweep the drive stages: only_drive, then csw_drive (stride + knee limit ×3). If csw_drive keeps 8800's passes
  and dash with fewer than 16 knee runs, it is the submission candidate.
- Possible follow-up: cap the bars column at about 12 cm (the judge's bars are 10 cm), so its top rows stop
  pinning the bars speed cap at 1.0 m/s.

### M.30 only_drive sweep, the evaluator's motor model, and what holds the speed at ~5.5 m/s (2026-11-27)

#### only_drive (M.27 ClearDrive, run `2026-11-26_18-58-41_only_drive`)

**Training (TensorBoard, against the `clear_cont` control on the same terrain, level ~13.3):**
- All four drive terms were at full weight from iteration ~7300:
  - `stance_knee_band` −0.23 → −0.14 (learned)
  - `stance_thigh_sweep` 0.25 → 0.28
  - `stance_wheel_drive` flat at 0.21
  - `leg_load_balance` flat at −0.29 (never reduced)
- Raw knee overspeed (penalty ÷ weight) was 0.0065 against clear_cont's 0.0107.
- Self-collision terminations 0.59 against 0.72; falls 0.11 against 0.14; lower on every terrain.
- But the stride stroke reward was 0.17 against 0.25, and sprint-lane mean speed 3.60 against 3.75 m/s.
- The uneven, drop and obstacle speed caps fell by 0.25–0.5 m/s.

**Sweep** (93-case set, deploy-file motor model, see below):

| checkpoint | pass /93 | self-coll. | falls | knee runs | E | H | flat dash s | vx held | legs at torque limit (dash) | wheel >40 rad/s (dash) |
|---|---|---|---|---|---|---|---|---|---|---|
| clear_6800 | 85 | 5 | 6 | 8 | 16 | 3 | 19.36 | 5.32 | 59 % | 60 % |
| csw_speed_8800 | **87** | 5 | 4 | 22 | 17 | 4 | **19.34** | 5.37 | 45 % | **0 %** |
| **only_drive_7800** | 86 | **5** | 4 | 17 | **17** | 3 | 20.35 | 5.07 | **6 %** | 53 % |
| only_drive_8200 | 83 | 10 | 4 | 13 | 13 | 4 | 19.90 | 5.18 | 13 % | 53 % |
| only_drive_9299 | partial (42 of 114 cases copied) | | | | | | 19.79 | 5.22 | 28 % | 53 % |

**Knee runs by group:**
- clear_6800: E 7, H 1 (peak 13.5 rad/s)
- csw_speed_8800: E 17, H 5 (peak 15.6)
- only_drive_7800: E 11, H 5, A 1 (peak 13.7)

Almost all are obstacle landings, which a stance-only knee term cannot reach.

**Findings:**
1. **only_drive_7800 is as robust as the best checkpoints** (86/93, 5 self-collisions, E 17/18). It misses the constrained rule by one knee run.
2. **It is 1 s slower because the legs do less.** On the dash the legs are at their torque limit 6 % of the time (clear_6800: 59 %). The wheels still propel at their limit, since only_drive has none of the wheel rules.
3. **Three of the four drive terms restrict the legs and only one pays them.**
   - Restricting: the knee band (blocks the late-stance extension), the knee penalty ×3, and the load-balance cost (−0.29, flat for the whole run).
   - Paying: `stance_thigh_sweep`, which pays the sweep rate capped at 3 rad/s, not force.
   - The policy took the cheap way out and pushed less.
4. **Later checkpoints are worse again** (E 17 → 13).

#### The evaluator's motor model was weaker than training's and the judge's

- **Training** puts hip, thigh and calf on xTerra's measured dyno curve: `MeasuredDcMotorActuatorCfg`, zero torque at 24.3 rad/s (knee 12.15), 38.7 N·m plateau.
- **Every sweep so far** (M.23–M.30, all `actuator_model: auto`) used the deploy file's DC line instead: hip/thigh zero torque at 19.03 rad/s (knee 9.52).
- **At a thigh speed of 9.5 rad/s** that is 20 N·m in the sweeps against 38.7 N·m in training.

Local re-run of the flat dash with `--actuator-model measured`:

| checkpoint | dash s (deploy model → measured) | vx held | legs at torque limit | wheel >40 rad/s |
|---|---|---|---|---|
| clear_cont_9299 | 19.16 → **19.02** | 5.39 → 5.46 | 64 % → **21 %** | 65 % → 59 % |
| csw_speed_8800 | 19.51 → **19.27** | 5.36 → 5.38 | 45 % → **12 %** | 0 % → 0 % |

**Consequences:**
- Dashes are 0.15–0.25 s faster on the measured curve.
- The legs are far from their torque limit, so the "legs saturate" readings of M.28–M.30 are artefacts of the eval model.
- The G/kp_1.2 speed gain (5.87 m/s) was explained wrongly in conversation as extra leg torque. On the real curve the legs have the torque already.
- `rank_sweeps.py` counts a knee run as `leg_speed_peak_frac > 12.15/9.5157`. On measured-curve sweeps that fraction is relative to 12.15, so the threshold must become 1.0 there.

Future sweeps should pass `--actuator-model measured`. The ranking so far is on the wrong model; passes and falls on obstacles may move.

#### What holds the top speed at ~5.5 m/s

**1. The curriculum is not the limiter.** The speed exam already does what a longer settle would do:
- `band_settle_s` = 2.0 s: since SprintTrotSteady (1 → 2 s), the exam scores only steps at least 2 s after each command change, at every speed.
- `track_lin_vel_x_transient` (−0.5): charges |cmd − v| for the first 2 s after every command change, so reaching the command sooner is strictly better.
- `min_accel_frac` 0.75: blocks a cap raise if the acceleration after command steps falls below 75 % of its reference.
- The speed error stays in every tracking reward.

csw_speed, iterations 8800–9300:

| exam signal | value | bar |
|---|---|---|
| fleet cap | 6.27 m/s | – |
| settled at-cap abs error | **0.73 m/s** | raise needs < max(0.35, 0.1 × cap) = 0.63 |
| relative error | 0.126 | raise needs < 0.20 (passes) |
| acceleration after command steps | **4.0 m/s²** | floor 0.75 × 2.70 = 2.0 (passes) |
| mean time to reach a high-band command | 1.2 s (`rise_time` / `rise_cnt`) | inside the 2 s settle |
| share of timed rises that never reach the command | 32 % | – |

- The robot accelerates fast and settles within the 2 s window, then holds ~0.7 m/s short of the cap.
- That is a steady-state shortfall, the same as the sweep's dash (commanded 6.0, held 5.37–5.46).
- A longer settle or a stronger acceleration reward would not raise the cap: the policy cannot hold more than ~5.5 m/s.

**2. The thighs work against the motion.** Flat dash, steady above 5 m/s, measured curve:

| | clear_cont_9299 | csw_speed_8800 |
|---|---|---|
| thigh +work / −work / net (J/m) | 7.0 / −33.3 / **−26.3** | 17.2 / −36.3 / **−19.1** |
| wheel net (J/m) | 56.7 | 47.2 |
| thigh share of positive work | 8 % | 20 % |
| thigh peak speed | 9.4 rad/s (39 % of 24.3) | 9.8 rad/s (40 %) |
| cadence / stride length | 3.50 Hz / 1.58 m | 3.26 Hz / 1.67 m |

- **Where the work goes.** Split by the direction the thigh turns:
  - Positive work is done while the leg sweeps back (the stance push).
  - Most negative work is done while the leg swings forward: front −468, rear −737 J over the run (csw_speed).
  - So the thighs mostly brake the leg's own return swing.
- **The motors are not the ceiling.** The thigh motors use 40 % of their speed and are at their torque limit 12–21 % of the time on the measured curve. The policy's gait is.
- **What 6.2 m/s would need.** At 3.26 Hz, a 1.9 m stride; at 1.67 m, 3.7 Hz.

**3. The wheels carry most of the drive at their limit.**
- They do 54–61 % of the positive work.
- Rim speed is capped at 45 × 0.086 = 3.87 m/s, and 3.4 m/s under the wheel rules (40 rad/s).
- Every m/s above that has to come from the leg sweeping the axle back in stance. With the thighs net braking, that sweep is the bottleneck.

**4. What the literature says**

**Shin et al. 2023** (KAIST HOUND, 45 kg, 6.5 m/s; arXiv 2312.17507):
- The motor operating region is enforced by clipping torque to the voltage-limited torque-speed region. It is not a reward penalty.
- Torque, joint-speed and acceleration penalties are tiny (‖τ‖² −2e-4, ‖q̇‖² −3e-4) against a velocity-tracking weight of 6.0. The tracking weights are raised further with speed, because the growing penalties made the policy give up tracking at high speed.
- Without the operating-region model: 4.5 m/s on hardware instead of 6.5. Without the gait reward: 6.0.
- Gait at 6.5 m/s: diagonal pairs, ~4 Hz.
- No acceleration reward. Commands ramp over the first 1 s from rest, and command jumps are capped at 2 m/s.

**Tao et al. 2026** (BlackPanther2, 36.5 kg, 13.2 m/s treadmill / 11.65 m/s outdoors; arXiv 2609.13289):
- **Refined motor model.** A PMSM model with the d-axis voltage gave +0.7 m/s in sim against a simplified DC model (12.4 against 11.7). Linear models overestimate torque at speed.
- **Adaptive command scheduling.** The next command is drawn within ±1 m/s of the current speed: 12.4 m/s against 11.0 with uniform sampling. Fixed-acceleration scheduling collapsed.
- **Rewards.** No acceleration reward. Joint power is charged at only −1e-6.
- **Stated limits.** Hip actuator output, hip–knee load coupling, and the actuator boundary.

**How our line maps onto these:**

| Lesson | Status in our line |
|---|---|
| Refined actuator model in training | ✓ xTerra's measured curve (the evaluator didn't use it, above) |
| ACS | tried in M.15: more robust, faster on rough ground, flat dash 0.16 s slower than 36899 |
| Tracking weight rising with speed | ✓ `tracking_weight_from_speed_cap` (gain 1 from cap 3.4 to 6.5) |
| Actuator limit by clipping, not penalty | ✗ we clip **and** penalise: `leg_torque_soft_limit` −4 (90 %, relaxed to 97 % above 5.5 m/s), `calf_over_no_load` −15 (−45 in the drive stages), `energy_eff` +0.5 |
| Small leg penalties against a dominant tracking reward | ✗ our tracking terms are weight ~1 among ~60 terms, several of weight 10–200 |

**Conclusion:** the remaining speed is in the gait (thigh braking on the return swing, cadence and stride), not in the motors or the curriculum. The papers point at two levers:
- Let the clipped actuator model set the leg limit instead of penalties (HOUND).
- Make tracking at the cap outweigh the leg penalties at high speed (HOUND §II-E3).

A third lever, charging the thigh's return-swing braking harder, is ruled out by the split-VPIES ladder (A8b): that
braking is the leg reversing in the air, and pricing it harder buys a shorter stroke.

The ladder's A9/A10 (phase2_split_vpies_progress.md §7) measured the same imbalance on this robot:
- At 6 m/s, +0.1 m/s earned ~0.07/s of tracking against ~1.23/s of effort penalties.
- A10 broke 6 m/s (A8b 5.91 → 6.09–6.18 held) by paying speed above 5 m/s, capped at the command, and halving six
  effort penalties on sprint commands only.

M.31 applies that.

The judge's knee rule (12.15 rad/s, back-driven on landings) has to stay a penalty: the motor cannot drive past it, it is pushed past it by impacts.

### M.31 ClearStackWheelSpeedSprint (csw_sprint): sprint pay and effort relax, resumes csw_speed `model_8800` (trained and swept: M.32, M.33)

`…_clear_stack_wheel_speed_sprint_h12_env_cfg.py`, queue name `csw_sprint`. Resumes `2026-11-26_14-47-15_csw_speed`
`model_8800` (87/93, 19.34 s); override with `SPEED_RUN` / `SPEED_CKPT`. Reward-only changes; the network, curriculum,
events, terminations and observations are csw_speed's.

| Change | Value | Source |
|---|---|---|
| `sprint_top_speed` (new, `sprint_speed`) | +2.0 × (min(vx, cmd) − 5), clamped to [0, 2], on commands ≥ 5 m/s | A10's term. Each 0.1 m/s above 5 earns +0.2/s on top of `sprint_speed` (+1 from 3 m/s); overshoot earns nothing |
| Effort penalties ×0.5 from 4.5 to 5.5 m/s commanded (`speed_relaxed`) | `swing_negative_work`, `joint_torque_rate`, `soft_landing`, `ground_reaction_force_moving`, `leg_torque_soft_limit` | A10's six (`joint_torques` has no match here; `joint_velocity_reserve` ≈ our torque reserve). HOUND: the measured-curve clip already sets the leg limit |
| `front_thigh_back_stop` (new, `joint_past_default`) | −10 per rad past default + 25° (62.2°), front thighs | The ladder's A8–A10 stop. A10's sprint pay moved the front wheel back under the belly (thigh peak 57.5 → 60.9°, same-side wheel gap 11.8 → 10.6 cm), and that wheel pair is where our self-collisions are. csw_speed_8800 peaks at 49°. Weight: 3° past the stop costs what +0.25 m/s earns |

**Kept whole:**
- the judge's knee rule (`calf_over_no_load` −15; not ×3, since the drive stages' restrictions cut the leg push, M.30)
- the joint-range guards, `self_collision`, the clearance barriers, every wheel rule, the attitude terms

**No curriculum change** (M.30): the exam already scores settled tracking 2 s after each command, and
`track_lin_vel_x_transient` charges the time to reach a command.

**Watch:**
- `Episode_Reward/sprint_top_speed` rising
- the fleet cap above 6.3 with the at-cap error falling below 0.63 m/s
- `front_thigh_back_stop` staying ≈ 0
- self-collision terminations against csw_speed's 0.53–0.67

A10's price was trunk steadiness and wheel gap, so sweep per checkpoint with `--actuator-model measured`.

**Tests** (`tests/test_m31_sprint.py`, 10 passed):
- the reward diff against csw_speed is exactly these terms
- A10's formula values, the 4.5 → 5.5 m/s gate and the thigh-stop maths
- the queue resumes csw_speed `model_8800`
- a live env steps on CPU
- `rank_sweeps.py`'s knee threshold follows each run's actuator model: 1.0 on `measured`, 12.15/9.5157 otherwise, with
  a warning when sweeps on different models are compared

A 2-iteration CPU training run built and logged every new term.

### M.32 Training of the single-change stages, csw_drive, csw_both_robust and csw_sprint (TensorBoard, 2026-11-27)

**Runs** (all 2500 iterations):
- From Clear `model_6800` (6800 → 9299): csw, only_stride, only_stack, only_terrain, only_track, csw_drive,
  csw_both_robust.
- csw_sprint resumes csw_speed `model_8800` (8800 → 11299).

All except csw_sprint started after the terrain-persistence fix (M.27). A new column starts at row 0; a renamed or
changed column keeps its row.

**Last 400 iterations:**

| run | terrain level | self-coll. | falls | sprint-lane m/s | stroke | knee (`calf_over_no_load`) | fleet cap | error at cap | reward |
|---|---|---|---|---|---|---|---|---|---|
| clear_cont (control) | 13.5 | 0.71 | 0.13 | 3.83 | 0.21 | −0.16 | 6.30 | 0.65 | 84.8 |
| only_stride | 13.3 | **0.50** | 0.10 | 3.72 | 0.19 | −0.18 | 6.17 | 0.90 | 85.0 |
| only_track | 13.2 | 0.71 | **0.09** | 3.82 | 0.22 | −0.18 | **6.30** | 0.76 | 83.5 |
| only_stack | 13.5 | 0.71 | 0.14 | 3.76 | 0.22 | −0.29 | 6.20 | 0.69 | 76.6 |
| only_terrain | 13.7 | 0.61 | 0.13 | 3.81 | 0.14 | −0.14 | 6.20 | 0.78 | 80.7 |
| csw (M.25 base) | 14.0 | 0.84 | 0.15 | 3.63 | 0.17 | −0.30 | 6.16 | 0.68 | 71.6 |
| csw_drive | 14.0 | 0.67 | 0.15 | 3.48 | **0.08** | **−0.64** | **5.80** | 0.88 | **48.5** |
| csw_both_robust | 14.1 | 0.69 | 0.16 | 3.49 | 0.15 | −0.30 | 5.80 | 0.86 | 57.4 |
| csw_sprint (8800 → 11299) | 12.8 | 0.73 | 0.13 | 3.78 | 0.24 | −0.37 | **6.40** | 0.87 | 72.5 |

**Findings:**

1. **The terrain fix exposed the pothole column.** With rows kept, the judge-terrain runs start the potholed uneven
   column at row ~11.5 instead of 0:

   | run | uneven cap | reached 1.0 at | uneven fall rate |
   |---|---|---|---|
   | csw | 5.26 → 1.0 | 7741 | 0.45 → 0.26 |
   | only_terrain | 5.23 → 1.0 | 7520 | 0.44 → 0.19 |
   | csw_drive | 5.22 → 1.0 | 7650 | 0.46 → 0.26 |
   | csw_both_robust | 5.25 → 1.0 | 7639 | 0.53 → 0.27 |
   | csw_sprint (climbed from row 0 in csw_speed) | 5.25 → 3.8, still falling | – | 0.20 → 0.30 |

   - These runs then trained uneven ground at 1 m/s for most of their run.
   - The bars column's cap sits at 1.0–1.3 in every judge-terrain run.
   - The training terrain's top rows are harder than the judge's (M.34): potholes 12 cm under 12 cm bumps, bars 15 cm.
2. **Stride alone has the lowest self-collision of any run** (0.46–0.50 against 0.71), with fewer falls, at ~0.1 m/s
   less sprint-lane speed.
3. **One-sided tracking alone** has the fewest falls (0.09) and holds the 6.3 cap: neutral to good.
4. **Stack alone does not learn.** The level falls from its 0.3 start to the 0.2 floor on Clear's columns, and knee
   overspeed doubles.
5. **Terrain alone** lowers self-collision (0.61) but shortens the stroke to 0.14; uneven and bars are pinned at their
   floors.
6. **The M.25 base (csw)** has the most self-collisions (0.84) and its uneven column collapsed.
7. **csw_drive collapsed.**
   - Reward 48, stroke 0.08, cap 6.2 → 5.8.
   - Raw knee overspeed rose to 0.014 although its weight is ×3 (clear_cont 0.0107).
   - With only_drive (M.30), the drive terms should be dropped.
8. **csw_both_robust:** denser pushes and payloads cost speed (cap 5.8, sprint-lane 3.49).
9. **csw_sprint is the first run whose fleet cap passed 6.3** (6.2 → 6.4 by ~10200).
   - Its error at the cap is back to 0.87.
   - Self-collision 0.51 at 10200 → 0.80 at the end.
   - `sprint_top_speed` reaches only ~2 % of robot-time (fleet mean 0.014).
   - The stack level restarted at 0.3 on the resume (state not checkpointed) and stayed at 0.4; csw_speed had reached 0.7.

**Checkpoints picked for the sweep** (lowest self-collision + 2 × falls in the second half, plus the fastest and the
last):
- csw_sprint 10000 / 10200 / 10800 / 11299
- only_stride 8900 / 9100 / 9299
- only_track 8800 / 9299
- csw 7800 / 9299
- tier 2: only_stack 8300 / 9299, only_terrain 9100 / 9299, csw_drive 7800 / 9299, csw_both_robust 9100 / 9299

### M.33 Sweep on the measured motor curve (`stages_measured`, 2026-11-27)

**Setup:**
- `run_sweeps_m32.sh` (server); the same two passes as M.28 (heading hold only on uneven ground and obstacles).
- New: `--actuator-model measured`, the curve training uses.
- Baselines re-swept on the same model.
- Ranked with `rank_sweeps.py --max-payload 10`; its knee threshold is 1.0 on measured runs (M.31).

**Not in the local copy:**
- only_stride 8900 / 9100: no folders, checkpoint files probably missing.
- clear_cont_7400 (20 / 114 cases) and only_drive_7800 (40 / 114).
- One csw_speed_8800 case.
- All of tier 2.

**Results** (93-case set):

| checkpoint | pass /93 | self-coll. | falls | E | H | flat dash s | held / peak m/s | uneven dash s | wheel >40 (dash) | wheel / leg at torque limit (dash) | knee median / max rad/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **csw_sprint_10800** | **85** | 8 | **0** | 15 | 4 | 19.01 | 5.47 / 5.60 | 23.14 | 0 % | 27 % / 19 % | 14.5 / 19.1 |
| **csw_sprint_10000** | 83 | 8 | 2 | 12 | **5** | **18.94** | **5.49 / 5.64** | 23.43 | 0 % | 18 % / 11 % | 15.4 / 19.3 |
| csw_sprint_10200 | 83 | 9 | 2 | 13 | 4 | 19.40 | 5.35 / 5.47 | **22.86** | 0 % | – | 14.9 / 18.8 |
| csw_sprint_11299 | 81 | 12 | 0 | 12 | 3 | 19.14 | 5.40 / 5.57 | 23.20 | 0 % | – | 14.9 / 20.3 |
| csw_speed_8800 | 81 | 10 | 3 | 12 | 4 | 19.27 | 5.38 / 5.55 | 23.70 | 0 % | 29 % / 12 % | 14.7 / 19.8 |
| clear_6800 | 80 | 13 | 3 | 11 | 3 | 19.10 | 5.38 / 5.55 | 23.03 | 56 % | 99 % / 22 % | 16.1 / 20.8 |
| csw_both_9200 | 83 | 10 | 1 | 14 | 3 | 19.67 | 5.24 / 5.40 | 24.03 | 0 % | – | 15.0 / 19.4 |
| **only_stride_9299** | **89** | **4** | 3 | **18** | **5** | 20.36 | 5.09 / 5.24 | 24.13 | 65 % | 99 % / 6 % | 14.9 / **18.5** |
| only_track_8800 / 9299 | 82 / 81 | 11 / 12 | 2 / 2 | 13 / 12 | 3 / 3 | 19.18 / 19.11 | 5.38–5.39 | 23.6 / 23.2 | 56 / 53 % | – | 14.6 / 19.8–21.3 |
| csw_7800 / 9299 | 86 / 77 | 7 / 16 | 0 / 4 | 17 / 8 | 3 / 3 | 22.45 / 20.26 | 4.54 / 5.10 | 27.2 / 24.1 | 0 % | – | 13.8–14.4 / 18.7–20.5 |

Every checkpoint passes all of groups B, C, D, F and G.

**Self-collisions are higher for every checkpoint than on the deploy-file model** (clear_6800: 13 against 5): the
legs are stronger on the measured curve. Compare checkpoints within this table only.

**Knee overspeed is a property of the motor model, not of the policies:**
- Every checkpoint passes 12.15 rad/s in all 18 E runs, all 9 H runs and all 3 uneven dashes, and in none of the flat
  dashes (32–39 runs each).
- The deploy-file DC clip forces braking above its no-load speed: its upper torque limit goes negative past 9.5 rad/s,
  which holds the knee near that speed.
- The measured curve gives zero drive torque above 12.15 rad/s but forces no braking. A wheel landing on a block or
  bar back-drives the knee to a median of 14.5–16 rad/s and a peak of 18–21.
- Training uses the same measured model, which is why `calf_over_no_load` sits at ~−0.37 in every csw run.
- Whether this fails a run depends on how xTerra's simulator treats a motor above its zero-torque speed and on its
  knee rule; both are unconfirmed.
- The count cannot separate checkpoints, so selection here drops it (`--max-knee 99`) and compares severity
  (median / max). Under that rule the pick, fastest dash first, is: csw_sprint_10000, csw_sprint_10800,
  only_stride_9299, csw_7800.

**Findings:**
1. **The sprint stage worked** (A10's direction, smaller).

   | | csw_speed_8800 | csw_sprint_10800 | csw_sprint_10000 |
   |---|---|---|---|
   | flat dash | 19.27 s | 19.01 s | 18.94 s |
   | speed held | 5.38 m/s | 5.47 | 5.49 |
   | passes | 81 | 85 | 83 |
   | falls | 3 | 0 | 2 |
   | self-collisions | 10 | 8 | 8 |

   The wheels never pass 40 rad/s. The training curves did not show the gain, as the split-VPIES ladder warned.
2. **csw_sprint_10800 beats clear_6800 on every count:** 85 against 80 passes, 8 against 13 self-collisions, 0
   against 3 falls, E 15 against 11, a 0.09 s faster dash, a milder knee peak, and no wheel time above 40 rad/s
   (56 %).
3. **Later is worse again:** csw_sprint_11299 has 12 self-collisions and E 12.
4. **Attribution** (against clear_6800):

   | change | result | cost |
   |---|---|---|
   | stride (only_stride_9299) | the robustness fix: the first perfect E (18/18), 89 passes, 4 self-collisions, lowest knee peak; confirms M.29 | dash 1.3 s slower; wheels above 40 rad/s 65 % and torque-limited 99 % (no wheel rules) |
   | one-sided tracking (only_track) | neutral | – |
   | M.25 base (csw) | robust at 7800 (86, 0 falls, E 17) | slow (22.45 s); degraded to 77 by 9299, after its uneven cap collapsed at 7741 |

5. **stack_bars fails in almost every checkpoint,** and stack_uneven fails 1–3 of 3. The weakest group is still H.

**Yaw and lateral tracking baselines** (B group; for the next stage not to worsen):

| checkpoint | turn wz rms | spin wz rms | lateral vy rms | random_cmds vx / vy / wz rms | max_left wz rms |
|---|---|---|---|---|---|
| clear_6800 | 0.563 | 0.124 | 0.064 | 0.18 / 0.076 / 0.088 | 0.166 |
| csw_speed_8800 | 0.368 | 0.081 | **0.040** | 0.12 / 0.074 / 0.100 | 0.126 |
| csw_sprint_10000 | 0.357 | 0.067 | **0.116** | 0.11 / 0.090 / 0.110 | 0.178 |
| csw_sprint_10800 | 0.366 | 0.097 | 0.088 | 0.13 / 0.074 / 0.098 | 0.152 |
| only_stride_9299 | 0.252 | 0.145 | 0.105 | 0.21 / 0.086 / 0.088 | 0.120 |

csw_sprint tracks yaw as well as its parent, but its lateral error grew (0.040 → 0.088–0.116, one seed per case).

### M.34 Attitude penalties, motor derating and the terrain against the judge's (2026-11-27)

**Do the pitch, roll and yaw penalties cost speed? No.**

Method:
- csw_speed_8800 and clear_cont_9299 run at constant commands of 4.5–6.5 m/s (flat, measured curve, 14 s).
- Every attitude and yaw term recomputed from the trunk motion with its exact formula, weight and speed gate.
- Training and eval share the pitch sign (`asin(g_x)`, + nose down).

csw_speed_8800, cost per second at steady speed:

| command (m/s) | 4.5 | 5.0 | 5.5 | 6.0 | 6.5 |
|---|---|---|---|---|---|
| speed held | 4.48 | 5.08 | 5.39 | 5.44 | 5.38 |
| `roll_attitude` (−30) | 0.012 | 0.011 | 0.010 | 0.009 | 0.009 |
| `flat_orientation` (−2.5) | 0.003 | 0.001 | 0.002 | 0.003 | 0.003 |
| `sprint_pitch` (−10) | 0.002 | 0 | 0.000 | 0.005 | 0.002 |
| `accel_pitch` (−100) | 0 | 0 | 0 | 0 | 0 |
| `ang_vel_xy` (−0.2) | 0.025 | 0.036 | 0.038 | 0.037 | 0.035 |
| `lin_vel_z` (−2, off above 5.5) | 0.011 | 0.006 | 0 | 0 | 0 |
| `heading_hold` (−2) | 0.082 | 0.012 | 0.010 | 0.011 | 0.024 |
| `track_bias_yaw` (−3) | 0.036 | 0 | 0 | 0 | 0.000 |
| **all** | 0.17 | **0.065** | **0.060** | **0.064** | 0.073 |
| speed income (sprint pay + tracking) | 3.4 | 3.9 | 5.0 | 4.3 | 4.0 |

- **Size:** ~1.5 % of the speed income at sprint speed, flat from 5.0 to 6.5 m/s.
- **At the margin:** +0.1 m/s near the top earns ~+0.3/s and costs < 0.005/s of attitude terms.
- **`accel_pitch` (−100) never fires on the flat:** the launch stays under its 5° band.
- **In training** (fleet means, last 300 iterations of csw_sprint / csw_speed / clear_cont):

  | group | csw_sprint | csw_speed | clear_cont |
  |---|---|---|---|
  | pitch / roll terms | −0.23 | −0.21 | −0.21 |
  | yaw / direction terms | −0.51 | −0.51 | −0.55 |
  | effort terms | −1.16 | −1.18 | −0.90 |
  | tracking and progress income | +4.6 | +4.6 | +4.9 |

  The larger training totals come from turns, lateral commands, pushes and obstacles, not straight sprinting.
- **A shakier, faster gait would still pay.** A10's steadiness loss (pitch sd 0.28 → 0.64°, roll 0.69 → 1.06°) adds
  ~0.006/s through these formulas.
- **Decision:** keep the attitude terms. The speed levers are the effort terms (relaxed at sprint in M.31) and the
  stride.
- **Minor:** `sprint_pitch` aims at ~5.6° nose-up at 6 m/s (the TO gait) while the policies run 1–4° nose-up. Its 3°
  band keeps the cost under 0.005/s.

**Motor derating** (organisers: motors asked for more than their limit are derated).

Two mechanisms, from the README and standard BLDC drive behaviour:

1. **Speed-dependent limit (back-EMF).**
   - Available torque falls with speed, τ_max(ω) = τ_stall (1 − ω/ω_nl): the drive runs out of voltage headroom as
     the back-EMF rises.
   - Torque asked beyond it is not delivered. The simulator already clips this instantly (DcMotor, measured curve).
   - Example: at 40 rad/s a wheel has 14 × (1 − 40/45) = 1.6 N·m. Its own damping and friction take ~1.56, so a
     wheel held there is asking for more than it can give all the time.
2. **Thermal derating (current/time, I²t foldback).**
   - Copper heat grows with current², and current with torque.
   - A drive lets the motor exceed its continuous rating only briefly. It integrates the excess over time and, past a
     threshold, lowers the current limit until the motor cools.
   - A motor kept at its torque limit (demand at or above what it can give) heats at the highest rate, so sustained
     saturation is what triggers derating; brief saturation (a launch, a landing) is not.
   - The consequence is less torque for the rest of the run: a slower top of the dash and less margin for pushes and
     obstacles.

What the simulator does: training clips instantly but does not lower the limit afterwards, so a policy is never
charged for sustained saturation. How often each checkpoint sits at its torque limit (measured sweep):

| checkpoint | wheels, flat dash | wheels, all cases | legs, flat dash | legs, all cases |
|---|---|---|---|---|
| clear_6800 | 99 % | 88 % | 22 % | 22 % |
| only_stride_9299 | 99 % | 88 % | 6 % | 9 % |
| csw_speed_8800 | 29 % | 32 % | 12 % | 15 % |
| csw_sprint_10000 | 18 % | 28 % | 11 % | 17 % |
| csw_sprint_10800 | 27 % | 29 % | 19 % | 20 % |

- Under derating, the policies without the wheel rules (clear_6800, only_stride) would lose wheel torque within
  seconds. only_stride's robustness cannot be taken over by dropping the wheel rules.
- The organisers' exact derating law (threshold, time window, reduced limit) is not known here; confirm it with xTerra
  before modelling it.

**Training terrain against the judge's** (difficulty = row / 19; judge obstacles "to ~10 cm", README):

| column | row 0 | row 12 (fleet level) | row 19 | judge |
|---|---|---|---|---|
| obstacles, blocks | 10 cm | 13 cm | 15 cm | ~10 cm |
| bars (rings 0.7–1.0 × h) | 3 cm | 10.6 cm | 15 cm | 10 cm, 5 cm thin, every 2 m |
| uneven: Perlin bumps / pothole deck | 2 / 0 cm | 8.3 / 7.6 cm | 12 / 12 cm | 6–8 cm bumps, pits 50–100 % of that |

The uneven and bars caps collapse at the top rows (M.32), well above anything the judge runs.

**Next stage (built as M.35):**
- Resume csw_sprint_10000.
- Keep only_stride's robustness (E 18/18) with csw_sprint's speed.
- Flat 100 m dash peak above 6 m/s; uneven and obstacles stable at ~5.5–5.75 m/s.
- Yaw and lateral tracking no worse than the baselines above.
- Avoid sustained motor saturation (derating).

### M.35 ClearStackWheelSpeedSprintSix (csw_sprint6): judge-height terrain, sprint lane from 5 m/s, derating guard (not trained yet)

`…_clear_stack_wheel_speed_sprint_six_h12_env_cfg.py`, queue name `csw_sprint6`. It resumes
`2026-11-27_03-21-33_csw_sprint` `model_10000` (the fastest dash of the line: 18.94 s, 5.49 m/s held, 83/93);
override with `SPRINT_RUN` / `SPRINT_CKPT`.

**Goals:**
- Flat 100 m dash peak above 6 m/s.
- Uneven ground and obstacles stable at ~5.5–5.75 m/s.
- only_stride's obstacle robustness.
- Yaw and lateral tracking no worse than the M.33 baselines.
- No sustained motor saturation.

| Change | Value | Why (evidence) |
|---|---|---|
| `bars` height | 3–15 → 3–**12 cm** | The bars cap sits at 1.0–1.3 m/s in every judge-terrain run (M.32). The judge's bars are 10 cm; 12 cm keeps a 20 % margin |
| `uneven` bumps / pothole deck | 2–12 / 0–12 → 2–**10** / 0–**10 cm** | The uneven cap collapsed to 1 m/s in csw, only_terrain, csw_drive and csw_both_robust (falls 44–53 % at row ~11.5). csw passed E 17/18 at 7800 and 8/18 at 9299, after its collapse at 7741. The judge's bumps are 4–8 cm with pits 50–100 % of that; 10 cm is +25 % |
| obstacles, blocks | unchanged (10–15 cm) | Never collapsed; only_stride passed every E run trained on them |
| sprint lane `sprint_range` | 3.5–7.5 → **5.0**–7.5 m/s (still ≤ fleet cap + 1) | `sprint_top_speed` reached ~2 % of robot-time (A10, which held 6.09 m/s: 3–4 %). ~40 % of sprint-lane commands were below 5 m/s and earned none of it. 3.5–5 m/s is still drawn by the uniform, at-cap and terrain-capped lanes |
| `motor_heat` (new) | −1 × Σ over 16 motors of relu(h − 0.5) / 0.5, h = 2 s mean of use², use = torque / what the motor can give at its speed | Derating with a safe margin (M.34; the exact rule is unknown). Sustained RMS use is allowed up to 71 %; a launch or landing at full use for 0.3 s stays free; a motor held at its limit costs 1/s, what +0.5 m/s of top speed earns. Calibration on the flat runs: csw_speed_8800 h ≤ 0.38 on every motor (0 cost); clear_cont_9299 wheels 0.84–0.86 (~2.9/s) |
| runner | `_CURRICULUM_PREFIXES` += `"_xt_stack"` | The stacked-disturbance level now survives a resume (csw_sprint fell from 0.7 to 0.3 and stuck at 0.4). This run still starts at 0.3, because `model_10000` predates the fix |

**Kept from csw_sprint:**
- the sprint pay and effort relax
- the front thigh stop
- every yaw, lateral and attitude term (M.34: ~0.06/s at sprint)
- the judge's knee rule and the wheel rules

**Checks against the parent** (M.33 baselines):

| signal | target | parent's value |
|---|---|---|
| B/turn wz rms | ≤ 0.37 | – |
| B/lateral vy rms | ≤ 0.08 | csw_speed 0.040, csw_sprint 0.088–0.116 |
| random_cmds vy rms | ≤ 0.09 | – |
| flat-dash wheel / leg time at torque limit | not above the parent's | 18–27 % / 11–19 % |

**Watch in training:**
- `Curriculum/terrain_speed_caps/cap/uneven` and `cap/bars` climbing off their floors
- `Episode_Reward/sprint_top_speed` above csw_sprint's 0.014
- `Episode_Reward/motor_heat` staying small
- self-collision near csw_sprint's 0.51–0.73
- the fleet cap above 6.4 with the error at the cap falling

**Sweep:** with `--actuator-model measured`, against csw_sprint_10000 / 10800.

**Tests** (`tests/test_m35_sprint_six.py`, 9 passed):
- The diff against csw_sprint is exactly `motor_heat`, the sprint lane's lower bound and the two terrain columns. The
  parent's generator is not mutated.
- `motor_heat` maths: a pinned motor converges to 1; 0.3 s at full use is free; 71 % RMS is the margin; a new
  episode starts cool.
- The runner saves `_xt_stack` and `_xt_stack_scale`.
- The queue resumes csw_sprint `model_10000`.
- A live env steps on CPU, and a 2-iteration CPU training run logs the term.

## N. The measured leg motor and the fastest checkpoints

### N.1 Motor model

xTerra's dyno curve (21 Nov, all 12 units, P50) is far stronger at speed than
mjlab's linear DC model. At 7.9 rad/s the knee gets 50.9 N·m against 13.6.
`scripts/_actuator.py --actuator-model measured` applies it in the sweep:
- hip and thigh no-load speed 24.3 rad/s
- knee 12.15 rad/s
- braking held at the full effort limit

The stronger motor did not by itself make any trained policy faster:
- 36899's flat dash went 20.09 → 19.98 s.
- 35900's went 19.29 → 19.22 s.
- In 36899's dash, the wheels sit at their torque-speed bound 97 % of the time,
  and the leg joints peak at 0.71 of no-load speed.

### N.2 35900 against 36899, measured sweep

| Course | 35900 | 36899 |
|---|---|---|
| Pass / falls / self-coll. runs | 95 / 9 / 18 | **105 / 6 / 7** |
| Front–rear wheel hits | 23 | 6 |
| Knee peak > 1 (runs) | 62 (max 2.21) | 32 (max 1.74) |
| Flat dash | **19.22 s** (5.47 m/s) | 19.98 s (5.20) |
| Uneven dash (seeds 0, 2) | **23.9 s** | 25.2–25.6 s |
| 10 kg / 25 kg corner payload | **20.09 / 22.75 s** | 21.09 / 25.93 s |
| 25 kg at −7 cm x | 32.94 s (rolled at ~2.65 m/s from 4 s to ~25 s, then trotted to 5.1) | **24.54 s** |
| Turn at max vx + max yaw | holds 5.15 m/s | slows to 2.27 m/s |
| Dash tilt | **12.4°** | 18.9° |

- **Deploy limit:** at vx 6.5 (`analysis/scenario_sweep_dhav1w/vx6p5_measured`),
  35900 ran 19.23 s at 5.49 m/s, the same as at 5.5. 36899 slowed to 20.41 s.
  So **5.5 is the right deploy limit**; neither gets faster when asked for more.

## O. What helped and what hurt

The evidence for each line is in M and N.

**Stability: helped**

| Change | Stage | Evidence |
|---|---|---|
| `calf_limit_overrun` −80 + `joint_speed_over_no_load` (calf, wheel) | HwSafe | Sweep 92 → 105, E 9 → 16/18, self-coll. runs 21 → 7, knee from 74 mrad past its stop to 110 mrad clear |
| `sprint_pitch` toward the TO pitch | LongFlightPitchHwSafe | Dash tilt 18.8° → 13.8°, sweep 104, same speed |
| TO joint reference (`sprint_joint_ref`) | JointRef | Sweep 106 (E 18/18), but slower |
| Imitation share ×3 + trunk / hip references | RsiImit | 43200: E 18/18, sweep 103, dash tilt 3.6° |
| Adaptive command scheduling | ACS | Against SpeedUnlock: falls 6 → 3, sweep 95 → 99, no rear-payload stall |
| Resume at the checkpoint's LR (239c9eb) | infra | First-update KL 138.6 → 0.025 on a self-resume |

**Speed: helped (small)**

| Change | Stage | Evidence |
|---|---|---|
| Reference-state init on the TO trot | Rsi | Dash 20.00 → 19.88 s, pitch +8° → +4°; stride unchanged |
| RsiImit, later checkpoints | RsiImit | 44299: 19.60 s at 5.40 m/s, the fastest after 35900 on the linear sweep |
| ACS (early checkpoint) | ACS | 37900: 19.52 s flat, 23.54 s uneven (measured), but sweep 93 |

No change after 35900 beat its flat dash: 19.29 s on the linear model, 19.22 s
on the measured one.

**Degraded**

| Change | Stage | What went wrong |
|---|---|---|
| Stride period / flight paid toward the TO | ToGait | Top 5.53 → 5.35 / 5.10 m/s; gait unchanged |
| Flight uncharged, larger leg std | FlyTrot | One-step hops farmed; sweep 87–90; self-collisions back |
| Over-asked commands | RowCaps, NearAsk | Fleet cap 6.1 → 5.2 (RowCaps), flat cap 6.0 → 4.5 (NearAsk) |
| Gait-phase estimator (H12 / H30) | Phase tasks | Ignored by the policy (< 1 % action sensitivity) |
| Hip-limited reference + row caps | HipRefRowCaps | Dash 20.0 → 20.8–21.7 s, uneven 25.7 → 27.6–32.7 s |
| Training the RSI stage from scratch | scratch line | Best 99–100/114 at 22–24.7 s; training curves hid the sim2sim regression |
| Latency ramp to 35 ms | NoRef | Flat cap 5.9 → 5.0, held speed 4.9 → 4.4 m/s |
| Loose speed-cap bars (0.7 / 1.0, drop 0.5) + relaxed pitch / flight / stance terms | SpeedUnlock | Sweep 105 → 95, dash 19.98 → 20.80 s, front–rear wheel hits 6 → 26, rear-payload stall |

## P. Open problems after 2026-11-23

1. **Front–rear wheel clashes.**
   - Every policy faster than 36899 clashes its same-side front and rear wheels
     (`FL–RL`, `FR–RR`): 19–30 hits per sweep, against 6.
   - That includes 35900, which never had the later terms.
   - The long stride brings the rear wheel into the front wheel's path, and
     `leg_pair_clearance` (left–right only) doesn't see it.
   - This is the main reason no fast checkpoint reaches 105.
2. **Stacked disturbances (group H).** `stack_uneven` and `stack_bars` fail on
   every checkpoint, mostly roll falls.
   - The best H score is 3/9: 36899 (both motor models), 38600, and scratch
     8400 / 10400.
   - The rest score 0–2/9.
3. **Latency of 20–30 ms** fails on most checkpoints by self-collision.
   Training uses at most 15–20 ms.
4. **Gait.** Every probed resumed policy keeps a 0.26–0.32 s stride with
   20 ms flights (`runs/gait_to_probe_*.txt`). The TO's 0.45–0.58 s flying stride can't be held in the sim (M.6).
5. **Submission choice.**
   - 36899 is the robust candidate: 105/114 and a 19.98 s dash.
   - 35900 is the fast one: 95/114, 19.22 s, and its knee peaks above
     12.15 rad/s in 62 runs.
   - Whichever ships, `deploy.yaml`'s vx stays 5.5 (N.2).

6. **Wheel target saturated and wheel peaks above 45 rad/s (2026-11-25).** The raw wheel action is 13–15 against a clip of 9
   (target clipped on 96–99 % of steps), and the physical wheel reaches 48–52 rad/s on payload, stacked, terrain and push
   cases (M.20.2). M.21 addresses the first; the judge's wheel-speed rule is unknown.
7. **Yaw bias without heading hold (2026-11-25).** Mean yaw rate −0.05…+0.09 rad/s depending on checkpoint and speed (4400:
   +0.09 at 3.4 m/s = 108° in 21 s); the sweep's line hold hides it (M.20.3).
8. **Terrain self-collisions and stacked cases remain** for the whole M.20 line (9 / 16 / 19 / 25 runs; H 3-4/9). M.22 tests
   one change each on them.
9. **Hip abduction at its 40 N·m limit** under 25 kg with a lateral COM shift (48 % of the time on one leg pair); those cases
   pass, so it is monitored only.
