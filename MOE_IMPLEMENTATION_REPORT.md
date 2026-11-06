# MoE for DHAV-Hy: implementation report

Branch `Arpit_MoE` (from `main` 21d2684). Paper: He et al., *Front. Robot. AI*
13:1788395 (2026). Design rationale and the audit behind it:
[MOE_PHASE0_AUDIT.md](MOE_PHASE0_AUDIT.md).

**Status.** The code is implemented and tested on CPU (section D). **No policy has
been trained yet.** Every speed, tracking or robustness number for M0–M4 is
*pending* until the GPU runs in section E finish.

---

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
cd ~/high-speed-locomotion-for-wheeled-quadrupeds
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
