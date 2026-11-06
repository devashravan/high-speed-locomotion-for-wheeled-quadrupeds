# MoE for DHAV-Hy: Phase 0 audit (paper, codebase, rewards, curriculum)

Status: **audit only. No source file was changed.** Everything below was read
from the paper's text and from the code and configs as they load, not from
comments.

**Branch.** MoE work lives on `Arpit_MoE`, created from `origin/main` at
`21d2684`. The audit was first run on `Arpit_RL` (E6 task, commit `0694f99`) and
re-checked on `main`. What differs on this branch:
- **No CPG.** `cpg.py`, the `cpg_*` rewards and critic term, E0–E6 and the
  staged 6 m/s curriculum exist only on `Arpit_RL`.
- **Base env for every MoE run:** `new_env_cfg.dhav1w_new_env_cfg`. It is on
  `main` but not registered as a task.
  - Actor: 360 inputs, the same contract.
  - Critic: 414 inputs.
  - Rewards: 37 terms (the 40 below minus the three `cpg_*`).
  - Speed: `speed_from_tracking` to `x_max` 4.0 m/s.
  - Terrain: flat, rough, ±slope, obstacles 2–10 cm, stairs 5–12 cm.
- **The registered `HighSpeed-Dhav1w-Phase1` task is not a suitable base.**
  It uses `speed_from_terrain_level` with a 1.0 m/s cap, 14 s episodes, and has
  no stairs or obstacles.
- **The probe lane on `main` is narrower.** It is 10%, reaching
  `min(1.2·cap, cap + 0.5)`, and half of its forward probes are negative (reverse
  commands at the forward cap's magnitude). The fix is on `Arpit_RL` only.
- **CLAUDE.md is not on `main`.** It was committed only on `Arpit_RL` (`0c32cc2`).

Paper: He, Zhao, Duan, Wang, Lei, *Adaptive multi-mode locomotion for bipedal
wheel-legged robots via sparse mixture-of-experts deep reinforcement
learning*, Front. Robot. AI 13:1788395 (2026). It is a 10-page Brief Research
Report. Its Supplementary Material (noise amplitudes, seeds, ablation
figures) is **not** in the PDF and was not available.

---

## 1. What the paper actually specifies

| Item | Paper (exact) | Where |
|---|---|---|
| Robot / sim | Diablo biped wheel-leg, Isaac Gym, 4096 envs, 20 s episodes | §2.1, 2.2.1 |
| Policy input S_t | R^153 = O_base (33) + 10-frame history of joint pos error and joint vel (120) | Eq 1–2 |
| O_base | base **linear** vel v_t (3), ang vel (3), projected gravity (3), commands (6: vx, vy, wyaw, jump height, left/right leg angle), joint pos error (6), joint vel (6), last action (6) | Eq 1 |
| Actions | R^6, position offsets q* = q_nom + σ·a, PD torque clipped at τ_max. σ not given. | Eq 3–4 |
| Baseline PPO | actor and critic MLP [512, 256, 128] | §2.2 |
| MoE | **actor only**. Gating net [128, 64], **2 experts** of [512, 256, 128]. Gate and experts take the same S_t. Critic unchanged. | §2.3, Eq 9–11 |
| Routing | g = Softmax(W_g s + b_g); keep top-K, renormalise the kept weights, μ = Σ_{i∈K} w_i E_i(s). **K = 1.** "The final action output of the Actor corresponds to the expert network with the highest weight." | Eq 9–11, §2.3 |
| Loss | L_total = L_clip + c1·L_value − c2·H + c_moe·L_aux | Eq 6–7 |
| L_aux | Σ_i w̄_i ln w̄_i + 0.5·(1/N)·Σ_i \|w̄_i − 1/N\|, where w̄_i is the mean gating weight of expert i over the current training batch | Eq 8 |
| Rewards | Table 1, **identical for PPO and MoE** | Table 1, §2.3 |
| Training | two phases of 6000 iterations each. Phase 1: flat, slopes, stairs (max 14 cm). Phase 2: warm-start from phase 1 and add wave, discrete and Perlin noise (6 cm). | §2.4, §3.1 |
| Curriculum | terrain levels only: promote if the robot covers more than half the terrain length in the allotted time, otherwise demote; robots at the maximum level are reassigned to a random intermediate level | §2.5 |
| Controls | standard PPO, plus a **capacity-matched "large PPO"** [768, 384, 192]. Identical hyper-parameters and rewards. | §3.1 |
| Results | MoE has a more stable training reward and higher obstacle success (6–12 cm, 500 robots each). Expert 2 (leg-lifting) is used far less in phase 1 and more in phase 2. Commanded speed in the stair test is 0.6 m/s. | §3.1–3.4, Fig 3–4 |

**Not specified in the paper:**
- the gate's hidden activation, and whether "[128, 64]" are hidden layers (Eq 9 is written as one linear layer)
- c_moe, c1, c2, learning rate, epochs, minibatches
- the action std (shared across experts or per expert)
- whether w̄ uses pre- or post-top-K weights
- whether "batch" means a minibatch or a whole rollout
- whether the gate is noisy or stochastic during training
- whether wheels are position- or velocity-controlled
- action scale σ, number of seeds, observation noise (deferred to the Supplementary)

**The paper makes no claim about high-speed locomotion.** Its experts separate
*rolling* from *leg-lifting over obstacles* at about 0.6 m/s. Nothing in it shows MoE
creating leg-assisted propulsion above the wheel speed limit. Its leg-lifting
skill came from a +20 "leg lifting" reward, not from the MoE itself.

### 1.1 A gap in the paper: how the gate is trained with K = 1

With K = 1 and the kept weight renormalised, w_{i*} = 1, so **μ = E_{i*}(s)
exactly**. Two consequences follow:

- The PPO loss sends **no gradient to the gate**. The argmax is not
  differentiable and the renormalised weight is a constant 1.
- The gate's only learning signal is L_aux. That term depends only on the
  batch-mean probabilities w̄ and pushes them toward uniform. It cannot tell
  the gate *which* states belong to which expert.

Read literally, the routing is therefore whatever partition the randomly
initialised gate draws, reshaped only by the pressure to balance usage. The
experts specialise to the states they happen to receive. The paper neither
discusses this nor names an estimator (straight-through, noisy top-K, etc.).

Any implementation has to choose, and the choice must be labelled:

| Option | Forward pass | Gate gradient | Status |
|---|---|---|---|
| **A. Paper-literal** | top-1 expert mean | L_aux only | exact reproduction of the text |
| **B. Straight-through top-1** | identical to A (top-1 expert mean) | as if dense: μ = Σ ĝ_i E_i with ĝ = onehot(argmax g) + g − stopgrad(g) | engineering choice, **not in the paper** |
| **C. Dense soft gating** | Σ g_i E_i | full | the user's "E1" ablation, not the paper's method |

In A and B the action the environment sees is the same, so deployment and
PPO log-probs are identical. They differ only in how the gate learns.

### 1.2 PPO consistency (installed rsl-rl 5.4.0)

- The actor is `MLPModel` with `GaussianDistribution(std_type="scalar")`. The
  network output is the **mean**, and the std is one learned 16-vector clamped to `std_range`.
- Routing is a deterministic function of the observation. The policy is
  therefore N(μ_routed(s), σ): a single Gaussian with a piecewise mean, not a
  stochastic mixture. `log_prob`, `entropy` and `kl_divergence` are already exact for it.
- The routed mean can therefore replace `self.mlp` with no change to the distribution code.
- **One risk.** If a stored state is routed to a different expert during the
  update epochs than during the rollout, the mean jumps and the PPO ratio can
  become extreme. Clipping bounds the surrogate, and the adaptive-KL learning
  rate will react. Log a "re-routed fraction" per update to see whether this happens.
- **`PPO.update` has no hook for an auxiliary loss.** L_aux needs a PPO
  subclass, following the repo's existing `vpies_ppo.py` and `velocity_estimator_ppo.py`.
  - The optimiser already covers all actor and critic params.
  - The stock gradient clip (`clip_grad_norm_(actor)`) will include gate and experts automatically.
  - L_aux depends only on gate params, so it cannot reach the critic.

---

## 2. Paper-to-code table

| Paper component | Exact paper method | Existing implementation | Gap | Proposed adaptation |
|---|---|---|---|---|
| Blind proprioceptive actor | S_t: IMU, joints, commands, 10-frame history, **plus base linear vel** | actor group: 6 frames × 60 = 360, no base lin vel (stricter than the paper) | none. Ours is stricter. | Keep our 360-dim contract unchanged and give the gate the same input. Do **not** add base lin vel. |
| History | 10 frames of joint pos/vel | 6 frames of all actor terms (`XT_ACTOR_HISTORY_LEN`) | only the length differs | Keep 6. History length is the only actor change CLAUDE.md allows, so it is not worth confounding the MoE result. |
| Experts | 2 × MLP [512, 256, 128] | single `MLPModel` [512, 256, 128], ELU | missing | New model class, N experts at the same width |
| Gate | Softmax gate "[128, 64]" | none | missing | MLP [128, 64] (ELU, an assumption) → N logits |
| Top-K, K = 1 | argmax expert | none | missing | top-1 forward pass, with gate-gradient option A or B (§1.1) |
| L_aux | Eq 8 on batch-mean gate probabilities | no auxiliary-loss hook in PPO | missing | PPO subclass that adds c_moe·L_aux per minibatch |
| Critic | unchanged | asymmetric critic, 414 inputs (`new_env_cfg`; 418 with `cpg_contact` on `Arpit_RL`) | none | unchanged |
| Rewards | Table 1 | 37 active terms on this branch, 40 with CPG (§4) | all of Table 1 except "leg lifting" and "no moonwalk" is already covered | Keep our set **unchanged across all MoE comparisons**; this is also the paper's own protocol |
| Domain randomisation | friction U(0.5, 1.25), ±1 m spawn, obs noise, 1 m/s push every 15 s | friction 0.25–1.5, PS force pushes of 150–250 N every 5–10 s, payload, COM, yaw moment, encoder bias, obs noise | ours is wider | unchanged |
| Terrain curriculum | promote on half the length, demote otherwise, max level → random | `terrain_levels_tracking` (promote at 90% of commanded displacement, 50% on stairs; demote below 40% or on a fall); mjlab's `update_env_origins` sends max-level envs to a random level | equivalent | unchanged |
| Two-phase terrain pipeline | flat/slope/stair, then + Perlin/wave/discrete | one mixed set: flat, rough, ±slope, obstacles 2–10 cm, stairs 5–12 cm; staging via `--warm_start` is available | no Perlin/wave terrain | Not needed for the MoE question (§5) |
| Capacity control | large PPO [768, 384, 192] | none | missing | Register a single-MLP [768, 384, 192] task. It is cheap and essential (§7). |
| Export | not discussed | JIT export pattern in `XTerraVpiesRunner` / `XTerraVelocityEstimatorRunner`; sim2sim and eval load a JIT that takes the flat actor vector | missing | `as_jit()` doing argmax routing, exported next to every checkpoint |

---

## 3. Biped vs quadruped (from the code, not assumptions)

| | Diablo (paper) | DHAV-Hy (ours) |
|---|---|---|
| Legs / wheels | 2 / 2 | 4 / 4 |
| Actions | 6, all position offsets | **16**, interleaved per leg: `[Pos_FL(hip, thigh, calf), Vel_FL(wheel), Pos_FR, Vel_FR, Pos_RL, Vel_RL, Pos_RR, Vel_RR]` |
| Wheel control | position (as stated) | **velocity** target, scale 5.0, clipped ±45 rad/s |
| Leg scales | σ not given | hip 0.125, thigh 0.25, calf 0.25 |
| Wheel radius | not given | 0.086 m, so ~3.87 m/s at 45 rad/s (~3.44 m/s loaded) |
| Policy rate | not given | 50 Hz (0.005 s × 4) |
| Commands in actor | 6 (incl. jump height, per-leg angle) | 3 twist + 3 pose (height, pitch, roll) |
| Contact ordering | L, R | FL, FR, RL, RR (`wheels_ground_contact` order) |
| Gait signal | none; a leg-lifting reward induces stepping | **None on this branch.** On `Arpit_RL` only: a CPG (Table I trot/walk/drive, E6 speed-scheduled and phase-locked), **training-only**: critic input `cpg_contact` and reward gate, never actor input |

**Consequences:**
- **Leg lifting does not carry over.** The paper's "leg lifting" (L/R hub-height
  difference) and "no moonwalk" (L/R fore-aft offset) are biped-specific. A
  quadruped analogue of "leg lifting" would reward lifting **independent of
  need**, which conflicts with efficient rolling. Do **not** add either.
  - Our stair stepping is already induced by flag-gated terms (`riser_lift`,
    `riser_push`, `pair_double_lift`, `terrain_rise`).
  - The CPG swing terms do the same above 3.4 m/s (E3+).
- **The CPG is training-only and stays that way.** It must not feed the gate:
  its phase-locked clock is built from simulator contact events.

---

## 4. Reward inventory (40 terms on E6; the 37 without `cpg_*` are this branch's `new_env_cfg`)

Per-step value = weight × term × dt (summed). Positive weight = reward,
negative = penalty. "Paper" = the overlapping Table 1 term.

| Term | Weight | Behaviour encouraged / penalised | Acts on | Paper overlap |
|---|---|---|---|---|
| track_lin_vel_x | 1 | exp tracking of vx, std scales with command (std_max 2.4) | base / all | Tracking lin vel (5.5) |
| track_lin_vel_x_lin | 0.3 | linear vx tracking | base | same |
| track_lin_vel_y / _y_lin | 1 / 1 | lateral tracking | base | same |
| track_avg_lin_vel_xy | 0.5 | tracking of averaged velocity | base | same |
| track_ang_vel_z / _z_lin | 1 / 1 | yaw-rate tracking | base | Tracking ang vel (5.5) |
| directional_progress | 1 | new displacement along the command, capped at 1.05·\|cmd\| | base | (none) |
| off_direction | −0.5 | motion off the commanded direction | base | (none) |
| heading_hold | −0.5 | heading drift on straight commands | base | (none) |
| lin_vel_z | −2 | vertical bounce | base | Lin vel z (−0.1) |
| ang_vel_xy | −0.05 | roll/pitch rates | base | Ang vel xy (−0.25) |
| flat_orientation | −2.5 | attitude vs commanded pitch/roll, terrain-relative | base | Orientation (−5.5) |
| base_height | −5 | height vs commanded, above terrain | base | Base height (−0.25) |
| joint_torques | −2e-5 | Σ τ² | all joints | Torques (−1e-5) |
| joint_torque_rate | −5e-8 | torque slew | all joints | (none) |
| action_rate / smoothness | −0.08 / −0.04 | leg action 1st/2nd difference | legs | Action rate (−0.008) |
| wheel_action_rate / _smoothness | −0.01 / −0.005 | same, for wheels | wheels | Action rate |
| joint_pos_limits | −1 | approaching soft limits | legs | Dof pos limits (−0.5) |
| joint_deviation_hip | −0.1 | hip abduction off nominal | hips | (none) |
| joint_pos_penalty | −0.5 | leg pose deviation (running vs standing) | legs | (none) |
| stand_still / no_command_motion | −0.5 / −0.005 | motion when commanded still | all | (none) |
| wheel_air_dwell | −1 | bounded airborne dwell per wheel (relaxed on risers / lateral / stall) | wheel contacts | No fly (+0.25), same intent |
| wheel_contact_cycles | −0.005 | touchdowns per second | wheel contacts | (none) |
| soft_landing | −0.002 | peak impact at first contact | wheel contacts | (none) |
| ground_reaction_force_moving | −2e-5 | GRF overload above reference | wheel contacts | (none) |
| wheel_slip | −0.05 | lateral wheel slip | wheels | (none) |
| energy_eff | +0.5 | bounded, tracking-gated cost-of-transport bonus | all | (none) |
| leg_terrain_contact | −1 | thigh/calf load-bearing on terrain | leg links | Collision (−180) |
| self_collision | −1 | self-contacts | links | Collision |
| riser_lift | +1 | swing of a flagged wheel at a riser | flagged legs | Leg lifting (+20), gated quadruped analogue |
| riser_push | −1 | pressing on a riser too long | wheels | (none) |
| pair_double_lift | −1 | both wheels of a pair airborne at a riser | wheel pairs | (none) |
| terrain_rise | +3 | rate at which the ground under the base rises (climbing) | base | (none) |
| cpg_swing_clearance (`Arpit_RL` only) | −20 (gated on vx > 3.4) | wheel too low in CPG swing | legs | Leg lifting, speed-gated analogue |
| cpg_swing_contact_force (`Arpit_RL` only) | −0.2 (gated on vx > 3.4) | wheel loaded in CPG swing | wheel contacts | (none) |
| cpg_stance_patch_slip (`Arpit_RL` only) | −0.1 | contact-point slip in CPG stance | wheels | (none) |

- **No paper reward is missing that applies to a quadruped.**
- **Not adopted:**
  - **Leg lifting (+20):** need-independent, biped-specific.
  - **No moonwalk (−2.5):** biped-specific.
- **Weights differ from the paper,** with our tracking scaled for 6 m/s. They
  are **not** to be copied; the paper's own MoE-vs-PPO comparison kept rewards fixed.
- **No reward conflicts with MoE as an architecture.** The mode-gated terms
  (riser flags, CPG speed gate) give a piecewise reward landscape that is, if
  anything, favourable to specialisation.
- **The open issue is not a reward conflict.** No reward yet produced leg
  propulsion: E5's sim2sim leg share of positive work was 0.00 at every speed.
  MoE does not add a propulsion incentive by itself (§6).

---

## 5. Curriculum assessment

1. **What does the paper's curriculum change?**
   - Terrain levels per robot: promote on more than half the length, otherwise demote, max level to a random level.
   - A two-phase **terrain-set** change with a warm start.
   - It has no speed curriculum and no reward schedule.
2. **What does ours already do?**
   - Per-column terrain levels, judged by tracking ratio, with the same max-level re-randomisation (mjlab `update_env_origins`).
   - A fleet speed cap up to 4.0 m/s (`new_env_cfg`; 6 m/s in four stages on `Arpit_RL`), judged on the flat column only by at-cap error and fall rate.
   - A probe lane commanded above the cap: 10% on this branch, 20% and forward-only on `Arpit_RL`.
   - Lateral, yaw, heading, pure-axis (15%) and standing lanes.
3. **What is already satisfied?** Terrain progression, the anti-forgetting
   reassignment, the obstacle and stair mix (stairs 5–12 cm vs the paper's
   14 cm), and mixed commands.
4. **Is an additional curriculum necessary? No, not for MoE.**
   - The paper's own ablation finds phasing *auxiliary* ("the mechanism of MoE itself plays a more dominant role").
   - Our missing Perlin/wave terrain is a terrain-generalisation question, independent of MoE.
5. **Could the paper's curriculum conflict with ours? Yes.**
   - A phase with no flat column would remove the speed exam's only terrain (`exam_terrains=("flat",)`) and freeze the speed cap.
   - Changing the terrain set mid-comparison would confound the MoE result.
6. **Smallest justified change: none.**
   - The capability that *is* thin is exposure above 3.44 m/s. On this branch, probe envs exceed 3.44 m/s only once the cap reaches ~2.9 m/s (cap + 0.5), and half of the forward probes are reverse commands. That affects every architecture equally, so it is not MoE-specific; it stays unchanged for the MoE comparison.
   - Expert sample starvation is a routing question. It should be detected by logging (routing frequency per speed band and per terrain column), not fixed in advance by a curriculum.

---

## 6. Expert specialisation for four legs

Candidate regimes, with evidence from this repo:

| Regime | Exists today? | Evidence |
|---|---|---|
| Wheel rolling (drive) | yes, dominant | E5 2300: tracks 2.0–3.0 m/s with leg share 0.00 |
| Stepping on stairs / obstacles | trained (stairs column, riser terms) | terrain curriculum columns |
| Turning / lateral / skid-steer | yes (lanes) | track_y / track_wz terms |
| Leg-assisted propulsion > 3.44 m/s | **not yet observed in any run** | E5 leg share 0.00 at 3.3 and 3.6; E6 pending |

**Recommendations:**
- **Use N = 2, as in the paper.** The paper's own split (rolling vs leg
  motion over obstacles) maps directly onto regimes that exist here, and N = 2 is the only count it validates.
- **Run N = 3 as an ablation, not the default.** A third expert for
  high-speed leg propulsion has nothing to specialise on until some policy
  produces that behaviour. With sparse top-1 routing it would be starved or
  absorbed. Experts are behaviours, never limbs.
- **MoE is an optimisation and forgetting tool, not a source of new behaviour.**
  The evidence it can give is training stability, and keeping rolling, turning
  and stepping while a new skill is learned. Whether legs propel above
  3.44 m/s is still decided by rewards and exposure (E6's CPG terms, the probe lane).

---

## 7. Proposed architecture (design preview; nothing implemented)

```
actor obs (360 = 6 x 60, term-major, deploy contract, unchanged)
  ├─> gate: MLP 360 -> 128 -> 64 -> N logits -> softmax g      (ELU: assumption)
  └─> experts E_1..E_N: MLP 360 -> 512 -> 256 -> 128 -> 16 (ELU, as today)
routing (train and deploy): i* = argmax g ; mean = E_{i*}(s)
gate gradient: option A (L_aux only, paper-literal) or B (straight-through, labelled)
distribution: existing GaussianDistribution, one shared 16-d std (unchanged)
critic: unchanged (414, new_env_cfg)
loss: stock PPO + c_moe * L_aux(Eq 8) on minibatch-mean g
export: JIT  flat 360 -> argmax -> selected expert mean (deterministic)
```

**Files** (following CLAUDE.md §4.2.2):
- `xterra_loco/mjlab/rl/moe.py`: `MoeActor(MLPModel)` with `as_jit`.
- `xterra_loco/mjlab/rl/moe_ppo.py`: `MoePPO(PPO)`, which adds L_aux and the logging.
- `xterra_loco/mjlab/rl/config.py`: `MoeActorCfg` and `MoePpoCfg`.
- `xterra_loco/mjlab/rl/runner.py`: `XTerraMoeRunner`, with JIT on save and a layout check.
- `config/dhav1w/moe_rl_cfg.py`: `Dhav1wMoeRunner` with the deploy-contract assert.
- `__init__.py`: task registration (M-tasks on `dhav1w_new_env_cfg`, unchanged).
- `tests/test_moe*.py`: unit tests.

**Unchanged** (and asserted by tests):
- `deploy.yaml`, actor observation terms and order, actions, scales, PD gains, `clip_actions`.
- The critic.
- Every existing task.

**Logging per update:**
- routing frequency per expert and mean g
- routing entropy
- L_aux
- the re-routed fraction (§1.2)
- per-expert action mean and norm
- a dead-expert flag (frequency below 1% over K updates)
- routing frequency by commanded-speed band and by terrain column

**Warm start.** Copying the single-actor MLP into every expert reproduces
the donor exactly whatever the routing (identical experts, same std), so it is
mathematically valid.
- **Catch:** identical experts start with no specialisation, and under option
  A the gate never learns from the task.
- **Paper protocol:** the paper trained from scratch. Use from-scratch for the
  paper comparison, and the warm start only as a labelled variant.

---

## 8. Revised experiment table

One environment config, `dhav1w_new_env_cfg` as is, is held fixed for all
rows. Same seeds, budget and evaluation.

| ID | Actor | Purpose |
|---|---|---|
| M0 | single MLP [512, 256, 128] (existing) | baseline |
| M0L | single MLP [768, 384, 192] | **capacity control** (paper's large PPO) |
| M1 | MoE N = 2, dense soft gating (C) | specialisation without sparsity |
| M2 | MoE N = 2, top-1, c_moe = 0 | sparse routing alone. Under option A the gate is frozen, which tests "partition vs learned routing". |
| M3 | M2 + L_aux (paper method, option A) | paper reproduction |
| M3b | M3 with straight-through gate (option B) | is the paper's gate-gradient gap a problem? |
| M4 | best of M1–M3b with N = 3 | is a third (high-speed) expert justified? |

- **Dropped:** the user's "E4 (MoE + CPG)" and "E5 (curriculum)". The CPG is not
  on this branch; MoE + CPG would be a later merge with `Arpit_RL` once E6's
  verdict is in. §5 found no curriculum change justified.
- **Primary evidence that MoE helps:** the following, vs **both** M0 and M0L:
  - a higher stable speed cap and at-cap tracking
  - no loss on low-speed rolling, turning, stairs, payload, friction and pushes
  - a stable training reward with no collapse like E5's
  - non-degenerate routing (no dead expert; routing correlates with speed band or terrain)

---

## 9. Decisions needed before Phase 2

1. **Gate-gradient option:** compute is not a constraint (remote GPU), so run
   both A (paper-literal, M3) and B (straight-through, M3b).
2. **Base environment:** settled. `dhav1w_new_env_cfg` on `Arpit_MoE` (the
   branch is based on `main`, which has no E6/E6c).
3. **c_moe:** the paper leaves it unspecified. Proposal: 0.01, logged. The
   paper's own Fig 3D shows very unequal usage in phase 1, so the true value
   must be small enough not to enforce balance.

---

## 10. Notes and caveats

- **No Slurm here.** The brief mentions a Slurm workflow, but this project
  trains over SSH on `vitallab2` in tmux; no Slurm scripts exist in the repo.
  Commands will follow that workflow.
- **The paper is incomplete on hyper-parameters** (Supplementary missing).
  Every value it does not give is marked as an assumption in §1, and must be
  recorded in `agent.yaml` as a config field.
- **No tests were run for this phase.** It changes no code.
