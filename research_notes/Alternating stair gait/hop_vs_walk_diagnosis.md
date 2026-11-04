# Hop vs. walk on risers: why RL quadrupeds lift both front legs together, and what fixed it

Scope: RL-trained quadrupeds (legged and wheeled-legged) that clear a curb or stair riser by lifting both front legs at once (pronk/bound-like hop, jerky) instead of stepping one leg at a time. Written for DHAV-Hy: 16 DoF (12 position joints + 4 velocity wheels), wheel radius 8.6 cm, blind, 50 Hz, fixed 360-d input (6-frame history, no clock can be added), single network, privileged critic allowed, PPO in MuJoCo (mjlab / rsl_rl). Main score is top speed on a 100 m dash, so every gait term below must be zero or harmless while rolling on flat ground.

Evidence labels used throughout: **[paper]** peer-reviewed or arXiv paper, **[code]** verified source file, **[forum]** GitHub issue/discussion or project README, **[inference]** my reasoning from the evidence, not something a source states. arXiv ids marked (verified) were confirmed by fetching the abstract/HTML; anything else is marked (unverified).

---

## Takeaways

1. **"Both front legs together" is not reported by name anywhere I could find.** No paper, legged_gym issue, or IsaacLab discussion describes "front pair hops up the riser" as a named failure. What exists is strong indirect evidence that *simultaneous lifts are the default attractor of symmetric reward sets on discrete terrain*: pronking is what people get in IsaacLab without a stepping term [forum, IsaacLab #1977]; simultaneous lifting "provides maximum ground clearance" and emerged as the optimum of a multi-term reward [paper, Advanced Robotics 2025]; a trot-to-pronk transition emerges on its own to avoid non-viable states at gaps [paper, Nat. Commun. 2024]; the CTBC ablation without its contact trigger "merely executes repetitive lifting motions" [paper, arXiv 2509.02986].
2. **Nothing in the standard legged_gym/IsaacLab reward set distinguishes alternating from simultaneous lifts.** `feet_air_time` is a per-foot sum credited at touchdown, so two feet that lift and land together earn exactly what two alternating feet earn. `lin_vel_z`, `action_rate`, `dof_acc`, torque and contact-force penalties are all per-step and symmetric: one combined event is never dearer than two sequential ones, and is usually cheaper because it is over sooner [inference from the formulas; see Causes 1].
3. **The one minimal term with a track record is a diagonal-sync / same-side-async contact-timing reward** (IsaacLab Spot `GaitReward`, weight 10 vs. 5 for velocity tracking in that config) [code]. It needs no clock. As shipped it is gated on `cmd > 0`, i.e. it is active whenever the robot moves, which would fight rolling on the dash. The DHAV version must be gated on "at least one foot in swing" (or on the stair-terrain flag inside the reward, which is allowed because rewards may use privileged info), so it is identically zero while all four wheels roll.
4. **History length is not the blocker.** The only blind stair-climbing paper covering both quadrupeds and wheeled-legged robots used *no* proprioceptive history at all (last action only, 27-d observation) and still climbed one leg at a time [paper, arXiv 2402.06143]; the Go2-W long-range policy used one past step [paper, arXiv 2606.21387]. The biped result that memory matters (Siekmann, RSS 2021) is about *detecting* a stair from a feedforward policy, not sequencing two swings. Six frames (0.12 s) is comparable to CTBC's 3-frame contact buffer and to the 5-step (0.1 s) contact-force window in 2402.06143. Sequencing two swings is a *trigger* problem (what starts leg 1, what starts leg 2), not a memory problem; the leg that has already stepped is visible in the current joint positions.
5. **For a wheeled robot the hop is additionally a curriculum artefact.** With r = 8.6 cm, legged_gym's default stair curriculum (`step_height = 0.05 + 0.18*difficulty`) spends its first levels on risers the wheels can roll over, so the policy reaches high command speeds before it ever needs to step; when stepping first becomes necessary the quickest thing that satisfies a velocity-tracking reward is a hop [inference, supported by Lee et al. 2024: the robot drives when height deviations are comparable to the wheel radius and only steps when it must]. Start the stair column at a riser that cannot be rolled (>= 8-10 cm), keep single-step "curb" rows before flights (as 2402.06143 does), and lower or soften the speed command on stair terrain.
6. **Symmetry must be broken somewhere.** Both front wheels pressed against a riser is a symmetric state; CTBC resolves it with an explicit rule (lift the foot with the larger horizontal contact force) [paper]; 2402.06143 spawns with heading jitter of +/-0.1 rad [paper]. With a symmetric spawn, symmetric morphology and symmetric reward, a symmetric hop is the fixed point [inference].
7. **Jerkiness has its own known cause**: without actuation-delay randomization, policies in 2402.06143 showed high-frequency joint oscillation (joint velocity peaks 15 rad/s vs. <1.5 rad/s with a 20 ms delay simulated 50% of the time) [paper]. A second-order action penalty (`action_curvature`, -0.1 to -0.5 in the Go2-W work) is the other practitioner lever [paper].
8. **Motion priors are a heavier but compatible option**: AMP needs mocap/reference clips but *no clock* in the policy input [paper, arXiv 2203.15103]; a clock-conditioned teacher distilled into a clock-free student has precedent (humanoid, arXiv 2601.06286) and would respect the fixed 360-d input. DTC needs a planner at run time and is not blind-compatible.

---

## Causes (with evidence)

### 1. Reward structure

**1a. `feet_air_time` cannot tell a hop from a step.** The legged_gym term is `sum_i (air_time_i - 0.5) * first_contact_i`, multiplied by `(|cmd_xy| > 0.1)` [code, legged_gym `legged_robot.py`; default weight 1.0 in `legged_robot_config.py`]. Two feet lifting and landing together credit the same total as two feet alternating. Practitioner reports confirm the term does not shape the gait by itself: "Whenever I train with the feet air time reward the policy doesn't learn to take a step at all"; without it, "a pronking-like gait" that even transferred sim-to-real [forum, IsaacLab discussion #1977, Go2, Feb 2025; no resolution posted]. A Genesis Go2 project reports the air-time reward "stayed near 0" [forum, go2-running README].

**1b. Simultaneous lifting is the clearance-maximising solution of a symmetric reward.** "The simultaneous lifting of all legs provides maximum ground clearance, which is theoretically advantageous for navigating more challenging terrain. The one-after-three gait pattern appears to have emerged as an optimal solution for simultaneously satisfying multiple components of the reward function" [paper, *Deep RL of quadrupedal gaits without motion references: emergence of pace and other locomotion patterns*, Advanced Robotics 2025, doi 10.1080/01691864.2025.2587837; abstract-level, full text not read].

**1c. Pronk emerges on discrete terrain to stay viable.** On gap terrain "the trot-pronk transition emerges to prevent the robot from falling into gaps"; conversely, *imposing* walk/trot/bound phase couplings cut success to 48% / 13% / 25% [paper, Shafiee, Bellegarda, Ijspeert, Nat. Commun. 2024, doi 10.1038/s41467-024-47443-w]. Two lessons: the hop is a genuine local optimum on step-like terrain, and a *hard* trot constraint can hurt; prefer a soft alternation term.

**1d. Per-step smoothness/energy penalties price one big event below two small ones.** [inference] With `action_rate = -0.01 * ||a_t - a_{t-1}||^2` (legged_gym default), `dof_acc`, torque and `lin_vel_z = -2.0` all summed per step, a simultaneous two-leg lift is penalised for roughly one swing duration while an alternating sequence is penalised for two swing durations plus the inter-swing transition. The Go2-W work adds `action_curvature` (second difference) at -0.1 / -0.5 and `lin_vel_z` at -2.0 [paper, arXiv 2606.21387]; neither distinguishes the two strategies, both make the longer alternating sequence more expensive. No source states this explicitly; the CTBC ablation is the closest evidence that without a term that *gates* leg lifts the optimiser produces "repetitive lifting motions" with "high energy use" [paper, arXiv 2509.02986].

**1e. Velocity-tracking formulation itself favours the hop.** "Pure velocity-based controllers could not produce the observed stair behavior because the robot is constrained to track a specific velocity"; a goal-position formulation lets the robot "accelerate, decelerate, and adjust its path around a step", and the resulting Ascento policy "lifted one leg at a time" on a 15 cm step [paper, arXiv 2402.06143, ICRA 2024]. Siekmann et al. found "an optimal approach speed for climbing stairs and a separate optimal descent speed" for a blind biped [paper, arXiv 2105.08328, RSS 2021]. [inference] On a dash-oriented velocity reward, a sequential two-swing climb costs more tracking reward than one fast hop; the fix is not to drop velocity tracking but to make it tolerant on stair terrain (lower command range there, or reward `min(v, v_cmd)` style saturation so a slow-down is not punished).

**1f. No term that rewards *alternation* exists in the default set.** Every published fix adds one: a diagonal-sync/same-side-async timing reward [code, IsaacLab Spot], a contact-pattern penalty against a desired schedule [paper, SayTap arXiv 2306.07580: r3 = -(1/4) sum_i |c_i - c_hat_i|, weight -1], a scheduled diagonal gait reward [paper, MPC-Injection arXiv 2606.26392 (unverified id): phi = (t/0.52) mod 1, delta_FR = delta_RL = 0, delta_FL = delta_RR = 0.5], a reward machine over contact states [paper, arXiv 2107.10969, RMLL], or contact-triggered per-leg lift rewards [paper, CTBC].

### 2. Observation / history

- **Biped evidence that memory matters for stairs:** feedforward policies trained on stairs "performed poorly", LSTM (2x128) policies succeeded; failure rate rose on slatted (open-riser) stairs because the strategy relies on "a solid stair face" [paper, Siekmann et al., arXiv 2105.08328].
- **Quadruped/wheeled evidence that it does not need to be long:** 2402.06143 actor observation is 27-d with *no* history beyond the last action (angular velocity, projected gravity, goal direction, heading error, height command, terrain boolean, joint pos/vel, last action); the critic gets a 5-step (~0.1 s) filtered contact-force window and a 187-point height grid [paper]. Go2-W rough-terrain policy: 57-d base obs including 16 previous actions, plus one past step (114 inputs); flat policy: two EMA filters (tau = 0.029 s, 0.144 s) instead of raw history [paper, arXiv 2606.21387]. CTBC: no history stated; contact is declared "stable" only if horizontal foot force > tau (e.g. 30 N) in the three latest frames [paper].
- **Longer windows in the literature are for terrain/dynamics estimation, not swing sequencing:** 24-step LSTM student history and a 50-step RMA CNN window [paper, MDPI Symmetry 2025, skeleton-driven RL]; RMA uses 50 steps.
- [inference] With 6 frames at 50 Hz the policy can see a wheel decelerating against a riser (CTBC needs 3 consecutive frames), and it can see which leg has already stepped from the *current* joint configuration. What it cannot do is hold a clock across a 0.3-0.6 s swing; that is why a clock-free alternation reward (which depends on realised contact timing, not on the policy remembering a phase) is the right lever here.

### 3. Terrain / curriculum

- legged_gym stairs: `step_height = 0.05 + 0.18 * difficulty`, `step_width = 0.31` fixed, `platform_size = 3.0`; discrete obstacles `0.05 + 0.2 * difficulty`, rectangles 1-2 m [code, `legged_gym/utils/terrain.py`]. Difficulty = row index / num_rows.
- 2402.06143 stair column: first 6 of 12 rows are a *single* step of increasing height (curb), rows 7-12 are five-step flights; spawn 0.3-1 m before the step, heading within +/-0.1 rad of the stair normal, goal at the top; promotion within 20 cm of goal, demotion beyond 50 cm; riser heights and tread depths "vary by robot" (not given) [paper].
- Lee et al. 2024 (wheeled ANYmal): on stairs and steep hills "the robot trots like a point-foot quadruped"; on bumpy terrain "where height deviations are comparable to the wheel radius, it drives and uses its legs as active suspension"; stepping on slopes emerged only at friction 0.7 and commands above 0.5 m/s; command range x in [-2.5, 2.5] m/s [paper, arXiv 2405.01792 / Sci. Robot. 9, eadi9641].
- [inference for DHAV] With r = 8.6 cm, legged_gym levels 0-1 (5-7 cm) are rollable. If the stair column starts there, the robot earns promotions by rolling and meets its first un-rollable riser at a level where the sampled commands are already fast. Tread 0.31 m vs. a wheelbase likely larger than that means front and hind pairs are on different risers at the same time, so a front-pair hop also leaves the hind pair in a symmetric state at the next riser. Treat riser >= ~8 cm as level 0 and randomise tread depth so no single wheelbase/tread ratio is learned.

### 4. Exploration / entropy

- "Through pure exploration ... the bounding gait emerged as the robot's gait. To learn different gaits like trotting, pronking, etc., will require reward shaping" [report, Tankasala, UT Austin course report 2020; non-peer-reviewed].
- Static heuristic rewards "can be sufficient for learning a single dominant gait" and "may fail to induce distinct gait regimes" [paper, arXiv 2607.00442 (unverified id)].
- CTBC: removing the feedforward instruction trajectory lowers the ceiling (20 cm success 86% -> 58%), attributed to "lack of exploration guidance" [paper]. The trajectory is `a_ff(t) = A (1 - cos(2 pi t / T))`, T = 0.6 s, hip:knee = 1:2, annealed `k_ff(n) = max(0, k0 - n k0 / N_ann)` so it is gone at deployment.
- No source quantifies the effect of PPO action-noise std or entropy on which gait locks in. [inference] Once a hop clears the riser the tracking gradient keeps rewarding it; a sequenced two-swing climb is a two-step plan that a single random perturbation rarely discovers, so the first working strategy sticks unless a reward term pays for alternation.

### 5. Morphology (wheeled legs)

- Rolling defers stepping: Lee et al. drive whenever deviations are within roughly a wheel radius [paper]; the Go2-W rough-terrain policy "primarily uses the wheels", climbed a single 24 cm step and a 13 cm staircase, and foot-lifting was encouraged only "indirectly" through terrain and reward adjustments [paper, arXiv 2606.21387].
- Symmetric both-wheels-against-riser state: CTBC's rule set lifts "the only stably-contacting foot" if one wheel is loaded, and if both are stable "the foot with the larger contact force lifts first"; a stated limitation is "a persistent bias where the policy favors leading with the front legs" [paper]. In 2402.06143 "a purely one-leg-at-a-time strategy failed on hardware due to the sim-to-real actuation gap for aggressive motions" and the wheel "can slip during kick-back and momentarily lose contact with the step edge"; high sim friction let wheeled robots exploit grip that failed on hardware [paper].
- Wheel feed-forward as the lifted foot swings: CTBC adds a "wheel zero velocity" style reward (0.5) and a "same-foot x-position" penalty (-2.0) so the lifted wheel does not spin and the stance wheel does not run ahead [paper, Table II].

---

## Fixes that worked

Ordered from lightest to heaviest. Weights are the sources'; they are for other robots and reward scales, so treat them as ratios to the velocity-tracking weight.

### F1. Diagonal-sync / same-side-async contact-timing reward (clock-free)  [code, IsaacLab v1.4.0 `config/spot/mdp/rewards.py`]

```
for each synced pair (i,j):   sync  = exp(-( clip((air_i - air_j)^2, max_err^2) + clip((contact_i - contact_j)^2, max_err^2) ) / std)
for each cross pair  (i,k):   async = exp(-( clip((air_i - contact_k)^2, max_err^2) + clip((contact_i - air_k)^2, max_err^2) ) / std)
reward = sync_0 * sync_1 * async_0 * async_1 * async_2 * async_3
reward = where(cmd > 0 or |v_xy| > velocity_threshold, reward, 0)
```
`air_i`, `contact_i` are the running current air time / contact time of foot i from the contact sensor; synced pairs are the diagonals (FL,HR) and (FR,HL). Weights in the Spot flat config, **from memory, unverified** (file moved on `main`; the v1.4.0 tag still has `flat_env_cfg.py`): gait 10.0 with std 0.1, max_err 0.2, velocity_threshold 0.5; air_time 5.0 with mode_time 0.3; foot_clearance 0.5 with target 0.1 m, std 0.05; action_smoothness -1.0; air_time_variance -1.0; base_linear_velocity 5.0; base_angular_velocity 5.0.
Why it kills the front-pair hop: a front-pair hop makes FL and FR share air time while each diagonal partner is in contact, so the async terms (FL vs HL contact, FR vs HR contact) are at their maximum error and the product collapses. Why it is still soft: errors are clipped at max_err, so a bad stride costs at most a bounded factor; Nat. Commun. 2024 shows a *hard* trot coupling hurts on gaps, this one does not forbid momentary deviation.
**Already in this repo:** `xterra_loco/mjlab/tasks/velocity/mdp/go2_parity_rewards.py` line 1443, `class GaitReward` ("verbatim port of the IsaacLab ManagerTermBase"), same `_sync`/`_async` math, diagonals hard-coded as FL+RR = (0,3) and FR+RL = (1,2) in `feet_ground_contact` order, gated on `|cmd| > command_threshold or |v_xy| > velocity_threshold`. Only the gate needs changing for DHAV.
**DHAV adaptation:** replace the `cmd > 0` gate with `any_foot_in_air` (sum of air flags >= 1) so the term is exactly zero while rolling; the four-wheel-rolling state has air_i = 0 for all i, so without the gate the product would be 1 (a constant bonus for rolling, harmless but wasteful) and with a legged-style `cmd > 0` gate it would stay 1 as well; the gate matters only to keep the term from influencing the flat-ground gradient at all.

### F2. Explicit "simultaneous-pair swing" penalty  [inference, no published weight]

`p_pair = 1[FL_air and FR_air] + 1[HL_air and HR_air]` (optionally also both-left, both-right). Zero whenever all wheels roll, so it cannot touch the dash. This is the direct negation of the failure; it is the term the standard set is missing (Cause 1f). Start at the scale of `feet_air_time` and raise until the hop disappears in the contact-timing plots; it is a penalty on realised contact, so it does not need a clock.

### F3. Contact-triggered per-leg lift reward (CTBC)  [paper, arXiv 2509.02986 (verified; wheeled *biped* Tron1 and Cowarobot R0, not a quadruped)]

Leg-lifting terms (feet air time 2.0, feet contact number 2.0, feet clearance 2.0) are conditioned to fire only after a wheel-obstacle contact is detected (horizontal force > tau for 3 frames). Trigger selects one leg: the stably loaded one, or the one with the larger force if both are loaded; the contralateral leg follows, giving "coordinated alternating ascent". Other terms: nominal foot position 1.0, wheel zero velocity 0.5, same-foot x-position -2.0, feet distance -10, base height -20, orientation -12, collision -50, feet contact forces -5, action rate -0.01, action smoothness -0.005, torques -1e-5. Ablation success at 8..22 cm risers: full 100/100/100/98/96/86/70; no feedforward 96/96/96/92/80/58/38; no contact trigger 62/60/56/46/18/2/0; neither 46/34/28/8/4/0/0. Hardware: Tron1 climbs continuous 20 cm open-gap stairs; R0 (65 kg, 11 cm solid tyres) 5 and 7.5 cm steps without fine-tuning.
**DHAV adaptation:** the trigger uses privileged contact force, which is fine inside a reward (and inside the critic). Reward air time of *exactly one* front foot while the other front wheel carries horizontal riser force; give zero when both front feet are in the air. The feedforward instruction trajectory needs no extra input (it is added to the action and annealed to zero), so it is also compatible with the fixed 360-d input.

### F4. Make the speed objective tolerant on steps  [paper, arXiv 2402.06143]

Position-based task (reach a goal in the last 2 s of a 6 s episode, weight 10; movement bias 1.0; stall penalty when speed < 0.1 m/s and > 0.5 m from goal; face-goal -0.1*heading error) let Go1, Cassie, Ascento and ANYmal-on-wheels pick their own gait and speed on stairs; Ascento climbed 15 cm one leg at a time. **DHAV adaptation:** keep velocity tracking for the dash, but on stair terrain sample a lower command range or reward saturated progress so a two-swing sequence is not punished relative to a hop; the paper's own argument is that the constraint on speed is what prevents the stepping behaviour.

### F5. Curriculum geometry  [paper 2402.06143, code legged_gym]

Single-step "curb" rows (6 of 12) before five-step flights; spawn 0.3-1 m before the step with heading +/-0.1 rad; promotion/demotion by distance to goal. legged_gym default riser 5 cm + 18 cm*difficulty, tread 0.31 m. **DHAV:** start risers at >= wheel radius (8-10 cm) so stepping is required from level 0, randomise tread depth around and beyond the wheelbase, randomise lateral offset and heading to break the symmetric both-wheels-on-riser state.

### F6. Smoothness without rewarding fewer events

- Actuation delay randomisation (previous state reused with p = 0.5, ~20 ms) cut joint-velocity peaks from 15 rad/s to < 1.5 rad/s [paper, 2402.06143].
- Second-order action penalty `action_curvature` -0.1 (rough) / -0.5 (flat) alongside `action_rate` -0.01 / -0.015, `dof_acc` -2.5e-7 / -5e-7, `lin_vel_z` -2.0, `leg_effort_std` -0.01 / -0.03 (penalises uneven torque across legs) [paper, Go2-W arXiv 2606.21387].
- legged_gym defaults for reference: `lin_vel_z` -2.0, `feet_air_time` 1.0, `action_rate` -0.01, `tracking_sigma` 0.25 [code]. Practitioner notes: raising `lin_vel_z` from -1.0 to -2.0 "to prevent excessive bouncing" [forum, go2-running]; `lin_vel_z_l2` "to prevent jumping" and `feet_air_time` with 0.5 s threshold "preventing crawling" [forum, DX1 project]. These suppress the *vertical* part of the hop but do not by themselves produce alternation.

### F7. Gait-schedule rewards that need a clock (not directly usable, listed for completeness)

Walk These Ways: per-foot phase references from offsets (trot [0.5,0,0], pronk [0,0,0], bound [0,0.5,0], pace [0,0,0.5]), contact-schedule tracking rewards, gait parameters in the observation; stair traversal shown [paper, arXiv 2212.03238]. SayTap contact-pattern penalty [paper, 2306.07580]. MPC-Injection scheduled diagonal gait [paper, 2606.26392, unverified]. RMLL reward machines over contact states, gaits trot/bound/pace/walk/three_one/half_bound [paper, 2107.10969; the RM state is appended to the observation, so it also adds an input]. AllGaits CPG phase matrices [paper, 2411.04787]. Use only via a clock-conditioned *teacher* (see Motion-prior options).

### Checklist for DHAV (ordered)

1. Log per-foot contact timing on stair terrain; confirm the symptom is FL/FR air intervals overlapping > ~80%.
2. Add F2 (simultaneous-pair swing penalty) gated to zero when no foot is in the air; confirm dash reward unchanged on flat.
3. Add F1 (diagonal-sync/async) gated on `any_foot_in_air`; weight ~2x `feet_air_time`, raise toward the Spot ratio (2x tracking) only if F2 alone leaves a bound.
4. Start the stair column at >= 8-10 cm risers; keep curb rows before flights; randomise tread, heading (+/-0.1 rad), lateral offset.
5. Lower / saturate the speed command on stair terrain (F4 logic).
6. Add F3-style trigger: air-time credit only for the single front foot whose partner wheel carries riser force.
7. Add delay randomisation and `action_curvature`; check joint-velocity peaks.
8. Only if the above fails: clock-conditioned teacher -> clock-free student (below).

---

## History length

- Needed for *detection* on a feedforward biped: yes (Siekmann, RSS 2021, FF fails vs. LSTM succeeds) [paper].
- Needed for blind quadruped / wheeled stair climbing: not in practice. 27-d observation with last action only, plus a privileged critic (base velocity, height, 187-point height grid, 5-step contact-force filter, friction) [paper, 2402.06143]; one past step on Go2-W [paper, 2606.21387]; AMP policies use joint angles/velocities, orientation and previous actions only [paper, 2203.15103].
- Longer windows (24-step LSTM, 50-step CNN) are used when the student must *estimate* terrain or dynamics latents [paper, MDPI Symmetry 2025], not for gait sequencing.
- [inference] 6 frames at 50 Hz (0.12 s) exceeds the 3-frame contact buffer CTBC uses to declare a stable riser contact and matches the 0.1 s contact-force window 2402.06143 gives its critic. The information "leg A already stepped, leg B next" is in the current joint configuration (asymmetric leg heights), so no memory is required; the information "riser ahead" is in the wheel-speed and hip-torque transient, which 0.12 s captures. The missing piece is a reward that pays for alternation, not more frames. Note that with no contact sensor in the input, the *critic* should get the contact forces (privileged) so the value function can resolve the per-leg event the actor can only infer.

---

## Wheeled-legged evidence

| System | Stair strategy | What produced it | Source |
|---|---|---|---|
| ANYmal on wheels (Lee et al. 2024) | "trots like a point-foot quadruped" on stairs; drives on bumps within a wheel radius; asymmetric creep+drive on large discrete obstacles | CoT- and torque-minimising rewards, no CPG or predefined gait; GRU student with noisy IMU, joints, circular height scan around wheels; 16-d action (12 joints + 4 wheel velocities) at 50 Hz; stepping on slopes appeared only above 0.5 m/s at friction 0.7 | [paper] arXiv 2405.01792 (verified), Sci. Robot. 9, eadi9641 |
| Ascento / ANYmal-on-wheels / Go1 / Cassie (Vijayan et al.? authorship not checked, ICRA 2024) | one leg at a time on a 15 cm step (Ascento hardware); quadruped and biped modes in sim | position-based goal task, terrain-mode boolean, feet-air-time reward, joint-acceleration penalty, curb rows then flights, asymmetric critic | [paper] arXiv 2402.06143 (verified) |
| Go2-W (Tsukuba Challenge 2025) | rough policy "primarily uses the wheels"; single 24 cm step and 13 cm staircase climbed; flat policy combines "periodic foot-lifting" with rolling and cannot climb the 13 cm staircase | foot-lifting encouraged "indirectly" via terrain and rewards; `leg_effort_std` to spread load; no explicit gait term; 1 past step | [paper] arXiv 2606.21387 (verified) |
| Tron1 / Cowarobot R0 (wheeled bipeds, CTBC) | contact-triggered one-leg lift then contralateral leg; 20 cm continuous stairs | horizontal-contact-force trigger, stability-first leg selection, annealed cosine feedforward lift, per-leg air-time/contact/clearance rewards gated on contact; wheel-zero-velocity reward | [paper] arXiv 2509.02986 (verified) |
| Diablo | no RL stair-climbing source found in this search | - | unverified |

Common thread: every successful wheeled stair climber steps alternately, and in every case *something other than the default reward set* produced it: a free-speed task, an explicit contact-triggered gate, or a cost-of-transport objective on a robot whose stairs were too tall to roll.

---

## Motion-prior options

| Method | What it needs | Input requirement on the policy | Blind / fixed-input compatible? | Source |
|---|---|---|---|---|
| AMP (Escontrela et al., IROS 2022) | motion-capture or retargeted reference clips; discriminator on state transitions replaces style terms | joint angles/velocities, orientation, previous actions; no clock | yes; reference clips of a trotting/stepping quadruped would be needed (A1 mocap exists; wheeled-leg clips do not) | [paper] arXiv 2203.15103 (verified); code `Alescontrela/AMP_for_hardware` |
| WASABI (Li et al., CoRL 2022) | "rough and partial" demonstrations (hand-held robot), Wasserstein adversarial reward | no clock stated | yes in principle; demonstration quality is the issue | [paper] arXiv 2206.11693 (verified) |
| Opt-Mimic (Fuchioka et al., ICRA 2023) | trajectory-optimised (SRB model) references, tracked by imitation RL; trot, front hop, backflip on Solo 8 | tracking a reference normally requires a phase/time variable in the observation (not verified for this paper) | probably not without an input change | [paper] arXiv 2210.01247 (verified) |
| DTC (Jenelten et al., Sci. Robot. 2024) | model-based planner (TAMOLS) producing footholds at run time, policy tracks them | planner outputs in the observation | no (needs perception and a planner) | [paper] arXiv 2309.15462 (verified) |
| Instruction learning (Shi et al.?) / CTBC feedforward | hand-designed feedforward joint trajectory added to actions, annealed to zero | none | yes | [paper] arXiv 2309.09167 (id seen in CTBC references, unverified content) |
| MPC-Injection | MPC rollouts injected into off-policy RL plus a scheduled diagonal gait reward | clock for the gait reward | no as-is | [paper] arXiv 2606.26392 (unverified) |
| Clock-conditioned teacher -> clock-free student | phase-dependent reward/inputs for the teacher only, DAgger distillation, then RL fine-tuning with deployable observations | student: proprioception only | yes; demonstrated on a humanoid ("Walk the PLANC", arXiv 2601.06286, unverified id); a quadruped variant with clock/contact-phase/gait-phase inputs that differ between teacher and student reports stair gains of 13.65% and 6.6% over plain teacher-student (arXiv 2504.10390, unverified) | [paper] |

Practical reading for DHAV: AMP is the only motion-prior route that is both clock-free and documented on quadruped hardware, but it needs stepping reference data for a wheeled-leg morphology that does not exist; a clock-conditioned teacher distilled into the 360-d student is the cheaper heavy option and reuses the existing network. Both are second-tier after F1-F6.

---

## Sources

Papers (arXiv ids verified by fetch unless marked):
- CTBC: Contact-Triggered Blind Climbing for Wheeled Bipedal Robots with Instruction Learning and RL. arXiv 2509.02986 (verified; wheeled biped, Tron1 / Cowarobot R0). https://arxiv.org/html/2509.02986
- Reinforcement Learning for Blind Stair Climbing with Legged and Wheeled-Legged Robots. ICRA 2024. arXiv 2402.06143 (verified). https://arxiv.org/html/2402.06143
- Lee, Bjelonic, Reske, Wellhausen, Miki, Hutter. Learning robust autonomous navigation and locomotion for wheeled-legged robots. Sci. Robot. 9, eadi9641 (2024); arXiv 2405.01792 (verified). https://arxiv.org/html/2405.01792
- Long-Distance Real-World Navigation of the Legged-Wheeled Robot Go2-W Using Deep RL. arXiv 2606.21387 (verified). https://arxiv.org/html/2606.21387v1
- Siekmann et al. Blind Bipedal Stair Traversal via Sim-to-Real RL. RSS 2021; arXiv 2105.08328 (verified via search listing).
- Agarwal et al. Legged Locomotion in Challenging Terrains using Egocentric Vision. CoRL 2022, PMLR v205.
- Shafiee, Bellegarda, Ijspeert. Viability leads to the emergence of gait transitions in learning agile quadrupedal locomotion on challenging terrains. Nat. Commun. 2024, doi 10.1038/s41467-024-47443-w.
- Deep RL of quadrupedal gaits without motion references: emergence of pace and other locomotion patterns. Advanced Robotics 2025, doi 10.1080/01691864.2025.2587837 (abstract only).
- Margolis, Agrawal. Walk These Ways. CoRL 2022; arXiv 2212.03238 (verified).
- Learning Quadruped Locomotion Policies using Logical Rules / Reward Machines (RMLL). arXiv 2107.10969 (verified); code bu-air-lab/RMLL.
- SayTap: Language to Quadrupedal Locomotion. arXiv 2306.07580 (id from search, unverified content).
- MPC-Injection: Biasing Off-Policy Locomotion RL Toward Controller-Induced Behavior Basins. arXiv 2606.26392 (unverified).
- Learning Gait-Aware Quadruped Locomotion with Temporal Logic Specifications. arXiv 2607.00442 (unverified).
- AllGaits: Learning All Quadruped Gaits and Transitions. arXiv 2411.04787 (unverified).
- Bridge the Gap: Enhancing Quadruped Locomotion with Vertical Ground Perturbations. arXiv 2510.13488 (unverified; reports trot arises naturally with default rewards and that pronk never showed an airborne phase).
- Isaac Sim-to-Real: RL based Locomotion for Quadrupeds (Dowdy, Chagas Vaz). arXiv 2607.18135; search snippet mentions a gait term "rewarding synchronous and asynchronous foot contact" with large clearance/air-time weights; PDF not parseable, details unverified.
- Escontrela et al. Adversarial Motion Priors Make Good Substitutes for Complex Reward Functions. IROS 2022; arXiv 2203.15103 (verified).
- Li et al. Learning Agile Skills via Adversarial Imitation of Rough Partial Demonstrations (WASABI). CoRL 2022; arXiv 2206.11693 (verified).
- Fuchioka, Xie, van de Panne. OPT-Mimic. ICRA 2023; arXiv 2210.01247 (verified).
- Jenelten, He, Farshidian, Hutter. DTC: Deep Tracking Control. Sci. Robot. 9, eadh5401 (2024); arXiv 2309.15462 (verified).
- From Knowing to Doing: Learning Diverse Motor Skills through Instruction Learning. arXiv 2309.09167 (unverified).
- Walk the PLANC: Physics-Guided RL for Agile Humanoid Locomotion on Constrained Footholds. arXiv 2601.06286 (unverified).
- Enhancing Robot Locomotion over Challenging Terrain. arXiv 2504.10390 (unverified).
- Skeleton Information-Driven RL Framework for Robust and Natural Motion of Quadruped Robots. MDPI Symmetry 17(11):1787, 2025.
- Terrain-Height-Blind Quadrupedal Locomotion Through Privileged Teacher-Student Learning and a Shared Gait-Structured CPG. MDPI Biomimetics 11(9):677.
- RL for Quadrupedal Locomotion survey. arXiv 2410.10438 (unverified).

Code (verified by fetch):
- leggedrobotics/legged_gym `legged_gym/utils/terrain.py` (stair and obstacle formulas) and `envs/base/legged_robot_config.py` (default scales: lin_vel_z -2.0, feet_air_time 1.0, action_rate -0.01, tracking_sigma 0.25).
- isaac-sim/IsaacLab v1.4.0 `source/extensions/omni.isaac.lab_tasks/omni/isaac/lab_tasks/manager_based/locomotion/velocity/config/spot/mdp/rewards.py` (`GaitReward`, `air_time_reward`, `foot_clearance_reward`, `action_smoothness_penalty`). The Spot weights quoted above are from memory of `config/spot/flat_env_cfg.py` and are unverified.

Forum / practitioner (not peer-reviewed):
- isaac-sim/IsaacLab discussion #1977 "How to tune feet_air_time weight for reward" (pronking without air-time term; no fix posted as of Nov 2025). https://github.com/isaac-sim/IsaacLab/discussions/1977
- isaac-sim/IsaacLab discussion #4169 (stairs with randomised step heights).
- wilsonchenghy/DX1_Quadruped_Robot_Reinforcement_Learning README (lin_vel_z_l2 against jumping, feet_air_time 0.5 s threshold against crawling).
- MSakai-1/go2-running README (lin_vel_z -1.0 -> -2.0 against bouncing; feet_air_time near zero).
- Tankasala, "Learning optimal control policies for quadruped locomotion", UT Austin CS391R course report, 2020 (bounding emerges from pure exploration).
- awesomericky/multiple-gait-controller-for-quadruped-robot issue #1 (poorly tuned weights or action-exploration terms collapse to a single gait).

Searched but not found: a legged_gym issue or paper naming "both front legs lift together on stairs" as a failure mode; a Diablo RL stair-climbing source; any paper quantifying PPO noise std vs. emergent gait.
