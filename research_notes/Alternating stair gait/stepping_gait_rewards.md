# Alternating stepping gait on stairs: reward terms and training tricks (literature notes)

Scope: RL locomotion papers / public reward configs that produce one-leg-at-a-time stepping on stairs and curbs, with emphasis on wheeled-legged robots. Constraint we care about: no clock/phase in the policy input (fixed 360-d input), so clock-based methods are background only; reward-only, terrain-only and training-time-only tricks are preferred. Target platform: DHAV-Hy (16 DoF, blind, 50 Hz, 12 leg joints + 4 velocity wheels), PPO in MuJoCo, privileged critic allowed, main score = 100 m dash top speed.

Verification legend: [V] = read from the paper/code in this pass; [M] = from memory of a well-known paper/repo, exact numbers not re-verified here; [U] = unverified / not found.

---

## Takeaways

1. Nothing in the standard legged_gym / Isaac Lab reward set asks the two front legs to alternate. `feet_air_time` (Rudin et al. 2022), `foot_clearance`, `lin_vel_z`, `ang_vel_xy`, `joint_pos` deviation, `action_rate`, `smoothness`, and the user's `wheel_air_dwell` / `wheel_contact_cycles` are all symmetric in the two front legs and are satisfied equally well (or better) by lifting both front wheels at once. Alternation on flat ground usually emerges only as a side effect of base-stability penalties (trot keeps the base level) plus energy penalties; on stairs, where the robot is stalled and velocity tracking is already lost, the cheapest policy under per-time penalties is one short simultaneous hop. Your observed "both front wheels together, jerky" is the expected minimiser of your current reward set (see "Terms that suppress stepping").

2. The only clock-free, published quadruped term that explicitly rewards diagonal synchrony and front-pair anti-synchrony is Isaac Lab's Spot `GaitReward` (Boston Dynamics AI Institute example, weight 10.0, formula below) [V]. It is a product of exp-kernels over differences of *current air time / contact time* between feet. It needs no phase input. Caveat for a wheeled robot: with all four wheels rolling, air times are all zero and the async factors evaluate to a constant low value, so the term must be gated to "stepping episodes" (any wheel airborne or in riser-face contact recently, privileged terrain flag, or stall) or it will tax pure rolling, which is what the dash needs.

3. The wheeled-legged papers that climb stairs blind either (a) do not alternate at all and roll over the steps with all four wheels down (Go2-W navigation paper, 24 cm single step and 13 cm stairs with wheels only [V]); (b) get alternation from a *contact-triggered one-leg-at-a-time rule* in training (CTBC on Tron1, Liao 2025 [V]): when both wheels press a riser, only the wheel with the larger/stable contact force is lifted, the contralateral leg follows; the ablation without the trigger drops from 100% to 62% success at 8 cm and to 2% at 20 cm; or (c) get it from a *position/goal-based task* with privileged critic and a stair-mode boolean (Chamorro et al. 2024, Ascento steps left wheel first then right [V]). Your `lift_limb_on_face_contact` is a symmetric trigger: when the robot is square to the riser both front wheels trigger at the same instant and the reward is maximised by lifting both. Make it asymmetric (CTBC rule) and add a "no two front wheels airborne" penalty.

4. Direct, clock-free alternation terms that are zero on flat ground (safe for the dash) and that the literature supports:
   - Front-pair anti-sync / hind-pair anti-sync (Spot `_async_reward_func` restricted to the (FL,FR) and (RL,RR) pairs, or the simpler indicator `1[FL airborne and FR airborne]`, weight -1 to -2). Analogue of Humanoid-Gym / CTBC "feet contact number" and of Isaac Lab's biped `feet_air_time_positive_biped` single-stance gate [V]/[M].
   - "At most one wheel of a pair airborne" and "at most two wheels airborne" count penalties.
   - Air-time variance penalty (Spot `air_time_variance_penalty`, weight -1.0) so one leg does not do all the stepping [V]. Zero when nothing is airborne.
   - CTBC "same foot x position" penalty (-2.0) and "feet distance" (-10.0) for bipeds: translate to "front wheels on different treads" (height split of |z_FL - z_FR| close to one riser) while on stairs, gated by terrain [V].

5. Training-time-only tricks with published evidence: (i) CTBC's feedforward "instruction" trajectory `a_ff(t) = 0.5(1 - cos(2*pi*t/T))`, T = 0.6 s, on hip/knee pitch, mixed into the action `a = k_fb a_pi + k_ff a_ff` and annealed `k_ff -> 0`, triggered per leg by contact; the deployed policy keeps the learned alternation (still climbs 20 cm with the feedforward removed abruptly) [V]; (ii) position/goal reward instead of pure velocity tracking on stair tiles (Chamorro: velocity-based formulations did not produce step-ups; stall penalty -1 if |v| < 0.1 m/s and > 0.5 m from goal) [V]; (iii) stair-tile boolean (not usable with a fixed input unless carried on the command channel) [V]; (iv) curriculum that raises risers and *shrinks treads* together (CTBC: 8 -> 20 cm height while width 50 -> 28 cm) [V]; (v) no reward change at all, only stair terrain randomisation, is enough for a clocked biped (Siekmann et al. 2021) [V, headline claim] but that relies on the periodic clock reward that you cannot feed to the policy.

6. Recommended minimal change set for DHAV-Hy (ordered by expected effect/risk):
   1. Make `lift_limb_on_face_contact` one-leg-at-a-time: reward only the front (or hind) wheel with the larger riser-face force; give the contralateral wheel its lift reward only once the first wheel has re-landed; add `front_pair_air = -1.5 * 1[FL_air and FR_air]`, same for hind pair. Zero on flat.
   2. Add Spot-style `air_time_variance` (-1.0, clipped at 0.5 s) and a stepping-gated `GaitReward`-like diagonal term (sync FL-RR, FR-RL; async FL-FR, RL-RR), weight 1-3, gated by "any wheel airborne or face-contact within last 0.5 s" (privileged OK).
   3. Zero `wheel_stumble` while the robot is on a stair tile and stalled (the face contact is the blind robot's only sensor; Siekmann/Chamorro/FLORES all rely on the stumble as a trigger) and instead penalise *sustained* face contact without a lift (> 0.3 s).
   4. Relax the per-time costs during stepping: scale `joint_pos_penalty`, `action_rate`, `smoothness`, `wheel_air_dwell` by ~0.3-0.5 while a riser contact is active (Spot relaxes `joint_pos` 5x when moving; CTBC uses action_rate -0.01, dof_acc -2.5e-7 only).
   5. Raise pitch-rate cost relative to roll (both-front hop pitches the base; alternating steps roll it): e.g. ang_vel_xy -> (-0.05 roll, -0.3 pitch) following Lee et al. 2024's 0.4|wx|+0.4|wy| scale; monitor dash.
   6. Terrain: add 6-12-step straight flights with tread 20-40 cm randomised per flight and random start offset, so the wheelbase/tread phase varies and the hind wheels hit a riser while the front wheels are mid-step (this is what jams at 20 cm treads with 1-4-step concentric stairs that never exercise it).

---

## Terms that create alternation

### 1. Isaac Lab Spot `GaitReward` (clock-free diagonal gait) [V]
Source: `isaac-sim/IsaacLab` v2.1.0 `source/isaaclab_tasks/.../velocity/config/spot/mdp/rewards.py`, config `spot/flat_env_cfg.py` (v1.4.0 path `omni.isaac.lab_tasks/.../spot/flat_env_cfg.py`). Weight 10.0, `std = 0.1`, `max_err = 0.2`, `velocity_threshold = 0.5`, `synced_feet_pair_names = (("fl_foot","hr_foot"), ("fr_foot","hl_foot"))` (diagonal pairs -> trot).

```
# a_i = current air time of foot i, c_i = current contact time of foot i (ContactSensor)
sync(i,j)  = exp( -( clip((a_i - a_j)^2, max_err^2) + clip((c_i - c_j)^2, max_err^2) ) / std )
async(i,j) = exp( -( clip((a_i - c_j)^2, max_err^2) + clip((c_i - a_j)^2, max_err^2) ) / std )
r_gait = sync(FL,RR) * sync(FR,RL)
       * async(FL,FR) * async(RR,RL) * async(FL,RL) * async(FR,RR)
r_gait = r_gait if (|cmd| > 0 or |v_xy| > velocity_threshold) else 0
```
Why it alternates: the four async factors require that whenever one foot of a diagonal pair is in the air the other diagonal pair is in contact for a matching duration, which is a trot; both front feet airborne together gives `a_FL ~ a_FR` and `c_RL ~ c_RR`, so `async(FL,FR)` collapses to exp(-2*min(a^2,0.04)/0.1) (as low as 0.45) and the product with the other three falls to ~0.04.
Risk for a wheeled robot: when all wheels roll, `a_i = 0` and `c_i` grows; each async factor becomes exp(-2*clip(c^2,0.04)/0.1) = 0.45 after 0.2 s of contact, so r_gait ~ 0.04 while rolling. With weight 10 this is a constant "reward for not stepping" of -9.6 relative to the trot maximum, i.e. the term pushes the robot to step on flat ground. Gate it (reward only when a stepping episode is active) or restrict it to the two async factors of the front pair and hind pair only. The companion Spot `air_time_reward` (weight 5.0, `mode_time = 0.3`) rewards each foot for mode durations up to 0.3 s and must also be gated: it, too, pays for stepping on flat ground.

### 2. Isaac Lab Spot `air_time_variance_penalty` (weight -1.0) [V weight; formula M]
```
r = var_i( clip(last_air_time_i, max=0.5) ) + var_i( clip(last_contact_time_i, max=0.5) )
```
Pushes all four feet to have equal most-recent swing and stance durations. It does not by itself force alternation (both-front-together also has equal air times), but it stops "one leg hops twice, the other never lifts". Zero when nothing lifts, so dash-safe. Isaac Lab PR #7813 (2025) adds the same idea to bipeds because "nothing in [the existing biped air-time reward] distinguishes left from right or asks the feet to alternate" [V].

### 3. Single-stance / contact-count terms (clock-free)
- Isaac Lab biped `feet_air_time_positive_biped` [M]: reward = min over feet of current mode time, only while exactly one foot is in contact, clamped at `threshold` (0.4 s). Quadruped translation: reward swing time only while `n_contact in {2,3}` and never when both wheels of a pair are airborne.
- Humanoid-Gym `feet_contact_number` [M] and CTBC "Feet contact number: +1 if a foot's contact matches the desired stance, -1.3 if not, weight 2.0" [V]. In Humanoid-Gym the desired stance comes from a phase clock that is also in the observation; CTBC lists no clock in its actor observation (ang vel, gravity, q, qdot, last actions) so the desired stance there must come from the training-time feedforward schedule. A clock used only in the reward is compatible with your fixed input, but the policy then has to infer phase from its 6-frame history; a contact-triggered rule (next item) avoids this.
- Proposed direct indicator for your case: `r_pair_air = -w * (1[FL_air and FR_air] + 1[RL_air and RR_air])`, w in [1, 2], and `r_n_air = -w2 * max(0, n_airborne - 2)`. Zero on flat.

### 4. Contact-triggered one-leg-at-a-time rule (CTBC, Liao 2025, arXiv 2509.02986, Tron1 wheeled biped) [V]
Rule (training-time gating of which leg is allowed/rewarded to lift): monitor horizontal (xy) wheel contact force; contact is "stable" if it exceeds a threshold in all of the last 3 frames (to kill contact flicker). If only one wheel is in contact -> lift that one. If both, lift the stable one; if both stable, lift the one with the larger contact force; the contralateral leg follows. Ablation (sim success % by step height 8/10/12/15/18/20/22 cm): full 100/100/100/98/96/86/70; without feedforward 96/96/96/92/80/58/38; without contact trigger 62/60/56/46/18/2/0; without both 46/34/28/8/4/0/0. "Removing the contact-triggered mechanism causes rapid, inefficient stepping motions." Deployed on Tron1 (wheel radius 12.7 cm): continuous 20 cm open-riser stairs, 16 cm steps, 10 cm hole.
Why it alternates: the symmetric situation "both wheels press the riser" is broken by an explicit priority; the second leg is only triggered after the first has landed.
Relevance: your `lift_limb_on_face_contact` (+0.5) is the symmetric version of this and is maximised by lifting both triggered wheels. CTBC's remaining stepping-related rewards: Feet air time `sum_i min(t_air_i, 0.5)` on first contact, weight 2.0; Feet clearance (count of swing feet with h_min < h < h_max, weight 2.0; sim lift constrained to 10-20 cm); Nominal foot position 1.0; Same foot x position -2.0; Feet distance -10.0; Wheel zero velocity for swing wheels +0.5; Wheel spin -5.0; Opposite wheel velocity -2.0; Feet contact forces -5.0; Collision -50; Base height -20; Orientation -12; lin_vel_z -0.3; ang_vel_xy -0.01; torques -1e-5; dof_acc -2.5e-7; dof_vel -1e-5; action_rate -0.01; smoothness -0.005; tracking x exp(-20 e^2) weight 1.2, y 1.0, yaw 1.0.

### 5. Training-time feedforward "instruction" trajectory (CTBC; "From knowing to doing", arXiv 2309.09167 [M id]) [V]
`a_ff(t) = 0.5 (1 - cos(2 pi t / T))`, T = 0.6 s, applied to hip-pitch and knee-pitch with knee amplitude 2x hip, started per leg by the contact trigger; action `a = k_fb a_policy + k_ff a_ff`, `k_ff` annealed to 0; "last actions" in the observation is the fused action. The 10 cm feedforward template was enough for the policy to learn 20 cm lifts, and the policy kept climbing 20 cm when the feedforward was removed abruptly. This is the cleanest published way to seed an alternating pattern without any clock in the deployed input. Risk: the template is only active when a riser is touched, so no effect on the dash.

### 6. Goal/position-based stair task + stair boolean (Chamorro, Klemm, Valls, Pal, Siegwart, ICRA 2024, arXiv 2402.06143) [V]
Rewards: position `1/T_r * 1/(1+|x-x_goal|^2)` (10.0, only in the last 2 s of a 6 s episode), position-bias cosine(v, goal dir) (1.0, temporary), stall penalty -1 if |v| < 0.1 m/s and > 0.5 m from goal (1.0), face-goal -|theta - theta_goal| (0.1); legged robots additionally get Rudin-style feet air time and joint acceleration terms (no weights given). A terrain boolean (1 on stair tiles) is an actor observation; teacher-student did not produce step reflexes; "pure velocity-based approaches did not produce this behaviour" (the robot has to slow, step, re-accelerate). Observed gait: Ascento advances with one leg slightly in front of the other, left wheel contacts the step first, left leg lifts, right follows (alternating). ANYmal-on-Wheels: rolls mostly and steps only at the step; stepping pattern not described. Ascento (25 cm wheel radius) climbs 15 cm single steps on hardware (CTBC notes: deflated tyres, single step only).
Relevance: a privileged, training-only goal reward on stair tiles is allowed by your constraint; the boolean is not (fixed input), unless encoded in the command channel.

### 7. Energy minimisation and gait emergence (Fu, Kumar, Malik, Pathak, CoRL 2021, arXiv 2111.01674) [V]
Minimising mechanical energy (sum |tau * qdot| style term [M]) with velocity commands yields walking at 0.375 m/s, trotting at 0.9 m/s, and bouncing/galloping at 1.5 m/s on flat terrain; on rough terrain gaits become unstructured. Relevance: energy terms produce alternation only at moderate speeds and *produce bounding at high speed*; on stairs (stalled, rough) they do not select a gait. Not a tool for stair alternation.

### 8. Lee et al. 2024 (Science Robotics 9(89) eadi9641, arXiv 2405.01792, ANYmal on wheels / Swiss-Mile) [V, partial]
Early variants used an explicit gait reward `r_gait = 0.1 * sum_i 1[fc(i) = fc_g(i)]` (contact matches a commanded gait pattern); "our final design removed the gait selection for simplicity", i.e. no clock and no gait reward in the final controller. Other low-level terms (supplement): linear-velocity tracking `exp(-2|v_xy - v_des|^2) + v_des . v_xy` (2 exp(-2|v|^2) when |v_des| < 0.05), yaw `exp(-2 (w_z - w_des)^2)`, base motion `-1.25 v_z^2 - 0.4|w_x| - 0.4|w_y|`, orientation `arccos(R33)^2`, base height `max(0, |h - 0.55| - 0.05)`, torques `-sum tau^2`, joint vel/acc `-c sum(qdot^2 + 0.01 qddot^2)`, action smoothness (1st+2nd difference), knee soft limit, non-wheel contact `-|I_contact_body \ I_wheel|`. Reported behaviour: on stairs/steep hills the robot "trotted like a normal point-foot quadruped"; on a large discrete obstacle an asymmetric creeping+driving gait; hierarchical controllers "only stepped when faced with the obstacle". In simulation, stepping appeared only on steep slopes (mu = 0.7) above 0.5 m/s commands. No explicit stepping/alternation reward in the final design; alternation came from base-motion penalties + teacher-student + terrain. Stair riser/tread numbers not given in the text read (Miki et al. terrain generator with adaptive curriculum).

### 9. Clock-based methods (background only)
- Walk These Ways (Margolis & Agrawal, CoRL 2022, arXiv 2212.03238) [M]: phase variables per foot in the observation; rewards `sum_i [1 - C_des_i] exp(-|f_i|^2/sigma_f)` (swing feet unloaded) and `sum_i C_des_i exp(-|v_foot_i|^2/sigma_v)` (stance feet still), plus Raibert footswing heuristic and swing-height tracking. Produces any gait on command; needs the clock in the input.
- Siekmann et al. periodic reward composition (arXiv 2011.01387 [M id]) used by Blind Bipedal Stair Traversal (RSS 2021, arXiv 2105.08328 [V]) - clock in the input.
- CPG-RL (arXiv 2211.00458) and AllGaits (arXiv 2411.04787) [V ids from search]: CPG state in the observation.
A clock used *only in the reward* (never in the observation) remains legal under your constraint but gives a noisier learning signal than the contact-triggered rule.

---

## Terms that suppress stepping (or favour one simultaneous hop)

Observed in your config, with the mechanism:

| Term (yours) | Effect on stairs | Evidence / analogue |
|---|---|---|
| `wheel_air_dwell` (-1 per wheel-time in the air, relaxed 80% when stalled) | Total airborne time of an alternating sequence equals that of a simultaneous hop, but alternation takes twice as long in wall-clock stall, so stall-coupled losses (tracking, `body_lift_when_stalled` timing) make the hop cheaper. Also penalises the necessary high swing. | Go2-W navigation paper has no air-time reward and its rough policy never lifts a wheel (rolls over 24 cm step) [V]. Spot pays +5.0 for air time up to 0.3 s instead [V]. |
| `wheel_contact_cycles` (-0.005/touchdown) | Small, but it is exactly a "fewer touchdowns" signal: it never favours alternation and slightly penalises the extra regrasp alternation sometimes needs. | None of the surveyed stair papers penalise touchdown counts; CTBC penalises contact *force* (-5.0) not count [V]. |
| `lin_vel_z` (-2), `ang_vel_xy` (-0.05) | lin_vel_z -2 is the standard legged_gym value [M] and is what discourages pronking on flat. On stairs the base must rise ~riser per step; with 0.5 s per step at 10 cm that is 0.2 m/s -> -0.08/step, negligible. ang_vel_xy at -0.05 is too small to discriminate: a both-front hop pitches the base, alternating steps roll it. | Lee 2024 uses -1.25 v_z^2 - 0.4|w_x| - 0.4|w_y| and gets trot on stairs [V]; CTBC -0.3 / -0.01 [V]; Go2-W nav -2.0 / -0.05 and gets no stepping at all [V]. |
| `joint_pos_penalty` (-0.5 from default), `joint_deviation_hip` (-0.1) | Per-time cost of being away from default; alternating = two sequential excursions, hop = one; the hop wins. Also fights the high knee flexion needed to clear a riser. | Spot `joint_position_penalty` -0.7 but scaled x5 only when standing still (i.e. relaxed when moving) [V]; CTBC Default pose -1.0 with tracking terms much larger [V]; FLORES static pose +5.0 / dynamic pose +1.0 (positive shaping) [V]. |
| `action_rate` (-0.08), `smoothness` (-0.04) | Same "one burst is cheaper than two" effect; your values are 8x and 8x the CTBC values (-0.01, -0.005) and the Go2-W nav values (-0.01/-0.015 rate, -0.1/-0.5 curvature) [V]. | |
| `wheel_stumble` (-0.5, horizontal > vertical wheel force) | For a blind robot the riser-face contact *is* the stair sensor. Penalising it at the same time as rewarding the lift (`lift_limb_on_face_contact` +0.5) cancels the trigger; the policy learns to minimise face-contact time by hopping both wheels at once as soon as one touches. | legged_gym `feet_stumble` = any(|F_xy| > 5|F_z|), default weight 0 [M]; Extreme Parkour uses -1 but with a depth camera [M]; Siekmann (blind) relies on "proprioceptive reflexes" to ground-height disturbances [V]; FLORES "detects a stumble from proprioceptive feedback and switches to walking mode" [V]. |
| `body_lift_when_stalled` (+0.25) | Rewards raising the base while stalled. A simultaneous front hop raises the base faster than an alternating sequence. | No analogue in the literature; Lee 2024 and CTBC penalise base-height error around a target instead [V]. |
| `soft_landing` (-0.002), thigh/calf contact (-1), self-collision (-1) | Fine; CTBC collision -50, Lee 2024 non-wheel contact penalty [V]. | |

General literature statements on the trade-off:
- Energy and torque penalties push toward bounding/galloping above ~1.5 m/s on flat (Fu et al.) [V]; keep them but do not expect them to pick a stair gait.
- Spot's `base_motion_penalty` (-2.0, 0.8 v_z^2 + 0.2 |w_xy| [M formula]) and `base_orientation` (-3.0) are what make the trot level; GaitReward does the alternation [V].
- The Go2-W navigation paper's `leg_effort_std` (-0.01 rough / -0.03 flat): std across the four legs of EMA-smoothed torque; discourages loading one leg; a mild symmetry term that is zero when loading is even [V].

---

## Stair-specific terms

- Foot/wheel clearance. Spot `foot_clearance_reward` weight 0.5, `target_height = 0.1`, `std = 0.05`, `tanh_mult = 2.0` [V weights]; formula [M]: `r = exp( -sum_i ( (z_i - target)^2 * tanh(tanh_mult * |v_xy,i|) ) / std )`, i.e. only fast-moving (swinging) feet are asked to be at the target height. For wheels, replace the xy-velocity gate with an airborne gate, otherwise rolling wheels (nonzero xy velocity, z = radius) are taxed. CTBC: band-count clearance (h_min < h < h_max), weight 2.0; sim lift 10-20 cm [V]. DreamWaQ (arXiv 2301.10602) and HIM (arXiv 2312.11460) use a foot-clearance term of the same family [M].
- Foothold placement / edge avoidance. Extreme Parkour (arXiv 2309.14341) `feet_edge` penalty (-1, feet within an edge mask of the heightfield) and `feet_stumble` (-1) [M]; needs privileged terrain, allowed in your reward. Raibert-style foothold (Walk These Ways) is clock-based [M].
- Base height relative to local terrain. Lee 2024 `max(0, |h - 0.55| - 0.05)` (dead-band) [V]; CTBC base height -20 [V]; DreamWaQ/HIM base-height terms measure height above the local terrain scan [M]. A dead-band keeps the term from fighting the climb.
- Stumble. legged_gym `_reward_stumble = any_i(|F_xy,i| > 5 |F_z,i|)` [M], default weight 0.0 in `legged_robot_config.py` [M]; Extreme Parkour -1 [M]. For blind stair climbing it is the trigger, not a fault; CTBC uses the horizontal force threshold with a 3-frame window as the trigger [V]. Recommendation: penalise only *sustained* face contact without a lift response.
- Swing-leg retraction / stance still-foot. Walk These Ways stance-velocity term (clock-based) [M]; Spot `foot_slip_penalty` (-0.5, threshold 1.0 N: xy foot velocity while in contact) [V] - for wheels compute slip as rim velocity minus wheel surface speed, not foot velocity.
- Feet-under-hips / split stance. CTBC "Nominal foot position" +1.0, "Same foot x position" -2.0, "Feet distance" -10.0 [V]: on a biped the x-split penalty forces one foot ahead of the other, which is intrinsically an alternating stance. Quadruped translation: while on stair terrain, reward `exp(-(|z_FL - z_FR| - h_riser)^2 / sigma)` (front wheels on consecutive treads) with `h_riser` from privileged terrain; zero on flat by gate.
- Position/progress instead of velocity on stairs. Chamorro: goal reward with stall penalty; velocity-only formulations failed [V]. Your "relax tracking when stalled" is a step in that direction; consider rewarding forward displacement per second (`delta x / dt` averaged over 1 s) on stair tiles instead of instantaneous velocity.

---

## Wheeled-legged specifics

| Robot / paper | Perception | How stepping was obtained | Gait on stairs | Stair numbers |
|---|---|---|---|---|
| Tron1 wheeled biped, CTBC (arXiv 2509.02986) [V] | Blind (ang vel, gravity, q, qdot, last actions; critic + lin vel + contact forces) | Contact-triggered leg-lift priority + annealed feedforward lift template; feet air time 2.0, feet contact number 2.0, clearance 2.0, wheel zero velocity in swing +0.5, wheel spin -5, opposite wheel velocity -2 | Alternating ("coordinated alternating ascent"); front leg tends to lift first | Curriculum 8 -> 20 cm height while width 50 -> 28 cm; eval 40 cm width, 8-22 cm; real 20 cm open-riser stairs; wheel r = 12.7 cm |
| Ascento, Go1, Cassie, ANYmal-on-Wheels, Chamorro et al. ICRA 2024 (arXiv 2402.06143) [V] | Blind + stair boolean; critic has 187-point heightmap, contact forces, friction | Goal-position reward (10.0, last 2 s), stall penalty, boolean stair mode; Rudin-style air time for legged robots | Ascento: left wheel contacts, left lifts, right follows (alternating). ANYmal-on-wheels: rolls, steps at the step; pattern not stated | Tiles 6 m x 6 m, rows 1-6 single step of increasing height, rows 7-12 five-step flights; sim tests 14-30 cm (26-30 beyond training); Ascento real 15 cm |
| ANYmal on wheels / Swiss-Mile, Lee et al. Sci. Robotics 2024 (arXiv 2405.01792) [V partial] | Exteroceptive (height samples around wheels) + IMU + encoders; teacher-student | No gait reward in final design (removed `r_gait = 0.1 sum 1[fc = fc_g]`); base-motion, non-wheel-contact, torque, smoothness penalties; adaptive terrain curriculum | "Trotted like a normal point-foot quadruped" on stairs/steep hills; asymmetric creep+drive on a big obstacle; steps only when needed | Not given in the text read; real tests 40 cm block, 60 cm table |
| Go2-W, ATRos (arXiv 2510.09980) [V] | Proprioceptive (57-d) | HIM reward set + unspecified wheel-related and energy-aware terms | Forward and backward wheeled-legged ascent; which legs step not stated | Real 13 cm stairs; 200 heightfield curriculum terrains |
| Go2-W long-distance navigation (arXiv 2606.21387) [V] | Proprioceptive 57-d base obs, 50 Hz, 16 outputs (same I/O as DHAV-Hy) | Rewards: tracking 1.0/2.0, ang 0.5/1.0, action_rate -0.01/-0.015, ang_vel_xy -0.05, collision -1, dof_acc -2.5e-7/-5e-7, dof_pos_limits -10, leg_effort_std -0.01/-0.03, lin_vel_z -2, orientation 0/-1, slip -0.1/0, torque_limits -0.01/0, action_curvature -0.1/-0.5; no air-time or clearance term | Rough policy keeps all four wheels on the ground (no lifts) and rolls over a 24 cm step and 13 cm stairs; flat policy "alternates periodic foot lifts with wheel rotation" | Legged Gym stairs; flat policy: fewer stairs, open-riser removed, ascending suppressed; real course 13 cm x 3, 18-step flight, ~20 cm x 8 |
| FLORES (B2W-type reconfigured wheel-legged, arXiv 2507.22345) [V] | Proprioceptive | Mode switch driving -> walking on stumble detection; rewards: tracking 8.0/4.0, v_z^2 -0.1, w_xy -0.05, orientation -0.2, base height 2.0, static pose 5.0, dynamic pose 1.0, dof_acc -2.5e-7, power -5e-5, torques -5e-5, action_rate -0.01, smoothness -0.01 | Not stated; hip yaw lets front wheels stay down in turns so only rear legs lift | Real max 15 cm; no training stair numbers |
| Diablo (arXiv 2407.21500) [V] | - | LQR hardware paper, no RL stairs | - | - |
| B2-W | - | No stair-RL paper found in this pass [U] | - | - |

Hybrid rolling vs stepping lessons:
- Wheel-lock in swing is rewarded explicitly (CTBC +0.5 for zero wheel velocity of swing wheels; -5 wheel spin) [V]. Add `wheel_spin_airborne = -w * |omega_wheel| * 1[airborne]`; zero on flat.
- Stepping must be "paid for" only when triggered; every wheeled paper that rolls fast (Go2-W nav, Lee 2024, ATRos) either has no air-time reward or gates stepping by terrain/trigger. A global air-time reward will make the robot trot on flat and cost dash speed.
- With a square approach to a riser both front wheels trigger simultaneously; CTBC's priority rule, or an approach-angle/yaw randomisation on stair tiles, breaks the symmetry. Chamorro spawns facing the stairs within +/-0.1 rad only [V]; consider +/-0.3 rad so one wheel reaches the riser first.
- Wheel radius vs riser: Ascento r = 25 cm climbs 15 cm single steps; Tron1 r = 12.7 cm climbs 20 cm continuous stairs with the trigger + template. Tread vs wheel: Tron1 trained down to 28 cm tread; no wheeled paper in this pass trained 20 cm treads [U].

---

## Stair geometry & curriculum

| Source | Riser | Tread / width | Steps per flight | Curriculum |
|---|---|---|---|---|
| CTBC (Tron1) [V] | 8 -> 20 cm linear over 10 rows | 50 -> 28 cm linear over 10 rows (eval 40 cm) | not given | height up and width down jointly; 6 of 10 columns are stairs |
| Chamorro et al. [V] | per-robot, not given; sim eval 14/18/22/26/30 cm (26, 30 beyond training) | not given | rows 1-6: single step; rows 7-12: five-step flights | promote within 20 cm of goal, demote if > 50 cm away; top-level robots randomly reassigned |
| legged_gym / Rudin et al. 2022 (arXiv 2109.11978) [M] | `step_height = 0.05 + 0.18 * difficulty` (5-23 cm) | `step_width = 0.31 m` | pyramid stairs, platform 3 m | promote on distance travelled > half the terrain, demote on < half the commanded distance |
| Isaac Lab rough terrain default [M] | pyramid stairs `step_height_range = (0.05, 0.23)` | `step_width = 0.3` | pyramid | same distance-based curriculum |
| Siekmann et al. 2021 (Cassie, arXiv 2105.08328) [V claim, ranges U] | real test stairs 17 cm | 30 cm | up to full flights | stair-like terrain randomisation only, "without any changes in reward function"; randomised number of stairs, height, length, friction. Exact training ranges not extracted (PDF not parseable here) |
| Go2-W navigation [V] | real 13 cm, ~20 cm | not given | 3, 8, 18 | Legged Gym distance curriculum; flat policy suppresses ascending stairs |
| ATRos Go2-W [V] | real 13 cm | not given | - | 200 heightfield terrains by difficulty |
| Lee 2024 ANYmal-on-wheels [V] | not given | not given | - | Miki-style parametrised terrains with adaptive (Monte-Carlo/GA) parameter selection by success-rate band |

Implications for DHAV-Hy (currently 1-4 concentric steps, 1-11 cm risers, 30-40 cm treads):
- Published stair curricula go to 20-23 cm risers for legged and to 20 cm for a small-wheel biped; your 11 cm cap is conservative but fine for the 10 cm target. Riser curriculum alone does not teach short treads: CTBC shrinks width while raising height; do the same (40 -> 20 cm).
- Use straight flights of 6-12 steps in addition to concentric 1-4-step stairs so that hind-wheel riser contact overlaps with a front-wheel swing (the jam at step 3 on 20 cm treads). Randomise the spawn distance to the first riser continuously (Chamorro: 0.3-1 m) so the wheelbase/tread phase varies.
- Keep stair tiles a minority of terrain so the dash policy is not stepping-biased (Go2-W nav flat policy reduced stairs explicitly).

---

## Sources

Verified in this pass (ids checked against arXiv listings or GitHub):
- Liao, "CTBC: Contact-Triggered Blind Climbing for Wheeled Bipedal Robots with Instruction Learning and Reinforcement Learning", arXiv:2509.02986 (2025). https://arxiv.org/abs/2509.02986
- Chamorro, Klemm, de la Iglesia Valls, Pal, Siegwart, "Reinforcement Learning for Blind Stair Climbing with Legged and Wheeled-Legged Robots", ICRA 2024, arXiv:2402.06143. https://arxiv.org/abs/2402.06143
- Lee, Bjelonic, Reske, Wellhausen, Miki, Hutter, "Learning Robust Autonomous Navigation and Locomotion for Wheeled-Legged Robots", Science Robotics 9(89) eadi9641 (2024), arXiv:2405.01792. https://arxiv.org/abs/2405.01792
- "ATRos: Learning Energy-Efficient Agile Locomotion for Wheeled-legged Robots" (Go2-W), arXiv:2510.09980. https://arxiv.org/abs/2510.09980
- "Long-Distance Real-World Navigation of the Legged-Wheeled Robot Go2-W Using Deep Reinforcement Learning", arXiv:2606.21387. https://arxiv.org/abs/2606.21387
- "FLORES: A Reconfigured Wheel-Legged Robot for Enhanced Steering and Adaptability", arXiv:2507.22345. https://arxiv.org/abs/2507.22345
- Siekmann, Green, Warila, Fern, Hurst, "Blind Bipedal Stair Traversal via Sim-to-Real Reinforcement Learning", RSS 2021, arXiv:2105.08328. https://arxiv.org/abs/2105.08328 (headline "no reward change" claim and 17 cm / 30 cm test stairs verified; training ranges not extracted)
- Fu, Kumar, Malik, Pathak, "Minimizing Energy Consumption Leads to the Emergence of Gaits in Legged Robots", CoRL 2021, arXiv:2111.01674; project page https://energy-locomotion.github.io/ (walk 0.375, trot 0.9, bounce 1.5 m/s)
- Isaac Lab Spot locomotion rewards and config (GaitReward, air_time_reward, air_time_variance_penalty, foot_clearance_reward, weights): https://github.com/isaac-sim/IsaacLab/blob/v2.1.0/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/spot/mdp/rewards.py and .../spot/flat_env_cfg.py (v1.4.0 path under `omni.isaac.lab_tasks`)
- Isaac Lab PR #7813 (biped `feet_air_time_variance`): https://github.com/isaac-sim/IsaacLab/pull/7813
- DIABLO hardware paper, arXiv:2407.21500 (no RL stairs). https://arxiv.org/abs/2407.21500
- CPG-RL arXiv:2211.00458; AllGaits arXiv:2411.04787 (clock-based, background; ids from search results)

From memory, not re-verified here [M]:
- Rudin, Hoeller, Reist, Hutter, "Learning to Walk in Minutes Using Massively Parallel Deep RL", CoRL 2021, arXiv:2109.11978; legged_gym `feet_air_time` = sum_i (t_air,i - 0.5) * first_contact_i * 1[|cmd_xy| > 0.1], weight 1.0; `feet_stumble` any(|F_xy| > 5|F_z|), weight 0.0 by default; pyramid stairs 5-23 cm, 31 cm width.
- Margolis, Agrawal, "Walk These Ways", CoRL 2022, arXiv:2212.03238 (clock-based contact-schedule rewards, Raibert heuristic, swing height).
- Cheng, Shi, Agarwal, Pathak, "Extreme Parkour with Legged Robots", arXiv:2309.14341 (`feet_edge` -1, `feet_stumble` -1).
- Nahrendra, Yu, Myung, "DreamWaQ", arXiv:2301.10602; Long et al., "Hybrid Internal Model", arXiv:2312.11460 (foot clearance / base height terms).
- Miki et al., "Learning robust perceptive locomotion for quadrupedal robots in the wild", Science Robotics 2022, arXiv:2201.08117 (terrain generator reused by Lee 2024).
- Humanoid-Gym `feet_contact_number` and Isaac Lab `feet_air_time_positive_biped` formulas.
- "From knowing to doing: learning diverse motor skills through instruction learning", arXiv:2309.09167 (instruction learning used by CTBC).

Not found / unverified [U]:
- Any B2-W stair-climbing RL paper; any wheeled-legged paper training treads below 28 cm; Siekmann's exact riser/tread training ranges.
