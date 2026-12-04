# Gear three must lengthen stride, not cadence

No source in the notes shows a gait change raising top speed on a rigid-trunk robot. The case for a "gear 3" on DHAV-Hy therefore rests on this robot's own limits, not on published speed gains. The current trot (m36b) is not thrust-limited. Its stance wheel cannot move backward any faster, because the same-side front and hind wheels would come closer than the rule allows. Its knees already sit at the motor rule's 35 % ceiling, almost entirely during the swing reversal. The cadence lever is spent; only stride length is left. Animals and fast robots add top speed the same way, by lengthening stride at a near-fixed 3-5 Hz. The options most likely to raise trunk peak and mean speed inside the rules are, in order:

1. **Split the front and hind tracks so the same-side wheels can pass.** The team's own rig search found +0.3 m/s from front/hind splay.
2. **Run a short-lag paired gait.** Front pair and hind pair land about a quarter stride apart, gallop-like, with little flight. The rig estimates its trunk peak at about 1.10 × mean, against 1.025 for the trot. It also puts the idle hind thighs to work.
3. **Run a low-flight bound or half-bound**, the gait the team lead has already accepted. Its phase does not relieve the same-side wheel gap, it needs active pitch control, and it has failed once on the rig.

The way to get any of them is a hybrid, the only route with precedent here: a closed-loop scripted pattern-plus-feedback teacher, tuned by CMA-ES on the full robot, distilled into the clock-free policy with command-gated BC-in-PPO (DAgger). Pure reward training has produced no clock-free bound above about 1.7 m/s anywhere and none on this robot. Before building any teacher, spend a few hours finding where and why the same-side gap closes. The measured trot is not the textbook half-cycle trot, and the geometric argument for choosing a gait depends on that answer.

## The trot is capped by its wheel gap and its knee swing, not by thrust

**What the measurements say.** m36b runs a 100 m dash at command 7 with the wheel capped at 34 rad/s.

| m36b, one dash | Value |
|---|---|
| Trunk speed, mean / peak | 6.24 / 6.40 m/s |
| Stride | 4.08 Hz, 1.53 m per stride |
| Airborne | 11 % of the time |
| Pitch | -1.8 ± 0.8 deg |

Front-leg speed bookkeeping splits the 6.24 m/s into two parts. The first is an absolute rim speed of 3.66 m/s: the wheel joint at its cap gives 2.9-3.0 m/s, and the leg's own backward rotation adds the rest. The second is a backward stance sweep of 2.83 m/s, from a 91 ms stance over a thigh range of 0.81 rad. Net horizontal ground force over the sprint is about zero, so "the stance foot simply cannot move backward faster" ([own measurements](../research_notes/Fast%20gait%20options%20for%20DHAV%20Hy/own_measurements_4dec.md)).

Motor use is lopsided:

| Joint | Share of samples at ≥ 95 % of torque limit | Note |
|---|---|---|
| Hind knee | 40 % (10 stance / 30 swing) | joint speed up to 21 rad/s, past its 12.2 rad/s no-load speed |
| Front knee | 23 % | |
| Front thigh | 25 % | |
| Hind thigh | 6 % | thigh range only 0.36 rad |

The context file puts the knee as a whole at 34-35 % of the dash, which is the binding rule, "almost all of it in the SWING reversal" ([robot context](../research_notes/Fast%20gait%20options%20for%20DHAV%20Hy/00_robot_context.md)).

Across 36 seeds the minimum same-side wheel centre gap is 281-286 mm, against a wheel diameter of 172 mm. The rule is that the gap may not get closer than the parent's, so the margin under the rule is zero, not the 110 mm that physics would allow ([own measurements](../research_notes/Fast%20gait%20options%20for%20DHAV%20Hy/own_measurements_4dec.md)).

**Inference.** The motor rule and the gap rule bind at the same time.

- **More cadence costs the knee.** It means more swing reversals per second, and the knee pays for each one.
- **More sweep at the same stance time costs the gap.** Stance travel is 2.83 × 0.091 = 0.26 m, and more sweep lengthens it, bringing the same-side wheels closer.
- **More sweep with a shorter stance and longer flight breaks other rules.** This is the teammate's flying trot (below).

What is left is a gait or posture that lengthens the stride per swing reversal without closing the same-side gap. The animal reading points the same way. The front swing is 150 ms, already shorter than the fastest animal swing in the notes (0.19-0.20 s, greyhound and cheetah). In those animals the minimum swing time "was not often utilised" ([Hudson et al. 2012](https://journals.biologists.com/jeb/article/215/14/2425/10852/)), whereas here the swing is the binding item.

The wheel offers one more lever that is not a gait. The rim term includes leg rotation: contact-point speed from the wheel is the sum of pitch, hip, knee and wheel-joint rates times the effective radius ([Hosseini et al. 2022, Eq. 5](https://arxiv.org/abs/2211.11390)). Today about 0.7 m/s of the 3.66 m/s comes from calf rotation, not from the wheel motor. *Inference:* more calf rotation in stance adds speed without touching the wheel cap, if the evaluator's 33-35 rad/s damping acts on the wheel joint's relative speed. Nobody has checked which quantity it acts on ([wheeled notes, P2](../research_notes/Fast%20gait%20options%20for%20DHAV%20Hy/wheeled_legged_fast_gaits.md)).

## Vmax rewards trunk surge, which is why the flying trot looks fast

**What the measurements say.** The leaderboard's Vmax is the trunk's instantaneous peak forward speed. The trunk is only 35 % of the robot's mass, so when the legs sweep back together the trunk surges ahead of the centre of mass. The rig puts peak / mean at:

| Gait (rig estimates) | Peak / mean |
|---|---|
| Trot | 1.02-1.03 |
| Front and rear pairs a quarter stride apart | ~1.10 |
| All legs in step | ~1.13-1.16 (not validated on the free robot) |

([robot context](../research_notes/Fast%20gait%20options%20for%20DHAV%20Hy/00_robot_context.md))

The teammate's flying trot, Robust3, at the same wheel limit:

| Robust3, wheel 34 rad/s | Value |
|---|---|
| Peak / mean, one dash | 7.46 / 6.47 m/s (×1.153) |
| Airborne | 53 % |
| Peak vertical force | 3.6-4.0 body weights |
| Front thighs at ≥ 95 % of limit | 65-69 % of the time |
| Hind wheels at ≥ 95 % of limit | 94-97 % of the time |
| 12 seeds: peak, falls, self-contact runs | 7.10 m/s, 5 falls, 11 runs |

Its mean is only about 0.2 m/s above the clean trot ([own measurements](../research_notes/Fast%20gait%20options%20for%20DHAV%20Hy/own_measurements_4dec.md)). The animal analogue is the racehorse gallop: forward CoM speed swings about ±5 % within a stride, dipping in lead-fore stance and peaking at the end of hind stance ([Pfau et al. 2006](https://doi.org/10.1242/jeb.02439)).

**Inference.** Much of the gap between 6.4 m/s and the leaderboard's 7.2-8.2 m/s is trunk surge plus flight, not mean speed. A gait like Robust3's also breaks the team's own motor rule three times over: front thighs 65-69 %, hind wheels 94-97 %, front knees 41-44 %. So "match the leaderboard" and "keep our rules" may not both be achievable, and the notes cannot say how the other teams do it.

The momentum identity in the animal notes gives v_trunk − v_CoM = (m_legs / M) × (the legs' mean backward speed relative to the trunk). By this identity, any gait whose stance legs sweep back together while the swing legs are not yet driving forward raises the peak above the mean. A sequenced gait does this more than a trot, and the effect peaks right after a hind-pair push. A cheap way to raise the scoreboard number is therefore to change the fore-hind timing, before any change in mean speed. The rig's +10 % applied to today's 6.24 m/s mean gives about 6.9 m/s (6.24 × 1.10, arithmetic on an unvalidated rig estimate). Validating that number on the free robot is the first thing the experiments below must do.

## Published fast gaits buy speed with stride length at a fixed cadence

**What the animal sources say.**

- **Trot speed comes from cadence.** Stride frequency rises about 1.55-fold from the slowest trot to the trot-gallop transition ([Heglund & Taylor 1988](https://doi.org/10.1242/jeb.138.1.301)).
- **Gallop speed comes from stride length.** Frequency rises only about 10 % per doubling of speed ([Heglund & Taylor 1988](https://doi.org/10.1242/jeb.138.1.301)). Cheetahs go from 2.4 to 3.2 Hz between 9 and 17 m/s, both species top out at 3.9 Hz, and stride length rises linearly with speed ([Hudson et al. 2012](https://journals.biologists.com/jeb/article/215/14/2425/10852/)).
- **Horses leave the trot at the energetic crossover.** Maximum sustained trot is 5.09 m/s against an equal-cost speed of 5.11 m/s. The slowest sustained gallop sits 0.54-0.62 m/s higher, and stride frequency jumps +7 % at the switch ([Wickler et al. 2003](https://doi.org/10.1242/jeb.00276)).
- **The hind limbs propel.** In dogs galloping at 9.2 m/s, net propulsion comes from the hind limbs; the forelimbs act as struts with near-zero net fore-aft impulse; stance lasts 71-75 ms and peak force is only 1.5-2.2 body weights per limb ([Walter & Carrier 2007](https://doi.org/10.1242/jeb.02645)).
- **Collisional models do not settle it.** A pitching rigid-body model predicts trot, then canter, then trot again at the highest speeds. A trot's simultaneous fore and hind impulses produce no pitch ([Usherwood 2020](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6916616/)).

**What the robot sources say.** The fastest hardware results the notes could verify are trots and one bound:

| Robot | Gait | Speed | Notes | Source |
|---|---|---|---|---|
| HOUND (45 kg) | diagonal-pair trot | 6.5 m/s | 6.0 m/s without the gait reward | [HOUND](https://arxiv.org/abs/2312.17507) |
| MIT Cheetah 2 | bound | 6.4 m/s | legs under 10 % of mass; 66 % of actuator torque used; ended by roll instability | [Park et al. 2017](https://dspace.mit.edu/handle/1721.1/119686) |
| BP2 | trot | 10.74 m/s outdoors | policy observes a gait phase | [arXiv 2609.13290](https://arxiv.org/html/2609.13290v1) |

Where a gallop was tried, it came out slower or less efficient:

- **HOUND.** The same lab's rotary gallop reached only 4.67 m/s ([arXiv 2409.15780](https://arxiv.org/pdf/2409.15780)).
- **Unitree A1.** A gallop forced by limiting phase offsets was "30% less efficient than the flying trot on our robot, in contrast to animals" ([Yang et al. 2021](https://arxiv.org/pdf/2104.04644)).
- **S-Cheetah, rigid trunk, simulation.** Its gallop reached 6.0 m/s in Isaac Sim and 4.8 m/s in MuJoCo ([arXiv 2605.27909](https://arxiv.org/pdf/2605.27909)).

The one study that treats low-flight gallops explicitly is a trajectory optimisation on an A1 model with legs about 60 % of mass. The no-flight gallop G0 was feasible to 5.5 m/s with a pitch range of about 10 deg at 5 m/s. One-flight gallops reached 5.8 m/s (12-14 deg). The two-flight G2 reached 6.6 m/s (~20 deg), and "high-speed motion is restricted by hip and knee torque saturation" ([Alqaham et al. 2025](https://arxiv.org/pdf/2503.13716)). The same group's bound study found the two-flight B2 cheapest above 1.3 m/s at duty ~0.5 and ~5 Hz, with swing work rising sharply with speed in every bound ([Alqaham et al. 2023](https://arxiv.org/abs/2303.04861)). MIT's open-source convex-MPC table gives trotRunning, bound and gallop the same duty of 0.4, which means two 0.1-cycle flights, or 20 % airborne ([Cheetah-Software](https://github.com/mit-biomimetics/Cheetah-Software/blob/master/user/MIT_Controller/Controllers/convexMPC/ConvexMPCLocomotion.cpp)).

The wheeled-legged literature has nothing in this regime:

- **Wheeled ANYmal** rolls at 5.0 m/s against a 6.3 m/s rim limit ([Lee et al. 2024](https://arxiv.org/html/2405.01792)).
- **AgileBot** is the only measured case of stepping beating rolling under a capped driven wheel, at 1.41×. DHAV-Hy is already at about 2.15× ([Geilinger et al. 2020](https://crl.ethz.ch/papers/skaterbotsRAL.pdf)).
- **PAW**, the one wheeled quadruped documented bounding with flight, bounded at 0.81-0.99 m/s against 2.0 m/s rolling ([PAW thesis](https://www.academia.edu/10254269/Galloping_Bounding_and_Wheeled_Leg_Modes_of_Locomotion_on_Underactuated_Quadrupedal_Robots)).

**Inference.** Every fast gait that shares the trot's ~4 Hz cadence adds speed through longer stance travel and flight, under a fixed swing time with stance time = stance length / speed. This is the Cheetah 2 law of a 0.22 s swing and 0.4 m stance, and HOUND's gallop law of a 0.36 s swing and stance = 0.63 m / v. On DHAV-Hy, stance travel is the quantity the wheel-gap rule caps. A gear 3 is worth building only if it raises stance travel or sweep without closing the gap, and without adding knee swing work.

The low-flight end is dynamically feasible: G0 runs with no flight, and MIT's gaits use 20 % flight, both far below Robust3's 53 %. But on the A1 model, low flight costs about 1.1 m/s of top speed against the two-flight gallop. The team lead has not put a number on "little flight". The cleanest reference points are the trot's own 11-15 % and MIT's 20 %.

## Same-side timing, not the gait's name, decides whether the wheel gap opens

**The open geometric question.** The notes raise it as their own reasoning. In a trot and in a bound, the same-side front and hind legs land about half a cycle apart. When the front wheel is swept back at the end of stance, the hind wheel is reaching forward at the end of swing, so the two scissor toward each other. A pace or pronk puts them in step, and a gallop sits in between ([animal notes, Q3](../research_notes/Fast%20gait%20options%20for%20DHAV%20Hy/animal_gait_mechanics.md)).

The table checks this against every phase table the notes quote. Separation means how far apart in the cycle the same-side front and hind touchdowns are: 0 = in step, 0.5 = opposite. The separations are this report's arithmetic on the published offsets.

| Gait and source | Published touchdown phases | Same-side separation |
|---|---|---|
| Ideal trot ([AllGaits](https://arxiv.org/pdf/2411.04787), FR/FL/HR/HL) | 0 / 0.5 / 0.5 / 0 | 0.5 |
| **m36b as measured** ([own measurements](../research_notes/Fast%20gait%20options%20for%20DHAV%20Hy/own_measurements_4dec.md)) | contacts gave FL 0, FR 0.50, RL 0.68, RR 0.19, but the rear contacts chatter. **Correction 4 Dec ~20:30** (`collab/obj5/g3_phase.py`, fundamental phase of the thigh angles and axle fore-aft motion): FR 0.50, RL 0.55-0.57, RR 0.05-0.07 | **≈0.43-0.45**, almost a textbook trot (Robust3: RL 0.63-0.69, RR 0.12-0.18, separation ≈0.31-0.37) |
| Bound (AllGaits; [MIT](https://github.com/mit-biomimetics/Cheetah-Software/blob/master/user/MIT_Controller/Controllers/convexMPC/ConvexMPCLocomotion.cpp) (5,5,0,0)/10; [IRRL](https://github.com/WoodenJin/High_Speed_Quadrupedal_Locomotion_by_IRRL) [0.5,0.5,0,0]) | front pair vs hind pair half a cycle apart | 0.5 |
| Pace, pronk (AllGaits) | 0 / 0.5 / 0 / 0.5; all 0 | 0 |
| Canter (AllGaits) | 0 / 0.7 / 0.3 / 0 | 0.3 |
| Rotary gallop, HOUND ([arXiv 2409.15780](https://arxiv.org/pdf/2409.15780), RH/LH/RF/LF) | 0 / 0.2 / 0.7 / 0.5 | 0.3 |
| Gallop, MIT cMPC (FR/FL/HR/HL) | (0, 2, 7, 9) / 10 | 0.3 |
| Rotary gallop (AllGaits) | 0.5 / 0.6 / 0.1 / 0 | 0.4 |
| Transverse gallop (AllGaits); IRRL gallop | 0.6 / 0.5 / 0.1 / 0; [0, 0.25, 0.5, 0.75] | 0.5 |
| Team rig, "pairs a quarter stride apart" ([robot context](../research_notes/Fast%20gait%20options%20for%20DHAV%20Hy/00_robot_context.md)) | front pair, hind pair 0.25 apart | 0.25 |

Two caveats on the sources: the AllGaits values were transcribed from the figure's text layer, and the HOUND paper's leg indexing is internally inconsistent for its trot.

**Inference, to be checked before committing to a gait.** Four points follow from the table.

1. **"Gallop" does not mean "less scissoring".** Published gallop tables range from 0.3 to 0.5 separation.
2. **A pure bound scissors exactly like an ideal trot.**
3. **A half-bound relieves only one side.** It splits the front pair while the hind pair stays in phase, so one side keeps the 0.5 separation while the other shrinks. Scout II produced it with front touchdown angles of 17 and 32 deg ([Poulakakis, Smith & Buehler](https://bpb-us-w2.wpmucdn.com/sites.udel.edu/dist/2/1060/files/2022/10/BC02-On-the-Dynamics-of-Bounding-and-Extensions-Towards-the-Half-Bound.pdf)).
4. **Corrected 4 Dec ~20:30:** the measured trot is NOT strongly skewed. From joint motion (not the chattering rear contacts) the hind legs run only 0.05-0.07 of a stride behind their diagonal front legs, so the same-side separation is about 0.44. The gate's minimum gap occurs with both same-side wheels in swing: the front wheel just lifted ~210 mm behind its hip while the rear wheel swings forward ~50 mm behind its own hip (`collab/obj5/gap_audit.py`).

Touchdown phase is only half the geometry. The minimum gap also depends on duty factor, stance travel, swing path, and whether the gate measures a 3D centre distance or a fore-aft one. That is why the first experiment below is a measurement, not a gait.

**The track split.** A track split attacks the same constraint from the side instead of through timing.

- **Own data.** An earlier full-model check found that a 7 cm overlap clears with the front hips 0.3 rad further in, and 15 cm with 0.4-0.5 rad. On the old 40 rad/s wheel, the rig's level-trunk trot thrust limit rose from 7.0 m/s with the gap rule to 7.3 m/s with front/hind splay ([own measurements](../research_notes/Fast%20gait%20options%20for%20DHAV%20Hy/own_measurements_4dec.md)).
- **Published precedent, front narrower.** An A1 bound hit "mechanical interferences ... as the legs converged beneath the torso" at about 4 m/s. Narrowing the front track and widening the rear fixed it, though tracking then degraded ([Cheng et al. 2024](https://arxiv.org/pdf/2405.17579)).
- **Published precedent, front wider.** BP2 was built with its front track wider than its rear, to avoid front-rear leg collisions at long strides ([team write-up §1.9](file:///C:/Users/acer/Desktop/Gait_Optimization_Papers.md)).

The same write-up flags a conflict: this collides with the team lead's preference for hips near zero in straight running, and that is the team lead's call.

**A second reason to move off the half-cycle timing.** The team's own Huygens toy model is fore-aft motion only, with the trunk set against a same-side leg pair at mass ratio 1.09. In it, the trunk's coupling lowers peak leg torque by 46 % with the legs in phase and 43 % at a 45° offset. At 180°, the pure trot, it gives nothing ([team write-up §1.4](file:///C:/Users/acer/Desktop/Gait_Optimization_Papers.md)). *Inference:* a smaller fore-hind separation could unload the saturated swing reversal as well as raise surge. The model ignores pitch, so this is a hypothesis for the full-robot torque decomposition, not a finding.

## A bound on this robot needs active pitch control from the first stride

**What the sources say.**

- **Inertia sets which pairing is self-stabilising.** In the vertical-hopper template, the dimensionless pitch inertia χ = I / (m d²) decides it. Below 1 the bound is stable with no coordination feedback; above 1 the pronk is. A bound at χ ≥ 1 needs a phase controller that pushes the lagging pair harder ([De & Koditschek 2018](https://kodlab.seas.upenn.edu/wp-content/uploads/2018/06/avg_two_vh_final.pdf), Eq. 9).
- **Scout II** (20.865 kg, pitch inertia 1.3 kg m², χ ≈ 0.82 by the notes' arithmetic) bounded stably to 1.3 m/s using fixed touchdown angles alone. Its passive fixed points need a matched pitch rate, and span 0-500 deg/s at 1-4 m/s ([Poulakakis et al. 2006](https://nereus.mech.ntua.gr/pdf_ps/IJRR06.pdf)).
- **Holding the trunk level caps the speed.** An A1 bound held level could not exceed 0.3 m/s. Letting it pitch reached 3.0 m/s, and a SLIP-style hip reference reached about 4 m/s, with pitch oscillating up to 0.3 rad ([Cheng et al. 2024](https://arxiv.org/pdf/2405.17579)).
- **Cheetah 2's recipe** kept pitch within [-0.26, 0.13] rad up to 6.4 m/s. It used a gait-pattern stabiliser that corrects stance time from footfall timing error (κ = 0.3), and moved the vertical force peak earlier in stance to cancel nose-down pitch from the swing legs ([Park et al. 2017](https://dspace.mit.edu/handle/1721.1/119686)).

**What the measurements say.** DHAV-Hy's χ is 1.27 / (22.9 × 0.2235²) = 1.11, computed from the whole-robot pitch inertia with the legs counted as rigid. The team's one planar bound search found no pattern: everything fell within 0.35 s. The first front stance alone gave the trunk about 6.5 rad/s of pitch rate, and the rig had no pitch-rate initial condition ([robot context](../research_notes/Fast%20gait%20options%20for%20DHAV%20Hy/00_robot_context.md)).

**Inference.**

- **Pitch rate.** 6.5 rad/s is inside Scout II's range of fixed points, so the pitch rate itself was not fatal.
- **Cause of the failure.** What the search lacked was closed-loop touchdown-angle and phase rules, plus a start on the cycle. Open-loop bounding at χ > 1 is predicted to drift toward pronking or tumble, which is what the search saw.
- **Template caveat.** The template assumes massless legs, while DHAV-Hy's legs are 65 % of its mass. Measure an effective trunk-plus-stance-leg χ before trusting 1.11.
- **Pitch budget.** A bound or gallop that is fast enough to matter should be expected to pitch 10-20 deg peak to peak. That is the band covering the A1 gallops (10 deg for G0 to ~20 deg for G2), horses (11.2-19.0 deg) and Cheetah 2. Today's trot holds ±0.8 deg.
- **Decision for the team lead.** Bound pitching was accepted in principle; these magnitudes should be seen before a teacher is built ([animal notes, Q5](../research_notes/Fast%20gait%20options%20for%20DHAV%20Hy/animal_gait_mechanics.md); [Pfau et al. 2006](https://doi.org/10.1242/jeb.02439)).

## Only a distilled teacher has carried a new gait into a clock-free policy

**What the sources say.** Every published policy that switches gait by speed, with bounds or gallops, falls into one of four classes:

- **A clock or oscillator in the observation:** CPG coupling matrices, Siekmann's periodic reward, Yu's phase vector, BP2's gait phase.
- **Per-speed experts distilled into one student:** Fu 2021 annealed an L2 imitation loss to zero over 2,500 epochs, then ran RL alone. Their naive multi-speed policy "collapse[d] to only two modes: walking and trotting" ([Fu et al. 2021](https://arxiv.org/pdf/2111.01674)).
- **A style discriminator with no clock:** AMP switched from pace to canter as the command rose from 1 to 2 m/s, tested to 1.6 m/s ([Escontrela et al. 2022](https://ar5iv.labs.arxiv.org/html/2203.15103)).
- **A clock in the reward only, bootstrapped from a scripted controller.** The 22 kg Jueying Mini is the closest match to this team's pipeline. A Raibert-style FSM bound was pre-fit, then refined with RL, and the actor saw no clock. Without the pre-fit the policy "stayed in place"; pre-fit alone fell. Peak speed was only 0.75 m/s ([arXiv 2011.00446](https://arxiv.org/html/2011.00446)).

Several distillation details matter:

- **Keep a reinforcement or cost-to-go term.** Plain behaviour cloning of an MPC teacher survived rough terrain for 6.8 of 20 s, against 18.9 s when a cost-to-go term was kept ([Reske et al. 2021](https://ar5iv.labs.arxiv.org/html/2103.14331)). Dropping the PPO term in STRIDER raised foothold error from 113 to 160 mm ([arXiv 2609.23483](https://arxiv.org/html/2609.23483)).
- **Never switch discretely.** Manual discrete switches failed on hardware: bound to gallop tripped the power protection, and trot to bound "at an improper gait phase" put the rear knees near the ground ([Yu et al. 2025](https://arxiv.org/html/2502.06676v1)).
- **Morph the timing.** Smooth switches moved the phase offset continuously over about 1.3-1.5 s ([Shao et al. 2022](https://ar5iv.labs.arxiv.org/html/2201.00206)), or came from one distilled generalist ([Barkour](https://ar5iv.labs.arxiv.org/html/2305.14654)).
- **History length is a risk.** Barkour's student used 0.3 s of history and found that longer context helps.

On this robot, pure-reward routes have failed every time. The contact-template reward bought no half-bound in 750 updates. Pure PPO fine-tunes have repeatedly lost the gait. What has worked is a privileged teacher distilled by BC inside PPO. A scripted trot pattern with IMU feedback (`hold_gait.py`) held 6.45-6.81 m/s on the full 3D robot for 30-60 s ([robot context](../research_notes/Fast%20gait%20options%20for%20DHAV%20Hy/00_robot_context.md); [own measurements](../research_notes/Fast%20gait%20options%20for%20DHAV%20Hy/own_measurements_4dec.md)).

| Route | Precedent | Cost | Main risk | Verdict |
|---|---|---|---|---|
| Scripted closed-loop pattern + feedback teacher (CMA-ES-tuned), then command-gated BC-in-PPO DAgger | 2011.00446 (22 kg, worked); Scout II; Cheetah 2; own `hold_gait.py` | days of teacher tuning + one standard run | no scripted bound for a ~20 kg robot above ~4 m/s exists | **recommended core** |
| Add-on: clock or phase in reward / critic only, re-zeroed at the switch event | 2011.00446 (clock in reward, actor clock-free) | small on top | untested for mid-episode switches | worth adding |
| PPO teacher with a privileged clock, then distil | Shao, Yu, Siekmann (all clocked) | extra RL run | teacher may lose the gait in PPO, as ours have | fallback |
| AMP style reward from teacher clips | Escontrela (≤ 2 m/s) | medium | constrains style, not stride timing; may keep the trot | low |
| Pure clock-free reward (pair synchrony, contact template) | none at speed; own 750-update null | low | low probability | reject as main route |
| TO / MPC → phase-conditioned tracker → distil | DTC, MPC-Net (trot only, phase inputs) | high | two extra layers | use only as a pattern source |

**Inference: the switch design.**

1. **Gate the teacher on two conditions.** The teacher engages gear 3 only when the command exceeds the trot's reach and the privileged true speed is near the trot ceiling. The launch then stays in the trot, and the xTerra vx sweep below the threshold sees no new gait.
2. **Switch at an event and morph over strides.** The switch fires at a physical event such as front-pair touchdown, and the fore-hind lag morphs over several strides rather than jumping.
3. **Use command-gated labels.** Below the threshold the labels come from the current trot policy; above it, from the gear-3 teacher.
4. **Fade the copy weight with commanded speed.** BP2's β = (v_cmd / v_max)^0.3 schedule does this ([team write-up §1.8](file:///C:/Users/acer/Desktop/Gait_Optimization_Papers.md)), with the PPO term kept throughout.
5. **Start BC episodes at random teacher phases,** so the student learns phase from state.

Six frames cover 0.12 s, about half of the 245 ms trot stride. A bound may actually be easier to place from IMU pitch than a trot is. Horses show a 0.54-0.62 m/s hysteresis between leaving the trot and settling into the gallop; a stateless student can only get hysteresis from the gait's own state, not from the command.

## Ranked options, each with a first experiment

Ranks weigh the likely gain in trunk peak and mean speed inside the motor, gap, self-contact and fall rules against cost. "Gate" means: peak above 6.40 m/s, knee at ≥ 95 % torque for under 35 % of the dash, same-side gap at least 281-286 mm, zero self-contacts, zero falls, at 0 and 20 ms delay.

| Rank | Idea | Why it might work (source → inference) | Cost | Risk | First experiment |
|---|---|---|---|---|---|
| 0 | **Gap and wheel-cap audit** (prerequisite) | Measured same-side separation ≈0.31, not 0.5; the gap argument for any gait depends on where the minimum occurs | hours, no GPU | none | On m36b physics-rate logs, find the instant of minimum same-side gap per stride, the two axles' positions relative to their hips, and the phase of each leg. Read how the gate computes the gap (3D or fore-aft). Read which quantity the 33-35 rad/s damping acts on. |
| 1 | **Splayed trot**: front/hind track split, more stance travel at ~4 Hz | Own rig: 7.0 → 7.3 m/s thrust limit with splay; 0.3-0.5 rad front hip-in clears 7-15 cm overlap; A1 bound fix ([Cheng 2024](https://arxiv.org/pdf/2405.17579)) → raises mean, keeps the proven trot and its low pitch | low: `hold_gait.py` sweep, then teacher rule + one distillation | conflicts with hips-near-zero preference; narrower front base may cost roll stability; knee swing still binds | Full 3D `hold_gait.py`: sweep front hip-in 0–0.5 rad × stance travel; log held mean, peak, knee/thigh time ≥ 95 %, 3D gap, roll. Go on if held mean rises with the gate met. |
| 2 | **Short-lag paired gait** ("gallop-like"): front pair and hind pair ~0.25 apart, duty 0.4-0.5, flight at or below MIT's 20 % | Rig peak/mean ~1.10 vs 1.025; separation 0.25 scissors less (inference); hind thighs idle (6 %); toy coupling −43 to −46 % peak torque at 0-45°; G0/GE gallops feasible to 5.5-5.8 m/s on A1 with 10-12 deg pitch | days (teacher) + one run | robot gallops lost to trots (HOUND 4.67 vs 6.5; A1 fly-trot 30 % more efficient); pitch at χ 1.11; a four-beat phase is harder to infer from 0.12 s | Same rig, lag sweep {0.5, 0.375, 0.25, 0.125} at ~4 Hz, closed-loop touchdown-angle + phase rules, CMA-ES the rest; first number to get: peak/mean on the free robot. |
| 3 | **Low-flight bound or half-bound**, hind-propelled (team lead's accepted gait) | Cheetah 2 6.4 m/s; MIT duty 0.4, 20 % flight; Scout II half-bound from a touchdown-angle split → uses hind thighs, pitch accepted | days to a week | separation 0.5: no gap relief by phase (half-bound: one side only); own planar search failed; χ > 1 needs a phase controller; no bound speed data on driven wheels; PAW bounded slower than it rolled | Rig with per-pair Raibert touchdown angle from (speed, pitch, pitch rate), [De & Koditschek](https://kodlab.seas.upenn.edu/wp-content/uploads/2018/06/avg_two_vh_final.pdf) Eq. 9 phase controller, Cheetah 2 κ = 0.3 timing stabiliser, start on-cycle at a matched pitch rate; first gate: hold 10 s at or above today's 6.24 m/s mean. |
| 4 | **Stance calf rotation** (rim lever, not a gait) | Rim term includes leg rotation ([Hosseini Eq. 5](https://arxiv.org/abs/2211.11390)); ~0.7 m/s of today's 3.66 m/s comes from it | hours, then a teacher rule | void if the cap acts on absolute wheel speed; competes with sweep | After audit 0: regress per-stride trunk speed on calf absolute rotation in stance across m36b seeds. |
| 5 | **Pace / amble** (same-side in step, left-right opposite) | Separation 0: no scissoring; pace lowest CoT 0.9-3 m/s on Go1 ([AllGaits](https://arxiv.org/pdf/2411.04787)) | rides on the rank-2 rig | roll sway; no data above 3 m/s; no surge gain | Add lag 0 with left-right opposite to the rank-2 sweep; measure roll and gap. |
| 6 | **Pronk** | χ > 1 makes it the passively stable pairing; all-in-step surge ~1.13-1.16 (unvalidated) | free (lag 0 of the rank-2 sweep) | own rig ceiling 5.4 m/s; flight-heavy (A1 "bounce" ~half the cycle airborne) | Endpoint of the rank-2 sweep only. |
| 7 | Higher-cadence trot | — | — | swing 150 ms already below animal minima; knee saturated in swing | Reject unless rank 2 shows coupling unloads the reversal. |
| 8 | Pure reward / AMP / clock-in-reward without a teacher | AMP pace → canter at ≤ 2 m/s | low | own 750-update null; PPO fine-tunes lost the gait | Reject as a main route. |
| 9 | TO / MPC pattern source (sagittal collocation with rolling and gap constraints; DIAL-MPC) | Team write-up §1.7.1 recipe; DIAL gate already agreed | 1-2 days set-up, high risk | physics parity; phase-conditioned outputs need a further distillation layer | Only if the rank-2/3 CMA-ES search finds no stable pattern. |

Ranks 1-3 and 5-6 share one tool: a full-3D `hold_gait`-style rig with a lag parameter, a front-hip-in parameter, and closed-loop touchdown-angle, pitch and phase rules. Building it once lets the gait choice come from measured peak/mean, knee time and gap, not from gait names.

## What the literature does not answer

The notes found no source on any of the following:

- **Bounds on driven wheels.** None gives the speed of a bound or gallop on driven wheels. The one wheel-bound (Hosseini) reported no speed, and PAW was slower than its own rolling.
- **Gait change versus trot on the same robot.** None compares trot and bound top speed on the same rigid robot with the same controller family. Hyun 2016's Cheetah 1 trot-to-gallop paper was not readable.
- **Leg mass.** None isolates how leg mass changes which gait is optimal.
- **Surge in a steady animal trot.** No measurement was found.
- **History needed to infer phase.** No source measures the minimum proprioceptive window.
- **Clock in the critic only.** Asymmetric actor-critic with the clock only in the critic is untested for quadrupeds.
- **Speed-gated switch inside one clock-free policy.** No published example exists.
- **Same-side wheel-gap geometry.** Nobody has modelled it; the scissoring argument above is entirely inference.
- **The leaderboard.** The notes cannot explain how other teams reach 7.2-8.2 m/s Vmax on this robot.

Several key numbers are also internal and unvalidated: the rig's +10 % and +13-16 % surge estimates, the 1.11 χ under heavy legs, and the toy-model coupling.

## Conclusion

The question "which gait" turns out to be the wrong unit. On this robot what matters are three continuous parameters:

- **Same-side fore-hind separation,** which sets scissoring, surge and the coupling channel.
- **Left-right relation,** which sets whether the trunk pitches or rolls.
- **Front/hind track offset,** which sets whether same-side wheels can pass at all.

Gait names map to corners of that space, and the measured trot already sits off its textbook corner. The literature cannot place DHAV-Hy in that space, but a full-robot rig sweep can, in days, using a tool the team already trusts. The scoreboard metric adds a twist: a timing change can raise Vmax through trunk surge without raising mean speed. That is legitimate under the rules, and it is probably part of what the flying trot is showing. But the flying trot also breaks the motor rule by a wide margin, so closing the leaderboard gap may be partly a question of rules rather than gaits.

The order follows from cost and from what each result decides. Run the hours-long gap and wheel-cap audit first. Then test the splayed trot and the lag sweep on the rig. Build a full bound teacher only if the lag sweep shows that half-cycle pairing beats the shorter lags on peak, knee time and gap together.
