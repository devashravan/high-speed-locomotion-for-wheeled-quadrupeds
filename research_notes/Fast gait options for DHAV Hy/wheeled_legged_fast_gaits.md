# Fast locomotion of wheeled-legged robots: hybrid gaits, leg sweep + rim speed, wheel speed limits (4 Dec 2026)

Scope: driven wheels at the feet, gaits that mix rolling and stepping, how leg sweep adds to rim speed, wheel speed
caps, top speeds and controllers, how the gait is specified. Already-read sources are cited, not re-summarised:
`D:\inter iit\collab\obj5\paper\notes\rolling_in_the_deep.md` (Keep Rollin' 2019 + Rolling in the Deep 2020),
`wheeled_wbmpc_ocs2.md` (Bjelonic IROS 2021 whole-body MPC + gait generator), `horizon_centauro.md`, `multi_amp.md`.

Reading log (what was opened per source) is kept inline in each finding as [read: ...].

---
## S1. Lee, Bjelonic, Reske, Wellhausen, Miki, Hutter, "Learning robust autonomous navigation and locomotion for wheeled-legged robots", Science Robotics 2024 (arXiv 2405.01792)
[read: arXiv HTML full text, both halves (main text + Materials and Methods + the supplementary sections included in
the HTML: reward equations 14-27, Tables S2-S3). NOT available: the numeric weights combining the low-level reward
terms (text says "linear combination", weights not printed). Videos not watched.]
URL: https://arxiv.org/html/2405.01792

Source says:
- Robot: wheeled ANYmal (Swiss-Mile), wheel radius 0.14 m, max joint speed 45 rad/s -> hardware wheel speed limit
  "6.3 m/s (45 rad/s x 0.14 m)" (Results, "Hybrid locomotion"); Discussion restates "up to 6.2 m/s" (inconsistent in
  the paper itself). Mass: the text only says the wheeled robot is "heavier (~12 kg)" in the energy comparison with
  ANYmal (reads as 12 kg heavier than ANYmal; absolute mass not found in what I read).
- **Peak speed on flat ground 5.0 m/s** (Results, "Hybrid locomotion") = 0.79 of the rim-speed limit: pure rolling,
  no leg-added speed.
- Action: 12 joint position targets + 4 wheel velocity targets. No CPG / clock: "discarded the use of the CPG in the
  action space to remove any engineered bias"; gait switching learned "without handcrafted heuristics like CPG or
  predefined gait sequences". (Supplement baselines: a CPG variant with 1.0 Hz, duty 0.5, random initial phases; a
  hierarchical gait-selection variant with r_gait = 0.1 * sum_feet 1[contact == target] (Eq. 27). Both dropped.)
- Emergent gaits: drives on flat ground ("mostly drove on flat terrain"); stepping "emerged only on steep slopes with
  command speeds over 0.5 m/s" (simulation, friction 0.7); asymmetric creep+drive on a large obstacle; trot "like a
  normal point-foot quadruped" on stairs / steep hills; legs as active suspension on bumps up to ~wheel radius. No
  stride frequencies reported.
- Low-level reward (Eqs. 14-25): r_lv = exp(-2||v_xy - v_des||^2) + v_des . v_xy (or 2 exp(-2||v||^2) if |v_des| < 0.05);
  r_av = exp(-2(w_z - w_des)^2); r_bm = -1.25 v_z^2 - 0.4|w_x| - 0.4|w_y|; orientation arccos(R33)^2; base-height hinge
  max(0, |h - 0.55| - 0.05); -sum tau^2; -c_k sum(qdot^2 + 0.01 qddot^2) over the 12 leg joints; -c_k (1st and 2nd
  differences of joint targets)^2; knee soft limit; body-contact penalty -|I_c,body \ I_c,wheel|; survival +1.
  **No air-time, stepping, swing or wheel-speed term.** The "+ v_des . v_xy" term is an unbounded bonus for speed along
  the command.
- Training: PPO teacher with privileged state (contacts, normals, forces, friction, velocity), dt 0.02 s, 10 s
  episodes, batch 500000 (Table S2); GRU student by DAgger, squared-error loss.
- Commands: LLC trained vx in [-2.5, 2.5], vy in [-1.2, 1.2] m/s (Materials and Methods); HLC vx in [-1, 2].
- Deployment: Glattpark 8.3 km at mean 1.68 m/s, mechanical COT 0.16 ("Kilometer-scale deployments"); "three times
  the speed with a 53 % lower COT" than legged ANYmal; in driving the leg joints contribute "almost zero" COT (~0.01).

Inference for DHAV-Hy (marked):
- (inference) The flagship wheeled-legged RL result is a roller at speed: 5.0 of a 6.3 m/s rim limit, legs "relatively
  static". It has nothing for the regime DHAV-Hy is in (command 2.2-2.4x the 2.9 m/s rim cap). Its emergent rule is
  "roll unless terrain forces steps"; with a rim cap below the command, the same reward makes stepping the only way to
  speed, which is what our policies found.
- (inference) Blind clock-free policy + privileged teacher + DAgger student = same structure as ours; gait emerges from
  tracking + regularisers, with no gait reward.

---
## S2. Roller-Walker (Hirose & Takeuchi 1995; Endo & Hirose 1999, 2000, 2008, 2012), passive wheels, leg-sweep propulsion
[read: Gen Endo lab project page (https://www.robotics.mech.e.titech.ac.jp/gendo/en/archives/research/t02) in full;
search-engine snippets of the IROS 2008 and ICRA 1999 papers. COULD NOT OPEN any paper body: the Tokyo Tech T2R2 PDF
links now return a shutdown notice, academia.edu returned 403, the RSJ page did not resolve, IEEE is paywalled.
So: no equations or scaling law read first-hand. Treat the items marked "snippet" as unverified.]

Source says (lab page):
- TITAN-VIII modified with passive wheels at the feet; sole disc flips to become a wheel; 24 kg, 0.25 m high, 0.6 m
  wide, 0.5 m long; hybridisation added 7 % mass; a wire-pulley parallel link keeps wheel camber constant.
- Propulsion on flat ground by "symmetrical periodic leg trajectories"; the wheel's inclination to the direction of
  travel "acts as the transmission mechanism"; leg trajectories for figure-8 propulsion, steering, rotation.
- **Straight high-speed propulsion ~2.2 m/s**, ">10 times faster than walking", "8 times" more efficient than walking.
- Papers: Hirose & Takeuchi, ICAR 1995 pp. 917-922; Endo & Hirose ICRA 1999 pp. 2032-2037; ICRA 2000 pp. 2808-2814;
  Advanced Robotics 26(8-9) 2012 pp. 969-988; IROS 2008 pp. 1532-1537 ("Adaptation of characteristics of the
  propulsion by a leg trajectory").
- (snippet, unverified) IROS 2008: symmetric leg trajectory with parameters "amplitude of the normal oscillation d0",
  "angular velocity omega" and "amplitude of the tangential oscillation theta0"; high-speed vs slope-climbing
  propulsion obtained "by simply changing parameters of the leg trajectory". (snippet) ICRA 1999: optimised front-leg
  trajectory gave a max average velocity of 0.82 m/s, 2.3x the basic leg motion. (snippet, from a later Tokyo Tech
  review, text garbled in extraction) "propulsive velocity is proportional to omega".

Inference for DHAV-Hy (marked):
- (inference) Roller-Walker is the swizzle / skating mechanism: thrust from a sideways leg oscillation against a wheel
  set at an angle to travel (like a skate). It needs passive wheels with a yaw angle and lateral leg motion; DHAV-Hy's
  wheels are driven, non-steerable and aligned with travel, so the skate "transmission" does not exist. The relevant
  number is only that a leg-driven passive-wheel vehicle of the same mass (24 kg) reached ~2.2 m/s; nothing in this
  line exceeds a driven wheel's rim limit.

## S3. Passive-wheel quadruped skating with RL (arXiv 2603.18408, "Efficient and Versatile Quadrupedal Skating: Optimal Co-design via RL and BO")
[read: arXiv HTML full text. Not given in the paper: robot mass, reward weights, optimal wheel angles, max speed.]
- Go1 with passive wheels at the toes, wheel yaw angle psi per leg; at psi = 0 (wheels parallel to travel) "forward
  velocity is effectively uncontrollable" because leg kinematics leave almost no x traction (text). The baseline
  design skates in a diagonal-pair trot. PPO, IsaacLab, 4096 envs, joint-position PD actions, no clock mentioned.
- Claims passive wheels reduce leg inertia vs actively driven wheels, "particularly at high speeds" (no numbers).
  Tests at 1.5-2 m/s commands only; no max speed reported.
- (inference) Confirms the S2 point: leg sweep on wheels aligned with travel gives no thrust unless the wheel is braked
  or driven; on a driven wheel the "skating" thrust is the wheel motor's torque, and the leg only adds kinematic
  (sweep) speed to the hub. Not a fast-gait source.

## S4. Energy-aware nominal gait selection for wheeled quadrupeds (arXiv 2601.10723)
[read: arXiv HTML full text.]
- Modified Go1, 16 kg, rubber tyres driven by Tmotor AK80-6 (Sec. II). Wheel radius only a symbol.
- Gait table (Table I), phases [FL? order as printed] / swing duty / frequency: Driving [0,0,0,0] / 0 / 0 Hz;
  Trotting [0, 0.5, 0, 0.5] / 0.4 / 1.2 Hz; Walking [0, 0.25, 0.5, 0.75] / 0.225 / 0.8 Hz. Actor observes an 18-dim
  gait vector (phase, frequency, duty, nominal wheel speeds; Eq. 4) and outputs residuals on phase (4), foot position
  (12), wheel speed (4); leg IK + PD, wheel PID. Gait choice = softmax over a learned power predictor.
- Reward weights (Table II): vx 2, vy 2, yaw 3, residual -0.3, orientation -2, vz -2, roll/pitch rate -0.05, joint acc
  -2.5e-7, torque -1e-5, action smoothness -0.01, collision -2, energy -1e-5.
- Commands only |vx| <= 1 m/s; selects driving for forward motion and trotting for yaw / lateral; "up to 35 %" energy
  saving vs fixed gait (abstract). No per-gait energy-vs-speed curve, no crossover speeds, no max speeds.
- (inference) Gait selection in the wheeled literature is driven by command direction and terrain, not by speed above
  the rim limit; I found no paper in this group that selects a stepping gait because the wheel is too slow.

## S5. ATRos (arXiv 2510.09980), Go2-W RL
[read: arXiv HTML full text. Not given: mass, wheel radius, reward weights, any speed number.]
- Go2W EDU, 16 DoF; actions: legs q_des = k_l a + q_ref, wheels target velocity k_w a; 57-dim proprioception; no clock
  ("Without giving predefined gait patterns"); rolls on grass, wheels only on stair descent, mixed on ascent.
- No speed numbers anywhere: useless for top speed; listed only so it is not re-searched.

## S6. Company specifications (all are manufacturer CLAIMS, not measured by anyone independent)
- **Unitree B2-W** [read: official page https://www.unitree.com/b2-w spec block]: "15km/h" max speed with footnote
  "realized in special configurations, in practice there is a speed limit for security purposes"; ~85 kg with
  battery; wheel diameter 225 mm; wheel max speed 50 rad/s; wheel max torque 40 N.m. Reseller pages disagree
  (5.56 / 6 m/s, 57 rad/s; e.g. top3dshop) and are not trusted; the 6 m/s figures look copied from the legged B2.
  (own arithmetic) rim limit = 50 x 0.1125 = 5.6 m/s; claimed 4.17 m/s = 0.74 of the rim limit -> rolling, not
  leg-added speed.
- **Unitree Go2-W** [read: official page https://www.unitree.com/go2-w]: "0~2.5m/s"; ~18 kg; "7 Inch Pneumatic Tire";
  max joint torque ~45 N.m; no wheel motor speed / torque given.
- **Deep Robotics LYNX M20** [read: https://www.deeprobotics.us/products/lynx-m20/]: "Maximum Speed (Lab-tested):
  5 m/s", "Safe Operational Speed: 2 m/s", 33 kg with battery; no wheel size or motor data. The older "LYNX Sport"
  page lists ">= 5 m/s", 30 kg (search snippet of https://www.deeprobotics.us/products/lynx/, page not opened).
- (inference) No manufacturer page I opened claims a speed above its wheel rim limit (the unverified RIVR 27 km/h
  press claim in S9 is the only possible exception), and none publishes
  a gait for top speed. The commercial "fast" numbers (4.2-5 m/s) are pure rolling on large wheels (radius
  0.11-0.14 m with 45-50 rad/s). DHAV-Hy's rim limit (0.086 m x 34 rad/s = 2.9 m/s) is about half of theirs; reaching
  6.4 m/s by leg sweep is outside anything these products document.

## S7. Hosseini, Rodriguez, Behnke, "State Estimation for Hybrid Locomotion of Driving-Stepping Quadrupeds", IEEE IRC 2022 (arXiv 2211.11390)
[read: full PDF, all 8 pages (text, equations 1-32, Figs. 1-7 captions, references). Video not watched.]
URL: https://arxiv.org/abs/2211.11390

Source says:
- Robot: MIT Mini Cheetah with actively driven wheels replacing the rubber feet; wheel radius 5 cm vs shank 19 cm
  (Sec. III); wheel motors 2.1 N m max torque, 2150 rpm, "theoretically allowing the robot to reach up to 40 km/h";
  +0.39 kg per leg, 12.5 kg total (from 10 kg) (Sec. VI). ODrive drivers, Hall encoder 84 pulses/rev.
- **Rim speed includes leg and base rotation (Eq. 5):** the wheel-induced contact-point velocity along x is
  p_dot_cpw,x = (theta_dot * cos(q1) + q2_dot + q3_dot + q4_dot) * r_eff, where theta_dot = base pitch rate, q2 = hip
  (thigh) pitch, q3 = knee, q4 = wheel joint, r_eff = effective radius (Eq. 4, r_eff = a_end - b_end sin(q1 + roll)).
  Text: pitch, hip and knee velocities "directly result in additional angular velocity of the end effector (i.e.,
  wheels)". Total contact velocity = leg kinematic part J q_dot (Eq. 2) + this wheel part (Eq. 6).
- Controller = Mini Cheetah convex MPC + WBC, gait from a periodic phase scheduler (trot, walk, pronk; Sec. IV).
  Driving and stepping are separated: stepping velocity v_g = p_dot - p_dot_w (Eq. 26), and the Raibert foothold
  p_symmetry = (t_stance/2) v_g + g_v (v_g - v_cmd_g) (Eq. 28) uses only the stepping part; the centrifugal term
  (h/2g) p_dot x omega (Eq. 29) uses the total velocity.
- Wheel controller: wheel velocity command q_dot = (1/r_eff) [R(p_dot_cmd + p_dot_corrective)]_x (Eq. 32) with a
  P-correction along the rolling direction (Eq. 30), plus feed-forward wheel torque tau = r_eff [R f]_x from the WBC
  reaction force (Eq. 31). Fig. 7: in a **bounding gait** on wheels the feed-forward torque reduced "unwanted wheel
  joint rotations" (speed of the bound not given).
- Results: **20 km/h (5.6 m/s) "while driving with wheels"** (Sec. VI); hybrid trot-while-driving with corrective side
  steps under kicks (Fig. 4); no speed reported for any stepping gait.

Inference for DHAV-Hy (marked):
- (inference) This is the cleanest published statement of our bookkeeping: ground speed of the stance wheel's contact
  point = rim term (pitch + thigh + knee + wheel joint rates) x r + leg kinematic term. When the leg rotates backward
  in stance (thigh rate negative in the sweep sense) the rim term of a wheel spinning forward grows, which matches our
  log: "absolute rim speed 3.66 m/s = 2.9-3.0 from the wheel joint + leg rotation" (own_measurements_4dec.md, sec. 1).
  The sign convention must be checked on our model (calf pitch rate adds to wheel spin when the leg swings backward
  about the hip with the wheel ahead/below the hip).
- (inference) Their separation of "driving velocity" from "stepping velocity" (Eq. 26) is exactly the split a teacher
  would need: rim part capped at ~2.9-3.7 m/s, stepping part = everything above. The Raibert foothold then uses only
  the stepping part. They did not push this to high speed: their fast number (5.6 m/s) is pure driving with a 225 rad/s
  wheel; the wheel was never the bottleneck.

## S8. Geilinger, Winberg, Coros, "A Computational Framework for Designing Skilled Legged-wheeled Robots", RA-L 2020 (ETH CRL) — THE ONE PAPER THAT MEASURES "STEPPING ADDS SPEED ABOVE A CAPPED DRIVEN WHEEL"
[read: full PDF, all 8 pages incl. Tables I-III, Fig. 3-4 captions, references. Not opened: the accompanying video,
the TOG 2018 "Skaterbots" paper [1] that holds the full TO formulation.]
URL: https://crl.ethz.ch/papers/skaterbotsRAL.pdf

Source says:
- TO: centroidal dynamics (Eqs. 1-2) + full kinematics (Eqs. 3-6), direct transcription, user-given footfall pattern
  (binary contact flags c), Coulomb friction, penalty method solved with Newton (Sec. II-A). Wheel model per end
  effector: wheel speed omega and orientation alpha as variables; no-slip in contact
  ((e_{i+1} - e_i)/h + omega x rho(alpha)) c = 0; passive wheels: f . t(alpha) = 0 (no force along the free rolling
  direction); "bound constraints on joint angles and velocities to account for motor limits".
- Hardware: 3D-printed quadrupeds, Dynamixel XM430-W210T / XM540-W150T servos for joints AND active wheels, Raspberry
  Pi, plans played open loop at 60 Hz (Sec. III-C). AgileBot = 4 joints + 1 actuated wheel per leg.
- **Table III, "measured max. speed" (each motion optimised to maximise speed, Sec. III-E):**
  AgileBot walking (wheels held at zero speed) 0.1483 m/s; AgileBot rolling (all feet in stance) 0.3380 m/s;
  **AgileBot walking & rolling 0.4762 m/s** (walking footfall pattern, wheels free to rotate "as best determined by the
  motion generator"); SwizzleBot (passive wheel, never lifts feet) 0.6897 m/s; SkaterBot (passive inline pairs, trot
  footfall) 0.9677 m/s.
- Quote (Sec. III-E): "the speed limit of the wheels imposes strict constraints on the overall movement speed of the
  robot." Skating is "more than twice as fast as AgileBot's roll-walking" with the same servos.
- SwizzleBot design study (Table II, target 0.3 m/s): mean joint speed 4.87 / 3.26 / 3.07 / 0.68 rad/s for 2 / 3 / 4 /
  5 motors per leg -> more leg DOF makes the swizzle far smoother.

Inference for DHAV-Hy (marked):
- (inference) Table III is the only measured evidence I found that **stepping on driven wheels raises the top speed
  above pure rolling when the wheel motor is the limit**: 0.4762 / 0.3380 = 1.41x. The mechanism is the one in our
  robot (stance leg sweeps backward while its wheel rolls at the cap). Our ratio is larger: 6.24 / ~2.9 (rim) =
  2.15x mean (own_measurements_4dec.md sec. 1), so DHAV-Hy already exploits this further than AgileBot.
- (inference) With wheel speed capped, passive skating beat driven-wheel roll-walking 2x on that robot, because the
  passive wheel has no speed limit and the leg servos make the thrust. DHAV-Hy cannot use this (wheels are driven and
  enforce a 33-35 rad/s damping cap; a stance wheel over its cap is braked, see section P below), but it says the
  wheel cap, not leg power, is what a fast hybrid gait must route around.

## P. Physics: a stance wheel driven faster than its motor allows; rim speed + leg rotation

### P1. Motor side (what "over-speed" does in a real BLDC drive)
[read: Microchip slide deck "Regenerative Braking of BLDC Motors" (Torres & Heath), pages 1-14 of 21, via local PDF
text extraction (https://ww1.microchip.com/downloads/en/devicedoc/regenerative%20braking%20of%20bldc%20motors.pdf).
Patents US 5,291,106 and US 9,884,548 seen only as search snippets (NOT opened): treat as unverified.]
- Slide 8 ("4-Quadrant Motor Operation"): to brake while still turning forward (quadrant 2) "the value of the back EMF
  generated by the BLDC motor should be greater than the battery voltage (DC bus voltage). This ensures that the
  direction of the current reverses, while the motor still runs in the forward direction."
- Slides 4-7: with all MOSFETs off, the body diodes rectify the motor's EMF onto the DC bus (Hurst motor at 1563 rpm,
  Ke 7.24 Vpeak/krpm -> 11.3 Vpeak, bus ~9.5-10 V in the Simulink plot).
- Slide 10: a 24 V-rated motor must turn at >= 3,400 rpm to generate 24 V; below that, the bridge must boost (PWM)
  for the motor to brake. Slide 14: ~26 V bus at 2000 rpm and 50 % duty with the bridge used as a boost converter.
- (snippet, unverified) US 5,291,106: above no-load speed "the induced voltage is greater than the battery voltage";
  US 9,884,548: bridge diodes rectify back-EMF if it exceeds the bus, over-speed can push bus voltage "to uncontrolled
  levels"; regeneration can be used "to facilitate automatic control of maximum vehicle speed".

Inference (marked):
- (inference) A wheel motor turned by the ground past its no-load speed is no longer a source of thrust: its back-EMF
  exceeds the supply, current reverses through the bridge and the motor produces braking torque roughly proportional
  to (omega - omega_noload) / winding resistance, limited by the drive's current limit. A linear "damping above
  33-35 rad/s" in our simulator is the simplest model of that; the real braking torque would rise steeply (it is set by
  winding resistance, not by the torque-speed line) until the current limit. So "stance wheel faster than its cap" =
  stance braking, which removes trunk momentum every stance. This is consistent with our own finding that the stance
  wheel joint sits at ~34-35 rad/s and extra speed must come from the leg (own_measurements_4dec.md sec. 1).
- (inference) The motoring curve stated for DHAV-Hy (14 N m stall, linear to 0 at 45 rad/s) gives only
  14 x (1 - 34/45) = 3.4 N m at 34 rad/s, i.e. ~40 N of rim force at r = 0.086 m per wheel: near the cap the wheel can
  barely push; at speed it is effectively a rolling support whose joint speed is pinned at the cap.

### P2. Kinematics: rim speed and leg rotation (bookkeeping)
- Source (S7, Hosseini et al. 2022, Eq. 5): contact-point velocity from the wheel = (pitch rate cos(hip roll) + hip
  pitch rate + knee rate + wheel joint rate) x r_eff. Source (rolling_in_the_deep.md sec. 3.1, Keep Rollin'): rim angular
  rate relative to ground = calf/wheel-frame pitch rate + wheel joint rate. Both say the same thing.
- (inference) Rolling without slip, contact point at rest: v_hub = (omega_wheel_joint + omega_calf_abs) x r, where
  omega_calf_abs = trunk pitch rate + thigh rate + knee rate (signs: all in the same pitch sense as forward wheel spin).
  Trunk speed = v_hub + (velocity of trunk relative to hub) = rim term + sweep term. The wheel joint cap limits only the
  first summand of the rim term; a calf that rotates "forward-spin-wise" during stance (its lower end moving backward
  relative to the hip while it pivots) adds to the rim term without any wheel motor speed. Our log: rim term 3.66 m/s
  at a wheel joint of ~34-35 rad/s (2.9-3.0 m/s) -> calf absolute rotation adds ~0.7 m/s; sweep adds 2.83 m/s
  (own_measurements_4dec.md). Two levers that do not touch the wheel cap: (a) more calf absolute rotation in stance,
  (b) more hub sweep relative to the trunk. Both come from thigh/knee motion in stance.
- (inference) Consequence for the evaluator's damping cap: if the cap acts on the wheel JOINT speed (relative to the
  calf), leg rotation in stance is free speed; if a policy's calf rotates the other way in stance, it costs rim speed.
  Check in our MJCF which quantity the 33-35 rad/s damping acts on (joint velocity, as is standard for a joint
  damping/actuator model) -- not checked here.

## S9. Other speed claims seen only second-hand (NOT verified; do not use as facts)
- Swiss-Mile / RIVR (ETH spin-off, wheeled ANYmal lineage): search snippets of press articles quote "6.2 m/s" (2021,
  "reinforcement learning driving"; techeblog / mikeshouts) and "27 km/h" (7.5 m/s) from a company race video post
  (Jan 2024); commercial RIVR ONE/TWO "up to 15 km/h". None opened. The 7.5 m/s claim conflicts with S1, which gives
  this lineage's hardware limit as 6.3 m/s (0.14 m x 45 rad/s) and a measured flat peak of 5.0 m/s; possible
  different wheel / gearing, not resolvable from what I read.
- A DIABLO paper's related-work text (ResearchGate snippet only) lists "ANYmal on Wheels (max speed of 10 m/s)" and
  "Unitree B2-W (max speed of 6 m/s)"; both conflict with S1 and S6 primary pages. Treat as wrong until a primary
  source is found.
- DIABLO (wheeled biped, 22.9 kg): official spec "2 m/s" per search snippet of en.directdrive.com (not opened).
  Ascento Guard: ~1.39 m/s patrol (The Robot Report, typo "1389 m/sec"; not opened). Tencent Ollie: no speed found.
  Tachyon 3 (arXiv 2312.08668, HTML read in full): MPC stepping/driving at low speed, no top-speed number.
- Not obtainable: Bjelonic et al. IJRR 2022 "Offline motion libraries and online MPC for advanced mobility skills"
  (no arXiv copy found; arXiv API rate-limited); Bjelonic, Klemm, Lee, Hutter "A survey of wheeled-legged robots"
  (CLAWAR 2022, Springer only); Lee, Bjelonic, Hutter CLAWAR 2022 RL chapter (Springer only); Roller-Walker paper
  bodies (see S2). Belli et al. Humanoids 2020 (arXiv 2107.07507) abstract only, not read further (CENTAURO-type TO,
  no speed numbers in the abstract).

---
# Synthesis by key question

## Q1. Which hybrid gaits do wheeled-legged robots use, and how is the gait specified?
### Takeaway
Published driven-wheel quadrupeds use: pure driving; hybrid walk / pace / trot / running trot with stance wheels
rolling (gait library with fixed timings); trot or bound on wheels with an MPC phase scheduler; or a clock-free RL
policy that drives and steps only when terrain forces it. None uses a gait designed for speed above the rim limit.
### Cited findings
- Gait library with fixed lift-off / swing-height / touchdown timings: drive, hybrid walk, pace, trot, running trot
  with flight (Rolling in the Deep; notes `rolling_in_the_deep.md`, Table I there: running-trot horizon 0.64 s).
- Online gait generator by leg "utilities": drive / static walk / trot chosen from linear + yaw command; max reliable
  speed 2.5 m/s (IROS 2021; `wheeled_wbmpc_ocs2.md`, Table I).
- Phase-scheduler trot / walk / pronk and a bound on wheels, Mini Cheetah MPC + WBC; driving and stepping velocities
  separated (S7, Eqs. 26-28, Fig. 7).
- Gait table as observation + residual RL: driving [0,0,0,0], trot [0,0.5,0,0.5] duty 0.4 at 1.2 Hz, walk
  [0,0.25,0.5,0.75] at 0.8 Hz (S4, Table I).
- Clock-free RL, no gait reward; rolls on flat, steps on slopes > 0.5 m/s command, trots on stairs (S1).
- TO with user footfall pattern and wheel-speed bounds; walking-and-rolling footfall (S8).
- Passive-wheel skating: swizzle (feet never lift) and trot-footfall skating (S8, S3); Roller-Walker swizzle (S2).
### Inferences
- (inference) For a blind 50 Hz clock-free policy, the RL line (S1) is the only one structurally like ours; its gait
  vocabulary emerged from tracking + regularisers. Anything faster has to be put in by a teacher or a reward term.
### Gaps
- No source specifies a bound / gallop on driven wheels with timing and speed; Hosseini (S7) ran a bound but reported
  no speed or timing.

## Q2. How does leg sweep add to rim speed; are there push-off / skating gaits on DRIVEN wheels that exceed the wheel limit?
### Takeaway
Only one measured case: AgileBot's "walking & rolling" was 1.41x faster than pure rolling with servo-capped wheels
(S8, Table III). The kinematic bookkeeping (rim term includes leg rotation) is written out in S7 Eq. 5 and Keep
Rollin'. No paper describes a high-speed push-off gait on driven wheels like DHAV-Hy's trot.
### Cited findings
- 0.1483 (walk) / 0.3380 (roll) / 0.4762 (walk + roll) m/s; "the speed limit of the wheels imposes strict constraints
  on the overall movement speed" (S8, Sec. III-E, Table III).
- Contact velocity from the wheel = (pitch + hip + knee + wheel rates) x r_eff (S7, Eq. 5).
- Passive skating needs wheels angled to travel; with wheels parallel to travel forward velocity is "effectively
  uncontrollable" (S3); Roller-Walker uses wheel angle as "the transmission" (S2, lab page).
### Inferences
- (inference) DHAV-Hy's trot (trunk 6.24 = rim 3.66 incl. leg rotation + sweep 2.83, own_measurements_4dec.md) is
  already a "walking & rolling" gait at 2.15x the wheel-joint rim speed, well beyond the only published ratio (1.41x).
  The literature offers no faster scheme to copy; the speed above the rim must come from more sweep x stance
  time or more calf rotation in stance (P2).
- (inference) Skating / swizzle cannot help: it needs passive wheels angled to travel.
### Gaps
- The SkaterBots TOG 2018 paper (full TO with wheel-speed bounds) and the video were not read; AgileBot's stride
  timing in the walk+roll motion is unknown.

## Q3. How do they handle a wheel speed limit?
### Takeaway
Mostly they do not hit it: commercial and ETH robots run at 0.74-0.79 of a large rim limit (5.6-6.3 m/s) and roll.
Model-based work treats it as a joint-velocity bound (S8). Nobody in what I read models stance-wheel over-speed braking.
### Cited findings
- Wheeled ANYmal: 45 rad/s x 0.14 m = 6.3 m/s limit, 5.0 m/s peak (S1). B2-W: 225 mm, 50 rad/s, claim 15 km/h (S6).
  Mini Cheetah wheels: 2150 rpm, r 5 cm, "theoretically ... 40 km/h", achieved 20 km/h driving (S7).
- TO: "bound constraints on joint angles and velocities to account for motor limits" (S8, Sec. II-A).
- Motor over-speed: back-EMF > bus voltage reverses current, braking while still turning forward (P1, Microchip
  slide 8).
### Inferences
- (inference) DHAV-Hy's rim limit (2.9 m/s) is unusually low relative to its target speed; its regime is not covered
  by the wheeled-legged literature. A stance wheel pushed past its cap brakes (P1); the policy should keep wheel joint
  speed at or just under the cap in stance and get the rest from leg rotation + sweep (P2).
### Gaps
- No paper found that reports what happens when a driven stance wheel is overrun at speed (slip vs braking data).

## Q4. Top speeds and controllers
| Robot | Speed | Mode | Controller | Source (what read) |
|---|---|---|---|---|
| Wheeled ANYmal (Keep Rollin') | 4 m/s | driving | ZMP MPC + WBC | rolling_in_the_deep.md |
| Wheeled ANYmal (Rolling in the Deep) | 2 m/s hybrid trot | hybrid | decomposed TO + WBC | rolling_in_the_deep.md |
| Wheeled ANYmal (IROS 2021) | 2.5 m/s reliable | hybrid | whole-body MPC (OCS2 SLQ) | wheeled_wbmpc_ocs2.md |
| Wheeled ANYmal (Sci. Robot. 2024) | 5.0 m/s peak flat | driving | RL (PPO teacher + DAgger GRU) | S1 full text |
| Mini Cheetah + wheels | 5.6 m/s (20 km/h) | driving | convex MPC + WBC | S7 full text |
| AgileBot (servos) | 0.476 m/s | walk + roll | offline TO, open loop | S8 full text |
| Roller-Walker | ~2.2 m/s | passive skating | scripted leg trajectories | S2 lab page only |
| B2-W | 15 km/h (claim) | driving | not published | S6 official page |
| LYNX M20 | 5 m/s lab-tested (claim) | not stated | not published | S6 official page |
| Go2-W | 2.5 m/s (claim) | not stated | not published | S6 official page |
### Gaps
- No published wheeled-legged robot reaches a speed above its rim limit at more than 1.4x; nothing near DHAV-Hy's 6.4 m/s
  on 2.9 m/s rims. Leaderboard teams' 7.2-8.2 Vmax on this robot is unexplained by the literature I read.

## Q5. Gait selection by speed: roll vs trot-on-wheels vs bound-on-wheels
### Takeaway
In the literature, selection is by terrain and command direction, with rolling preferred whenever possible for COT;
I found no source that selects a stepping or bounding gait because the wheel is too slow, and no bound-on-wheels speed.
### Cited findings
- COT at 2 m/s: driving 0.1 vs hybrid trot 0.2 (rolling_in_the_deep.md; wheeled_wbmpc_ocs2.md); gait generator cuts
  COT by up to 85 % by stepping less (wheeled_wbmpc_ocs2.md).
- RL stepping emerges only on steep slopes above 0.5 m/s command (S1). Energy-aware selection picks driving forward,
  trot for yaw / lateral (S4).
- Stepping + rolling beat rolling alone on speed when wheel speed is capped (S8).
### Inferences
- (inference) For DHAV-Hy the order is forced by the 2.9 m/s rim: roll below ~3 m/s (as the policy already does),
  stepping trot above. Whether a bound beats the trot on wheels is untested anywhere in the literature I read; our own
  context file records one failed planar bound search (pitch rate ~6.5 rad/s from the first front stance). A bound
  would let the hind legs sweep with the thigh (own_measurements_4dec.md sec. 3, item c), but no wheeled source
  supports or refutes it.
### Gaps
- No data on bound / gallop on driven wheels at any speed; no crossover-speed data between hybrid gaits.
