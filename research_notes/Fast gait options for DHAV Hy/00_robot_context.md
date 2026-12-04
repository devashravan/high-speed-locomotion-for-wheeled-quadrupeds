# Context for every researcher: the robot, what is measured, what is already read (4 Dec 2026)

## The question
A faster gait ("gear 3") for the DHAV-Hy wheeled quadruped, to switch on only when the commanded speed is above what
the current gait reaches. The team lead does NOT want a high-flight gait (the teammate's flying trot is 54-66 %
airborne with 3x body-weight impacts: rejected as not deployable). A bound with its natural nose pitching is
acceptable; pitching is not acceptable in the trot. Decide: which gait, and how to get it (a teacher gait that is
distilled, or pure reward training, or something else).

## Robot (from the MuJoCo model; simulation only, there is no hardware)
- 22.9 kg; trunk 8.1 kg; each leg 3.71 kg (hip 0.95, thigh 1.46, calf 0.74, wheel 0.56) -> 65 % of the mass is legs.
- Leg: hip abduction, thigh, knee (calf), driven wheel at the foot (r = 0.086 m). Thigh 0.250 m, knee-to-axle 0.221 m.
  Hip-to-hip 0.447 m. Hip-to-axle 0.355-0.364 m at the default pose, 0.428 m max. Whole-robot pitch inertia 1.27 kg m2.
- Leg inertia about the thigh axis ~0.17 kg m2 (heavy distal mass: calf + wheel + wheel motor) -> slow swing.
- Motors (joint side, measured dyno curve): thigh / hip 38.7 N m plateau to 9.9 rad/s, zero at 24.3 rad/s; knee 77.4 N m
  plateau to 5.0 rad/s, zero at 12.2 rad/s (same motor, 2:1 extra gear). Braking is the mirrored curve (zero torque past
  no-load in either direction). Wheel: 14 N m stall, linear to 0 at 45 rad/s, and an "actual max speed" of 33-35 rad/s
  enforced as damping -> rim speed about 2.9 m/s; a wheel on the ground rolling faster than that is braked.
- Control: one blind neural policy at 50 Hz (6 frames of proprioception history, no clock / phase input allowed, no
  contact sensors, no exteroception), PD position targets on legs (kp 40, kd 1, fixed, must not change), velocity
  targets on wheels. Deploy contract fixed (observation list fixed).
- Rules: every joint may be at >= 95 % of its torque limit for < 35 % of the dash; same-side front and rear wheels must
  not come closer than now (they nearly touch at speed); no self-contact; no falls.

## What the current best policy does (m36b @6997, wheel limit 34 rad/s, flat 100 m, command 7 m/s)
- Peak trunk speed 6.37-6.41 m/s, 100 m in 17.7 s. Gait: trot (diagonal pairs), ~4.1 strides/s, ~15 % of the time
  airborne, stance ~50 ms. Speed = wheel rim speed (2.9) + backward sweep of the stance leg (~3.5 m/s, thigh ~8-10
  rad/s). Below ~3 m/s it only rolls on its wheels.
- Motor use: knee at >= 95 % of its limit 34-35 % of the dash (the binding limit), almost all of it in the SWING
  reversal (flexing the knee to clear the ground and re-extending), not in the push. Thighs 20 % (room), wheels 22-30 %.
- Scoreboard metric "Vmax" = the trunk's instantaneous peak forward speed (not the mean). Measured on this robot: the
  trunk is only 35 % of the mass, so when legs sweep back together the trunk surges ahead of the centre of mass:
  trot peak = mean x 1.02-1.03; front and rear pairs a quarter stride apart ~ +10 %; all legs in step ~ +13-16 %
  (rig estimates; the in-step ones were not validated on the free robot).
- Earlier own results: a level-trunk trot rig search (CMA-ES, open-loop) gave a thrust limit of 7.0-7.7 m/s for a trot
  (old wheel, 40 rad/s); a pronk 5.4; a bound was searched once on a planar rig and NOT found (every pattern fell within
  0.35 s; cause seen: the first front stance alone gives the trunk ~6.5 rad/s of pitch rate). Pure-reward attempts to get
  other gaits (contact-template reward, clock-free) bought no half-bound in 750 updates, and pure PPO fine-tunes have
  repeatedly lost the gait or slowed down. What works in this project: a "teacher" (the trained policy wrapped by
  hand-written rules, or any controller with privileged simulator state) whose actions the student copies
  (behaviour cloning inside PPO, DAgger-style), on selected rows.
- Leaderboard: other teams reach Vmax 7.2-8.2 m/s on the same robot (how is unknown).

## Already read in full by this team (do not re-summarise; build on them)
Notes for each are in `D:\inter iit\collab\obj5\paper\notes\` (hound.md, dial_mpc.md, bogdanovic.md, swing_retraction.md,
walk_these_ways.md, opt2skill.md, crocoddyl_aligator.md, rapid_locomotion.md, spot_distmatch.md, cheetah2_bounding.md,
tedrake_limit_cycles.md, multi_amp.md, rolling_in_the_deep.md, horizon_centauro.md, mjpc.md, ifm.md, opt_mimic.md,
wheeled_wbmpc_ocs2.md, ci_collocation.md, symmetry_gaits.md) and the long write-up
`C:\Users\acer\Desktop\Gait_Optimization_Papers.md` (BlackPanther2 10.7 m/s papers, KAIST Hound, DIAL-MPC, Bogdanovic,
swing-leg retraction, MIT Cheetah 2 bounding). Earlier reports: `reports/Fast legged gait RL literature.md` (7 Nov) and
`reports/Clockfree gaits contact and energy.md` (4 Nov) in `D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\`.
You may read any of these as background.

## Rules for the research (the team lead's words: "dont hallucinate", "must be read carefully not just the abstract")
- Read each source IN FULL (paper body, methods, appendix / supplementary, and for code the actual reward / gait files).
  For every source say exactly what you read and what you could not open. If you only saw an abstract, say so and do
  not draw conclusions from it.
- Every number needs its source and place (section / table / equation / file and line). No numbers from memory.
- Separate clearly: what the source says, and what is your own inference for this robot.
- To the point: facts, numbers, mechanisms, implementable details (reward terms with weights, gait timing, phase
  offsets, duty factors, flight fractions, stride frequencies, Froude numbers, controller structure). No padding.
