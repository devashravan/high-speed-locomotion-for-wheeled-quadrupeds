# rl_ownfast: Codex's plan, round 1 (29 Nov 2026), as returned (condensed by Claude, content unchanged)

Target: +0.10 m/s held and >= 0.25 s faster over 100 m on paired trials vs p2, no dash slowdown at 30 ms.
Base: p2 @2160 (actor, critic, estimator restored; optimizer moments and curriculum reset), task Phase4-ObjD2,
TrackBCPPO, 4096 envs, lr 2e-5.

Ranked changes
1. Corner-load turns and stops as complete manoeuvres: 15 % of resets get a paired command sequence + payload
   (10 kg at +-7, +-7, +14 cm), turns 1-5 m/s at +-0.5-1 rad/s both directions, 3-7 m/s steps to zero; bypass
   `straight_above_vx` only there. Evidence: critique 3.1. Success: zero falls on mirrored turn / stop grids, 3 seeds;
   >= 60 % of commanded yaw and speed in turns; < 0.2 m/s within 2 s of a stop.
2. Flipped braking law on 75 % of resets (`measured_leg.py::measured_leg_limits`), `XT_B_TERM_ALL=1`, plus an
   extension-only squared hinge on knee speed above 11 rad/s sampled at the physics rate (~10 % of sprint tracking
   reward). Evidence: braking plan sections 6-7 (front knees 13-21 rad/s at unload). Success: 0 of 36 contacts or
   falls at 30 ms, >= 51 of 54 flipped-law obstacle passes.
3. Leg Kp 0.85-1.15 per episode, half of sprint resets nominal; keep the 0-30 ms delay. Evidence: critique 3.2.
   Success: held-out Kp 0.8 / 1.2 at 0 and 30 ms, zero contacts, no loss of worst-cell held speed; at 40 ms a
   180 mm minimum same-side wheel-centre gap.
4. Standing and creep: sample zero, +0.25 / +0.5, -0.5 m/s; replace the p2 stand anchor with
   `estimator.py::stand_bc_loss`, add a wheel-speed cost at zero, taper to avoid chatter. Success: drift <= 10 cm in
   10 s with noise and with each 10 kg corner load; error <= 0.15 m/s on the creep grid.
5. Speed from one measured rear-knee change: the phase-gated rear swing fold (`kfr=0.12`, s3a / s3b line), probed on
   the promoted recovery checkpoint and distilled only if it passes dash, push and obstacle screens under the
   flipped law. Evidence: s3a +0.048, s3b +0.116 m/s peak (CHANGES.md 29 Nov).
6. Leg kicks only if the core gates are on track: one sampled thigh / calf / wheel per event (the existing event
   applies the full force to every selected body), 10 % of episodes, 100-150 N rising to 200-250 N.

Method: stage 1 recovery (changes 1-3) 10 critic + 80-120 actor updates, screens every 10 from update 40, stop at
60 if neither flipped clearance nor loaded manoeuvres improve; stage 2 creep 40-60; stage 3 sprint 60-100; optional
stage 4 leg kicks 40-60. Relax BC on manoeuvres that need new behaviour.

Not fixing: lateral stepping, full reverse, sprint yaw accuracy, exact track width, sprint-to-reverse, stacked
bars + payload; the 6.5 m/s donor (lost push and obstacle passes); global posture / impact penalties.

Failure modes to watch: PPO learns to slow down (check speed by command and payload, `jbc_grad_ratio`,
`jbc_grad_cos`, `kl_ppo`); wrong envelope in the simulator (requested vs applied torque against signed knee speed);
the student copies the sprint but loses recovery (flat vs obstacle / push at the first sprint screen).
