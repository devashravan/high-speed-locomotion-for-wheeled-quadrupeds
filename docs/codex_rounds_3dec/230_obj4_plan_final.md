# Objective 4 — sim-to-real robustness in simulation: final plan (Claude + Codex, rounds 228-229, 3 Dec)

Team lead's items: "1. sim2real (more important than sim2sim) and sim2sim papers implement." and "7. Self contact in
latency continuously fluctuating between 0 to 20 ms." Base: m18v @4724 now; qualification on the settled
objective 2 / 3 student. Rules that bind every step:
- **No speed may be traded**: dash peak, sustained speed and 100 m time, paired with the parent, at 0 ms, fixed
  20 ms and jitter; a reproducible loss vetoes acceptance; gains welcome.
- **Bars, steps and the mixed course count for nothing.** Obstacle cells are uneven 4 / 8 cm and blocks up to
  10 cm.
- **Too much domain randomisation hurts** (xTerra's remark; Xie et al. and Tan et al. measured it). The default is
  zero new randomisation, and existing over-wide ranges are candidates to narrow.
- No kp / kd / actuator changes in deploy.yaml; torque <= 95 % of the DC envelope; wheel target <= ~41 rad/s.

## Evidence so far (m18v, evaluator, noise seeds 0-5; `collab/obj4/lat_base.py`)
| cell | fixed 0 ms | fixed 20 ms | delay resampled every action, uniform 0-20 ms |
|---|---|---|---|
| 100 m dash, command 7 | 6.900 m/s, 16.53 s, closest pair calf-trunk ~40 mm | 6.373, 17.43 s, calf-trunk ~39 mm | 6.655, 17.13 s; **same-side front-rear wheels at 13.5 / 14.8 / 18.4 / 24.0 mm in 4 of 6 seeds** |
| 6 cm uneven, 5 m/s | 0 contacts | **2 of 6 self-contacts** | 0 contacts |
| turn (3, 0, 0.5) | wz 0.50 | 0.51 | 0.51 |
Training today holds **one fixed delay per episode** (0 / 10 / 20 / 30 ms), so the policy has never seen a delay
change inside a run. Jitter brings exactly the front-rear wheel pairs of item 7 close; no contact yet in 6 seeds.

## Literature (the bounded list that closes item 1)
| paper | what we take |
|---|---|
| Xie et al., "Dynamics Randomization Revisited", ICRA 2021 (arXiv 2011.02404) | randomisation neither necessary nor sufficient; it made the trot conservative (max 0.9 vs 1.1 m/s); latency-only randomisation (<= 20 ms) gave tolerance to 32 ms. Sensitivity first, randomise only what breaks |
| Tan et al., "Sim-to-Real: Learning Agile Locomotion for Quadruped Robots", RSS 2018 (arXiv 1804.10332) | measured motor model + latency; one-factor sweeps exposed a nominal-performance cost of randomisation. Use one-factor sweeps to pick ranges |
| Dai, Liu, Tang, "Robust Locomotion Control of Quadrupedal Wheel-Legged Robots via Contrastive History-Aware RL", Machines 2026 | blind wheel-legged robot; delay resampled every control tick, previous target held until the new one is due. Our first training change |
| Sandha et al., "Sim2Real Transfer for Deep RL with Stochastic State Transition Delays", CoRL 2020 | randomising varying delays is weaker than giving the policy the delay (Time-in-State: real car 20 / 17 / 13 vs 11 / 7 laps of 24 at 20 / 60 / 100 ms). **Not implementable** without a measured delay at inference (no hardware); we take its lesson instead: train on varying delay, not only fixed |
| Hwangbo et al., Science Robotics 2019 (actuator network) | **not possible** (needs logged hardware trajectories); our stand-in is the organiser's measured (dyno) leg curve with mirrored braking, already in the evaluator, plus the torque-scale sweep in step 2 |

## Steps
1. **Evaluator extensions** (a copy, never the official one): correlated action jitter (delay redrawn with
   probability 1 - exp(-20 ms / tau) per tick, tau 100 and 500 ms, held between draws); buffered proprioception delay
   (gyro, gravity, joints; fixed 10 / 20 ms and 0-20 ms jitter); timestamps of sensor sample, target issue and
   application; **wheel-to-wheel distance for the same-side pairs at every physics step** (the evaluator's "min
   clearance" picks any pair, e.g. calf-trunk).
2. **One-factor sensitivity sweep on m18v** (Xie / Tan), on the training machine, 12 fresh seeds per cell, cells =
   100 m dash, turns, braking 7 -> 0, 250 N push at top speed, uneven 4 / 8 cm, blocks 10 cm; factors one at a time:
   per-tick jitter 0-10 / 0-20 / 0-30 ms, correlated jitter, observation delay, leg torque x 0.8 / 0.9 / 1.1, kp / kd x
   0.8 / 1.2 (evaluator only), encoder bias x 2, friction endpoints. Output: which factor causes contacts, falls, near
   misses or speed loss, and at what level. Also replay the 6 cm uneven fixed-20 ms contacts to find their cause.
3. **Fix only what broke.** First and expected: **per-tick action jitter 0-20 ms in training** (Dai: resample each
   policy tick, hold the old target until the new one is due), mixed with the existing fixed episode delays and a
   clean sprint share. Torque scaling 0.9-1.0 by episode only if step 2 finds a failure in that range. Correlated
   jitter and observation delay stay test-only unless an isolated failure appears inside the 0-20 ms band the team lead specified (item 7); 0-20 ms is our stand-in for the unknown real timing.
   Consider narrowing the friction floor and the 30 ms delay tail.
4. **One student for objectives 2 + 3 + 4**: teacher = m18v + the objective-2 calf rule (+ the objective-3 stance rule
   once qualified), environment = m18v's recipe + the accepted objective-4 changes, copy stage from the parent, then
   every gate of all three objectives on the exported policy.
5. **Gates** (training machine, parent and student paired, shared scenario / noise / jitter draws, 12 fresh seeds per
   cell and mode, modes = 0 ms, fixed 20 ms, per-tick 0-20 ms jitter):
   - zero self-contacts, falls or missed finishes in every gated cell and mode (correlated and observation-delay
     modes on dash and braking too);
   - under jitter, the worst same-side wheel-to-wheel gap >= the parent's same-cell fixed-20 ms minimum minus 3 mm
     (floored at 3 mm; parent's 0 ms value if it contacts at 20 ms);
   - no new body contacts, no lost battery passes (bars / steps / mixed excluded), yaw / stopping / push recovery not
     worse;
   - speed: paired peak, sustained speed and 100 m time in all three modes, no reproducible loss.
6. **Close** when the gates pass and the paper list is exercised: Xie / Tan sweep done, Dai jitter trial done, the
   Sandha and Hwangbo recorded as not implementable without hardware, with the stand-ins used.

## No hardware (team lead, 3 Dec: "this is not possible we dont have the hardware")
Everything closes in simulation. Unknown real timing and actuator response are covered by ranges, not by
measurement: delay 0-20 ms fixed and jittered (item 7's own band, plus 30 ms as stress), leg torque x 0.8-1.1,
kp / kd x 0.8 / 1.2 in the evaluator only, the organiser's measured leg curve. Claims are worded as "robust
in simulation across these ranges", never as hardware results.
