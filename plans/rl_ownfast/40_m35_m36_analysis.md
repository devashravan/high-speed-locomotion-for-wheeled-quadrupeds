# 40: m35 @6500 and m36 @6797 on the 33-35 rad/s wheel, W1 results, and the next stages (4 Dec 2026)

The owner added two MoE-side checkpoints trained for the organisers' 33-35 rad/s wheel limit:
- m35 @6500 (`runs/m35_6500`): from m34 @6399, 101 updates, teacher rt3q10 (shake rule, slope rule, motor-rule trims).
- m36 @6797 (`runs/m36_6797`): from m35 @6698, 100 more updates, same task (`params/m36.env`).

Both have the same `deploy.yaml` as m22 (actor obs, actions, gains, 50 Hz unchanged).

The section on next stages is Claude's proposal. By the planning rule it still needs Codex's own plan and a discussion
round before anything is launched.

## How it was measured

- **Same battery for every policy:**
  - `run_sim2real.py`: delay jumps, drops and jitter; derating; kd; noise; bias; mismatch `mm_*`; the four wheel plants `w_*`; leg pushes.
  - `run_gate.py` under both braking laws.
  - `run_grass_battery.py`.
  - `run_multiseed.py --mid`.
  - `run_cmdsweep.py` at 0 / 10 / 15 / 20 ms.
- Every run uses the measured leg curve. All 1205 runs per policy were checked in their `run.log`.
- Every run uses the flipped braking law, except the gate's plateau rows. Noise is at training level.
- Seeds are matched across policies.
- **Wheel plants:**
  - D33 / D35: extra wheel damping, free spin 33 / 35 rad/s.
  - N33 / N35: weaker motor (no-load 36.4 / 38.9 rad/s), same free spin.
- **Partial screens:** arm c @5841 and R33 @119 were stopped on the owner's request. They have the wheel plants and part of the gate.
- **Summaries:** on the server in `analysis/m35_compare/` (`*.txt` for m35, `m36_*.txt` for m36).

## W1 results (plan 39), for context

All arms ran 500 iterations from m22 @5342 on the ramped wheel plant (40 → 33-35 rad/s), seed 42.

| arm | what it copies on fast rows | result |
|---|---|---|
| a | m22 only (PPO owns cmd > 3) | **no change from m22** at any checkpoint; PPO alone does not rediscover the sprint against the copy rows |
| b | r14d labels at cmd ≥ 5.5 | matches r14d within ~0.2 s on every plant and delay; inherits r14d's contacts (grass 28/96) and its slower 0 ms nominal dash (16.81 s) |
| c | m22 with wheel speed obs +4 rad/s (`wvel_wrap.py`) | fastest at 0 ms with no self-contact; 0.2-0.9 s slower than r14d at 20 ms; the +4 is a fixed offset, so it may not generalise past 33 rad/s (not tested) |

R33 (r14d warm-started on the 33-35 plant, 120 iterations) came out practically identical to r14d.

## Results

### 100 m on the 33-35 rad/s plants [s], 0 / 15 / 20 ms (2 seeds; S = self-contact; no falls in any dash)

| policy | D33 | D35 | N33 | N35 |
|---|---|---|---|---|
| **m36** | **18.0** / 18.5 / 19.3 | 17.6 / 18.2 / 18.9 | **17.8** / 18.3 / 19.0 | **17.4** / 17.9 / 18.6 |
| m35 | 18.1 / 18.6 / 19.3 | 17.7 / 18.2 / 18.9 | 17.9 / 18.4 / 19.0 | 17.4 / 17.9 / 18.6 |
| R33 @119 | 18.8 / **17.9 / 18.1** | 18.0 / **17.2 / 17.2** | 18.2 / **17.4 / 17.4** | 17.7 / **16.9 / 17.0** |
| r14d @89 | 18.8 / 18.0 / 18.3 S | 18.0 / 17.2 / 17.3 S | 18.3 / 17.5 / 17.6 S | 17.7 / 16.9 / 17.0 |
| W1 b @5841 | 19.3 / 18.0 / 18.3 | 18.2 / 17.4 / 17.5 | 18.5 / 17.6 / 17.8 | 17.8 / 17.1 / 17.2 |
| W1 c @5841 | 18.4 / 18.2 / 18.7 | **17.4** / 17.5 / 18.1 | 18.2 / 17.9 / 18.5 | 17.3 / 17.3 / 18.0 |
| m22 @5342 | 31.5 / 27.8 / 26.8 | 24.0 / 22.5 / 23.0 | 24.5 / 20.6 / 19.9 | 19.1 / 18.1 / 18.4 |

**Reading:**
- At 0 ms the m-line (m35 / m36, and arm c) is fastest: about 0.7 s better than r14d / R33 on D33.
- At 20 ms the order flips. m36 loses about 1.2 s between 0 and 20 ms, while R33 gets faster with delay. On D33 at 20 ms, R33 beats m36 by 1.2 s.
- The best policy at each delay is a different one. **No single checkpoint is best at both 0 and 20 ms on the new wheel.**

### Nominal robot (40 rad/s wheel), flip law

| | m36 | m35 | m22 | r14d |
|---|---|---|---|---|
| 100 m at 0 / 15 / 20 / 30 ms [s] | 16.77 / 17.45 / 17.96 / 20.21 | 16.76 / 17.43 / 17.99 / 20.27 | **16.54** / 16.80 / 17.41 / 19.15 | 16.86 / **16.36 / 16.43 / 16.65** |
| mid rms, 0 / 20 ms (multi-seed) | 0.28 / 0.28 | 0.33 / 0.34 | 0.19 / 0.44 | 0.04 at 20 ms |
| held at cmd 5.5 / 6.5 / 7 (0 ms) | 4.98 / 5.94 / 6.55 | 4.92 / 6.00 / 6.58 | 5.98 / 6.67 / 6.77 | 5.37 / 6.37 / 6.44 |
| obstacles, multi-seed (36) | 23 | **25** | 23 | 15 |
| grass self-contact runs (96) | 10 | 12 | **4** | 45 |
| payload multi-seed, falls of 85 | 32 | 34 | 36 | **20** |
| 30° slope falls (flip / plateau) | 1 / 2 | 0 / 1 | 0 / 0 | 0 / 0 |
| leg-push falls (12) | 2 | 2 | 4 | 3 |

- m35 and m36 undershoot every command from 5.5 to 6.5 by 0.5-0.7 m/s. This is probably the teacher's shake rule (it cuts commands above 3 m/s when the trunk shakes) together with the W-relative wheel bound.
- The undershoot is the same at every delay. Mid-speed tracking is therefore consistent but biased slow.

### Sim-to-real cases (flip law; t100 = 100 m time [s])

| case | m36 | m35 | m22 | r14d |
|---|---|---|---|---|
| wheel damping ×3, 0 / 20 ms | **17.9** / 19.2 | 18.0 / 19.2 | 30.3 / 26.0 | 18.6 / **17.9** |
| motor no-load −20 %, 20 ms | 21.2 | 20.8 | 22.0 | **19.9** |
| leg kd ×0.7, 20 ms | 20.8, self 3/3 | 20.7, self 3/3 | 20.3 | **16.7**, clean |
| sensor 10 ms + actuator 20 ms | 20.2, self 2/2 | 20.8, self 2/2 | 19.6, self 2/2 | **16.7**, clean |
| sensor 20 ms + actuator 20 ms | 21.5 | 22.2 | 20.8 | **18.8** |
| torque −30 %, 20 ms | 19.7 | 19.7 | 19.2 | **18.0** |
| delay jump 0 → 30 ms (12 runs) | **fell 1**, pitch 27° | pitch 47° | pitch 27° | pitch 18° |
| 10 kg corner payload, new plants | falls 2/2 every plant | 2/2 | 2/2 | 1/2 |

## What m35 / m36 fixed, and what is still open

**Fixed (against m22):**
1. **Wheel losses.** On the new plants and the damping ×3 mismatch there is no collapse: about 18 s instead of 30 s. Neither checkpoint relies on m22's wheel-speed-keyed sprint any more.
2. **Obstacles and leg pushes** are the best of all the policies tested.
3. **Mid-speed tracking no longer gets worse with delay.** It is biased slow, but stable.

**Open: sim-to-real.** Ordered by how likely each is to cost a run on hardware or in the hidden sim.
1. **Delay sensitivity.** The 20 ms dash costs about 1.2 s.
   - Adding low leg damping or sensor latency to the delay brings self-contacts on every run.
   - A jump to 30 ms delay pitches the trunk to 27-47°, and m36 falls once in 12.
   - r14d is clean on all of these. Its training had what the m-line does not:
     - weighted actuator delay 0/10/15/20/30 ms;
     - per-delay teacher rows;
     - kp randomisation ±15 %.
2. **Loaded corner stops.** These fall on every plant for every m-line policy. They are the biggest hidden-sim risk, because a fall is final.
3. **30° slope at 4-5 m/s.** m36 has new trunk-contact falls that m35 did not have.
4. **Battery sag at 20 ms.** With no-load −20 %, the dash takes 21 s. This compounds the delay cost.
5. **Grass contacts.** These are 10-12 of 96 runs, against m22's 4.

**Missing in training** (none of these are in the m-line events):
- per-joint kp / kd and torque spread;
- leg and wheel friction DR;
- leg battery sag;
- sensor delay and jitter;
- first-order motor lag;
- policy-rate jitter.

## Proposed next stages (Claude's proposal, to be argued with Codex before launch)

**Goal:** one checkpoint that is at least as fast as m36 at 0 ms and at least as fast as R33 at 20 ms, on all four plants:
- 0 ms ≤ 18.0 / 17.6 / 17.8 / 17.4 s;
- 20 ms ≤ 18.1 / 17.2 / 17.4 / 17.0 s.

The data says both are physically possible on this wheel. They have only been reached by different networks so far.

### Stage D1: delay-gated distillation into m36 (about 300 iterations)

- **Base:** m36 @6797, same task and copy rows as m36.
- **New:** on straight fast rows (cmd ≥ 5.5), the label depends on the robot's actuator delay. Training knows the delay per robot (`_xt_b1_lag`); the actor never sees it.
  - delay ≤ 5 ms: m36's own output, so the 0 ms sprint stays;
  - delay ≥ 10 ms: R33 @119's output, which is fast and clean at 10-30 ms on the new plants.
- **Training delay:** weighted at 0 / 10 / 15 / 20 / 30 ms = 0.25 / 0.15 / 0.20 / 0.25 / 0.15, as r14d.
- **Mid-speed rows** (cmd 2-5.5) under delay: R33's labels, which track within 0.1 m/s. This also removes m36's slow bias where R33 is better.
- **Why this should work:**
  - Arm b showed that R33/r14d labels transfer the delayed sprint in about 300 iterations, with no falls.
  - r14d itself already holds several per-delay behaviours in one network, so the actor can infer the delay from its 6-frame history.
- **Risk:** arm b also took on r14d's grass contacts (28/96) and lost 0 ms speed. Gating by delay and keeping m36's labels at 0 ms is meant to prevent both.
  - Watch grass contacts at every screen.
  - Stop if 0 ms gets more than 0.2 s slower.

### Stage D1-mirror: the same, with the bases swapped (parallel arm)

- **Base:** R33 @119.
- **Labels:** at delay ≤ 5 ms, m36's sprint on straight fast rows; R33's own labels elsewhere.
- This tests whether it is easier to teach the r-line the 0 ms sprint, or the m-line the delayed sprint.
- Same seed, same screens. Keep the better arm.

### Stage D2: sim-to-real robustness on the D1 winner (about 200-300 iterations, one family at a time)

1. **Actuator:** kp ±15 % (as r14d), kd ×0.7-1.3, per-joint gain and torque spread ±10 %, leg no-load ×0.8-1.0 for battery sag.
2. **Timing:** sensor latency 0-10 ms on top of actuator delay, a jump-and-hold delay schedule, policy-step jitter.
3. **Loaded corner stops:** the brake-and-hold rule teacher from plan 39 W2. It must be validated in closed loop first. A fix that only brakes softly, or creeps, fails.
4. **30° slope:** add m35's slope labels back on 25-30° tiles if m36's slope falls persist.

### Gates

**D1 (every plant, 2 seeds, then 4 seeds for promotion):**
- every plant at 0 ms ≤ m36 + 0.1 s;
- every plant at 15 and 20 ms ≤ R33 + 0.3 s;
- no dash falls or self-contact;
- grass self-contact runs ≤ 12/96;
- obstacles ≥ 23/36;
- mid rms ≤ 0.15 at 0 / 15 / 20 ms;
- payload falls not worse than m36.

**D2 (in addition):**
- no self-contact at kd ×0.7 + 20 ms, or at sensor 10 + actuator 20 ms;
- 0 → 30 ms jump with no falls and pitch < 25°;
- zero falls on the 10 kg corner stops and turns on all four plants;
- every D1 gate still holds.

## Hardware measurements that decide the checkpoint

- **End-to-end loop delay** (command to motor, plus sensor age). Below about 5 ms the m-line is faster; at 15 ms or more the r-line is faster.
- **Wheel spin-down.** A Coulomb plus viscous fit tells D (extra damping) from N (weaker motor).
- **No-load wheel speed at full and low battery.**
- **Total mass.** Robot plus payload, so the dash numbers can be scaled.

Until the loop delay is measured, the pair to carry is m36 (0 ms) and R33 (≥ 10 ms). D1 tries to merge them into one network.
