# 228 — Claude's independent literature search and plan for objective 4 (sim-to-real robustness in sim)

Written before reading `228_codex_plan.md`. Base: m18v @4724 (+ objective 2 / 3 rules once settled).

## Part A — literature: my two

### C1. Xie, Da, van de Panne, Babich, Garg — "Dynamics Randomization Revisited: A Case Study for Quadrupedal Locomotion", ICRA 2021 (arXiv 2011.02404, https://arxiv.org/abs/2011.02404; full text read)
- **What:** Laikago; ablations of what matters for transfer (dynamics randomisation, PD gains, observation choices,
  latency), sim-to-sim tests (max mass, P gain, latency, lateral push, slope a policy tolerates) and sim-to-real.
- **Numbers:** transfer worked **without** dynamics randomisation; randomisation was "neither necessary nor
  sufficient". A trot trained with dynamics randomisation was more **conservative: max speed 0.9 vs 1.1 m/s**
  without it (sim and robot). Policies without latency randomisation failed above **17 ms**; randomising **only
  latency (up to 20 ms) gave tolerance up to 32 ms**, in sim and on the robot. Their robot's real latency < 4 ms, so
  latency randomisation there bought robustness they did not need and cost performance elsewhere.
- **What we take:** (1) a **sensitivity-first** protocol: measure which sim-to-real parameters actually break m18v
  (a one-at-a-time / Morris screen over perturbation ranges, exactly our SSD stage 3 tool turned on the plant instead
  of the rule), and randomise / fix only those; (2) every robustness change gets a paired **speed** check, because
  broad randomisation measurably lowers top speed (this is the team lead's no-speed-loss rule, with evidence);
  (3) latency is the one parameter where randomisation clearly paid; we need the robot's real latency figure.

### C2. Sandha, Garcia, Balaji, Anwar, Srivastava — "Sim2Real Transfer for Deep Reinforcement Learning with Stochastic State Transition Delays", CoRL 2020, PMLR 155 (https://proceedings.mlr.press/v155/sandha21a.html; full text read)
- **What:** models execution latency and sampling interval as random, with step-to-step jitter; compares domain
  randomisation of the delays (DR) with Time-in-State (TS): the measured latency and sampling interval appended to
  the observation. HalfCheetah, Ant, DeepRacer sim and a real 1/18 car.
- **Numbers:** performance degrades with delay variation even with DR. Real car, laps completed of 24 at execution
  latency 20 / 60 / 100 ms: **TS 20 / 17 / 13 vs DR 20 / 11 / 7**; TS slowed itself as latency grew (1.50 -> 1.40 m/s)
  while DR held speed and crashed more. Appendix E tests delays varying within an episode.
- **What we take:** (1) the team lead's item 7 (delay fluctuating 0-20 ms within a run) is the regime where plain
  per-episode delay randomisation is weakest; our training holds one delay per episode, so the policy has never seen
  jitter; (2) cheap first fix = per-step jittered delay in training (no new observation); (3) the stronger fix is to
  give the policy the delay (time-in-state); on our robot that needs a measurable latency on hardware (timestamps of
  the action reaching the drivers), so it is a hardware question to raise now; (4) their TS policy traded speed for
  robustness automatically, which we must watch.

### Runners-up (one line each)
- Hwangbo et al., "Learning agile and dynamic motor skills for legged robots", Science Robotics 2019: actuator
  network from real data; the standard for actuator modelling (not re-read).
- Bjelonic, Tischhauser, Hutter, IJRR 2026 (PACE, arXiv 2509.06342): fit joint inertia, damping, friction, bias and
  one global delay from ~20 s of in-air encoder data; competitive with the actuator network (secondary summary).
- "Reinforcement Learning for Blind Stair Climbing with Legged and Wheeled-Legged Robots" (Ascento), arXiv 2402.06143:
  reusing the previous state with p = 0.5 emulates ~20 ms delay; without it high-frequency oscillation, joint speeds
  up to 15 rad/s vs <= 1.5 with it (secondary summary).
- "Extending the speed limit of quadrupedal locomotion via refined actuator modeling and adaptive command
  scheduling", arXiv 2609.13289: voltage coupling + magnetic saturation as torque limits; 100 m in 11.67 s, peak
  11.65 m/s (secondary summary): relevant to our measured torque-speed curve at sprint.
- Sumarac, dr-ablation-study (GitHub, Go2, sim-to-sim only, not peer reviewed): leave-one-out DR; without latency
  randomisation > 60 % collapsed at 100 ms.

## Part B — plan

### 1. Gaps to cover, ranked by expected hardware risk for this robot
1. **Latency and its jitter** (item 7): action delay drifting 0-20 ms within a run; also observation delay
   (IMU / encoder timestamps) and dropped / repeated frames. Highest risk: our sprint is a near-flight gait whose
   timing is tight, and we already lose 0.5 m/s and get wheel brushes at fixed 20-30 ms.
2. **Actuator model at speed**: the measured torque-speed curve, mirrored braking, joint friction / damping, motor
   strength spread (+-10-20 %), joint stops; the sprint uses the thighs at ~97 % of the limit (p99).
3. **Sensors**: IMU bias / noise / saturation at impacts, encoder bias (already in training), wheel slip on real
   grass.
4. **Mass / COM / inertia** and payload (already randomised; payload is objective 5).
5. **Ground**: friction (already 0.04-1.5), compliance / damping of real turf (football pitch model exists).
Out of scope for sim: thermal derating, battery sag (note for hardware).

### 2. Test protocol
- **Sensitivity screen on the parent first** (Xie): one perturbation at a time at 3-4 levels each (latency jitter
  0-10 / 0-20 / 0-30 ms; observation delay 0 / 1 / 2 frames; frame drop 0 / 5 / 10 %; leg torque x 0.8 / 0.9 / 1.1;
  joint friction / damping x 0.5 / 2; IMU bias; encoder bias x 2), cells dash 0 ms, bars 10 cm, mixed, braking,
  push, turn, 6 noise seeds each (obstacles always >= 6 seeds, judged on the training machine only). Output: which
  parameters create falls / self-contacts / speed loss and at what level. Then a Morris screen only if interactions
  look likely (latency x torque is the obvious one).
- **Gate (item 7):** delay resampled every action uniform 0-20 ms (and a slow drift variant: a random walk between
  0 and 20 ms with ~0.5 s correlation), on dash, obstacles, turning, braking, pushes: **0 falls and 0 self-contacts
  over >= 6 seeds per cell**; peak / 100 m time compared paired with the parent at fixed 0 and 20 ms.
- Always paired speed: dash peak and 100 m time at 0 / 20 ms, against the parent on the same seeds.

### 3. Fixes, in order
1. If jitter breaks things: **per-step jittered delay in training** (mix of per-episode fixed and per-step resampled
   0-20 ms, plus 0-1 frame observation delay), as a copy stage on the settled teacher (objectives 2 / 3 rules), so
   speed stays anchored by the copy term; PPO sees the jitter. This is the one new randomisation we add, per Xie.
2. Actuator spread only if the screen shows sensitivity (torque x 0.9 is the likely one at sprint).
3. If the policy still needs to know the delay: time-in-state (Sandha) is a hardware-interface change; raise it with
   the team now, decide after hardware latency is measured.
- Distillation: one student for objectives 2 + 3 + 4 (rules as teacher, jitter / sensitivity randomisation as the
  environment). Retention checks on every earlier gate and on speed.

### Team lead's note (3 Dec, while this was being written)
"xTerra also said that too much domain randomization hurts." Same finding as Xie et al. (conservative policies,
lower top speed). So the default is **no new randomisation**; each one must earn its place in the sensitivity
screen (a measured failure on the parent) and pass the paired speed check. Existing ranges that are wider than the
hardware needs (e.g. friction down to 0.04, delay up to 30 ms) are candidates to narrow, not to widen.

### 4. Closing and hardware
- Close when the item-7 gate passes with no paired speed loss and the bounded paper list (Xie, Sandha, PACE /
  actuator net, Ascento delay trick) is implemented or explicitly ruled out with a measurement.
- Hardware: measure end-to-end latency and its jitter (timestamps sensor -> action -> driver), motor constants and
  friction (PACE-style 20 s in-air log), IMU noise; these replace our assumed ranges.
