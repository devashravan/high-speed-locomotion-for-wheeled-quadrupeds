# 226 — Claude's independent literature search: cost-of-transport optimisation (objective 3)

Written before reading `226_codex_lit.md`. Links opened and read (abstract / HTML) unless marked.

## Shortlist

### C1. Nai, You, Cao, Cui, Zhang, Xu, Gao — "Fine-Tuning Hard-to-Simulate Objectives for Quadruped Locomotion: A Case Study on Total Power Saving", ICRA 2025. arXiv 2502.10956, https://arxiv.org/abs/2502.10956
- **What:** Unitree Go1. Battery current logged at 50 Hz on hardware; an LSTM maps motor torques + joint velocities to
  battery current (384 k real samples, 4 iterations x 6 elite policies); its prediction is a reward
  (r = r_sim - lambda x i_hat, lambda 0.5-5) for PPO fine-tuning from the sim-pretrained policy, with a KL anchor
  (0.2-1) to the previous best policy so the model stays in distribution; each round the top 6 candidates (by
  simulated reward) are tested on the robot and the best becomes the next anchor.
- **Numbers:** net battery power -28.4 / -27.0 / -24.2 % at 0.5 / 0.8 / 1.1 m/s (gross -19.6 / -20.3 / -19.4 %).
  The analytical proxy (sum max(tau dq + (r / k^2) tau^2, 0), i.e. exactly the mechanical + I^2 R model we planned)
  saved only 5-12 %, and its ranking of policies correlated **negatively** with real battery power for many
  policies. Observed change: front legs moved from pointing outward to closer under the body; smoother, lower
  torque profiles. Tracking error not reported (power counted only in segments within +-10 % of the command).
- **What we take:**
  1. Our electrical proxy is a **filter, not a judge**: it may rank stance candidates wrongly. The final pick between
     2-4 sim-qualified candidates must be made on hardware battery current, A/B alternating on the same robot
     (they swapped every 80 s), reporting **net** power (minus all-motors-idle draw) and gross.
  2. Log battery current + joint torques / velocities whenever the robot runs (any policy): that data trains a
     current model like theirs, which then replaces our hand proxy in sim.
  3. Their KL anchor = our copy anchor (lambda 1000): same design, keeps the student near the parent.
  4. Independent evidence that "legs closer under the body" lowers battery power at low speed, i.e. xTerra's remark.

### C2. Kanaan, Jomaa, Challita, Zaidan, Saab, Hussein — "Efficient and Robust Standing Postures of Quadruped Robots", Advanced Robotics Research 2026, e202500178, DOI 10.1002/adrr.202500178 (publisher page blocked; read via abstract and the first author's site, https://mak1711.github.io/)
- **What:** static-equilibrium + kinematics model of the quadruped; optimise body posture (and the distribution of
  load between legs, inside friction / contact limits) to minimise joint torques while standing, for a known payload;
  a **robust** version minimises torque under the worst case of a set of external loads from all directions, so the
  posture is not efficient in one direction and fragile in another. Gazebo + Unitree Go1, re-optimised at 10 Hz.
- **Numbers:** up to 50 % lower joint torque than position-controlled standing (scenario dependent); payload
  estimation error < 0.7 N with 3 kg.
- **What we take:**
  1. A **model-based starting point** for the stance box instead of a blind range: with the MJCF statics (mass,
     COM, legs) compute the torque-minimal nominal pose (hip side, thigh / calf for wheel x) for standing and cruise,
     subject to our constraints (wheel gap >= parent, track, support margin). Joint torque scales with the wheel's
     lever arm, so this tells us which way (and how far) X and H should move before any rollout.
  2. Score with the **worst case over loads**: our panel's pushes, 10 kg front / rear / side payload and slope act as
     that load set; a stance setting is judged by its worst cell, not the mean.
  3. Holding torque, not angle, is the target: our 1 m/s front hips hold ~4.5 Nm at ~+1 deg, so "hip at 0" and
     "low hip torque" need not coincide; the statics model shows where the zero-torque hip angle is.

## Runners-up (one line each)
- Yang et al., "Energy-Efficient Omnidirectional Locomotion for Wheeled Quadrupeds via Predictive Energy-Aware
  Nominal Gait Selection", arXiv 2601.10723 (2025): wheeled Go1 (16 kg), predicted power picks drive / trot / walk
  nominal gait + residual RL; up to 35 % less energy than fixed gaits, tracking comparable; power = |tau dq| only.
- Bjelonic et al., "Rolling in the Deep — Hybrid Locomotion for Wheeled-Legged Robots Using Online Trajectory
  Optimization", RA-L 2020: ANYmal on wheels, 4 m/s, CoT 83 % lower driving than walking (secondary source; not
  re-read). Supports keeping the rolling regime as long as speed allows.
- Aractingi et al., "Controlling the Solo12 quadruped robot with deep RL", Sci. Rep. 2023 (arXiv 2309.16683): power
  penalty = Joule (K^-1 (tau + tau_f)^2) + friction losses; > 30 % less power for slightly worse tracking.
- Runtime learning in the wild, arXiv 2503.04794: non-regenerative motor power max(tau w + L_cu tau^2, 0) as reward.
- Johnson et al., "Standing Self-Manipulation for a Legged Robot", IROS 2012: torque-variance-reducing posture
  controller, up to 90 % better standing power efficiency (X-RHex).
- Thermal residual policy, arXiv 2605.27046: Joule + driver + friction heat model for motor temperature.

## Not verified
- Per-speed numbers of Yang et al. (bar chart only). Kanaan's full text (403). Bjelonic's 83 % (secondary).
