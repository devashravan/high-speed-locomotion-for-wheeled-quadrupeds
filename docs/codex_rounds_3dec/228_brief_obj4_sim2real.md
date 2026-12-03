# 228 — Objective 4 (sim-to-real robustness in simulation): independent literature search + independent plan

Write `228_codex_plan.md`. Do both parts yourself, independently of Claude (who does the same in parallel); we then
exchange, debate (229) and write the final plan (230) for the team lead. Planning only: no code edits, no launches,
no git, no ssh. Web search allowed and expected for part A.

## The objective (`collab/220_objectives_final.md`, row 4)
Team lead's items, verbatim: "1. sim2real (more important than sim2sim) and sim2sim papers implement." and
"7. Self contact in latency continuously fluctuating between 0 to 20 ms." Agreed scope: literature sim-to-real
techniques applied in sim (latency, actuator, sensor, randomisation ranges); latency drifting 0-20 ms within a run
is the first concrete gate; on the settled gait (after objectives 2 / 3); item 1 needs a bounded paper list so it
can close. Sim-to-sim (objective 1) is closed: training sim vs evaluator agree except a known sprint gap
(5 ms step + implicitfast integrator), accepted by the team lead.

## Facts
- Base: m18v @4724 (package `collab/sub_m18s/m18v_4724`). Blind policy, 50 Hz, 6-frame observation history
  (gyro, gravity, joint pos / vel, last action, commands), PD legs + velocity-controlled wheels, measured leg
  torque-speed curve with mirrored braking in the evaluator. Rules: no kp / kd / actuator changes in deploy.yaml,
  torque <= 95 % of the DC envelope, wheel target <= ~41 rad/s, **no speed may be traded** (team lead today: speed
  must drop as little as possible, gains welcome; he will push the dash past 6.9 m/s later).
- Training randomisation today (`xterra_loco/mjlab/tasks/velocity/config/dhav1w/env_cfgs.py`, phase recipes in
  `collab/m18s/phase4_arm21s_env_cfg.py`): wheel friction 0.04-1.5; trunk mass -1..+3 kg and COM +-25 / 25 / 30 mm
  (pseudo-inertia); random push velocities every 1-3 s; encoder bias (actor sees biased joints), observation noise;
  measured leg motor law; payload cases (10 kg) in some stages; **actuator delay = one fixed value per episode,
  0 / 10 / 20 / 30 ms (p 0.2 / 0.2 / 0.3 / 0.3), held for the whole episode**; no PD-gain randomisation.
- Evaluator (`D:\inter iit\rith-eval-local\scripts\eval_scenario_dhav1w.py`): `--latency-ms LO HI` resamples the
  delay uniformly for every action (the team lead's "continuously fluctuating"); `--obs-noise`, `--encoder-bias`,
  `--kp-scale / --kd-scale / --torque-scale`, friction, pushes, payload. Team battery group G = latency 10 / 20 /
  30 ms, noise + bias, kp / kd x 0.8 / 1.2, torque x 0.8 at max speed.
- Known: m17a-line models get self-contacts (front-rear wheel brushes) mainly at fixed 20-30 ms; at 20 ms the dash
  costs ~0.5 m/s peak (6.37 vs 6.90). Latency jitter baseline on m18v is running now (I will add it in 229).
- Objective 2 found that a rate limit on leg targets causes new self-collisions on 10 cm bars (the parent's fast
  recovery swings are needed); a jolt-release gate is being tested. Objective 3 plans stance operators below 4 m/s.

## Part A — literature (independent)
Search sim-to-real for legged / wheeled-legged RL with emphasis on: actuator latency and **time-varying / jittered
latency** (training and evaluation), actuator networks / motor models, observation delay and history length,
randomisation range design (too wide vs too narrow), and evaluation protocols that predict hardware failure. Shortlist
the **2 most relevant papers for our problem** (full citation, verified link, what they did, numbers, exactly what we
take), up to 5 runners-up in one line each. Mark anything unverified.

## Part B — plan (independent)
1. The bounded list of sim-to-real gaps we should cover in sim, ranked by expected hardware risk for this robot.
2. Test protocol: which perturbations, ranges and combinations (incl. latency jitter 0-20 ms, its correlation
   time, observation vs action delay), which cells (dash, obstacles, turning, braking, pushes, payload), seeds,
   pass / fail gates. How to avoid the "single noise-free trajectory" trap and the laptop-vs-training-machine chaos
   on obstacles (we judge obstacles over >= 6 noise seeds).
3. Fixes: training changes (randomisation of latency per step / per episode, actuator-model randomisation, history,
   etc.) vs the teacher-rule + distillation route we use (SSD), and how to keep the speed. What gets distilled
   together with objectives 2 / 3.
4. What would make you close the objective, and what needs hardware.
Under ~2 pages total.
