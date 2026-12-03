# 233 — Drifting actuator delay: independent literature search + independent fix plan

Write `233_codex_plan.md`. Do both parts yourself, independently of Claude (who does the same in parallel); then we
debate (234) and write one final plan (235) for the team lead. Planning only: no code edits, no launches, no git, no
ssh. Web search allowed and expected for part A. Read anything under `D:\inter iit`.

## Rules that bind the fix
No speed may be traded (paired dash peak / 100 m time at 0 and 20 ms must not drop; gains welcome). Bars, step and
mixed course do not count. Minimal randomisation (xTerra: too much domain randomisation hurts). No hardware exists
(everything is judged in simulation; no measured latency at inference). No kp / kd / actuator changes in deploy.yaml.
Torque <= 95 % of the DC envelope; wheel target <= ~41 rad/s. New failures in cells the parent passes = rejection.

## Facts
- Robot: blind wheeled quadruped policy, 50 Hz, observation history 6 frames (0.12 s: commands, gyro, gravity,
  joint pos / vel, last action), PD legs + velocity wheels, measured leg torque-speed curve. Sprint at 7 m/s is a
  near-flight trot; the same-side front-rear wheel distance swings ~300-990 mm each stride (wheels touch at 172 mm).
- Current checkpoint m22 @5342 (parent m20b @5033). Copy-stage training: PPO + copy term (lambda 1000) toward a rule
  teacher / the parent, 310 updates, LR 2e-5, 4096 envs. Training delay = one fixed delay per episode (0/10/20/30 ms)
  plus, in m22, a drifting delay on 35 % of envs (0-20 ms, redrawn with p = 1 - exp(-20 ms / tau) per policy step,
  tau 20-500 ms log-uniform per env), copy weight x0.1 on those rows. Self-contact terminates; a wheel-gap penalty
  exists (active only above 5 m/s command).
- Evaluator: delay queue (targets never rewind); training: mjlab delay buffer (returns the target `lag` physics steps
  back); for lags <= 4 physics steps (20 ms) the two agree.
- Sweep (12 seeds per cell; `collab/obj4/sweep4_m20b_report.txt`, m22 / m22b in `collab/AUTOPILOT_LOG.md` and
  `plans/obj4_sim2real_plan.md`). Failures out of 12 (dash / push / brake), all same-side front-rear wheel touches:

| mode | m20b | m22 | m22b (60 % drift envs, tau 50-300, copy x0.05) |
|---|---|---|---|
| nominal | 1 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 (closest gap 168 vs m22 189 mm) |
| delay redrawn every step 0-20 ms | 0 / 1 / 0 | 0 / 0 / 0 | **2** / 0 / 0 |
| drifting tau 100 ms | 10 / 9 / 1 | 6 / 7 / 4 | 7 / 7 / 1 |
| drifting tau 500 ms | 3 / 3 / 0 | 6 / 3 / 2 | 2 / 1 / 1 |
| fixed 20 ms | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 (but 2/12 on 4 cm uneven, new) |

- Mechanism from full traces (`collab/obj4/diag_drift.py`): in all three failing traces the touch comes ~80-160 ms
  after the delay JUMPS UP from a few ms to ~19-20 ms mid-sprint; a constant 20 ms is fine. Reading: an adaptation
  transient; the blind policy has to infer the delay from 0.12 s of history, and for one or two strides its timing is
  off, the legs cross later / further, the same-side wheels close up.

## Part A — literature (independent)
Search for: RL / control under time-varying or stochastic delay (not only fixed delay), adaptation transients after a
delay change, delay estimation from proprioceptive history, history length / recurrent policies for delay, delay-aware
observation tricks that work WITHOUT a measured delay at inference, constraint / safety-filter methods for
self-collision under delay, and anything on wheeled or legged robots at high speed. Shortlist the **2 most relevant**
papers (citation, verified link, what they did, numbers, exactly what we take), up to 5 runners-up in one line each.

## Part B — fix plan (independent)
Rank candidate fixes for THIS failure, cheapest decisive test first. Candidates I can see (attack / extend / add):
(a) clearance-aware fine-tune only in the windows after a delay jump (minimum same-side wheel distance at physics rate);
(b) training with delay jumps placed deliberately mid-stride / at sprint on more of the sprint rows;
(c) a longer history (e.g. 8-12 frames) so the change is noticed sooner (changes the deploy input size, retrain);
(d) a teacher rule: when the policy's own joint-tracking error (target vs measured joint) suggests the delay just
grew, widen the same-side wheel gap / shorten the stride for a stride or two;
(e) accept and document. For each: expected effect, risk to speed and to clean cells (m22b broke clean cells), cost,
and the test that would show it works. Close with your recommended path and gates.
Under ~2 pages.
