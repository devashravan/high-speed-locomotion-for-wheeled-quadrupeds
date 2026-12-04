# 258 — plan the flat-dash speed push from m36b @6997 (your own plan, then critique mine)

Write `D:\inter iit\collab\258_codex_reply.md` early in the turn. Planning only: no evaluator runs, no training.
The team lead wants Claude's and your plan side by side before choosing.

## Starting point: m36b @6997 (`high-speed-locomotion-for-wheeled-quadrupeds/runs/m36b_6997/README.md`)
- Wheel limit W 33-35 rad/s (organiser hardware); measured leg curve, mirrored braking; deploy.yaml / gains fixed.
- Laptop (3 seeds per W; `collab/obj5/m36b_rules6997.txt`): peak 6.41-6.49 / 6.37-6.41 / 6.28-6.32 at W 35 / 34 / 33;
  100 m 17.46-17.58 / 17.66-17.76 / 17.88-17.96 s; 20 m 4.76-4.98 s; 20 ms delay W34: 5.75 peak, 19.06 s.
- **Motor rule** (team lead): every joint >= 95 % of its torque limit for < 35 % of the dash; he accepts up to ~0.3 over.
  m36b: knee 33.9-35.3 % (BINDING), thigh 19.7-21.2 %, wheel 22.3-30.1 %, hip 0 %; wheels above W 12-19 % of the time.
- Rough ground / slopes / payload are now good (`runs/m36b_6997/README.md`); the speed push must not lose them, nor the
  wheel gap (team lead: wheels never closer than the parent; judge on 36+ seeds), nor add self-contacts.
- Team lead's speed goal: past 6.9 m/s peak eventually ("no speed margin": never trade speed away).

## History that matters (see the memory-style notes in `collab/AUTOPILOT_LOG.md`, plans/obj5_wheel_limit_plan.md)
- Before the wheel limit (W 40): m22 6.89 / 16.50 s; m16 line 6.85-6.93 with stride rules (front-knee stride agfk,
  rear-thigh stride agrt, gated command boost cmap 7:+0.3-0.45 gated on the speed estimate >= 5-5.6, rear-calf return
  agrk -0.05 against calf-hip contacts) — those add KNEE load (front knee share 24 -> 33 %).
- At W 34 the fastest trained model was m30 @6399: 6.59 peak / 17.18 s, but knee 37.5 % and wheel 93 % (rule fails).
- obj5 plan step 3 (b) longer stance sweep and rear-thigh timing, (c) wheel load / flight share were never done.
  m5's rear-thigh timing lead gave +0.17 peak at W 40 (30 Nov).
- m22 motor analysis (4 Dec): knees limit the SWING (rear knee 67 % of its limit time in swing, 9 % in push), rear
  thighs are barely used in push, legs net +211 W.
- teammate A's Robust3 (flying trot, 7.55 m/s at W 40, 36-47 % airborne, 3.2 Hz stride) shows the leg-driven ceiling; m36b
  strides at ~1.5 Hz on blocks (rolling) and sprints with a trot whose flight share we have not measured at W 34.
- Teacher tools that exist: pwrap rules (agfk, agrt, agrk, fc, rc, cmap boost, ev / vg gates), kret (rear-knee earlier
  return), joff, kfront, X6 / X6Q / RBias wrappers (`collab/obj5/*.py`), Morris + local response-surface method
  (3 Dec slope rule), distillation recipe of m36b (`collab/obj5/m36_setup.sh`, patches m28-m36b).

## My (Claude's) draft plan
S0 Baseline m36b at W 33 / 34 / 35, 0 / 20 ms, 36 seeds: peak, 20 m, 100 m; per-phase motor use at the sprint (which
   phase saturates the knee; when the thighs and wheels have headroom); flight share; stride frequency.
S1 Teacher search on m36b (no training), only levers that do not add knee duty, rules gated to calm flat sprint (shake
   <= Qref(v), speed estimate high) so rough / slopes stay m36b:
   (a) rear-thigh push / stride (agrt), (b) gated command boost, (c) rear-thigh timing lead and longer stance sweep,
   (d) knee relief to buy budget (earlier knee return, swing timing), (e) flight share / stride frequency.
   Morris screen, then a local response surface on the 2-3 strongest; score = worst of W 33-35 peak and 100 m at 0 and
   20 ms; gates = knee <= 35.3 % and other joints < 35 %, wheel gap >= m36b (36 seeds), 0 self-contacts, pitch.
S2 Distil: rt3r25 on rough + the speed rules on flat unloaded straight rows (m36b recipe, from m36b @6997, 300 updates,
   gates every 100 incl. 108-run blocks / push).
S3 Qualification incl. held-out W 31 / 32 / 36-38, command sweeps vx -1..7 / vy / wz, drifting delay, payload.
Targets: W34 peak >= 6.6 and 100 m <= 17.3 s first (m30 reached 6.59 at W 34); 6.9 likely needs a flight-gait change.

## Questions
1. Your plan (in steps, with what to measure first and why). Where is the speed at W 34 with the knee already at its
   limit? Is a flight gait / higher stride frequency the real lever, and how to get it without self-contacts?
2. What in my draft is wrong or missing? What is the honest ceiling at W 34 within the motor rule?
3. What from the earlier plans (obj5 steps 3b / 3c, held-out W gate, drift fix of objective 4, the plain PPO route,
   objectives 6-8: payload, high-friction yaw, terrain speed) should come before or after the speed push?
