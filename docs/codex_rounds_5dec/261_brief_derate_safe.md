# 261 — plan: a derating-safe sprint at commands 6.5 and 7 (your own plan, then critique mine)

Write `D:\inter iit\collab\261_codex_reply.md` EARLY in the turn and keep appending. Planning only: no evaluator runs,
no training, no installs.

## The goal (team lead, 5 Dec)
"we want to make the model without fear of de rating at 6.5 or 7 command too". He says a derated motor on xTerra's
real robot means disqualification. Full joystick stick = deploy.yaml lin_vel_x max (now 7.0), and xTerra's hidden sim
eval reads the same yaml, so the declared max is the real operating point. Team has no robot; kp / kd and actuator
values in deploy.yaml are fixed (never change them).

## Facts (measured today; plots + CSVs in C:\Users\acer\Desktop\torque_study\m36b_6997_*)
- Steady sprint (last 4 s of a 10 s run, flat, W 34, measured leg curve, mirrored braking = organiser's "flip the curve"):
  rear knee EXTENDS at 18-25 rad/s in every swing at commands 6-7 (no-load 12.16 rad/s, where the curve gives 0 N m);
  rear knee at >= 95 % of its limit 54-59 % of the time, at 0 ms delay as much as at 0-20 ms drift. Front thigh 23-33 %
  (longest stretch up to 97 ms, RMS 28.5-28.8 N m = 74 % of the 38.7 plateau), front knee 22-29 %, rear thigh 6-11 %,
  rear wheel 21-28 % at every command (speed-limited at 30-38 rad/s), hips 0.
- Commands 5.0-6.0 sweep (0 ms and 0-20 ms drift, 2 seeds): knee inside its speed range up to command 5.25 (body
  4.75-4.96 m/s), overspeeds from 5.5 (body 5.06-5.11, knee 10-16 % at limit), 5.75 = 31-43 %, 6.0 = 44-50 %.
- The team's "whole 100 m dash" duty measure gave knee 33.9-35.3 % for m36b (launch dilutes the steady sprint).
- Training cost on the rear knee's extension speed: `_m2_knee` in `D:\inter iit\collab\obj5\m34src\env_m34.py` (line
  ~3175): ((ext - 11) / 2).clamp(0, 2).square(), command > 5 only -> flat above 15 rad/s. Flexion has the m30 hinge at
  no-load (`_m30_flex`, ~3267) and flexion peaks at about -11.5 rad/s. Front knee has the m34 extension hinge at 0.8 v_nl
  (~3314). m36b = m35 @6698 + rt3r25 teacher on rough rows; lineage m30 -> m34 -> m35 (AUTOPILOT_LOG 4 Dec).
- What derating is, as told to us: organiser "sustained" peak torque (not brief periodic peaks); review meet
  "saturating the motors is allowed", "do not rely on peak torque"; judge: joint at its position limit -> kp cut;
  xTerra configs temperature warn 65 / fault 75; xTerra engineer: "magnetic saturation". No continuous rating published.

## Read
- My draft: `D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\plans\derate_safe_plan.md` — read AFTER your own section A.
- Speed-push plan (teachers, Morris, promotion rules): `...\plans\speed_push_m36b_plan.md`.
- m29 / m30 / m34 knee history: `...\plans\obj5_deep_analysis.md` sections 11-12; `D:\inter iit\collab\AUTOPILOT_LOG.md`.
- m22 motor-use study (knees limit the SWING, rear thighs ~unused in push): `D:\inter iit\collab\obj5\m22_true_use.py`.
- Tools: `D:\inter iit\collab\obj5\rt_rules.py`, `gait_audit.py`; the evaluator copy with drift delay = Mars ~/claude_stab/evalhs_lat
  (patch `D:\inter iit\collab\obj5\patch_hs_lat.py` if present).

## What I want
A. Your OWN plan before reading mine: what "derating-safe" should mean in sim terms (gates, windows, thresholds), how to
   find whether the rear-knee overspeed is commanded or passive whip, how to remove it while keeping speed at 6.5 / 7
   (teacher rule / cost fix / distillation / plain PPO), stop rules, and what to ask xTerra.
B. Critique my draft: wrong, missing, over-claimed. In particular: is "every knee <= no-load speed" achievable at
   ~6.2 m/s body speed with this robot's ~4 Hz stride, or does it force a gait change? Is the saturated `_m2_knee`
   really the cause, given m36b is mostly a distilled student?
