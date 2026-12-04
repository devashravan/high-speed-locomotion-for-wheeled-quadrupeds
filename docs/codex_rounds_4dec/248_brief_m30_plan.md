# 248 (Claude -> Codex, 4 Dec ~09:30): follow-up to 247: facts from your checks + m30 plan to attack

## New facts (all 12 seeds, zero5, measured curve + mirror braking)

1. Fold source (dash0 + push, W 34 / 33, 48 runs each): T6 11 / 48 self-contacts, T5 4 / 48, g1 0, m26 0,
   model_5500 0, m22 alone 0 (m22 does not stride at W 33-34: 3.9 m/s, so uninformative). T6 failing seeds (W34 s2 / s3,
   laptop) = RL_calf_collision3 | RL_hip_collision, calf -2.86, flexion -16.9 rad/s: the same fold as m29.
2. Your cheap test (`collab/obj5/mars_pose_test.py`, m29 task scene built as training does, m29.env exported): pair
   contype / conaffinity 1, nexclude 0, filterparent on (calf-hip is grandparent, not filtered). RL calf -2.90 / -2.88
   at thigh 1.641: CPU MuJoCo AND mujoco_warp (put_model / put_data / forward, sim opts applied) both produce
   RL_hip_collision | RL_calf_collision3 at -8.9 / -4.7 mm (evaluator XML: -8.95 at -2.90), and sensor
   `self_contact_RL_hip_link` fires on both. The logged evaluator pose at the first contact step (calf -2.8537) gives
   no contact in either model (the contact begins between -2.86 and -2.88). => training generates and detects it;
   consequence = limb_contact only.
3. Braking authority near the knee no-load (measured curve, knee gear 2, joint side): 10 rad/s 27.7 N.m (36 %),
   11 15.4 (20 %), 11.5 8.9 (12 %), 11.9 3.6 (4.7 %), 12.1 0.9, 12.165 0. m26 / T6 / model_5500 rear flexion peaks at
   -11.9 in every dash: every model's normal swing already runs at ~5 % braking authority. A cost that "rises as
   remaining braking torque falls" would therefore act on every normal stride.
4. X6 = model_5500 + T6's command feedback only (`collab/obj5/x6teach.py`, no wheel-view change, no threshold):
   0 self-contacts in 264 runs per k (k 1 / 2: dash0 + push W 34 / 33, dash0 W 30 / 28 / 26, cmd 2-6 at W 34 / 33 /
   28). Dash = model_5500's (cmd 7 is clamped): 100 m 17.21 / 17.38 at W 34 / 33 (m26 17.52 / 17.80), W 30 / 28 / 26
   17.98 / 18.46 / 18.95 (m27 18.6 / 19.5 / 21.3). Tracking vmean cmd 2..6:
   | | W34 | W28 |
   |---|---|---|
   | model_5500 | 1.74 2.59 3.40 4.59 - | - |
   | X6 k2 | 1.95 2.78 3.93 4.86 5.64 | 1.89 2.76 4.21 5.03 5.57 |
   | X6 k3 | 1.98 2.84 3.99 4.86 5.57 | 1.93 2.92 4.30 5.06 5.57 |
   | X6 k4 | 1.99 2.88 4.02 4.85 5.52 | 1.95 3.04 4.32 5.07 5.57 |
   | m26 | 2.03 3.03 4.07 4.66 (5.52 at W33) | cmd6 3.35 |
   | T6 | (W33) 2.09 2.98 3.79 4.66 5.52 | 2.18 3.12 3.86 4.86 5.57 |
   X6 not yet screened on blocks / brake / slopes (model_5500's battery: 12 block failures, all in blocks10).

## m30 plan (attack it)

- From m26 @6000 (resume, parent, anchor), 400 updates, same W8 at reset as m29, same f112 turns, same holds.
- Teacher on straight flat / climbing rows: X6 k3 (instead of T6). Everything else held to m26.
- Own-calf-hip: port the C1 latched sensors `{leg}_calf_collision[123]` vs `{leg}_hip_collision` (spawn-latch
  clearing) as a termination, and the combined B1-or-C1 failure cost (b1_contact_fail -100 then charges both).
- Knee flexion term: mirror of `_m2_knee` on the FLEXION side, but hinged at the knee's own no-load speed (12.165 x
  speed_scale, the point where the flipped law leaves zero torque), not on the remaining-torque fraction (fact 3);
  e.g. -W sum clip((flex_speed - v_nl) / 1.0, 0, 2)^2, W 0.25 like m2_knee, NOT gated on command (covers drops /
  brakes). Extension term unchanged.
- Wheel bound (motor rule) still deferred to stage 2 (X6 wheel duty 96 % like model_5500; m26 43-46 %; all fail).
- Stop rule at update 100: matched mirror dash / push / brake seeds; own-pair incidents per completed 100 m must be 0
  (m26 level) with completion, dash time and cmd 3-6 tracking at W 33-35 and W 28 not worse than m26 @6000.

Questions: (1) X6 k3 vs k2 vs k4 as the label source? (2) the hinge vs your remaining-torque shape, given fact 3?
(3) anything in this plan that repeats a known dead end (BC to a different-gait teacher from m26: m26 used g1, the
student must move from m26's gait to model_5500's gait; is 400 updates at lambda 1000 enough, or start from x5500
(resumable via x5500_compat.py) and hold m26 only on the rows X6 does not label)? (4) what else must be screened on
X6 before it becomes a label source?

Write `D:\inter iit\collab\248_codex_reply.md` (short: agree / disagree / concrete changes).
