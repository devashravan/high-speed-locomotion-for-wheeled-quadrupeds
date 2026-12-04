txt = """
- 4 Dec ~09:00 fold source + training check. 12-seed mirror screens (dash0 + push, W 34 / 33, 48 runs each): T6 11 / 48
  self-contacts, T5 4 / 48, g1 0, m26 0, model_5500 0, m22 alone 0 (but m22 does not stride at W 33-34: 3.9 m/s);
  T6 dash0 W30 1 / 12, W28 0 / 12. T6 failing seeds (W34 s2, s3, laptop) = same pair RL_calf_collision3 | RL_hip_collision,
  calf -2.86, flexion -16.9 rad/s. => the fold comes with the m22 sprint gait that the T5 / T6 wheel view unlocks, and
  T6's command feedback roughly triples it; m29 copied it (BC lambda 1000) and made it ~100 %.
  Training check (Codex 247's cheap test; mars_pose_test.py, m29 task scene compiled as in training): the pair has
  contype / conaffinity 1, no excludes; at RL calf -2.90 / -2.88 (thigh 1.64) CPU MuJoCo AND mujoco_warp both give the
  RL_hip | RL_calf_collision3 contact (-8.9 / -4.7 mm; evaluator XML -8.95 at -2.90) and sensor self_contact_RL_hip_link
  fires. So training generates and detects it; consequence = limb_contact only (-4, capped, latched once per policy
  step), no termination, no flexion-speed cost. Codex 247 reply: drop T6 as blanket label, restart from m26, port C1
  own-calf-hip latch + B1-or-C1 failure cost, add a flexion term that rises as the remaining braking torque on the
  measured curve falls (geared, speed-scaled, nominal knee no-load 12.165 rad/s), keep the extension term, cover
  command drops; screen by update 100. X6 teacher (x6teach.py = model_5500 + T6 command feedback, k 1 / 2) screen on
  Mars (x6_screen.sh) running.
"""
open(r"D:\inter iit\collab\AUTOPILOT_LOG.md", "a", encoding="utf-8").write(txt)
print("ok")
