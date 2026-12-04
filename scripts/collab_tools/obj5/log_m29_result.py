txt = """
- 4 Dec ~08:20 m29 stage 1 (from m26 @6000, T6 on straight flat/climbing rows, W8 at reset, no wheel bound, 400
  updates) trained + evaluated (zero5, 12 seeds, mirror braking). REJECTED: self-contact in 78-92 of the W 33-35 runs
  at every checkpoint (dash0 9-12/12, push 9-12/12, brake 3-4/12), pair RL/RR_calf_collision3 | RL/RR_hip_collision.
  Gains otherwise: 100 m @6200 17.23/17.44/17.74 (m26 17.27/17.51/17.80), peak +0.13-0.16, low W @6200
  18.4/19.3/20.8 (m27 18.6/19.5/21.3), W 28 cmd 6 5.33-5.44 (m26 3.35), gap 254-267 (m26 250). Losses: cmd 4 at
  W 33-35 3.78-3.90 (m26 4.02-4.12, = T6's 3.79), cmd 5 4.51-4.60 (m26 4.64-4.68). Motor rule m29 knee 38 % wheel 94 %.
  CAUSE (measured, fold_event.py on sub.npz): rear knee flexion rides at -11.9 rad/s in every model; m29 tips past the
  knee no-load 12.17 rad/s; the organiser's mirrored braking gives 0 N.m there in both directions (policy demands up
  to +119 N.m, gets 0 for ~60 ms); calf free-folds to the -2.80 stop and hits the hip; thigh whipped to 16.5 rad/s.
  Control: same checkpoint + seeds with plateau braking (training's law) = 0 self-contacts, thigh 10.7 rad/s.
  Training law (measured_leg.py) always gives the knee 54-77 N.m braking above no-load: no run ever trained on the
  mirrored law. Codex 247 asked (brief 247_brief_brake_gap.md); Mars screen t6_fold_screen.sh (T6 12 seeds, m26 /
  model_5500 low W) running. Stage 2 (wheel bound) NOT launched.
"""
open(r"D:\inter iit\collab\AUTOPILOT_LOG.md", "a", encoding="utf-8").write(txt)
print("ok")
