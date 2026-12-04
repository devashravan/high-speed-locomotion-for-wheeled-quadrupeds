txt = r"""

## 11. m29 stage 1 result and the rear-knee fold (4 Dec ~07:30-09:45)

### 11a. m29 stage 1: rejected

Settings:
- from m26 @6000;
- T6 k = 2 on straight flat and climbing rows;
- W at reset 50 % 33-35, 50 % 26-40;
- no wheel bound;
- 400 updates.

Results from zero5, 12 seeds, measured curve plus mirrored braking:

| | fails W 33-35 | self-contacts | blocks | 100 m W 35/34/33 | peak W 34 | 100 m W 30/28/26 | gap |
|---|---|---|---|---|---|---|---|
| m26 @6000 | 5 | 2 | 5 | 17.27 / 17.51 / 17.80 | 6.470 | 19.2 / 34.8 / - | 250 |
| m29 @6200 | 92 | 87 | 9 | 17.23 / 17.44 / 17.74 | 6.615 | 18.4 / 19.3 / 20.8 | 254 |
| m29 @6399 | 83 | 78 | 7 | 17.20 / 17.54 / 17.80 | 6.578 | 18.5 / 19.2 / 23.0 | 266 |

- Self-contacts appear in 9-12 / 12 runs of the dash and the push at every W from 28 to 35.
- Tracking at W 33-35: cmd 4 gives 3.78-3.90 (m26 4.02-4.12). At W 28, cmd 6 gives 5.33-5.44 (m26 3.35).
- Motor rule on m29: knee 38 %, wheel 94 %.

### 11b. Cause: the rear knee passes its no-load speed under mirrored braking

Measured with `fold_event.py` on the physics-rate log:
- Every model's rear knee flexion peaks at -11.9 rad/s. The knee's no-load speed is 12.165 rad/s.
- At -11.9 rad/s only 3.6 N.m of braking torque remains (4.7 % of the plateau); at 11 rad/s it is 20 %.
- In m29, and in T6, the knee sometimes passes 12.17 rad/s. Mirrored braking then gives 0 N.m in both directions.
- The policy asks for up to +119 N.m to stop the fold and gets 0 for about 60 ms.
- The thigh is driven forward. The calf folds to -16.9 rad/s and reaches the -2.80 stop.
- Pair: `RL/RR_calf_collision3 | RL/RR_hip_collision`. The thigh is then whipped to 16.5 rad/s.

Control test: the same checkpoint and seeds with plateau braking give 0 self-contacts, and the thigh stays at 10.7 rad/s.

Correction to my first reading: training does use mirrored braking. `XT_M2_MIRROR=0.75` puts it on 75 % of envs for m26 and m29.

What training lacks:
- a cost on knee flexion speed (`_m2_knee` costs extension above 11 rad/s only);
- an episode end on own calf-hip contact (`b1_contact` covers cross-leg contact only).

Training does generate the contact and does detect it (`mars_pose_test.py`):
- the m29 task scene is compiled as in training;
- RL calf at -2.90 / -2.88 gives the contact at -8.9 / -4.7 mm, in both CPU MuJoCo and mujoco_warp;
- sensor `self_contact_RL_hip_link` fires.

The only consequence in training is the small `limb_contact` cost.

### 11c. Source: the teacher

Self-contacts in 12-seed screens, dash plus push at W 34 / 33, 48 runs each:

| T6 | T5 | g1 | m26 | model_5500 |
|---|---|---|---|---|
| 11 | 4 | 0 | 0 | 0 |

- The fold comes with the m22 sprint gait that the T5 / T6 wheel view unlocks.
- T6's command feedback roughly triples it.
- m29 copied it (BC lambda 1000) and made it nearly every run.
- My earlier T6 screen used 2 seeds per W and missed it.

### 11d. X6 = model_5500 + T6's command feedback only (`x6teach.py`; no wheel view, no threshold)

Self-contacts: 0 in 264 runs per k (dash, push, W 26-34, cmd 2-6).

Full battery for k = 3 (`x6k3b`, W 35 / 34 / 33, 12 seeds):
- 6 failures, all in blocks10 (m26 5, model_5500 12);
- 100 m 17.05 / 17.20 / 17.38 s, about 0.3 s faster than m26;
- 20 ms dash 18.03 s (m26 18.19);
- push 17.91 s (m26 18.67);
- turn 2.78 (m26 2.59);
- 15 deg slope 2.92 (2.90);
- 25 deg slope 1.57 (1.62);
- uneven 22.2 s (m26 18.7). The feedback misreads speed there. Uneven rows are not labelled by the teacher.

Low W, dash at W 30 / 28 / 26: 17.98 / 18.46 / 18.95 s (m27 18.6 / 19.5 / 21.3).

Tracking, cmd 2-6:

| | W 34 | W 28 |
|---|---|---|
| X6 k = 2 | 1.95 / 2.78 / 3.93 / 4.86 / 5.64 | 1.89 / 2.76 / 4.21 / 5.03 / 5.57 |
| X6 k = 3 | 1.98 / 2.84 / 3.99 / 4.86 / 5.57 | 1.93 / 2.92 / 4.30 / 5.06 / 5.57 |
| m26 | 2.03 / 3.03 / 4.07 / 4.66 / (W 33) 5.52 | cmd 6: 3.35 |

Wheel duty is about 96 %, as for model_5500, so it fails the motor rule. That is for stage 2.

### 11e. Proposed m30 (Codex 247 / 248 agree; awaiting the team lead's go)

- Start from m26 @6000 (resume, parent and anchor). Use the same W at reset as m29, the same f112 turns and the same holds.
- Teacher on straight flat and climbing rows: X6 k = 3 instead of T6.
- Own calf-hip: port the C1 latched sensors (`{leg}_calf_collision[123]` vs `{leg}_hip_collision`) as an episode end. The existing -100 failure cost charges once on B1 or C1.
- Knee flexion hinge, mirroring `_m2_knee` on the flexion side, at the knee's own no-load speed (12.165 x the per-env speed scale):
  - -0.25 x sum of clip((flexion speed - v_nl) / 1, 0, 2)^2 over all four calves;
  - not gated on the command;
  - the extension term is kept.
  - It is not a cost on the remaining torque fraction, which is about 5 % on every normal stride (11b).
  - No m26 or model_5500 physics trace crosses it (Codex 248 checked seeds 0-2).
- Decision at +100 updates, matched mirrored seeds:
  - 0 own-pair events across all attempts;
  - completion and dash time not worse than m26;
  - cmd 3-6 tracking with a tolerance per cell declared in advance;
  - a measurable gain at W 28.
  - If the copy of the new gait stalls, branch from model_5500 with the same labels and m26 holds.
- The wheel bound (motor rule) stays deferred to stage 2.
"""
p = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\plans\obj5_deep_analysis.md"
open(p, "a", encoding="utf-8").write(txt)
log = """
- 4 Dec ~09:45 X6 k3 full battery (x6k3b): 6 fails (all blocks10), 100 m 17.05/17.20/17.38, uneven 22.2 s (m26 18.7),
  25 deg 1.57 (1.62); X6 k3/k4 tracking screened. Codex 248: agree hinge at no-load + C1 termination, start m26, decide at
  +100. Plan written to plans/obj5_deep_analysis.md section 11e; awaiting the team lead's go for m30 build + smoke.
"""
open(r"D:\inter iit\collab\AUTOPILOT_LOG.md", "a", encoding="utf-8").write(log)
print("ok")
