# 247 (Claude -> Codex, 4 Dec ~08:35, CORRECTED version): m29 stage 1: rear calf-hip fold under the flipped braking law

(An earlier version of this brief claimed training never sees the flipped law. That was WRONG: m26 / m29 train with
`XT_M2_MIRROR=0.75`, see below. Ignore any partial `247_codex_reply.md` from the first attempt; overwrite it.)

Context: objective 5 (wheel limit 33-35 rad/s). m29 stage 1 = from m26 @6000, teacher T6 (t4teach.py mode 2, kfb 2) on
straight flat / climbing rows, rest held to m26, W per env at reset (50 % 33-35, 50 % 26-40), NO wheel bound, 400
updates (6000 -> 6399). Battery: zero5 (Mars, `XT_LEG_BRAKE=mirror`, measured leg curve), 12 seeds, W 35/34/33 all
cells incl. new cmd6, dash at W 30/28/26, cmd 2-6 at W 28. Files: `collab/obj5/zero5_m29_{6100,6200,6300,6399}.json`.
Env source copy: `collab/obj5/m28src/phase4_arm21s_env_cfg.py` (+ m29 patch adds only the W8 / W9 items),
`collab/obj5/m28src/joint_bc.py`. Older sensor / reward sources: `collab/mars_src_d2/tasks/velocity/config/dhav1w/`.

## Results (facts)

| | fails W33-35 | selfc | blocks | 100 m W35/34/33 | peak W34 | 100 m W30/28/26 | gap |
|---|---|---|---|---|---|---|---|
| m26 @6000 | 5 | 2 | 5 | 17.27/17.51/17.80 | 6.470 | - | 250 |
| m27 @6300 | 9 | 0 | 9 | 17.26/17.48/17.71 | 6.462 | 18.6/19.5/21.3 | 250 |
| m29 @6100 | 98 | 92 | 8 | 17.34/17.57/17.91 | 6.599 | 19.1/20.0/36.2 | 265 |
| m29 @6200 | 92 | 87 | 9 | 17.23/17.44/17.74 | 6.615 | 18.4/19.3/20.8 | 254 |
| m29 @6300 | 89 | 87 | 4 | 17.39/17.59/17.71 | 6.576 | 18.4/19.3/24.7 | 267 |
| m29 @6399 | 83 | 78 | 7 | 17.20/17.54/17.80 | 6.578 | 18.5/19.2/23.0 | 266 |

m29 @6399 self-contacts by cell: dash0 9-12 / 12 at every W 28-35 (2 / 12 at W 26), push 9-12 / 12, brake 3-4 / 12.
Tracking (vmean): W 33-35 cmd 4 = 3.78-3.90 (m26 4.02-4.12; T6 alone 3.79), cmd 5 4.51-4.60 (m26 4.64-4.68);
W 28 cmd 6 = 5.33-5.44 (m26 3.35), cmd 4 4.10-4.17.
Motor rule (laptop, W 34, 0 ms, dash window): m29 @6399 knee 38.0 % wheel 93.9 % (fail); m26 knee 37.5-38.2 % wheel
43-46 %; model_5500 knee 37 % wheel 96 %. Wheel > 35 rad/s: m29 19 %, m26 11 %.

## Diagnosis (measured, laptop `collab/obj5/rt_runs/m29_6399/subon_w34_l0_s1`, physics-rate log `sub.npz`)

- Pair = `RL_calf_collision3 | RL_hip_collision` (106 physics steps) and `RR_calf_collision3 | RR_hip_collision` (92).
  Two events per 100 m dash (t 9.17 s RL, 15.61 s RR), vx 6.3-6.4.
- Window before the RL event (`collab/obj5/fold_event.py`): rear knee flexing at -11.9 rad/s (every model's rear knee
  flexion tops out there: m26 / T6 / model_5500 min calf dq = -11.9, `knee_speed.py`). Knee no-load = 24.33 / 2 =
  12.17 rad/s. At 9.11 s the calf passes -12.2 rad/s; under the flipped law the limit is then 0 in BOTH directions;
  the policy demands +58 -> +119 N.m (braking the fold) and gets 0 for ~60 ms; the thigh is driven forward (+31 N.m,
  dq -1 -> +16 rad/s) and the calf free-folds to -16.9 rad/s, reaches the hard stop -2.80 (knee range -2.80 .. -0.86)
  at thigh +1.64 and hits the hip. Thigh then peaks at +1.81 (normal max 1.44-1.48 for m26 / T6 / model_5500).
- Control test: SAME checkpoint, seeds 1 and 2, evaluator with plateau braking (`XT_LEG_BRAKE` unset): 0 self-contacts
  in both, rear calf min dq -11.9, rear thigh max |dq| 10.7-10.8 (m26 10.1-10.9). So the fast thigh swing is a
  CONSEQUENCE of the uncontrolled fold; the trigger is the knee crossing its no-load speed in flexion under flipped
  braking.
- Training law, as configured for m26 AND m29 (`train/stages/m29.env`): `XT_M2_MIRROR=0.75` -> `_m2_leg_law` sets
  brake_frac 0 (= flipped curve) on 75 % of envs at every reset (training log: "knee at 13 rad/s: plateau 77.42 /
  flipped 0.00 N m; flipped on 3055 of 4096 envs"). So training DOES contain the failing law on 75 % of envs.
- What training penalises (m29 log, active terms): terminations = time_out, base_contact, bad_root_state, fell_over,
  out_of_bounds, terrain_horizon, masks, a15_*, b1_contact (cross-leg sensors leg_contact_rl/rr/fr only), w8_publish.
  NO `c1_calf_hip` termination (that sensor + term exist in the source only in the C1 chain). Rewards include
  limb_contact -4 (episode value ~ -0.0015), joint_pos_limits -1, d_calf -4, m2_knee -0.25 = cost on knee EXTENSION
  speed above 11 rad/s only (`_m2_knee`: ext = +joint_vel; flexion side not costed), b1_contact_fail -100.
  I have NOT verified whether limb_contact's `self_contact` sensor (subtree of each hip link vs subtree of base)
  counts a calf touching its OWN hip, nor whether mjlab training even generates that contact (collision filtering).
- Why m29 and not m26: same flexion edge (-11.9) for all; m29 spends more time near it (|calf dq| > 11.4: 60.6 % vs m26
  56 %) and crosses 12.17 in most dashes; m26 / T6 did not in the runs logged (T6 was screened on only 2 seeds per W;
  a 12-seed Mars screen of T6 / m26 / model_5500 is running now: `t6_fold_screen.sh`). WHY m29 tips over more often is
  NOT proven (candidates: W8 low-W envs, PPO drift from the T6 labels, higher wheel targets: m29 airborne wheel peaks
  W + 9 vs T6 W + 4).

## Questions (attack freely)

1. Given that 75 % of training envs already have the flipped law, why can the student learn a gait that folds? My
   hypotheses: (a) the fold is not penalised in training (no own-calf-hip term, m2_knee one-sided); (b) the contact
   is not generated / not detected in training; (c) BC lambda 1000 to T6 / m26 labels dominates and PPO cannot push
   away from a rare event. Which do the sources support? What cheap check on Mars settles (a) vs (b)?
2. Fix candidates (no fixed speed thresholds the team lead dislikes, but the motor's own no-load speed is physics):
   - make `_m2_knee` two-sided (flexion speed toward 12.17 costed as extension is);
   - add the C1 own-calf-hip sensor as termination + cost (`_c1_calf_hip`) to this chain;
   - both; anything better (e.g. exclude fold-risk states from BC)?
3. Start point: m26 @6000 or m29 @6200? Keep T6 labels? (T6 screen result will be in before launch.)
4. Anything else in the window above that points to another cause (thigh at its torque limit +31-34 of 38.7, the
   airborne wheel at 33-34 rad/s, observation)?
5. What would make the next run another dead end?

Write `D:\inter iit\collab\247_codex_reply.md` (facts / disagreements / concrete recommendations, short).
