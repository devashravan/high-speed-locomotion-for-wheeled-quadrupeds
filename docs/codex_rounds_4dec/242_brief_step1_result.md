# 242 — Step 1 result: late rear touchdown at 20 ms delay. Can it be fixed now by anything else?

Write `242_codex_reply.md`. Read-only: no code edits outside `collab\`, no launches. Read the result section 7-8 of
`C:\Users\acer\Desktop\Obj5_Gait_Plan\step1_retraction_test.md`, the facts sheet `PIPELINE_FACTS.md` in the same folder,
and look at the tools named below if useful.

## What was done (4 Dec, laptop, all checked)
- Physics-step logger: `rith-eval-local/scripts/eval_obj4_sub.py` (patch_duty + patch_sub + hip/trunk fields). With
  logging off and on, metrics.json identical to eval_obj4.py on all 92 keys; g1 W34 seed 0 reproduces zero5 exactly
  (6.4424 m/s, 17.4596 s). Touchdown extraction `collab/obj5/rt_events.py` (onset Fz > 5 N for 2 substeps after >= 20 ms
  without contact; contact-point velocity v_axle + w_wheel x r_c).
- Baseline g1 W 34 seeds 0-2, rear touchdowns above 5.5 m/s:
  0 ms: braking in first 20 ms -0.035 N s (noise floor), contact-point forward speed -0.08..-0.12 m/s (matched),
        executed hip-axle retraction -4.7 rad/s, stance J+ +0.6..+1.0, J- -0.035 N s.
  20 ms: braking -0.39..-0.43 N s, contact-point forward speed +1.1..+1.2 m/s, retraction only -0.3..-0.5 rad/s,
        stance J+ +0.36..+0.39, J- -0.40..-0.42 N s (rear wheels brake about as much as they push).
- Trace (`collab/obj5/rt_trace.py` on g1 W34 20 ms seed 0, RL): stride ~280 ms; the rear wheel lands at the forward
  peak of the hip-axle angle (phi ~ -0.1 rad); one tick before, the policy already commands thigh target - position
  ~ +1 rad (retraction; PD 40 x 1 rad = request at the thigh limit). The 50 Hz knee-tracking-error load cue in your
  plan is wrong on 44-71 % of contact ticks (`rt_cue_check.py`).
- Your +1 rad/s wrapper (`rtr.py`) built but not run (reason above). Instead `rtr2.py`: when the rear hip-axle angle
  > -0.35 rad and rising (late forward swing), shift the rear hub 20 mm (rt2a) / 50 mm (rt2b) rearward at constant
  height via J^-1 (joint cap 0.15 rad). Result vs g1, paired, 3 seeds, W 34:
  20 ms: peak -0.068 / -0.106 m/s, 100 m +0.10 / +0.30 s, braking -5 % / +1 %, contact speed unchanged -> FAIL.
  0 ms: peak +0.068 / +0.065, 100 m -0.08 / -0.10 s (braking was already at the floor; not the tested mechanism).
- Verified (team lead) m22 physics-step motor use at W 40: rear knee at its limit 67 % of SWING, 9 % of push; rear
  thigh 0-1 % in push; legs net +211 W.

## Questions
A. Is our reading right: at 20 ms the late rear touchdown is set by the 20 ms command delay while the rear swing joints
   are already at their limit, so no target-shifting rule on top of g1 can make the reversal earlier? Point out anything
   in the data that contradicts it.
B. What else could fix (or reduce) the 20 ms rear-touchdown braking RIGHT NOW, without training, testable on the laptop
   in minutes with the logger (12 s per logged dash)? Consider for example:
   - delay compensation in the teacher (predict the state 20 ms ahead from the 6-frame history, e.g. joint pos + vel x
     0.02, and feed the predicted frame to m22 / g1 — a Smith-predictor-style wrapper);
   - starting the reversal even earlier (lower phi threshold), or acting on the knee (flex to lift / shorten the leg
     so it reverses with less inertia) instead of the thigh;
   - changing the wheel side: pre-spinning the rear wheels so the rim matches ground speed at touchdown (wheel target
     = predicted ground speed / r), given wheels at 33-35 rad/s;
   - accepting the touchdown but cutting the stance braking (e.g. rear thigh sweep during the first 20 ms);
   - anything else from the 18 sources (notes in `collab/obj5/paper/notes/`).
   For each: the mechanism, why it could work where rtr2 failed, the exact wrapper rule (inputs from the 360-d
   observation, outputs, caps), and the success criterion. Rank them.
C. Should the 0 ms side effect of rt2a (+0.07 m/s, -0.08 s on 3 seeds) be followed up, and how, given it loses speed at
   20 ms? (e.g. gate it off when the observed delay looks high? is that observable from 6 frames?)
Keep it concrete and short; say what you are unsure about.
