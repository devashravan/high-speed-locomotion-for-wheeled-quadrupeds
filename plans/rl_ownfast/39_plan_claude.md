# 39: Claude's plan for the next stages on m22 (written before reading Codex's)

## Principle

Fix the plant first, then the falls, then the remaining sim-to-real items. Each stage:
- warm-starts from the previous stage;
- keeps the network and the actor obs, so no architecture change;
- keeps m22's own behaviour wherever that behaviour is still valid on the new plant, using copy rows labelled by m22 itself.

Every gate is measured with our evaluators on all four new plants: D33, D35, N33, N35.

## Stage W0: measure and settle the plant (no training) — mostly done

1. **Measure.** Done. m22 loses its sprint at cmd ≥ 6 on slow wheels: 4.5–5.1 m/s instead of 6.4. r14d keeps 5.9 m/s on the same plant, so the physics is not the limit. m22's mid commands overshoot.
2. **Owner or xTerra decides the loss model.**
   - Option A: damping only. This is the team's constants change.
   - Option B: a weaker motor.
   - Option C: a mix.
   - **Proposal:** train on a per-robot mix of both. Report D33 as the hard case and N35 as the easy case. Both models produce the same free spin, so the policy cannot tell them apart from its observations, and a mix covers both.
3. **Free-spin check** on the new plant in mjlab itself: one env with the wheels in the air. It must settle at 33–35 rad/s, so the training plant matches the evaluator.

## Stage W1: new wheel plant, ramped (about 500 iterations; the judge's recipe)

**Env:** new `phase4_w33_env_cfg.py`, built on m22's task once the owner pushes it. New DR event `wheel_plant` (in `mdp/domain_randomization.py`), drawn per robot at reset:
- a free-spin target w* ∈ [33, 35] rad/s;
- a split β ∈ [0, 1] between damping and motor. Damping = β·d(w*) + (1−β)·0.0339. The no-load speed is solved so that the free spin equals w*;
- an extra spread of ×U[0.85, 1.2] on the wheel damping and ×U[0.5, 2] on the wheel friction loss.

**Ramp:**
- iterations 0–300: the upper bound of w* moves linearly from 40 to 35, and the lower bound from 40 to 33;
- iterations 300–500: hold.

The ramp uses the env step counter, so it survives a warm start.

**Commands:** unchanged, top cmd 7. r14d shows that about 6 m/s is physically reachable.

**Algorithm:** TrackBCPPO, as m15–m17a.
- **Copy rows labelled by m22 itself**, while the plant is still near nominal or in the regimes it doesn't change:
  - commands ≤ 2.5 m/s, since the wheels stay below 30 rad/s there;
  - standing, lateral and yaw rows.

  These keep the stance, the low-speed rolling and the lateral authority.
- **PPO on the rows ≥ 3 m/s.** PPO owns the speed and has to rediscover the sprint on slow wheels.
- **Weight on the copy:** a schedule from 1000 down to about 100 at cmd ≥ 3, so the policy can move away from m22 there.

**Watch:** speed per command (cmd 3–7), thigh rate, the gap between same-side wheels, and falls.

**Gate W1:**
- **Speed:** 100 m on D33 and N33 ≤ 18.5 s at 0 / 15 / 20 ms, against r14d's 17.5–18.8.
- **Original plant:** at nominal it loses ≤ 0.5 s against m22.
- **Robustness:** no new falls in the gate.
- **Contacts:** grass wheel-contact runs ≤ 10 of 96.
- **Obstacles:** ≥ 20/36 multi-seed.
- **Mid-speed tracking:** rms ≤ 0.25 at all delays.

**Fallback if PPO cannot rediscover the sprint** (speed at cmd 6 stays below 5.5 at 300 iterations): add sprint teacher rows labelled by r14d on rows ≥ 5 m/s. r14d keeps its sprint on these plants. Its contact margin on grass is worse, so check the wheel gap. This distils r14d's sprint into m22, which was plan 37's second option.

## Stage W2: loaded stops and turns (the biggest hidden-sim risk)

**Problem:** with 10 kg on a corner, m22 falls in 29/30 stops and 7/20 turns. On the new plants it falls in 2/2 for every plant.

**Training:**
- **Teacher:** a rule teacher on loaded stop and turn rows, built as r14d's hold rows were. Possible forms:
  - a braking ramp that limits the deceleration;
  - a wider stance;
  - r14d's own labels, since r14d falls less: 0/20 turns.
- **Rows:** add loaded stop rows (corner COM ±7 cm, 5–10 kg, stops from 3–7 m/s) and loaded turn rows (vx 2–4, wz ±1), at about 15 % of the envs.
- **Length:** about 150 iterations.

**Gate W2:**
- loaded corner stop falls ≤ 5/30 and loaded turns 0/20, on the new plants;
- peak pitch and stopping distance reported;
- W1 metrics within noise.

## Stage W3: total loop delay and tracking

**Problem:** m22 is fine up to about 10 ms of total delay, while r14d holds up to about 30 ms.

**Training:**
- Per-delay mid-speed rows, r5-style, with labels from the W2 policy plus a per-delay correction.
- Training sees the total delay split into an actuator part (as m22's drifting delay) and a sensor part.

**Prerequisite:** measure the hardware loop delay before this stage. Skip it if the delay is under 10 ms.

**Gate W3:**
- 100 m at 20 ms within 0.3 s of 0 ms;
- mid rms ≤ 0.1 at 15 / 20 ms;
- sensor delay 10 ms plus actuator 20 ms costs ≤ 1 s.

## Stage W4: wider sim-to-real DR (can run inside W2 or W3)

Add the losses from the plan 38 sweep:
- mass ×U[0.9, 1.1];
- leg mass ×U[0.9, 1.2];
- per-joint gain spread ±15 % and torque spread ±15 %;
- leg friction loss ×U[1, 3];
- battery no-load ×U[0.9, 1.0] on all joints.

**Gate:** every run of the `run_sim2real.py` mm_* battery at most 1.0 s slower than the matching nominal run, and no falls.

## Deploy / submission

- The actor and the action contract are unchanged.
- deploy.yaml: forward limit set to the measured achievable speed on the D33 plant, wheel clip ±45 unchanged.
- The WHEEL_MAX_SPEED 33 characterisation is committed with the checkpoint, noting it was confirmed by the organisers.

## Main risks

1. **The sprint gait does not come back under PPO** on the slow plant within 500 iterations. Mitigation: the r14d teacher rows.
2. **Copying m22 at low speed fights the new plant at mid speed.** It overshoots cmd 3–4 today, so the copy rows stop at 2.5.
3. **The loss model is wrong.** D or N, or worse than 33. Mitigation: train on the mix, and get the spin-down measurement from the hardware team.
4. **m22's code is not yet pushed.** W1 waits for it. The env DR event and the ramp can be written now.
