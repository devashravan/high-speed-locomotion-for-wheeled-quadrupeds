# xTerra (judge) on Discord: everything said so far (to 18 Nov)

The judge is **Aerofreak** (xTerra, PoC for this problem statement). Other posters are participants or the organising committee (Garv, lly, Amar Krish). Dates are message dates. Quotes are shortened; the meaning is kept.

## 1. Rulings and facts from the judge

### Evaluation and scoring

| date | what the judge said | what it means for us |
|---|---|---|
| 1 Nov | The public leaderboard is "unrelated to the final eval scoring"; it is there "to help you with stability analysis". | The leaderboard is a stability check, not the score. |
| 1 Nov | The online check "is the same check I use", but "limited, so there will be a sim to real gap ... mostly only during boundary conditions at high speed". | High-speed edge cases are where sim and hardware differ. |
| 4 Nov | The real event is a **sprint**; "some uneven will be tested and that will be very quick". | No stairs. Flat sprint plus a short uneven section. |
| 10 Nov | "Even if it falls once, self collides once, it's a fail." | **Any self-collision, even a short wheel brush, fails.** Brushes in Deva's sweep are real failures, not noise. |
| 10 Nov | Test cases are "PS specs but cover more real-world scenarios". | Test inside the spec, but with realistic combinations. |
| 10 Nov | "I don't recommend trying to just pass my evals ... you will suffer from Goodhart's law." Judge the policy by whether it "strikes you with confidence that the robot will remain safe and will keep an expensive payload safe". | Robust-looking behaviour everywhere, not passing a list of cases. |
| 10 Nov | "Sim already has a low weightage, focus on getting a good result on hardware." | Hardware (the real 100 m) is the target. |
| 17-18 Nov | The online eval is "still very naive" (8 scenarios); the judge checks his own policies on "upwards of 150". He **retracts** "if the online eval passes, the policy is deployable": "you guys are completely ignoring stability". More scenarios are coming, and a meeting on common locomotion-policy issues. | Passing the leaderboard is not enough. Expect a harder eval soon. Deva's 93-run sweep is closer to his 150 than the leaderboard is. |
| 13 Nov | "Great to see our first 8 m/s mark. Has anyone calculated what the actual limit for the robot might be? Would require some good mechanics." | The mechanics work (stance speed budget, wheel-only thrust) is worth showing him and putting in the report. |
| 13 Nov | Offered a public review of policies' behaviour for teams that opt in (behaviour only, no architecture). | Opt in with the stability candidate. |

### Hardware and joint limits

| date | what the judge said | what it means for us |
|---|---|---|
| 10 Nov | On real robots, when a joint reaches its limit, "it will derate the joint (reduce its kp) until it goes back into normal working zone". | A policy that presses a joint stop gets a softer leg on hardware. Keep the calf-stop margin (CaT) and do not ride the stops. |
| 17-18 Nov | "The policy output won't be clipped, however, if the joints are hitting their limits in hardware, they will be derated; I am not simulating this yet." | Same: sim does not show this yet; our margin has to. |
| 17-18 Nov | Hardware joint angle and joint velocity limits are "as designed by the team"; hardware updates will be shared; manufacturing variation is the sim-to-real gap. | Use `dhav1w_constants.py`. |
| 18 Nov | The URDF's 6.8 rad/s leg limits and 73 rad/s wheel limit are **wrong** ("URDF is wrong, my bad"). | The constants file (hip / thigh 19.03, knee 9.52, wheel 45 rad/s) is the reference. |

### deploy.yaml, constants, gains, architecture

| date | what the judge said | what it means for us |
|---|---|---|
| 4 Nov | TorchScript `final.pt` is accepted; the rebuild from the runner is the same as the current eval setup. Update the **whole codebase** in the fork, not only `submission/`. | Keep architecture code committed with every submission. |
| 4 Nov | "Make sure your deploy.yaml has the correct max speed your policy is trained to." | The forward limit must match training (and is the speed every case is tested at). |
| 10 Nov | The leaderboard script currently reads actuator values from `deploy.yaml`; **the final evaluation uses the `dhav1w_constants` characterisation by default**. A different training characterisation is not disqualified, but the policy is expected to be robust to his. | Never edit actuator values in `deploy.yaml`. Leaderboard numbers from edited files will not hold in the final eval. |
| 17-18 Nov | In the final eval, the **actuator blocks, effort limit, wheel velocity clip and policy_dt are fixed**. The ongoing leaderboard is "not concerned with the final evaluation". kp / kd are the values you train with (40 / 1 tested; others allowed). | Same as above; kp / kd remain ours. |
| 10 Nov (8 items) | 1. Don't play with action scales. 2. No point changing joint limits / torques / velocities in `deploy.yaml`; in training use whatever you want. 3. Default joint positions may change. 4. kp / kd may change (watch oscillation or slow motion); **never wheel kd > 1.5**. 5. **Don't change observations.** 6. Policy rate 50 Hz. 7. History size / length is our choice. 8. Nominal height changes with the default pose. | Recorded in `CLAUDE.md` §1. |
| 1 Nov | Actor size: "you can comfortably scale to a million params"; the real upper cap is still to be measured (18 Nov: "you guys are really pushing the limits", answer coming with priority). | A larger actor is allowed up to ~1 M parameters. Our 512-256-128 actor is ~0.5 M with a 12-frame input; 1024-512-256 with a 12-15 frame input is ~1.4-1.6 M, above that. |

### Payload, COM shift and heading (private thread, 14-16 Nov)

| question | answer |
|---|---|
| Upper cap of the payload? | **10 kg, as in the PS** ("at least 10 kg" does not mean more). |
| Does the hidden sim have a heading / yaw controller that corrects the robot if it loses track? | **No heading control.** |
| (14 Nov, private thread) Is the 7 cm COM shift in the PS the COM of the entire robot or only the trunk / torso? | **Whole robot.** |
| (14 Nov, private thread) Where is our policy failing in your eval script? | He offered to review our policy in the public Google Meet; we accepted. |

### Process

- 31 Oct / 1 Nov: "This is a research based PS, treat it like one": extensive literature review; **cite your sources**.
- 6 Nov: log experiments; the final report must show **ablations, including failed experiments**, enough to explain the whole month run by run.
- 6 Nov: use server-grade GPUs and many envs.
- 9 Nov: hide personal information in the fork; the OC may disqualify a team that reveals its identity.
- Doubts: ask in the channel or the team's private thread; the judge answers in batches.

## 2. Still not answered (ask in the private thread)

1. Where is the payload mounted (position and height on the trunk)?
2. How is "max vx" on the leaderboard measured: instantaneous, or averaged over a window?
3. Is a new submission's leaderboard result replacing the previous one, or does the best count?
4. Which 8 scenarios run now, and when do the new ones arrive?

(Answered 14 Nov: the ±7 cm x / y, +14 cm z COM shift is the **whole robot's**.)

## 3. What changes in our plan

- **Self-collision is a hard fail, however short.** Robust3 1000 (0 brushes in Deva's sweep) is preferred over checkpoints with brushes; Robust5 EYS (leg-to-leg contact ends the episode) matters more than planned.
- **Joint-limit derating on hardware.** Margins on the calf stop and on torque saturation are a hardware requirement, not a nice-to-have.
- **The leaderboard is no proof of safety** (judge's own words). Keep Deva's sweep and more seeds as the gate; expect a harder official eval.
- **The real event is a sprint plus a short uneven stretch.** Straight-line holding, launch and the 10 cm in-spec features matter most.
- **Actor size cap ~1 M parameters** for the fresh-start architecture choice.
- **The whole-robot COM shift is confirmed** (14 Nov). Deva's group C and our training payload (`payload_whole_body_com`: 10 kg placed up to ~23 cm off the robot's COM) model the right case, so C (the off-centre turn) is an in-spec failure to fix, not a stricter reading of the spec.
- **Policy review in the public meet:** the judge offered to review our policy; bring the submission candidate (Robust3 1000 or the best Robust5) and its Deva-sweep summary.
