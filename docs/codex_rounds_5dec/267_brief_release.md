# 267 brief: release decision m36b / ff04 / m38 / m39 (5 Dec 13:40 IST, deadline 6 Dec 23:00)

Goal (unchanged): real robot holds >= 5.5 m/s at cmd 7 and does not fall; declared max 7.0; gains/interface fixed.
All runs: measured leg curve, mirrored braking, W34 unless stated, obs noise 1.

## Candidates
- m36b @6997: parent, current submission.
- ff04: m36b with front-thigh offset -0.04 rad folded exactly into mlp.6.bias ch 1/5 (constant, all commands).
- m38 @7296: m36b distilled (TrackBCPPO, 300 upd, LR 1e-5) from g04 = offset gated 0 below cmd 5.0, full at 6.5.
- m39 @7296: m38 recipe + leg motor randomisation (35 % rows: torque x0.8-1.0, speed x0.85-1.0; 20 % overspeed alpha 0.3-1.0).

## Fresh-seed qualification, cmd 7, seeds 10000-10059, failures / 60 (dash / push / brake / un4)
| factor | m36b | ff04 | m38 |
|---|---|---|---|
| nominal | 0 | 0 | 0 (held 6.10) |
| drift100 | 34/26/13/8 | 0/0/0/4 | 0/1/0/? (partial) |
| kp1.2 | 23/18/10/1 | 3/7/3/0 | 10/10/8/2 |
| jump | 18/18/18/2 | 0 | (running) |
| miss2 | 11/11/11/1 | 4/4/4/0 | 3/3/3/0 |
m38 kp1.2 failures are flips (pitch 71 deg).

## Skills, laptop, fresh seeds 11000-11029 (falls / 30; mean speed)
(see table in AUTOPILOT_LOG; key) drift20 17 / 0 / 0; blocks10 6 / 6 / 8; cmd5 mean 4.78 / 4.42 / 4.74;
cmd6 5.57 / 5.15 / 5.32; slope15 3.47 / 3.41 / 3.22; dash0 mean 6.16 / 6.03 / 6.03.

## m39 dev seeds (12 / cell) cmd 7: nominal held 6.11; failures drift100 3, kp1.2 3 (un4 partial), tick2 3, jump 0, miss2 0.
m38 dev same cells: drift100 1, kp1.2 6, tick2 2.

## New risk battery (12 seeds x 4 tasks, cmd 7): RISK_TABLE

## Buzz (lag-1 autocorr of action steps, after launch): all leg groups +0.41..+0.86 for all three; wheels ~0 at dash
(step reversal 34-41 %, RMS step 0.09). No every-tick alternation.

## Questions
1. Which one ships: ff04 (most robust at 7, under-tracks mid commands by 0.3-0.4) or m38 (tracks, weaker at kp1.2) or m39?
2. Is the mid-command under-tracking of ff04 a real problem for the judge (they command stepped speeds; scoring is max vx + stability)?
3. With ~33 h left, is one more short run worth it (e.g. m38 recipe with kp-spread rows, XT_M37_KP) or freeze now?
Keep the answer short: decision, reason, the one check that could overturn it.
