# Plan m15: lower 100 m dash time from m14 @3289 (1 Dec 2026)

Team lead, 1 Dec: "nah now lets optimize 100m dash time". Base = m14 @3289 (not adopted as submission yet).

## Where m14's time goes (laptop = Mars: 17.30 vs 17.31 s)
Held 6.37 m/s -> ideal 15.71 s; the launch loses 1.59 s: 0.67 below 3 m/s, 0.63 in 3-5, 0.29 above 5
(`tools/dash_loss.py`, `dash_bands.py`, `dash_bands_m14.txt`). Below 4.5 m/s the leg motors are almost never
saturated: the slow 3-5 m/s phase is the policy's choice. With 10 ms delay the same policy runs 17.02 s, 0.19 s of it
from a higher cruise speed (longer thigh stroke), 0.09 s from the launch.

## Screens (laptop, 2 seeds, rules on top of m14, no training)
Score = mean 100 m over 0 / 10 / 20 ms (GPT 198 agrees; 30 ms reported, not gated).

| rule | 0 ms | 10 ms | 20 ms | mean | vs m14 |
|---|---|---|---|---|---|
| m14 | 17.34 | 17.03 | 17.36 | 17.24 | - |
| stride +10 % | 17.21 | 16.99 | 17.51 | 17.24 | 0 |
| rear lead +0.2 (`pwrap ld=0.2,ldm=rt`) | 17.35 | 16.83 | 17.20 | 17.13 | -0.12 |
| wheel boost to 38 rad/s (`lboost bf=4,br=4,w=30:38,q=1.6:2.6`) | 17.27 | 16.93 | 17.17 | 17.12 | -0.12 |
| **boost + lead (T1)** | **17.24** | **16.67** | **17.02** | **16.98** | **-0.27** |

T1: peak 6.47 / 6.66 / 6.43; wheel gap 293 / 266 / 253 mm (m14 289 / 265 / 249); dip 3.6-3.7 deg; no fall or contact;
wheel max 42.5-43.2 rad/s (m14 41.9-43.0, all over the 40-41 rule on the laptop - GPT: judge against the parent).
Costs: rear track at the launch 430-434 mm at friction 0.4 / 0.8 (m14 412-420), rear hip out 3.4 deg (m14 1.5);
friction 0.2 same as m14 (421); wheel slip in the launch 1.43 m/s (m14 0.88); 0-3 m/s 3.66 m/s2 (m14 3.23).
Strides +20 % help at 0 ms but lose at 10-20 ms (they act like extra delay).

GPT 198 (`198_codex_reply.md`): rank lead first, back-half stride second, small wheel assist (<= +1 rad/s) third;
launch-loss floor ~1.35-1.45 s; gate mean <= 17.15 s on 36 paired seeds, no delay slower by > 0.05 s; warns the
boost risks the first obstacle 4 m after the start and must be checked on bars / step entry.

## Steps (each needs the team lead's go)
1. Mars screen of T1 and T2 = lead only (no training): 36-seed dashes at 0 / 10 / 20 / 30 ms, obstacle group (bars
   and step at 4 m read separately), pushes, friction 0.2-1.0 stance. Mars disk at 583 MB: clear old packages first.
2. Copy run m15 from m14 @3289 with the teacher that passes (labels every row; where the teacher equals m14 it holds
   m14, so the vector tracking is kept), 10 critic + 300 actor updates, ~35 min.
3. Gate: mean 100 m over 0 / 10 / 20 ms <= 17.15 s (Mars m14 17.23); no delay slower than m14 by > 0.05 s; peak >= 6.0
   at every delay; 0 falls / contacts at 0-20 ms; wheel gap >= 288.1 mm at 0 ms; dip <= 4 deg; obstacles >= 96/108;
   pushes >= 96/102; vector table and friction stance kept; wheel speed and torque no worse than m14.
