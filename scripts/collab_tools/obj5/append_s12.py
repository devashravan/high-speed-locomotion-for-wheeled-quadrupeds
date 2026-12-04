txt = r"""

## 12. Night of 4 Dec: what was found and fixed (autopilot; Codex 249 / 250)

All numbers are measured. They come from 12-seed Mars batteries (zero5, measured leg curve + mirrored braking) or from
laptop physics-rate logs (`rt_rules.py`). Log: `collab/AUTOPILOT_LOG.md`.

### 12a. m30 (stage 1) final: fast and fold-free, but it breaks the gap rule and the motor rules

m30 @6399 against m26 @6000:

| | m26 @6000 | m30 @6399 |
|---|---|---|
| 100 m, W 35 / 34 / 33 | 17.27 / 17.51 / 17.80 s | 17.03 / 17.18 / 17.40 s |
| peak, W 35 / 34 / 33 | 6.545 / 6.470 / 6.374 | 6.655 / 6.590 / 6.513 |
| 100 m, W 30 / 28 / 26 | loses the stride at W 28 | 18.2 / 18.8 / 20.1 s |
| failures | 5 | 5 (blocks only) |
| minimum dash gap, W 34 / 33 | 291 / 285 mm | 270 / 274 mm |
| minimum gap on blocks, W 33 | 213 mm | 156 mm |

- Self-contacts: 0 on the flat dash, the push and the brake at 0-20 ms.
- Motor rules: knee about 37.5 %, wheel about 93 %. Both fail.
- Package: `runs/m30_6399.zip`.

### 12b. Where the fold comes from in training

A diagnostic run of 30 updates from m30 @6399 recorded 78 calf-hip hits. Hits per 10k steps:

| condition | hits per 10k steps |
|---|---|
| mirrored braking | 0.31 |
| plateau braking | 0.05 |
| lag 0 / 5 ms | 0.12 / 0.09 |
| lag 10-30 ms | 0.23-0.33 |
| payload | 0.32 |
| slopes | 0.42 |
| command >= 6 m/s | 0.41 |

95 % of hits came on mirrored-braking environments.

What the evaluator shows at 30 ms delay:
- self-contacts: m26 8 / 12 runs, X6 3 / 12;
- the pair is the FRONT-left calf against its own hip, by the same mechanism as the rear fold.

### 12c. Motor rules: mechanism, and what passes

- **Rear knee duty is about 37 % in every model.** 30 of those points are the knee DRIVING at 11-12.2 rad/s in swing,
  where the measured curve leaves 0-15 N.m. Formulas were verified against the evaluator logs.
- **Capping knee drive through the position target is costly.** Inside the 20 ms step the PD request decays as the knee
  moves:
  - cheapest pass (cap above 11.9 rad/s): +0.2 s / 100 m;
  - a cap active at all speeds: -0.66 m/s peak.
- **Codex's earlier-return trim is cheaper.** It adds +0.10 rad to the rear-knee target during fast, late flexion.
  Reproduced on the laptop: knee 33.8-34.0 % at 17.64 s.
- **Wheel cap 0.90 x L(w) above 27 rad/s** brings wheel duty from about 96 % to 22-27 %.
- **The caps cost wheel gap.** They shift the rear legs' working range forward by about 0.05 rad, and the minimum gap drops
  about 10 mm. **Fix:** move the rear thighs back +0.03 rad. That restores 294-299 mm at no extra speed cost.

**rt03** = X6 k3 + wheel cap 0.90 above 27 + knee trim 0.10 + rear thighs +0.03:

| W | knee | wheel | thigh |
|---|---|---|---|
| 35 | 34.4-34.6 % | 24 % | 21 % |
| 34 | 33.7-34.5 % | 24-25 % | 21 % |
| 33 | 33.6-33.7 % | 26-27 % | 20 % |

All motors pass at W 35-33. Rule checks are at 0 ms. Under 10-20 ms delay some motors exceed 35 %; the team lead accepted
limit hits under delay on 28 Nov.

rt03's 12-seed battery:

| | m26 | rt03 |
|---|---|---|
| 100 m, W 35 / 34 / 33 | 17.27 / 17.51 / 17.80 s | 17.47 / 17.68 / 17.90 s |
| peak, W 35 / 34 / 33 | 6.545 / 6.470 / 6.374 | 6.49 / 6.42 / 6.33 |
| 100 m, W 30 / 28 / 26 | loses the stride at W 28 | 18.6 / 19.0 / 19.2 s |
| push | 18.67 s | 18.30 s |
| failures | 5 | 9 (blocks only) |

- **Gap:** at or above m26's minimum in every cell except blocks at W 33 (196 vs 213 mm), with -1 mm on the dash at W 34
  and -1.5 mm on the push at W 33.
- **Price of the motor rules:** about 0.1-0.2 s / 100 m and 0.05 m/s peak against m26, which does not meet the rules, and
  about 0.5 s against the uncapped m30 / X6.

### 12d. m31 (stage 2), launched during the night

- Start: m26 @6000.
- Teacher: rt03 on straight flat and climbing rows.
- Wheel-gap floor per action delay, at rt03's minima: 288 / 279 / 254 / 210 mm at 0 / 10 / 20 / 30 ms; 218 mm on
  push-recovery rows.
- C1 calf-hip termination and the flexion hinge are kept from m30.
- 400 updates.

Decision gates:
- motor rules on the student below 35 % at W 33-35;
- 0 own-pair contacts at 0-20 ms;
- gap at least rt03's minimum per cell;
- dash, push, W 28 and tracking against m26 and m30.

Results: see 12e, written when they are in.
"""
p = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\plans\obj5_deep_analysis.md"
open(p, "a", encoding="utf-8").write(txt)
print("ok")
