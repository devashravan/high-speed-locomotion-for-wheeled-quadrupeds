txt = r"""

### 12f. m34 final (@6399): full battery (12 seeds, `zero5_m34_6399.json`) + laptop motor rules (seeds 1-3)

**Motor rules.** At 0 ms, W 33-35, 9 of 9 runs pass:

| | m34 @6399 |
|---|---|
| knee | 33.2-34.4 % |
| wheel | 19.9-28.7 % |
| thigh | 17-18 % |
| wheels above 35 rad/s | 1.5 / 4-5 / 12-13 % at W 33 / 34 / 35 |

**Speed and stability** (m26 @6000 / m30 @6399 / m34 @6399):

| | m26 @6000 | m30 @6399 | m34 @6399 |
|---|---|---|---|
| 100 m, W 35 / 34 / 33 | 17.27 / 17.51 / 17.80 | 17.03 / 17.18 / 17.40 | 17.65 / 17.85 / 18.08 |
| peak, W 35 / 34 / 33 | 6.545 / 6.470 / 6.374 | 6.655 / 6.590 / 6.513 | 6.390 / 6.325 / 6.259 |
| 100 m, W 30 / 28 / 26 | stride lost at W 28 | 18.2 / 18.8 / 20.1 | 19.0 / 19.9 / 22.6 |
| failures (all on blocks) | 5 | 5 | 9 (3 self-contacts) |
| 20 ms dash | 18.19 | 17.88 | 19.15 |
| push | 18.67 | 18.34 | 18.79 |
| slope 15 deg | 2.90 | 2.76 | 2.62 |
| slope 25 deg | 1.62 | 1.58 | 1.57 |
| uneven | 18.74 | 19.25 | 19.45 |
| tracking at W 34, cmd 2-6 | 2.03 / 3.03 / 4.07 / 4.66 / - | 2.00 / 2.88 / 4.01 / 4.70 / 5.57 | 2.00 / 2.88 / 4.03 / 4.75 / 5.60 |
| motor rules | FAIL | FAIL | PASS |

**Minimum wheel gap, m34 against m26 (mm):**

| cell | W 35 | W 34 | W 33 |
|---|---|---|---|
| dash | 286.7 vs 271.3, ok | 285.3 vs 291.2, **-6** | 286.6 vs 285.3, ok |
| 20 ms dash | 258-265 vs 250-254, ok | ok | ok |
| push | 220.3 vs 219.5, ok | 227.1 vs 223.1, ok | 216.5 vs 227.8, **-11** |
| blocks | 185.0 vs 201.3, **-16** | 201.5 vs 160.5, ok | 165.1 vs 213.3, **-48** |
| brake | ok | ok | 281.7 vs 288.8, **-7** |

=> m34 is the only model that meets the motor rules, with no folds on the flat cells and the gap at m26's level on flat
ground (W 34 is -6 mm). Its costs:
- 0.3-0.4 s / 100 m and 0.13-0.16 m/s peak against m26;
- 15 deg slope -10 %;
- 20 ms dash +1 s;
- blocks: 9 failures, and the W 33 gap is -48 mm.

These trade-offs, and whether the gap rule allows per-cell exceptions, are the team lead's call.
"""
p = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\plans\obj5_deep_analysis.md"
open(p, "a", encoding="utf-8").write(txt)
log = """
- 5 Dec morning: m34 @6399 full battery (zero5_m34_6399.json): fails 9 (blocks: 3 selfc, 3 fell, 3 unfinished); 100 m W35 /
  34 / 33 17.65 / 17.85 / 18.08, peak 6.390 / 6.325 / 6.259; W30 / 28 / 26 19.0 / 19.9 / 22.6; dash20 19.15; push 18.79;
  slope15 2.62; tracking W34 2.00 / 2.88 / 4.03 / 4.75 / 5.60, W28 cmd6 4.90. Gap vs m26: dash W34 -6, push W33 -11, blocks
  W35 -16 / W33 -48, brake W33 -7, all other cells ok. Motor rules pass 9 / 9 (laptop). Written to plans section 12f.
"""
open(r"D:\inter iit\collab\AUTOPILOT_LOG.md", "a", encoding="utf-8").write(log)
print("ok")
