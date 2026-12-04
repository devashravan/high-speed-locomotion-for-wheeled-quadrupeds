txt = """

## 13. Blocks and slopes + the proportional shake rule (4 Dec ~13:00-14:00; Codex 254 / 255)

### 13a. Why rough ground is slow: the quiet-ground rule
Every model since m17a carries the qcalm rule, which was distilled into the policy: when the shake Q (largest
|roll rate| + |pitch rate| over the 6 stored frames) passes about 1.1-2.0 rad/s, the robot behaves as if commanded
about 3.5 m/s. Normal shake on flat ground rises with speed (`qref_vhat.py`, teacher family, p95): at most 1.0 below
2.5 m/s, 1.3-1.4 at 3.5-4, 2.5-2.7 at 4.5-5, and 3.1-3.3 above 5.5. A fixed trigger therefore fires on mild rough
ground, where m34 reaches 2.88 m/s on 4 cm uneven at command 7.

Hiding the shake from the policy does not release the cap (`qprop.py`: 4 cm uneven 2.88 -> 2.97), because the cap is
learned from other cues as well. A drop that ignores speed kills the sprint (dash 5.05 m/s).

### 13b. The team lead's rule, speed-aware (`x6qteach.py`, X6Q)
`c' = min(cs, max(2, cs - kq * max(0, Q - Qref(v))))`

- cs is X6's command after its feedback and saturation. Applying the drop before X6 would let the feedback push it
  straight back up.
- v is the same calibrated estimator speed X6 uses.
- The rule acts only where the raw command is above 3.
- Calm ground means no change; the drop grows with the shake above normal.
- kq 0 equals rt3s35 exactly.

### 13c. Teacher screens (Mars, seeds 0-11 paired, measured curve + mirrored braking)

| | m26 | m34 @6399 | rt3s35 (kq 0) | rt3q05 | **rt3q10** |
|---|---|---|---|---|---|
| blocks 10 cm, fails W 35 / 34 / 33 | 0/4/1 | 2/4/3 | 0/3/5 | 2/3/3 | **1/0/1** |
| blocks 10 cm, time (s) | 49.0/49.7/49.9 | 49.4/49.5/50.0 | 49.2/49.9/50.6 | 48.0/48.7/49.9 | 46.8/48.4/49.0 |
| 100 m dash (s), W 35 / 34 / 33 | 17.3/17.5/17.8 | 17.7/17.8/18.1 | 17.5/17.8/18.0 | 17.5/17.8/18.0 | 17.5/17.7/18.0 |
| uneven 2 / 4 / 6 cm, cmd 7 (m/s) | 4.49/2.74/2.43 | 4.81/2.88/2.48 | 4.94/3.90/2.74 | 4.94/3.93/2.77 | 4.93/3.94/2.88 |
| blocks 5 cm, cmd 7 (m/s) | 2.53 | 2.56 | 2.98 | 3.07 | 3.22 |
| slope 15 / 25 deg uphill | 2.90/1.62 | 2.62/1.57 | 3.66/2.10 | 3.66/2.10 | 3.66/2.10 |
| 10 kg on 4 cm uneven (m/s / min gap) | 2.82/316 | 2.85/312 | 3.21/247 | 3.23/238 | 3.22/275 |
| uneven 4 cm cmd 4 / 5, blocks 5 cm cmd 5 | - | 3.47/3.59/3.36 | 3.60/3.91/2.96 | - | 3.59/3.97/3.26 |

Payload on flat (pl10 / pl10f / pl10s): rt3s35 4.98 / 4.89 / 4.90 against m34 4.90 / 4.76 / 4.66. The 20 ms dash
takes 19.0 s (m34 19.1); W 28 dash0 19.1 s (m34 19.9). Every cell has 0 failures except 10 cm blocks.

=> rt3q10 is the m35 teacher. On 10 cm blocks it falls 2/36 times where m34 falls 9/36, and it finishes faster. Flat
speed is unchanged. The one cell where it is slower is 5 cm blocks at command 5: -3 % against m34.

### 13d. Training terrain, measured (`mars_terrain_probe2.py` on the m34 scene)
The scene has 20 rows x 5 columns of 24 m tiles:
- obstacles: boxes and pits, +-(2 + 0.5 r) cm;
- flat;
- random_rough: noise of about +-0.25 r cm;
- a15_uneven: the payload course, with 6 / 12 / 20 cm bumps by row band;
- d2_slope.

Mild rows that could be admitted: random_rough <= 9 (+-2.3 cm) and obstacles <= 8 (+-5 cm). The a15 tiles cannot be
admitted.

### 13e. m35 code (`patch_m35.py`, `patch_m35b.py`, `m35_setup.sh`)
- The env publishes a class for each robot, from the tile it is on now: a slope bit and a mild bit, both only for an
  unloaded robot outside a push-recovery window.
- The copy stage records the class for each transition, with the masked-anchor timing.
- Climb rows = slope tile AND the least nose-up tilt over the 6 frames above 0.17 AND command above 2.5.
- Mild rows = the mild bit AND command above 3.
- Everything else stays as in m34: W9 (W >= 31), C1, both knee hinges, the gap floors, HOLDFIX, and payload / severe
  rough / steering held to m26.
- Resume m34 @6399 with rt3q10 as teacher.
- Checks done: the patch chain reproduces the live m34 sources byte for byte; teacher parity between the Mars GPU and
  the laptop CPU is 3.8e-6; the anchors are verified.
"""
p = r"D:\\inter iit\\high-speed-locomotion-for-wheeled-quadrupeds\\plans\\obj5_deep_analysis.md"
open(p, "a", encoding="utf-8").write(txt)
print("ok")
