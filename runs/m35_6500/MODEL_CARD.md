# m35 @6500 (4 Dec 2026, objective 5: wheel limit 33-35 rad/s)

Stage 3 of the wheel-limit adaptation. Trained on Mars from m34 @6399 for 101 updates (6400 -> 6500). This is the
run's +100 checkpoint; the run continued to 6699.

## What was trained

- **Teacher rt3q10** (`params/teacher_rt3q10.pt`, built by `params/build_q_teachers.sh`). It stacks:
  - model_5500;
  - the slope rule (VBias b 3.5);
  - X6 command feedback;
  - the team lead's **proportional shake rule** (`params/x6qteach.py`);
  - the motor-rule trims of m34's teacher.

  The shake rule cuts the command after X6's feedback:
  `c' = min(cs, max(2, cs - 1.0 * max(0, Q - Qref(v))))`, where:
  - Q = largest |roll rate| + |pitch rate| over the 6 stored frames;
  - Qref(v) = the flat-ground 95th-percentile shake at that speed (`params/qref_vhat.py`);
  - it acts only where the command is above 3.

  It replaces the distilled fixed ~3.5 m/s drop.
- **Teacher rows** (`params/patch_m35.py`, `params/patch_m35b.py`; the tile is taken from the robot's current position):
  - straight flat unloaded rows, as in m34;
  - true climbs: slope tile, and the least nose-up tilt over 6 frames above 0.17;
  - admitted mild rough: random_rough rows <= 9 and obstacles rows <= 8, unloaded, command > 3.

  Every other row is held to m26 @6000.
- **Kept from m34:**
  - W-relative wheel bound (W >= 31);
  - own calf-hip termination;
  - knee flexion and front-knee extension hinges;
  - wheel-gap floors;
  - corrections on held rows.
- Setup: `params/m35_setup.sh`, `params/m35.env`.

## Results

Battery: `params/zero5_m35_6500.json`. 12 seeds per cell, measured leg curve, mirrored braking. Motor rules:
`params/motor_rules_6500.txt` (laptop physics-rate logs).

| | m34 @6399 | m35 @6500 |
|---|---|---|
| motor rules (9 dashes, W 33-35) | 9 / 9 pass | **9 / 9 pass** (knee 32.9-34.6 %, wheel 20.5-29.4 %) |
| 100 m, W 35 / 34 / 33 / 28 | 17.65 / 17.85 / 18.08 / 19.93 s | 17.64 / 17.85 / 18.09 / 19.95 s |
| peak, W 35 / 34 / 33 | 6.390 / 6.325 / 6.259 | 6.396 / 6.341 / 6.254 |
| 15 deg uphill, W 35 / 34 / 33 | 2.70 / 2.62 / 2.54 m/s | **3.52 / 3.45 / 3.39** |
| 25 deg uphill, W 35 / 34 / 33 | 1.60 / 1.57 / 1.54 m/s | **2.19 / 2.15 / 2.11** |
| uneven 2 / 4 / 6 cm at command 7 (W 34) | 4.81 / 2.88 / 2.48 m/s | 4.69 / 2.90 / 2.47 |
| blocks 5 cm at command 7 (W 34) | 2.56 m/s | 2.58 |
| blocks 10 cm falls, W 35 / 34 / 33 | 2 / 4 / 3 | 3 / 2 / 3 |
| payload 10 kg: centred / forward / side / on 4 cm (W 34) | 4.90 / 4.76 / 4.66 / 2.85 m/s | 4.84 / 4.68 / 4.59 / 2.84 |
| commands 2-6 (W 34) | 2.00 / 2.88 / 4.03 / 4.75 / 5.60 | 1.98 / 2.91 / 4.04 / 4.75 / 5.56 |
| 20 ms dash (W 34) | 19.1 s | 19.0 s (12 seeds), 19.10 (laptop s1) |
| failures outside blocks | 0 | 0 |

**Not fixed, and why:**
- **Rough-ground speed is unchanged.** On 4 cm uneven the teacher does 3.94 m/s and the student 2.90. The run resumed
  m34's terrain curriculum (mean row 14.8 of 19). So only about 1.5 % of the copy rows were admitted mild-rough rows; the
  smoke test, from a fresh curriculum, had 10-20 %. Candidate fix: `patch_m36.py` in `collab/obj5`, which pins a share
  of robots to the mild rows at reset.
- **The wheel gap after a push is closer than m34's:** 207.6 vs 227.1 mm at W 34, 211.1 vs 216.5 at W 33 (0 falls).
  Under the team lead's rule (wheels never closer than the parent's) this is a failure.
- **The wheel gap on the W 33 flat dash is 281.2 mm.** That is 4 mm under m26's 285.3.

## Files

| file | what it is |
|---|---|
| `model_6500.pt` | checkpoint |
| `model_6500_jit.pt` | policy, md5 d3b4c4099ccf18c1afd523a38e4a27d2 |
| `deploy.yaml` | the deploy configuration used in every test (md5 b3ab10a6..., same as m34 / m26; gains unchanged) |
| `params/deploy_written_by_training.yaml` | the copy training wrote; it differs only in the command range (lin_vel_x up to 4.25, the curriculum cap at write time) |
| `params/` | stage environment, patches, teacher, gate tools, battery and motor-rule results |

Viewer: `.\scripts\view.ps1 -Model m35 -W 34 -Course dash -Speed 7` (or `-Slope 15`, `-Course blocks`, `-Course uneven`).
