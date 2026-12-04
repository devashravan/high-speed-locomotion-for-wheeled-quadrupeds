# m36b @6997 (4 Dec 2026, objective 5: wheel limit 33-35 rad/s) — clean checkpoint for the speed phase

Trained on Mars from m35 @6698 for 300 updates (6698 -> 6997).

- **Teacher: rt3r25** (`params/teacher.pt`; built by `params/build_r_teachers.sh`, `params/rbias.py`,
  `params/x6qteach.py`). It stacks four rules on model_5500:
  - the slope rule (VBias 3.5);
  - a **rough-ground speed-estimate bias** of 2.5 m/s, used only when the body shakes more than flat ground does at that
    speed;
  - X6 command feedback;
  - the team lead's **proportional shake rule**: the command drop grows with the shake above the flat-ground level,
    instead of a fixed 3.5 m/s;
  - the motor-rule trims of the m34 teacher.
- **Teacher rows** (`params/patch_m35*.py`, `params/patch_m36*.py`, with the tile taken from the robot's current
  position):
  - flat, unloaded, straight rows;
  - true climbs;
  - **all unloaded rough tiles** (random_rough and obstacles, every row) at full copy weight.

  Payload, steering and everything else are held to m26 @6000.
- **Kept from m34 / m35:**
  - W-relative wheel bound (W >= 31);
  - own calf-hip termination;
  - knee flexion and front-knee extension hinges;
  - wheel-gap floors per action delay and after a push.
- Stage file: `params/m36b.env`.

## Results

All results use the measured leg curve, mirrored braking and paired seeds. Gate battery: `params/zero5_m36b_6997.json`,
12 seeds. Blocks / push screen: `params/zero5_x_m36b_6997.json`, seeds 12-35, so 36 seeds per W together with the
battery. Motor rules: `params/motor_rules_6997.txt`, laptop physics-rate logs.

| | m35 @6698 (previous best) | **m36b @6997** |
|---|---|---|
| 100 m, W 35 / 34 / 33 / 28 | 17.62 / 17.84 / 18.06 / 19.80 s | **17.53 / 17.72 / 17.92 / 19.07 s** |
| peak (laptop, W 35 / 34 / 33) | 6.40-6.45 / 6.33-6.34 / 6.24-6.32 | 6.41-6.49 / 6.37-6.41 / 6.28-6.32 |
| 15 / 25 deg uphill (W 34) | 3.48 / 2.14 m/s | 3.48 / 2.17 |
| uneven 2 / 4 / 6 / 8 cm at command 7 | 4.87 / 2.99 / 2.49 / - | **4.98 / 4.03 / 3.05 / 2.50** (0 falls) |
| uneven 4 cm at command 5 | 3.57 | **4.03** |
| blocks 5 cm at command 7 / 5 | 2.57 / 3.32 | **3.32 / 3.59** (0 falls) |
| blocks 10 cm, 108 runs: failures | 22 / 108 | **14 / 108** |
| blocks 10 cm, clean mean (W 35 / 34 / 33) | 2.09 / 2.06 / 2.02 | 2.15 / 2.13 / 2.08 |
| blocks 10 cm at command 4 (12 runs) | 4 failures | 1 failure |
| push wheel gap, 36 runs per W: min / 5th percentile (W 34, W 33) | 215 / 225, 214 / 232 mm | 206 / 218, 216 / 221 mm (0 failures) |
| 10 kg: flat / forward / side / on 4 cm | 4.87 / 4.72 / 4.66 / 2.83 | 4.84 / 4.82 / 4.65 / 2.89 |
| 20 ms dash, turning, commands 2-6, braking | no failures | no failures, same tracking |
| motor rules (knee share at >= 95 % torque, rule < 35 %) | knee <= 34.8 % | knee <= 34.9 % at W 33 / 34; **35.1-35.3 % at W 35** (team lead: up to 0.3 over is fine) |

The teacher itself fails 7 / 84 runs on 10 cm blocks. It is the remaining headroom.

## Notes

- **Use 36+ seeds for blocks and push.** On 12 seeds, m35 @6698 showed 4 / 36 block failures. On 108 runs it is
  22 / 108. Single 12-seed draws of block falls and worst push gap swing by a factor of 2-3 between neighbouring
  checkpoints.
- **The knee share creeps up with training on this recipe:** 34.5 % at 6900 and up to 35.3 % at 6997, at W 35. The
  next speed work should watch it.
- **On 10 cm blocks every model rolls at about 2-2.5 m/s.** The team lead accepted that speed and asked only to minimise
  the falls.

## Files

| file | what it is |
|---|---|
| `model_6997.pt` | checkpoint |
| `model_6997_jit.pt` | policy, md5 93a950e3259a5c5dea34b78c78d58a54 (the file tested on Mars and the laptop) |
| `deploy.yaml` | the deploy configuration used in every test (md5 b3ab10a6..., same as m34 / m35 / m26; gains unchanged) |
| `params/` | stage environment, all patches, teacher and its build tools, gate scripts, results |

Viewer: `.\scripts\view.ps1 -Model m36b -W 34 -Course dash -Speed 7` (also `-Course blocks`, `-Course uneven`, `-Slope 15`).
