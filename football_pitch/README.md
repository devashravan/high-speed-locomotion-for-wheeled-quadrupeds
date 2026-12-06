# Football-pitch terrain for DHAV-Hy evaluations (model v6, 1 Dec 2026)

This is for anyone, human or AI assistant, who wants to test a DHAV-Hy policy on a natural-grass football pitch in
MuJoCo. The robot's real 100 m dash will be on such a pitch. Read section 1 before building any rough terrain for a
wheeled robot.

## 1. What was wrong with the first model, and why

**First model (v1–v5): a MuJoCo `hfield`.**
- The pitch was a height map: band-limited bumps of 2–12 m wavelength, fine roughness, divots and a 1 % cross-fall,
  scaled to the right evenness.
- It looked right, but every policy came out far too slow on it: 3.6–4.4 m/s, where the same policy holds about 6.3 m/s
  on a plane.

**The slowness came from the surface type, not the bumps.** Ablation (`evidence/heightfield_ablation.txt`, policy m14,
100 m at command 6.5, friction 0.5):

| surface | mean speed |
|---|---|
| ground plane | 6.26 m/s |
| hfield, perfectly flat (0.5 mm grade) | 4.21 m/s |
| hfield, 20 mm grade, fine roughness off | 4.21 m/s |
| hfield, 20 mm, only the long undulation | 4.28 m/s |
| hfield, 20 mm, only the fine roughness | 4.13 m/s |

Remove every feature and the robot is still 2 m/s slower on a perfectly flat hfield. The terrain shape is not the
cause.

**Mechanism:**
- MuJoCo has exact contact formulas for a cylinder (the wheel) against a plane or a sphere.
- Against an hfield it uses its general convex-collision routine, which builds contacts from prisms of the height map.
- A free-rolling wheel pair coasts down faster on the flat hfield: 1.006 m/s² deceleration against 0.762 on the plane
  (`evidence/wheel_coast_test.py`).
- A driven, loaded wheel loses even more thrust there. Switching MuJoCo's convex routine to libccd fixed the coasting
  but not the driven case.
- So the hfield adds artificial drag and slip at the tyre. A rigid wheel on rigid flat ground must behave like the plane.

**Lesson:**
- Before trusting any new terrain for a wheeled robot, run the robot on a perfectly FLAT version of it and compare with
  the plane.
- If flat-but-new is slower, the contact model is wrong, not the policy.

## 2. The correct model (v6): ground plane + sphere caps

The pitch is the normal ground plane with spherical domes: sphere geoms placed so only a shallow cap sticks out of the
plane. Plane and sphere both have exact wheel-contact formulas, so a flat stretch is exactly the plane.

**Shape:**
- **Long undulation:** broad domes 1.5–4 m across, covering about 70 % of the strip, height 30–100 % of the scale.
- **Tufts / fine roughness:** small domes 12–30 cm across, 1.2 per m², height 10–30 % of the scale.
- **Scale:** set so that the 95th-percentile **gap under a 3 m straightedge** equals the chosen grade. This is how
  pitches are actually specified and measured (FIFA, Grounds Management Association).

**Grades** (checked by ray-casting the built MuJoCo surface):

| grade | meaning | 3 m straightedge gap | height std | highest dome | local slope p95 |
|---|---|---|---|---|---|
| 10 mm | FIFA-quality surface | 9.9 mm | 5 mm | 21 mm | 1.6 % |
| 20 mm | ordinary natural pitch (Sport England / GMA figure) | 19.8 mm | 10 mm | 42 mm | 3.3 % |
| 35 mm | worn community / college ground | 34.7 mm | 18 mm | 73 mm | 5.7 % |

**Friction:** the wheel's sliding friction in the evaluator.

| condition | friction | source range |
|---|---|---|
| dry grass | 0.5 | tyre on grass 0.35–0.5, measured 0.21–0.59 |
| damp | 0.35 | |
| wet | 0.2 | wet grass 0.17–0.24 |

Rolling resistance needs no extra term: the evaluator's wheel already has rolling friction 0.01 m, which is 0.116 of
the load at r = 0.086 m. Measured on grass: 0.045–0.09.

**Not modelled:**
- hollows below the plane (divots) and the 1 % cross-fall (domes can only go up);
- soft soil, the wheel digging in, torn turf, long grass, wet patches.

It is rigid ground with the right shape and friction. Real traction can be lower than the friction number.

**Sources:**
- FIFA Quality Concept handbook (< 10 mm under 3 m): <https://www.uefa.com/newsfiles/38018.pdf>
- GMA straightedge method / 20 mm: <https://toolkit.thegma.org.uk/football/football-tasks-equipment/football-maintenance-specialist-tasks/assessing-pitch-quality-football/straight-edge/>
- FIFA Code of Practice 2023 (profile 0.5–1 %)
- Cenek, roadside grass friction (wet 0.17–0.24)
- ATV tyre rolling resistance on grass (0.045–0.09)

## 3. How to use it

### A. Any MuJoCo scene: `football_pitch.py` (standalone, needs only numpy; mujoco for `--check`)

```bash
python football_pitch.py --grade 0.020 --out pitch_geoms.xml
python football_pitch.py --grade 0.020 --scene your_scene.xml --out your_scene_pitch.xml --check
```

- **First command:** writes `<geom>` lines to paste inside your scene's `<worldbody>`, next to the ground plane.
- **Second command:** writes a copy of your scene with the pitch added. `--check` ray-casts the built surface and prints
  the straightedge gap, which should be close to the grade.
  - Put the output next to the original scene, so relative mesh / include paths still resolve.
- **Options:**
  - `--length 105` m of pitch along +x, starting at `--x0 3` (keep a flat run-up for the standing start);
  - `--width 4` m, centred on y = 0;
  - `--seed N` for another layout.
- **Then run the robot** with the wheel friction set to 0.5 / 0.35 / 0.2.

### B. The team evaluator (`scripts/_track_builder.py` + `scripts/eval_scenario_dhav1w.py`)

`evaluator_patch/_track_builder.py` is the evaluator's track builder with the `football` terrain added
(`evaluator_patch/_track_builder_football.diff` = the change against the unpatched file). Copy it over
`scripts/_track_builder.py`, then:

```bash
python scripts/eval_scenario_dhav1w.py --policy <final.pt> --deploy-cfg <deploy.yaml> --leg-curve measured \
  --cmd-vel 6.5 0 0 --distance 100 --heading-hold line --terrain football --terrain-height 0.020 --friction 0.5
```

- `--terrain-height` = the grade (0.010 / 0.020 / 0.035).
- `--friction` = dry / damp / wet (0.5 / 0.35 / 0.2).
- `--seed N` = another layout.
- The patched file can still build the old hfield model with env `XT_FB_MODEL=hfield`, only to compare. Do not use
  its numbers.

## 4. Reference result: policy m14 @3289, 100 m at command 6.5, 2 layouts each, 0 ms delay

`evidence/m14_on_the_pitch_v6.txt`. Time (mean speed over the 100 m):

| grade | friction 0.8 | 0.5 dry | 0.35 damp | 0.2 wet |
|---|---|---|---|---|
| flat plane | 17.45 s | 17.55 s | 17.89 s | 19.36 s |
| 10 mm | 17.53 s (5.70 m/s) | 17.72 (5.64) | 17.99 (5.56) | 19.55 (5.12) |
| 20 mm | 17.79 (5.62) | 17.92 (5.58) | 18.32 (5.46) | 19.97 (5.01) |
| 35 mm | 18.41 (5.43) | 18.48 (5.41) | 18.92 (5.29) | 20.73 (4.82) |

- No fall, self-contact or leg contact.
- Held speed 5.67–6.26 m/s.
- Wheel speed peaks at 40–46 rad/s on the bumps (40–42 on flat).
- A plausible pattern: bumps cost 1–6 %, and wet grass costs about 10 %.
