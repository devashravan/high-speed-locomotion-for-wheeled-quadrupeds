# Football-field terrain model (1 Dec 2026)

Team lead: "physically, this robot would be deployed on a football field ... make a general football field terrain ...
its friction coefficient, its roughness, the slight bumps ... test my model on a 100 m dash at 6.5 commanded velocity".

## What a football pitch is, in numbers (sources at the end)
| property | figure | used in the model |
|---|---|---|
| Surface evenness (largest gap under a 3 m straightedge) | FIFA football turf (artificial): < 10 mm; natural turf (Sport England / GMA): 20 mm; worn community ground: worse | three grades: 10 / 20 / 35 mm |
| Overall slope | 0.5-1 % fall from a crown along the long axis (FIFA max 1 %; community pitches up to 2 %) | 1 % cross-fall (the robot runs along one half of a crowned pitch) |
| Tyre-on-grass sliding friction, dry | 0.35-0.5 (measured range 0.21-0.59) | 0.5 |
| the same, damp / wet | wet 0.17-0.24 (reference table 0.20) | 0.35 damp, 0.2 wet |
| Rolling resistance of a tyre on grass | 0.045-0.09 short to long grass (ATV tyres), 0.08 driven | the evaluator's wheel already has rolling friction 0.01 m = 0.116 of the load at r = 0.086 m, so no extra term |
| Hardness | Clegg 65-130 g (firm ground) | not modelled (rigid ground) |

## The model (local evaluator copy, `rith-eval-local/scripts/_track_builder.py`, terrain `football`) - v6, 1 Dec 16:30
The ground plane plus spherical domes (shapes the simulator resolves a cylinder wheel against with exact formulas):
- undulation: broad domes, footprint 1.5-4 m across, 30-100 % of the dome scale tall, covering ~70 % of the strip;
- tufts / fine roughness: small domes 12-30 cm across, 10-30 % of the scale tall, 1.2 per m2;
- the scale is set so that the 95th percentile of the 3 m straightedge gap of the finished surface equals the grade
  (checked by rays on the built track: 9.9 / 19.8 / 34.7 mm; height std 5 / 10 / 18 mm; highest dome 21 / 42 / 73 mm;
  local slope p95 1.6 / 3.3 / 5.7 %).
Friction is the wheel's sliding friction (`--friction`), as everywhere in the evaluator. Built by
`collab/tools/_patch_football.py` ... `_patch_football6.py` (backup `_track_builder.py.pre_football`), checked with
`collab/tools/_football_check6.py`.

### The first model was WRONG (heightfield, v1-v5) - do not quote its numbers
It showed every model of ours stuck at 3.6-4.4 m/s. Cause: a perfectly FLAT heightfield already holds m14 at 4.1-4.4 m/s
(plane 6.26 at the same friction; `tools/football_ablate.txt`). MuJoCo resolves a cylinder wheel on a heightfield with
its general convex routine, on a plane / sphere with exact formulas, and the driven wheel loses thrust on the former
(free coast-down of the wheel pair: 1.006 m/s2 on the heightfield vs 0.762 on the plane with the native routine; the
libccd routine matches the plane when coasting but the driven robot still loses 2 m/s). `XT_FB_MODEL=hfield` keeps that
model for comparison only.

## m14 @3289 on the pitch (100 m, command 6.5, 2 layouts, 0 ms delay; `tools/football_m14_v6.txt`)
| grade | friction 0.8 | 0.5 dry | 0.35 damp | 0.2 wet |
|---|---|---|---|---|
| flat track | 17.45 s | 17.55 s | 17.89 s | 19.36 s |
| 10 mm | 17.53 s (mean 5.70 m/s) | 17.72 (5.64) | 17.99 (5.56) | 19.55 (5.12) |
| 20 mm | 17.79 (5.62) | 17.92 (5.58) | 18.32 (5.46) | 19.97 (5.01) |
| 35 mm | 18.41 (5.43) | 18.48 (5.41) | 18.92 (5.29) | 20.73 (4.82) |

Held speed 5.67-6.26 m/s; no fall, self-contact or leg contact, never off the track. Wheel speed peaks 40-46 rad/s on
the bumps (flat 40-42).

## Not modelled
Hollows below the plane (divots) and the 1 % cross-fall (the dome shapes cannot make them). Grass blades and soil give way (the real surface is softer and tears under a spinning wheel, so real traction can be
lower than the friction number and the wheel can dig in); wet patches inside a dry pitch; line markings; long grass
wrapping the wheel. The model is rigid ground with the right shape and friction.

## Run it
`scripts/view.ps1 -Model m14 -Course football -Speed 6.5 -Friction 0.5` (also `football_good`, `football_worn`;
`-Friction 0.35` damp, `0.2` wet; `-TerrainSeed 1` another pitch). Grid: `collab/tools/football_dash.py`.

## Sources
- FIFA Quality Concept handbook (surface regularity < 10 mm under a 3 m straightedge, gradient): https://www.uefa.com/newsfiles/38018.pdf
- Grounds Management Association, straightedge method and the 20 mm natural-turf figure: https://toolkit.thegma.org.uk/football/football-tasks-equipment/football-maintenance-specialist-tasks/assessing-pitch-quality-football/straight-edge/
- FIFA Code of Practice for football turf fields, 2023 (profile 0.5-1 %): https://digitalhub.fifa.com/m/235e3d6a9a502840/original/Code-of-Practice-for-the-Design-and-Construction-of-Football-Turf-Fields-2023-edition.pdf
- Barazzetti and Roncoroni 2016, "What is the slope of this pitch?": https://journals.sagepub.com/doi/full/10.1177/0020294016629177
- Tyre on grass 0.35-0.36: https://www.engineeringtoolbox.com/friction-coefficients-d_778.html , https://www.engineersedge.com/coeffients_of_friction.htm
- Cenek, frictional characteristics of roadside grass (dry 0.21-0.38, wet 0.17-0.24, table 0.20): https://saferroadsconference.com/wp-content/uploads/2016/05/Peter-Cenek-Frictional-Characteristics-Roadside-Grass-Types.pdf
- Rolling resistance of ATV tyres on grass (0.045-0.09): https://www.cambridge.org/core/services/aop-cambridge-core/content/view/ECD7544F00543D596B2D0EB3DD639516/S2633776220000758a.pdf/rolling-resistance-of-atv-tyres-in-agriculture.pdf
- Pitch hardness (Clegg 65-130 g): https://www.researchgate.net/publication/325989818_Hardness_measurement_of_natural_and_hybrid_turf_soccer_fields
