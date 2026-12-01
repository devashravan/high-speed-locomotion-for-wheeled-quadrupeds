# Lineage of the submitted policy (m14 @3289)

Every stage from training from scratch to the submitted policy, in order. For stage `NN_name`:
- `checkpoints/NN_name/` holds its end checkpoint (`model_<N>.pt`, the full training state; `_jit.pt` = TorchScript export);
- `configs/NN_name/` holds the configs the run wrote (`env.yaml`, `agent.yaml`, `deploy.yaml`), `STAGE.txt` (parent, task)
  and, from stage 37 on, the run's settings line;
- `logs/training/NN_name/` holds the TensorBoard event files and the run log.

Teachers used by the copy stages: `checkpoints/teachers/` (`<teacher>_for_<stage>.pt`), listed in `CHANGES.md` per stage.
`checkpoints/MANIFEST.txt` lists the md5 of every checkpoint file.

Iteration numbers follow the training runner's update counter. It restarts at warm starts (stages 02, 13, 15, 16, 18,
19, 20, 21) and is continuous from stage 22 on; 3289 therefore counts updates since stage 21 plus the restarts before.

| stage | parent | end checkpoint | task | curves | run log | configs | re-run |
|---|---|---|---|---|---|---|---|
| 01_p2_run1 | scratch | model_1000.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase2` | yes | - | yes | from scratch, recorded config |
| 02_p2_run5 | p2_run1 @1000 (warm start, counter reset); run3-5 resume | model_3500.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase2` | yes | - | yes | from its shipped parent with the recorded config / settings |
| 03_p3_s1d | p2_run5 @3500 | model_4299.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3 (XT_STAGE=1)` | yes | - | yes | from its shipped parent with the recorded config / settings |
| 04_p3_s2 | p3_s1d @4299 | model_5800.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3 (XT_STAGE=2)` | yes | - | yes | from its shipped parent with the recorded config / settings |
| 05_p3_s3 | p3_s2 @5800 | model_7299.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3 (XT_STAGE=3)` | yes | - | yes | from its shipped parent with the recorded config / settings |
| 06_p3_s4m | p3_s3 @7299 | model_7800.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3 (XT_STAGE=4)` | yes | - | yes | from its shipped parent with the recorded config / settings |
| 07_p3_s5bb | p3_s4m @7800 | model_9799.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3 (XT_STAGE=5, sprint lane)` | yes | - | yes | from its shipped parent with the recorded config / settings |
| 08_p3_sprint | p3_s5bb @9799 | model_10600.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Sprint` | yes | yes | yes | from its shipped parent with the recorded config / settings |
| 09_p3_sprint2 | p3_sprint @10600 | model_11800.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Sprint2` | yes | yes | yes | from its shipped parent with the recorded config / settings |
| 10_p3_course | p3_sprint2 @11800 | model_13500.pt, model_14799.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Course` | yes | yes | yes | from its shipped parent with the recorded config / settings |
| 11_p3_turn | p3_course @14799 | model_17000.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Turn` | yes | yes | yes | from its shipped parent with the recorded config / settings |
| 12_p3_soup | p3_course @13500 + @14799 + p3_turn @17000 | soup_13500_14799_17000.pt | `weight average (scripts/soup_checkpoints.py)` | - | - | yes | `scripts/soup_checkpoints.py` on the three shipped parents |
| 13_p4_track | p3_soup (warm start, counter reset) | model_3999.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Track` | yes | - | yes | from its shipped parent with the recorded config / settings |
| 14_p4_track2 | p4_track @3999 | model_5500.pt, model_6998.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Track2` | yes | yes | yes | from its shipped parent with the recorded config / settings |
| 15_entry59 | p4_track2 @5500 (warm start, counter reset) | model_59.pt | `Phase 7 course-entry run (separate code line, see CHANGES.md)` | yes | yes | yes | code state in configs/15_entry59/code_state/ |
| 16_warm_entry59 | entry59 @59 (warm start, counter reset) | model_119.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-FastV65` | yes | yes | yes | from its shipped parent with the recorded config / settings |
| 17_own2 | warm_entry59 @119 | model_200.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-FastV65` | yes | yes | yes | from its shipped parent with the recorded config / settings |
| 18_stab2 | own2 @200 (warm start, counter reset) | model_250.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Stab2` | yes | yes | yes | from its shipped parent with the recorded config / settings |
| 19_arm10 | stab2 @250 (warm start, counter reset) | model_150.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm10` | yes | yes | yes | from its shipped parent with the recorded config / settings |
| 20_arm11 | arm10 @150 (warm start, counter reset) | model_150.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm11` | yes | yes | yes | from its shipped parent with the recorded config / settings |
| 21_arm12 | arm11 @150 (warm start, counter reset) | model_50.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm12` | yes | yes | yes | from its shipped parent with the recorded config / settings |
| 22_arm15 | arm12 @50 (counter continuous from here) | model_199.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm15` | yes | yes | yes | from its shipped parent with the recorded config / settings |
| 23_arm15b | arm15 @199 | model_250.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm15b` | yes | yes | yes | from its shipped parent with the recorded config / settings |
| 24_arm16b | arm15b @250 | model_349.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm16b` | yes | yes | yes | from its shipped parent with the recorded config / settings |
| 25_arm20d | arm16b @349 | model_370.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20d` | yes | yes | yes | from its shipped parent with the recorded config / settings |
| 26_arm20g | arm20d @370 | model_395.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20g` | yes | yes | yes | from its shipped parent with the recorded config / settings |
| 27_w2a | arm20g @395 | model_469.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21W2A` | yes | yes | yes | from its shipped parent with the recorded config / settings |
| 28_w3a | w2a @469 | model_528.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21W3A` | yes | yes | yes | from its shipped parent with the recorded config / settings |
| 29_w3b | w3a @528 | model_587.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21W3A` | yes | yes | yes | from its shipped parent with the recorded config / settings |
| 30_ys3 | w3b @587 | model_620.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21YS` | yes | yes | yes | from its shipped parent with the recorded config / settings |
| 31_a1d | ys3 @620 | model_850.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjA1` | yes | yes | yes | from its shipped parent with the recorded config / settings |
| 32_a1e | a1d @850 | model_919.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjA1` | yes | yes | yes | from its shipped parent with the recorded config / settings |
| 33_b1a | a1e @919 | model_958.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjB1` | yes | yes | yes | from its shipped parent with the recorded config / settings |
| 34_b1c | b1a @958 | model_1027.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjB1c` | yes | yes | yes | from its shipped parent with the recorded config / settings |
| 35_b1d | b1c @1027 | model_1076.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjB1c` | yes | yes | yes | from its shipped parent with the recorded config / settings |
| 36_d2a | b1d @1076 | model_1175.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | from its shipped parent with the recorded config / settings |
| 37_d2b | d2a @1175 | model_1240.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | from its shipped parent with the recorded config / settings |
| 38_d2f | d2b @1240 | model_1399.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | from its shipped parent with the recorded config / settings |
| 39_d2g | d2f @1399 | model_1528.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | from its shipped parent with the recorded config / settings |
| 40_e2 | d2g @1528 | model_1687.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | from its shipped parent with the recorded config / settings |
| 41_e3 | e2 @1687 | model_1846.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | from its shipped parent with the recorded config / settings |
| 42_e5 | e3 @1846 | model_1940.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | from its shipped parent with the recorded config / settings |
| 43_e6 | e5 @1940 | model_2000.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | from its shipped parent with the recorded config / settings |
| 44_p1 | e6 @2000 | model_2080.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | from its shipped parent with the recorded config / settings |
| 45_p2 | p1 @2080 | model_2160.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | from its shipped parent with the recorded config / settings |
| 46_s3b | p2 @2160 | model_2260.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | from its shipped parent with the recorded config / settings |
| 47_s3d | s3b @2260 | model_2270.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | from its shipped parent with the recorded config / settings |
| 48_m3 | s3d @2270 | model_2380.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | from its shipped parent with the recorded config / settings |
| 49_m5 | m3 @2380 | model_2420.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | from its shipped parent with the recorded config / settings |
| 50_m11 | m5 @2420 | model_2499.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | from its shipped parent with the recorded config / settings |
| 51_m12 | m11 @2499 | model_2740.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | from its shipped parent with the recorded config / settings |
| 52_m13 | m12 @2740 | model_2980.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | from its shipped parent with the recorded config / settings |
| 53_m14 | m13 @2980 | model_3289.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | **exact** (`train/run_stage.sh 53_m14`) |

**Re-running.**
- **Stage 53 (m14) is exactly re-runnable:**
  - `bash train/teachers/build_m14_teacher.sh` rebuilds its teacher; the result is identical to the teacher file used.
  - `bash train/run_stage.sh 53_m14` trains it with the captured environment of the original run.
- **Every other stage starting from a shipped checkpoint can be re-run** from its parent, with its recorded config and
  settings, by the task named in the table (`scripts/mjlab/train.py --task <task> --resume_from <parent checkpoint>`).
  Stages 36–52 use the same task and algorithm as m14; their variables are in `configs/NN_name/<name>_settings.txt` and the
  run log.

**Exact code of the early stages.** Stages 01–11 ran on earlier versions of the Phase2 / Phase3 configs (later renumbered,
one change reverted). The code each ran on is in the repository's git history (other branches of this repository):

| commit | code of |
|---|---|
| `acb50e1` | Phase2 task, stages 01–02 |
| `a282371` | Phase3 Stage 5b, sprint lane (stage 07; stages 03–06 ran on the Phase3 stages before it) |
| `9e4cafc` | training on the evaluator's wheel contact (Phase3, before stage 08) |
| `274c757` | Phase3-Sprint, stage 08 (stage 09 adds `phase3_sprint2_*` on top) |
| `cbd0618` | Phase3-Course, stage 10 |
| `e667b04` | Phase3-Turn, stage 11 |

**Known gaps** (details in `CHANGES.md`):
- Stages 01–07 and 13 have no console run log (terminals not kept); stages 08–11 and 14 have the last ~2000 lines
  (`*_console_tail.log.gz`). Every stage's TensorBoard curves, configs and checkpoints are shipped.
- Stage 15 ran on a separate code line; its code state and recorded demonstrations are in `configs/15_entry59/code_state/`.
- The teacher file of stage 45 (p2) was lost and is rebuilt from its recorded settings
  (`train/teachers/build_p2_teacher.sh`, `checkpoints/teachers/m3_for_p2_rebuilt.pt`).
