# Lineage of the submitted policy (m38a @7595)

Every stage from training from scratch to the submitted policy, in order. For stage `NN_name`:
- `checkpoints/NN_name/` holds its end checkpoint (`model_<N>.pt`, the full training state; `_jit.pt` = TorchScript export);
- `configs/NN_name/` holds the configs the run wrote (`env.yaml`, `agent.yaml`, `deploy.yaml`), `STAGE.txt` (parent, task)
  and, from stage 37 on, the run's settings line;
- `logs/training/NN_name/` holds the TensorBoard event files and the run log.

Teachers used by the copy stages: `checkpoints/teachers/` (`<teacher>_for_<stage>.pt`), listed in `CHANGES.md` per stage.
The teachers of stages 58–68 keep the names the stage files use (`m32_teacher.pt` ... `m36b_teacher.pt` for stages 63–66,
`g04_for_m38.pt` for stage 67, `f220_for_m38a.pt` for stage 68).
`checkpoints/MANIFEST.txt` lists the md5 of every checkpoint file.

Iteration numbers follow the training runner's update counter. It restarts at warm starts (stages 02, 13, 15, 16, 18,
19, 20, 21) and is continuous from stage 22 on; 3289 therefore counts updates since stage 21 plus the restarts before.

| stage | parent | end checkpoint | task | curves | run log | configs | re-run |
|---|---|---|---|---|---|---|---|
| 01_p2_run1 | scratch | model_1000.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase2` | yes | - | yes | from scratch: command below (code at commit) |
| 02_p2_run5 | p2_run1 @1000 (warm start, counter reset); run3-5 resume | model_3500.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase2` | yes | - | yes | command below (code at commit) |
| 03_p3_s1d | p2_run5 @3500 | model_4299.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3 (XT_STAGE=1)` | yes | - | yes | command below (code at commit) |
| 04_p3_s2 | p3_s1d @4299 | model_5800.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3 (XT_STAGE=2)` | yes | - | yes | command below (code at commit) |
| 05_p3_s3 | p3_s2 @5800 | model_7299.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3 (XT_STAGE=3)` | yes | - | yes | command below (code at commit) |
| 06_p3_s4m | p3_s3 @7299 | model_7800.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3 (XT_STAGE=4)` | yes | - | yes | command below (code at commit) |
| 07_p3_s5bb | p3_s4m @7800 | model_9799.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3 (XT_STAGE=5, sprint lane)` | yes | - | yes | command below (code at commit) |
| 08_p3_sprint | p3_s5bb @9799 | model_10600.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Sprint` | yes | yes | yes | command below (code at commit) |
| 09_p3_sprint2 | p3_sprint @10600 | model_11800.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Sprint2` | yes | yes | yes | command below (code at commit) |
| 10_p3_course | p3_sprint2 @11800 | model_13500.pt, model_14799.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Course` | yes | yes | yes | command below (code at commit) |
| 11_p3_turn | p3_course @14799 | model_17000.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Turn` | yes | yes | yes | command below (code at commit) |
| 12_p3_soup | p3_course @13500 + @14799 + p3_turn @17000 | soup_13500_14799_17000.pt | `weight average (scripts/soup_checkpoints.py)` | - | - | yes | `scripts/soup_checkpoints.py` on the three shipped parents (command below) |
| 13_p4_track | p3_soup (warm start, counter reset) | model_3999.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Track` | yes | - | yes | command below |
| 14_p4_track2 | p4_track @3999 | model_5500.pt, model_6998.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Track2` | yes | yes | yes | command below |
| 15_entry59 | p4_track2 @5500 (warm start, counter reset) | model_59.pt | `Phase 7 course-entry run (separate code line, see CHANGES.md)` | yes | yes | yes | command below + code state in `configs/15_entry59/code_state/` |
| 16_warm_entry59 | entry59 @59 (warm start, counter reset) | model_119.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-FastV65` | yes | yes | yes | command below |
| 17_own2 | warm_entry59 @119 | model_200.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-FastV65` | yes | yes | yes | command below |
| 18_stab2 | own2 @200 (warm start, counter reset) | model_250.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Stab2` | yes | yes | yes | command below |
| 19_arm10 | stab2 @250 (warm start, counter reset) | model_150.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm10` | yes | yes | yes | command below |
| 20_arm11 | arm10 @150 (warm start, counter reset) | model_150.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm11` | yes | yes | yes | command below |
| 21_arm12 | arm11 @150 (warm start, counter reset) | model_50.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm12` | yes | yes | yes | command below |
| 22_arm15 | arm12 @50 (counter continuous from here) | model_199.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm15` | yes | yes | yes | command below |
| 23_arm15b | arm15 @199 | model_250.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm15b` | yes | yes | yes | command below |
| 24_arm16b | arm15b @250 | model_349.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm16b` | yes | yes | yes | command below |
| 25_arm20d | arm16b @349 | model_370.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20d` | yes | yes | yes | command below |
| 26_arm20g | arm20d @370 | model_395.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20g` | yes | yes | yes | command below |
| 27_w2a | arm20g @395 | model_469.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21W2A` | yes | yes | yes | command below |
| 28_w3a | w2a @469 | model_528.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21W3A` | yes | yes | yes | command below |
| 29_w3b | w3a @528 | model_587.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21W3A` | yes | yes | yes | command below |
| 30_ys3 | w3b @587 | model_620.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21YS` | yes | yes | yes | command below |
| 31_a1d | ys3 @620 | model_850.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjA1` | yes | yes | yes | command below |
| 32_a1e | a1d @850 | model_919.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjA1` | yes | yes | yes | command below |
| 33_b1a | a1e @919 | model_958.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjB1` | yes | yes | yes | command below |
| 34_b1c | b1a @958 | model_1027.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjB1c` | yes | yes | yes | command below |
| 35_b1d | b1c @1027 | model_1076.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjB1c` | yes | yes | yes | command below |
| 36_d2a | b1d @1076 | model_1175.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | one command: `train/run_stage.sh 36_d2a` |
| 37_d2b | d2a @1175 | model_1240.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | one command: `train/run_stage.sh 37_d2b` |
| 38_d2f | d2b @1240 | model_1399.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | one command: `train/run_stage.sh 38_d2f` |
| 39_d2g | d2f @1399 | model_1528.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | one command: `train/run_stage.sh 39_d2g` |
| 40_e2 | d2g @1528 | model_1687.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | one command: `train/run_stage.sh 40_e2` |
| 41_e3 | e2 @1687 | model_1846.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | one command: `train/run_stage.sh 41_e3` |
| 42_e5 | e3 @1846 | model_1940.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | one command: `train/run_stage.sh 42_e5` |
| 43_e6 | e5 @1940 | model_2000.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | one command: `train/run_stage.sh 43_e6` |
| 44_p1 | e6 @2000 | model_2080.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | one command: `train/run_stage.sh 44_p1` |
| 45_p2 | p1 @2080 | model_2160.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | one command: `train/run_stage.sh 45_p2` |
| 46_s3b | p2 @2160 | model_2260.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | one command: `train/run_stage.sh 46_s3b` |
| 47_s3d | s3b @2260 | model_2270.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | one command: `train/run_stage.sh 47_s3d` |
| 48_m3 | s3d @2270 | model_2380.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | one command: `train/run_stage.sh 48_m3` |
| 49_m5 | m3 @2380 | model_2420.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | one command: `train/run_stage.sh 49_m5` |
| 50_m11 | m5 @2420 | model_2499.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | one command: `train/run_stage.sh 50_m11` |
| 51_m12 | m11 @2499 | model_2740.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | one command: `train/run_stage.sh 51_m12` |
| 52_m13 | m12 @2740 | model_2980.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | one command: `train/run_stage.sh 52_m13` (re-run checked) |
| 53_m14 | m13 @2980 | model_3289.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | one command: `train/run_stage.sh 53_m14` (re-run checked) |
| 54_m15 | m14 @3289 | model_3598.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | one command: `train/run_stage.sh 54_m15` |
| 55_m16f | m15 @3598 | model_3907.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | one command: `train/run_stage.sh 55_m16f` |
| 56_m16g | m16f @3907 | model_4106.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | one command: `train/run_stage.sh 56_m16g` |
| 57_m17a | m16g @4106 | model_4415.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | one command: `train/run_stage.sh 57_m17a` |
| 58_m18v | m17a @4415 | model_4724.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | one command: `train/run_stage.sh 58_m18v` |
| 59_m20b | m18v @4724 | model_5033.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | one command: `train/run_stage.sh 59_m20b` |
| 60_m22 | m20b @5033 | model_5342.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | one command: `train/run_stage.sh 60_m22` |
| 61_m25 | m22 @5342 | model_5651.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | one command: `train/run_stage.sh 61_m25` |
| 62_m26 | m25 @5651 | model_6000.pt (run ended at 6050; 6000 used) | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | one command: `train/run_stage.sh 62_m26` |
| ww1 (side run: base gait of the stage 63-66 teachers, not a parent) | m22 @5342 | model_5500.pt (run ended at 5651; 5500 used) | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-WheelW` | yes | - | yes | one command: `train/run_stage.sh ww1` (see "Side run ww1" below) |
| 63_m32 | m26 @6000 | model_6100.pt (stopped at 6134; 6100 used) | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | one command: `train/run_stage.sh 63_m32` |
| 64_m34 | m32 @6100 | model_6399.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | one command: `train/run_stage.sh 64_m34` |
| 65_m35 | m34 @6399 | model_6698.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | one command: `train/run_stage.sh 65_m35` |
| 66_m36b | m35 @6698 | model_6997.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | one command: `train/run_stage.sh 66_m36b` |
| 67_m38 | m36b @6997 | model_7296.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | one command: `train/run_stage.sh 67_m38` |
| 68_m38a | m38 @7296 | model_7595.pt | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2` | yes | yes | yes | one command: `train/run_stage.sh 68_m38a` |

**Re-running** (step-by-step guide: `REPRODUCE.md`).
- **Stages 36–68 are one command each:** `bash train/run_stage.sh NN_name`.
  - `train/stages/NN_name.env` is the full environment of the original training process. For stages 36–54 it was
    rebuilt from that run's own settings line through the original launch scripts; the settings line it produces is
    identical to the original's. Stages 55–68 were launched with these stage files themselves (stages 58–68: comment
    lines replaced by a header, checkpoint paths rewritten to `checkpoints/NN_name/`).
  - `PARENT=<checkpoint>` starts from your own parent instead of the shipped one.
  - Stage 53's teacher is also rebuilt from shipped files by `bash train/teachers/build_m14_teacher.sh` (identical to the
    teacher used), and stage 45's by `build_p2_teacher.sh`. The teachers of stages 54–57 are the shipped files the
    training used (built with `wshow3.py`, `bramp.py`, `pwrap.py` and `qcalm.py` in `train/teachers/`; settings in
    `CHANGES.md`); they were not rebuilt from scripts.
  - The nine teachers of stages 58–66 are rebuilt from shipped files by `bash train/teachers/build_teachers_58_66.sh`,
    which compares each with the shipped file: largest action difference 0 for all nine. Stages 63–66 wrap
    `model_5500` (`checkpoints/teachers/inputs/`, see its README), a checkpoint outside this chain.
  - Stages 63–68 hold their payload and steering rows to m26 @6000 (`checkpoints/62_m26/model_6000.pt`), the anchor
    named in their stage files.
  - Stage 67's teacher `g04_for_m38.pt` (m36b @6997 + a command-gated front-thigh offset) is rebuilt from the shipped
    m36b export by `bash train/teachers/build_teacher_67.sh`, which compares it with the shipped file.
  - Stage 68's teacher `f220_for_m38a.pt` (m38 @7296 + a knee-fold floor: calf target >= -2.2 rad front, >= -2.0 rad
    rear) is rebuilt from the shipped m38 export by `bash train/teachers/build_teacher_68.sh` (`train/teachers/steer.py`),
    which compares it with the shipped file: largest action difference 0.
- **Stages 01–35:** the commands are in the section below: task, parent checkpoint in `checkpoints/`, updates, variables,
  and the code commit for stages 01–11.

**Exact code of the early stages.** Stages 01–14 ran on earlier states of the code (configs later renumbered, one change
reverted). The code of each is an exact copy of one development commit, in `train/code_states/<NN_name>/`, named after the last checkpoint it produced (see its README;
`bash train/code_states/verify.sh` checks every copy). The commands below run from that folder.

| folder | commit | code of | note |
|---|---|---|---|
| `02_p2_run5` | `acb50e1` | stages 01–02, Phase2 | stage 01 needs two run-1 values the commit already changed (see its command) |
| `03_p3_s1d` | `74b304e` | stage 03, Phase3 stage 1 | committed after the runs; holds the final recipe of the four stage-1 runs |
| `05_p3_s3` | `9e5ce5d` | stages 04–05, Phase3 stages 2–3 | committed after the runs |
| `06_p3_s4m` | `8de7874` | stage 06, Phase3 stage 4 (mirror actor) | committed 8 min before the run |
| `07_p3_s5bb` | `a282371` | stage 07, Phase3 stage 5b (sprint lane) | |
| `08_p3_sprint` | `274c757` | stage 08, Phase3-Sprint (on top of `9e4cafc`, the evaluator's wheel contact) | |
| `09_p3_sprint2` | `1edbb43` | stage 09, Phase3-Sprint2 | committed 3 min before the run |
| `10_p3_course` | `6bf7f6b` | stage 10, Phase3-Course run 2 | committed 4 min before the run |
| `11_p3_turn` | `e667b04` | stage 11, Phase3-Turn | |
| `13_p4_track` | `906aab4` | stage 13, Phase4-Track | committed a few minutes before the run |
| `14_p4_track2` | `9590496` | stage 14, Phase4-Track2; base of stage 15 | committed a few minutes before the run |

**Known gaps** (details in `CHANGES.md`):
- Stages 01–07 and 13 have no console run log (terminals not kept); stages 08–11 and 14 have the last ~2000 lines
  (`*_console_tail.log.gz`). Every stage's TensorBoard curves, configs and checkpoints are shipped.
- Stage 15 ran on a separate code line; its code state and recorded demonstrations are in `configs/15_entry59/code_state/`.
- The teacher file of stage 45 (p2) was lost and is rebuilt from its recorded settings
  (`train/teachers/build_p2_teacher.sh`, `checkpoints/teachers/m3_for_p2_rebuilt.pt`).
- Stages 58–68 have not yet been re-run from a fresh clone. The training code in `xterra_loco/` is the tree that trained
  stages 67 and 68 (stage 68 ran on the same code: only comment wording and the additive ww1 / WheelW task files differ; with later sim-to-real options `XT_M37_*`, all off unless set); the options of earlier stages default to off
  in it.

## Commands for stages 01-35

How to read the blocks below.

- `REPO` is this repository (the one holding `checkpoints/`, `configs/`, `logs/`). Every block starts from it.
- **Code.** Stages 01-11 ran on older code; each block runs from the copy of the commit that matches the run, in
  `train/code_states/<NN_name>/`. Stages 13 and 14 also have their own copies; their tasks are
  registered in this tree too. Stage 15 needs its saved code state. Stages 16-35 run on this repository's own tree:
  every task id used there is registered in `xterra_loco/mjlab/tasks/velocity/config/dhav1w/__init__.py`. That tree
  is the tree that trained stage 53. Earlier stages ran on earlier states of the same files.
- **Environment.** Every block assumes these two lines. On Windows leave out `MUJOCO_GL` and `PYOPENGL_PLATFORM`.
  Stages 01-05 and 15-18 ran on a Windows laptop GPU. The others ran on the Linux training machine; stage 07 ran on
  a cluster node.

```bash
REPO=/path/to/this/repository
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
```

- **Update counter.** `--max_iterations` is the number of updates in this run.
  - With `--resume_from`, the run starts at the parent's label. For example, 1027 with `--max_iterations 50` runs
    1027 to 1076, and its last file is `model_1076.pt`.
  - With `--warm_start`, the run starts at 0, and the last file is `model_<max_iterations-1>.pt`.
  - When the next stage starts from a checkpoint in the middle of a run, the original `--max_iterations` is given,
    and the note says which `model_<N>.pt` to take. To stop exactly at that checkpoint, use
    `--max_iterations N - start + 1`.
- **`XT_STAGE=5`** is set by every launcher of the training machine. Only the base `Phase3` task reads it: the Sprint
  family is pinned to stage 5 from commit 1edbb43 on. It is kept here as it was.
- **Certainty:**
  - **exact**: the run log confirms the start checkpoint, environments, seed, update range and run name. The
    variables come from the launcher whose start line is in that log (or, for 22-26, from the log's own
    read-outs).
  - **from the launcher**: a recorded command or launcher exists, but no full run log confirms it.
  - **reconstructed**: something was inferred; the note says what.

### 01_p2_run1

```bash
cd "$REPO/train/code_states/02_p2_run5"
export PYTHONPATH="$PWD"
python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase2 --device cuda:0 \
  --num_envs 1536 --num_steps_per_env 24 --max_iterations 20000 --seed 42 \
  --entropy_coef 0.01 --experiment_name mjlab/dhav1w/highspeed --run_name p2_run1 --logger tensorboard --headless
```

- **Updates:** from scratch. Stopped by hand after update 1004; stage 02 uses @1000. `--max_iterations 1001` ends
  exactly there.
- **Code:** the run started about 12 h before commit acb50e1. Its `agent.yaml` records `entropy_coef` 0.01 and
  `std_range` (1e-6, 4.0). acb50e1 already has the values set after this run (0.005, 0.6). `--entropy_coef` restores
  the first value. For the second, the std cap line in `dhav1w_phase2_ppo_runner_cfg` (`rl_cfg.py`) has to be
  removed: there is no flag for it.
- **Certainty:** reconstructed. The `scripts/train_hs_dhav1w.sh` defaults (1536 envs, 20000 updates, experiment
  name) match `configs/01_p2_run1/`. There is no run log.

### 02_p2_run5

```bash
cd "$REPO/train/code_states/02_p2_run5"
export PYTHONPATH="$PWD"
python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase2 --device cuda:0 \
  --num_envs 3072 --num_steps_per_env 24 --max_iterations 3501 --seed 42 \
  --warm_start "$REPO/checkpoints/01_p2_run1/model_1000.pt" \
  --experiment_name mjlab/dhav1w/highspeed --run_name p2_run5 --logger tensorboard --headless
```

- **Updates:** 0 to 3500; stage 03 uses @3500.
- **History:** originally four runs.
  - `p2_run2`: a warm start, counter reset. It ran to 187 and was continued from its @100.
  - `p2_run3` (100 to 608) and `p2_run4` (600 to 937): resumed with `--resume true --load_run '.*_p2_runN'`.
  - `p2_run5`: resumed from @900, ran to 3524.
  - Only @1000 of run 1 and @3500 of run 5 are shipped.
- **Certainty:** reconstructed. The parent of `p2_run2` is not named in any log; @1000 is the only earlier
  checkpoint. 3072 envs is recorded for `p2_run5` only.

### 03_p3_s1d

```bash
cd "$REPO/train/code_states/03_p3_s1d"
export PYTHONPATH="$PWD" XT_STAGE=1
python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3 --device cuda:0 \
  --num_envs 3072 --num_steps_per_env 24 --max_iterations 800 --seed 42 \
  --resume_from "$REPO/checkpoints/02_p2_run5/model_3500.pt" \
  --experiment_name mjlab/dhav1w/highspeed --run_name p3_s1d --logger tensorboard --headless
```

- **Updates:** 3500 to 4299; stage 04 uses @4299.
- **History:** originally four runs, launched by `scripts/train_phase3.ps1`.
  - `p3_s1`: 3500 to 3711, discarded.
  - `p3_s1b`: restarted at 3500, ran to 3992.
  - `p3_s1c`: from @3900 to 4274.
  - `p3_s1d`: from @4200 to 4299.
  - The slip and energy terms changed between these runs. Commit 74b304e (made after the runs) holds only the final
    recipe: sideways scrub, energy -0.05.
- **Certainty:** reconstructed. One command stands in for four runs with partly different rewards.

### 04_p3_s2

```bash
cd "$REPO/train/code_states/05_p3_s3"
export PYTHONPATH="$PWD" XT_STAGE=2
python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3 --device cuda:0 \
  --num_envs 2048 --num_steps_per_env 24 --max_iterations 1502 --seed 42 \
  --resume_from "$REPO/checkpoints/03_p3_s1d/model_4299.pt" \
  --experiment_name mjlab/dhav1w/highspeed --run_name p3_s2 --logger tensorboard --headless
```

- **Updates:** 4299 to 5800; stage 05 uses @5800.
- **History:** originally seven resumed folders. From the step ranges, the line is 4299 to @4300, then @4300 to 4694,
  then @4600 to 4854, then @4800 to 5531, then @5500 to 5865. The other two folders were restarts from 4600 that
  were overtaken.
  - The first segment (4300 to 4694) ran with entropy 0.005, std cap 0.6 and pushes up to 300 N.
  - The later segments, and commit 9e5ce5d, use 0.003, 0.5 and 250 N.
  - 2048 envs is recorded for the last folder.
- **Certainty:** reconstructed. The run predates commit 9e5ce5d (the first commit with this Stage 2).

### 05_p3_s3

```bash
cd "$REPO/train/code_states/05_p3_s3"
export PYTHONPATH="$PWD" XT_STAGE=3
python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3 --device cuda:0 \
  --num_envs 2048 --num_steps_per_env 24 --max_iterations 1500 --seed 42 \
  --resume_from "$REPO/checkpoints/04_p3_s2/model_5800.pt" \
  --experiment_name mjlab/dhav1w/highspeed --run_name p3_s3 --logger tensorboard --headless
```

- **Updates:** 5800 to 7299 in one run; stage 06 uses @7299.
- **Source:** the Windows launcher at this commit has this line as its example:
  `train_phase3.ps1 -Stage 3 -Iters 1500 -Envs 2048 -From <run>\model_5800.pt`. It sets `XT_STAGE`, `PYTHONUTF8`
  and `PYTORCH_CUDA_ALLOC_CONF`. The commit was made after the run.
- **Certainty:** from the launcher.

### 06_p3_s4m

```bash
cd "$REPO/train/code_states/06_p3_s4m"
export PYTHONPATH="$PWD" XT_STAGE=4
python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3 --device cuda:0 \
  --num_envs 2048 --num_steps_per_env 24 --max_iterations 600 --seed 42 \
  --resume_from "$REPO/checkpoints/05_p3_s3/model_7299.pt" \
  --experiment_name mjlab/dhav1w/highspeed --run_name p3_s4m --logger tensorboard --headless
```

- **Updates:** 7299 to 7898; stage 07 uses @7800.
- **Code:** 8de7874 ("Stage 4 rework: mirror-symmetric actor") was committed 8 min before the run started, on the
  training machine. At that commit, stage 4 is yaw robustness.
- **Certainty:** reconstructed. No launch record. The flags come from `configs/06_p3_s4m/agent.yaml`, `env.yaml`
  and the curve range.

### 07_p3_s5bb

```bash
cd "$REPO/train/code_states/07_p3_s5bb"
export PYTHONPATH="$PWD" XT_STAGE=5
python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3 --device cuda:0 \
  --num_envs 4096 --num_steps_per_env 24 --num_mini_batches 4 --max_iterations 2000 --seed 42 \
  --resume_from "$REPO/checkpoints/06_p3_s4m/model_7800.pt" \
  --experiment_name mjlab/dhav1w/highspeed --run_name p3_s5bb --logger tensorboard --headless
```

- **Updates:** 7800 to 9799; stage 08 uses @9799.
- **Flags:** `num_mini_batches` 4 is recorded in `agent.yaml`, while the task default is 8, so the flag was passed.
- **Records that disagree:** an older run README says "2048 envs" and "resumed from 8400-era weights". The recorded
  `env.yaml` (4096) and the curves (first step 7800) disagree with it.
- **Certainty:** reconstructed. Ran on a cluster node, with no launch record. Commit a282371 was made 17 min before
  the run.

### 08_p3_sprint

```bash
cd "$REPO/train/code_states/08_p3_sprint"
export PYTHONPATH="$PWD" XT_STAGE=5
python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Sprint --device cuda:0 \
  --num_envs 4096 --num_steps_per_env 24 --max_iterations 2000 --seed 42 \
  --resume_from "$REPO/checkpoints/07_p3_s5bb/model_9799.pt" \
  --experiment_name mjlab/dhav1w/highspeed --run_name p3_s5f_sprint --logger tensorboard --headless
```

- **Updates:** 9799 to 11798; stage 09 uses @10600.
- **Source:** the command and its variables (`XT_STAGE=5`, EGL, `PYTHONUTF8`) were written down with the run.
  `XT_STAGE=5` is required at this commit: the Sprint task was not yet pinned to stage 5. The console tail confirms
  the run name and the end at 11798.
- **Certainty:** from the launcher.

### 09_p3_sprint2

```bash
cd "$REPO/train/code_states/09_p3_sprint2"
export PYTHONPATH="$PWD" XT_STAGE=5
python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Sprint2 --device cuda:0 \
  --num_envs 4096 --num_steps_per_env 24 --max_iterations 1500 --seed 42 \
  --resume_from "$REPO/checkpoints/08_p3_sprint/model_10600.pt" \
  --experiment_name mjlab/dhav1w/highspeed --run_name p3_s5g_sprint2 --logger tensorboard --headless
```

- **Updates:** 10600 to 12099; stage 10 uses @11800.
- **Code:** the run started 3 min after commit 1edbb43. That commit adds the std unfreeze on load that this stage
  relies on (9 std entries moved under the cap), on top of the Sprint2 task of 032a682.
- **Certainty:** reconstructed. No command line was recorded; it has the same form as stages 08 and 10. The
  values come from `agent.yaml`, `env.yaml` and the curves.

### 10_p3_course

```bash
cd "$REPO/train/code_states/10_p3_course"
export PYTHONPATH="$PWD" XT_STAGE=5
python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Course --device cuda:0 \
  --num_envs 4096 --num_steps_per_env 24 --max_iterations 3000 --seed 42 \
  --resume_from "$REPO/checkpoints/09_p3_sprint2/model_11800.pt" \
  --experiment_name mjlab/dhav1w/highspeed --run_name p3_s5i_course2 --logger tensorboard --headless
```

- **Updates:** 11800 to 14799. Stage 12 uses @13500 and @14799; stage 11 uses @14799.
- **Code:** this is Course Run 2. It started 4 min after 6bf7f6b ("Run 2 - target cap of the tile under the robot").
  cbd0618 is the code of the discarded Run 1.
- **Certainty:** from the launcher (command recorded with the run).

### 11_p3_turn

```bash
cd "$REPO/train/code_states/11_p3_turn"
export PYTHONPATH="$PWD" XT_STAGE=5
python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Turn --device cuda:0 \
  --num_envs 4096 --num_steps_per_env 24 --max_iterations 3000 --seed 42 \
  --resume_from "$REPO/checkpoints/10_p3_course/model_14799.pt" \
  --experiment_name mjlab/dhav1w/highspeed --run_name p3_s5j_turn --logger tensorboard --headless
```

- **Updates:** 14799 to 17798; stage 12 uses @17000.
- **Certainty:** from the launcher (command recorded with the run; the console tail confirms the run name and end).

### 12_p3_soup

```bash
cd "$REPO" && mkdir -p out/12_p3_soup/params && cp configs/12_p3_soup/*.yaml out/12_p3_soup/params/
python scripts/soup_checkpoints.py out/12_p3_soup/soup_13500_14799_17000.pt \
  checkpoints/10_p3_course/model_13500.pt checkpoints/10_p3_course/model_14799.pt checkpoints/11_p3_turn/model_17000.pt
python scripts/export_policy_jit.py out/12_p3_soup/soup_13500_14799_17000.pt   # optional TorchScript export
```

- **Method:** equal weights, no training. The optimiser, curricula and counter are copied from the first input, so
  the order matters. The shipped soup stores iteration 13500, which confirms 13500 was first.
- **Certainty:** exact (script and inputs). The md5 of a rebuilt file was not compared with the shipped one.

### 13_p4_track

```bash
cd "$REPO/train/code_states/13_p4_track"   # or this repository's tree (task registered)
export PYTHONPATH="$PWD" XT_STAGE=5
python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Track --device cuda:0 \
  --num_envs 4096 --num_steps_per_env 24 --max_iterations 4000 --seed 42 \
  --warm_start "$REPO/checkpoints/12_p3_soup/soup_13500_14799_17000.pt" \
  --experiment_name mjlab/dhav1w/highspeed --run_name p4_track --logger tensorboard --headless
```

- **Updates:** warm start, counter 0, run 0 to 3999; stage 14 uses @3999.
- **Code:** commit 906aab4 ("Phase4-Track task") was made 20 min before the run.
- **Certainty:** from the launcher. The command is recorded; the variables are assumed to be those of the other
  training-machine runs. There is no console log.

### 14_p4_track2

```bash
cd "$REPO/train/code_states/14_p4_track2"   # or this repository's tree (task registered)
export PYTHONPATH="$PWD" XT_STAGE=5
python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Track2 --device cuda:0 \
  --num_envs 4096 --num_steps_per_env 24 --max_iterations 3000 --seed 42 \
  --resume_from "$REPO/checkpoints/13_p4_track/model_3999.pt" \
  --experiment_name mjlab/dhav1w/highspeed --run_name p4_track2 --logger tensorboard --headless
```

- **Updates:** 3999 to 6998. Stage 15 uses @5500; @6998 is the sideways donor of stages 52-53.
- **Code:** commit 9590496 ("Phase4-Track2 task") was made 7 min before the run.
- **Certainty:** from the launcher (command recorded; the console tail confirms the run name and end at 6998).

### 15_entry59

```bash
cd "$REPO/train/code_states/14_p4_track2"
CS="$REPO/configs/15_entry59/code_state"
sed -n '/^diff --git/,$p' "$CS/tracked_changes_at_run_start.diff" | git apply
(cd "$CS/files" && find . -type f ! -name __init__.py -exec cp --parents {} "$OLDPWD" \;)   # keep the run-start __init__.py from the diff
export PYTHONPATH="$PWD" XTERRA_LOG_BUCKET=phase7
python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase7Entry --device cuda:0 \
  --num_envs 64 --num_steps_per_env 24 --max_iterations 60 --seed 42 \
  --warm_start "$REPO/checkpoints/14_p4_track2/model_5500.pt" --run_name course_entry_64_s42 --logger tensorboard --headless
```

- **Updates:** warm start, counter 0, run 0 to 59; stage 16 uses @59. The extra input is the recorded demonstrations
  `configs/15_entry59/code_state/files/.../entry_demo.npz`, which the `EntryPPO` algorithm reads.
- **What the run log confirms:** the warm start from p4_track2 @5500, seed 42, 64 envs, 24 steps per env, 60
  updates and the run name. The task id is the `Phase7Entry` registration in the run-start diff.
- **Not re-runnable from the shipped files:** files that were untracked at the run start and are imported by the
  Phase 7 config are not in `code_state/`. These are `phase5_env_cfg.py`, `phase5_rl_cfg.py`, `phase6_env_cfg.py`,
  `mdp/contact_terminations.py`, `mdp/stride_rewards.py`, `xterra_loco/mjlab/sensor/` and `xterra_loco/mjlab/sim/`.
  `scripts/train_phase7.sh` was saved after the run and names runs differently.
- **Certainty:** reconstructed.

### 16_warm_entry59

```bash
cd "$REPO" && export PYTHONPATH="$PWD"
python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-FastV65 --device cuda:0 \
  --num_envs 192 --num_steps_per_env 24 --max_iterations 120 --seed 42 \
  --warm_start "$REPO/checkpoints/15_entry59/model_59.pt" \
  --actor_freeze_updates 50 --learning_rate 1e-4 --desired_kl 0.005 --estimator_before_ppo true \
  --run_name warm_entry59 --logger tensorboard --headless
```

- **Updates:** warm start, counter 0, run 0 to 119 (the first 50 critic-only); stage 17 uses @119.
- **Flags:** at the time, the FastV65 runner defaulted to 50 frozen updates, `desired_kl` 0.005, 24 steps per env,
  and estimator-before-PPO (this `agent.yaml` has no `estimator_before_ppo` key yet). Today's defaults are 0, 0.01,
  48 and PPO first, so those four values are passed as flags.
- **Certainty:** reconstructed. The run log confirms the start checkpoint, seed 42, 192 envs, 24 steps (4608 steps
  per update) and 120 updates. The flags come from `agent.yaml` and the night's run notes.

### 17_own2

```bash
cd "$REPO" && export PYTHONPATH="$PWD"
python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-FastV65 --device cuda:0 \
  --num_envs 192 --num_steps_per_env 48 --max_iterations 300 --seed 42 \
  --resume_from "$REPO/checkpoints/16_warm_entry59/model_119.pt" \
  --run_name own2_FastV65 --logger tensorboard --headless
```

- **Updates:** 119 to 418; stage 18 uses @200.
- **Source:** the laptop chain launcher ran FastV65 for 300 updates with 192 envs, seed 42 and `--resume_from`; its
  later stages were not run. The run log confirms the start checkpoint, 192 envs, 48 steps and 119/419.
  `agent.yaml` matches today's FastV65 defaults (freeze 0, `desired_kl` 0.01, PPO first).
- **Certainty:** exact.

### 18_stab2

```bash
cd "$REPO" && export PYTHONPATH="$PWD"
python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Stab2 --device cuda:0 \
  --num_envs 192 --num_steps_per_env 48 --max_iterations 1500 --seed 42 \
  --warm_start "$REPO/checkpoints/17_own2/model_200.pt" \
  --run_name stab2 --logger tensorboard --headless
```

- **Updates:** warm start, counter 0, 1500 planned. Stopped by hand at 484; stage 19 uses @250.
- **Flags:** learning rate 1e-5, 50 critic-only updates and `desired_kl` 0.0075 are the Stab2 task defaults, as in
  `agent.yaml`.
- **Certainty:** exact (run log: start checkpoint, 192 envs, 48 steps, 0/1500, run name). There is no launcher file.

### 19_arm10

```bash
cd "$REPO" && export PYTHONPATH="$PWD" XT_STAGE=5
python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm10 --device cuda:0 \
  --num_envs 4096 --num_steps_per_env 48 --max_iterations 401 --seed 42 \
  --warm_start "$REPO/checkpoints/18_stab2/model_250.pt" --run_name arm10 --logger tensorboard --headless
```

- **Updates:** warm start, counter 0, 401 planned. Stopped at 220; stage 20 uses @150.
- **Inputs:** the masked sprint anchor is a frozen copy of the start weights; no extra file.
- **Source:** launcher `run_task.sh Arm10 arm10 401`. The run log confirms 0/401, the start file (the same md5 as
  `checkpoints/18_stab2/model_250.pt`), 4096 envs and 48 steps.
- **Certainty:** exact.

### 20_arm11

```bash
cd "$REPO" && export PYTHONPATH="$PWD" XT_STAGE=5
python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm11 --device cuda:0 \
  --num_envs 4096 --num_steps_per_env 48 --max_iterations 151 --seed 42 \
  --warm_start "$REPO/checkpoints/19_arm10/model_150.pt" --run_name arm11 --logger tensorboard --headless
```

- **Updates:** warm start, counter 0, run 0 to 150; stage 21 uses @150.
- **Inputs:** the anchor is a frozen copy of the start weights.
- **Certainty:** exact (the recorded launch text and the run log agree).

### 21_arm12

```bash
cd "$REPO" && export PYTHONPATH="$PWD" XT_STAGE=5
python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm12 --device cuda:0 \
  --num_envs 4096 --num_steps_per_env 48 --max_iterations 251 --seed 42 \
  --warm_start "$REPO/checkpoints/20_arm11/model_150.pt" --run_name arm12 --logger tensorboard --headless
```

- **Updates:** warm start, counter 0, run 0 to 250; stage 22 uses @50.
- **Curriculum:** the task's runner carries the terrain rows over at the warm start (the log shows "restored
  terrain curriculum: mean level 9.97"); no flag is needed.
- **Certainty:** exact. The run log shows run name `arm12`; a planning note named it `arm12_gait`.

### 22_arm15

```bash
cd "$REPO" && export PYTHONPATH="$PWD" XT_STAGE=5
python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm15 --device cuda:0 \
  --num_envs 4096 --num_steps_per_env 48 --max_iterations 150 --seed 42 \
  --resume_from "$REPO/checkpoints/21_arm12/model_50.pt" --run_name arm15 --logger tensorboard --headless
```

- **Updates:** 50 to 199; stage 23 uses @199. From here on the counter is continuous.
- **Cohort levels:** `A15_START_LAUNCH` and `A15_START_UNEVEN` are unset, so both are 0 (the log shows
  `launch_level` 0 and `uneven_level` 0).
- **Certainty:** exact (run log). The shared variables are those of the sibling launchers.

### 23_arm15b

```bash
cd "$REPO" && export PYTHONPATH="$PWD" XT_STAGE=5 A15_START_LAUNCH=2 A15_START_UNEVEN=0
python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm15b --device cuda:0 \
  --num_envs 4096 --num_steps_per_env 48 --max_iterations 100 --seed 42 \
  --resume_from "$REPO/checkpoints/22_arm15/model_199.pt" --run_name arm15b --logger tensorboard --headless
```

- **Updates:** 199 to 298; stage 24 uses @250.
- **Cohort levels:** they live in environment memory, not in the checkpoint. The log's first read-out is launch 2,
  uneven 0, the same as the config comment.
- **Certainty:** exact (run log).

### 24_arm16b

```bash
cd "$REPO" && export PYTHONPATH="$PWD" XT_STAGE=5 A15_START_LAUNCH=3 A15_START_UNEVEN=1
python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm16b --device cuda:0 \
  --num_envs 4096 --num_steps_per_env 48 --max_iterations 100 --seed 42 \
  --resume_from "$REPO/checkpoints/23_arm15b/model_250.pt" --run_name arm16b --logger tensorboard --headless
```

- **Updates:** 250 to 349; stage 25 uses @349.
- **Cohort levels:** the log reads launch 3, uneven 1; both cohorts are frozen there by this task.
- **Certainty:** exact (run log).

### 25_arm20d

```bash
cd "$REPO" && export PYTHONPATH="$PWD" XT_STAGE=5 A15_START_LAUNCH=3 A15_START_UNEVEN=1
python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20d --device cuda:0 \
  --num_envs 4096 --num_steps_per_env 48 --max_iterations 75 --seed 42 \
  --resume_from "$REPO/checkpoints/24_arm16b/model_349.pt" --run_name arm20d --logger tensorboard --headless
```

- **Updates:** 349 to 423; stage 26 uses @370.
- **Defaults:** LR 1e-5 and 5 critic-only updates are task defaults. The standing BC and the sprint anchor act
  toward the start weights; no extra file.
- **Cohort levels:** the log reads launch 3, uneven 1.
- **Certainty:** exact (run log).

### 26_arm20g

```bash
cd "$REPO" && export PYTHONPATH="$PWD" XT_STAGE=5 A15_START_LAUNCH=3 A15_START_UNEVEN=1
python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20g --device cuda:0 \
  --num_envs 4096 --num_steps_per_env 48 --max_iterations 75 --seed 42 \
  --resume_from "$REPO/checkpoints/25_arm20d/model_370.pt" --run_name arm20g --logger tensorboard --headless
```

- **Updates:** 370 to 444; stage 27 uses @395.
- **Anchors:** the second masked anchor, toward 20d @370, is the snapshot of the start weights (no path in
  `agent.yaml`).
- **Cohort levels:** the log reads launch 3, uneven 1.
- **Certainty:** exact (run log).

### 27_w2a

```bash
cd "$REPO" && export PYTHONPATH="$PWD" XT_STAGE=5
export XT_W2A_TEACHER="$REPO/checkpoints/26_arm20g/model_395.pt" XT_W2A_BETA="1.0:15,0.5:15,0.25:15,0:30" \
  XT_W2A_LR=3e-5 XT_W2A_EPOCHS=3 XT_W2A_MB=8192
python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21W2A --device cuda:0 \
  --num_envs 4096 --num_steps_per_env 48 --max_iterations 75 --seed 42 \
  --resume_from "$REPO/checkpoints/26_arm20g/model_395.pt" --run_name w2a --logger tensorboard --headless
```

- **Updates:** 395 to 469; stage 28 uses @469.
- **Teacher:** arm20g @395 itself, given the corrected forward command (`checkpoints/26_arm20g/model_395.pt`).
- **Certainty:** exact (launcher `w2a_run.sh`; its start line and the resume are in the run log).

### 28_w3a

```bash
cd "$REPO" && export PYTHONPATH="$PWD" XT_STAGE=5
export XT_W3A_TEACHER="$REPO/checkpoints/27_w2a/model_469.pt" XT_W3A_K="0.25,0.08,0.5,0.08" XT_W3A_LAUNCH="0.7,6,0.025" \
  XT_W2A_BETA="1.0:10,0.5:10,0.25:10,0:30" XT_W2A_LR=1e-5 XT_W2A_EPOCHS=3 XT_W2A_MB=8192
python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21W3A --device cuda:0 \
  --num_envs 4096 --num_steps_per_env 48 --max_iterations 60 --seed 42 \
  --resume_from "$REPO/checkpoints/27_w2a/model_469.pt" --run_name w3a --logger tensorboard --headless
```

- **Updates:** 469 to 528; stage 29 uses @528.
- **Teacher:** w2a @469 plus the hip and launch layers (`checkpoints/27_w2a/model_469.pt`).
- **Certainty:** exact (launcher `w3a_run.sh`; the run log confirms it).

### 29_w3b

```bash
cd "$REPO" && export PYTHONPATH="$PWD" XT_STAGE=5
export XT_W3A_TEACHER="$REPO/checkpoints/28_w3a/model_528.pt" XT_W3A_K="0,0,0.25,0.08" XT_W3A_LAUNCH="" \
  XT_W2A_BETA="1.0:10,0.5:10,0.25:10,0:30" XT_W2A_LR=1e-5 XT_W2A_EPOCHS=3 XT_W2A_MB=8192
python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21W3A --device cuda:0 \
  --num_envs 4096 --num_steps_per_env 48 --max_iterations 60 --seed 42 \
  --resume_from "$REPO/checkpoints/28_w3a/model_528.pt" --run_name w3b --logger tensorboard --headless
```

- **Updates:** 528 to 587; stage 30 uses @587.
- **Teacher:** w3a @528 plus a rear-only hip layer (`checkpoints/28_w3a/model_528.pt`).
- **Certainty:** exact (launcher `w3b_run.sh`; the run log confirms it).

### 30_ys3

```bash
cd "$REPO" && export PYTHONPATH="$PWD" XT_STAGE=5
export XT_W3A_TEACHER="$REPO/checkpoints/29_w3b/model_587.pt" XT_W3A_LAUNCH="" XT_ST="0.4,1.0,0.06,1.5,1.0,1.0,1.3,1.0" XT_ST_SYNC=1 \
  XT_W2A_BETA="1.0:10,0.5:10,0.25:10,0:30" XT_W2A_LR=1e-5 XT_W2A_EPOCHS=3 XT_W2A_MB=8192 XT_Y_FLAT=1.0 XT_Y_ROUGH=0.0
python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21YS --device cuda:0 \
  --num_envs 4096 --num_steps_per_env 48 --max_iterations 60 --seed 42 \
  --resume_from "$REPO/checkpoints/29_w3b/model_587.pt" --run_name ys3 --logger tensorboard --headless
```

- **Updates:** 587 to 646; stage 31 uses @620.
- **Teacher:** w3b @587 plus the scripted turn (`checkpoints/29_w3b/model_587.pt`), phase-synced (`XT_ST_SYNC=1`,
  from `ys3_after.sh`).
- **What the run log confirms:** the start from w3b @587, `XT_ST` and 587/647.
- **Certainty:** from the launcher. `ys_run.sh` was edited after this run (its start line changed), so
  `XT_Y_FLAT=1.0` / `XT_Y_ROUGH=0.0` (code defaults 0.8 / 0.5) come from the current version and are not confirmed
  by the log.

### 31_a1d

```bash
cd "$REPO" && export PYTHONPATH="$PWD" XT_STAGE=5
export XT_W3A_TEACHER="$REPO/checkpoints/30_ys3/model_620.pt" XT_KG_GUARD=0.05,0.15,0.30,0.02,15 XT_KG_OFFS=0.03,-0.08,0,0 \
  XT_KG_GATE=5.0,6.0 XT_KG_WLEG=2.0 XT_KG_NOISE=0.0 XT_KG_WCHG=1 \
  XT_W2A_BETA="1.0:10,0.5:15,0.25:15,0:260" XT_W2A_LR=1e-5 XT_W2A_EPOCHS=3 XT_W2A_MB=8192 \
  XT_Y_FLAT=0.4 XT_Y_ROUGH=0.0 XT_S_FRAC=0.5 XT_S_VLO=5.0 XT_S_VHI=7.2 XT_S_CLIP=0 XT_S_WREQ=0 XT_S_WTH=45
python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjA1 --device cuda:0 \
  --num_envs 4096 --num_steps_per_env 48 --max_iterations 300 --seed 42 \
  --resume_from "$REPO/checkpoints/30_ys3/model_620.pt" --run_name a1d --logger tensorboard --headless
```

- **Updates:** 620 to 919 planned. Stopped by hand at 853; stage 32 uses @850.
- **Teacher:** ys3 @620 plus the knee wrapper (`checkpoints/30_ys3/model_620.pt`).
- **Certainty:** exact (launchers `a1d_launch.sh` and `a1_run.sh`; the run log's start line shows the
  guard/offs/gate and the init).

### 32_a1e

```bash
cd "$REPO" && export PYTHONPATH="$PWD" XT_STAGE=5
export XT_W3A_TEACHER="$REPO/checkpoints/30_ys3/model_620.pt" XT_KG_GUARD=0.05,0.15,0.30,0.02,15 XT_KG_OFFS=0.03,-0.08,0,0 \
  XT_KG_GATE=5.0,6.0 XT_KG_WLEG=2.0 XT_KG_NOISE=0.0 XT_KG_WCHG=1 \
  XT_W2A_BETA="0:70" XT_W2A_LR=1e-5 XT_W2A_EPOCHS=3 XT_W2A_MB=8192 \
  XT_Y_FLAT=0.4 XT_Y_ROUGH=0.0 XT_S_FRAC=0.5 XT_S_VLO=5.0 XT_S_VHI=7.2 XT_S_CLIP=0 XT_S_WREQ=0 XT_S_WTH=45
python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjA1 --device cuda:0 \
  --num_envs 4096 --num_steps_per_env 48 --max_iterations 70 --seed 42 \
  --resume_from "$REPO/checkpoints/31_a1d/model_850.pt" --run_name a1e --logger tensorboard --headless
```

- **Updates:** 850 to 919; stage 33 uses @919.
- **Teacher:** still ys3 @620 (`checkpoints/30_ys3/model_620.pt`), not the start checkpoint.
- **Certainty:** exact (`a1e_launch.sh` passes `XT_A1_INIT` = a1d @850 to `a1_run.sh`; the run log confirms it).
- `model_919` is also the source of `checkpoints/teachers/a1e_919_turn_hold.pt` (later stages).

### 33_b1a

```bash
cd "$REPO" && export PYTHONPATH="$PWD" XT_STAGE=5
export XT_Y_ANCHOR="$REPO/checkpoints/32_a1e/model_919.pt" XT_Y_BC=0 XT_B_LR=1e-5 XT_B_LAGS=0,2,4,6 XT_B_LAGP=0.2,0.2,0.3,0.3 \
  XT_Y_FLAT=0.4 XT_Y_ROUGH=0.0 XT_S_FRAC=0.5 XT_S_VLO=5.0 XT_S_VHI=7.2 XT_S_CLIP=0 XT_S_WREQ=0 XT_S_WTH=45 \
  XT_FORCE_LR_AFTER_LOAD=1 XT_S_MASK=0 XT_STD_KEEP=1
unset XT_STD
python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjB1 --device cuda:0 \
  --num_envs 4096 --num_steps_per_env 48 --max_iterations 40 --seed 42 \
  --resume_from "$REPO/checkpoints/32_a1e/model_919.pt" --run_name b1a --logger tensorboard --headless
```

- **Updates:** 919 to 958; stage 34 uses @958.
- **Anchor:** a1e @919 is loaded for drift read-outs only (BC weight 0).
- **Certainty:** exact. These are the `b1_run.sh` variables; the run log shows lags, shares, LR, BC 0, "learning
  rate forced after load" and "std frozen as loaded". `b1_run.sh` gained more fields after this run, but its
  defaults give the same settings.

### 34_b1c

```bash
cd "$REPO" && export PYTHONPATH="$PWD" XT_STAGE=5
export XT_Y_ANCHOR="$REPO/checkpoints/33_b1a/model_958.pt" XT_Y_BC=50 XT_B_BCMASK=1 XT_B_BC_LAGMAX=0 \
  XT_B_LR=1e-5 XT_B_LAGS=0,2,4,6 XT_B_LAGP=0.2,0.2,0.3,0.3 \
  XT_Y_FLAT=0.4 XT_Y_ROUGH=0.0 XT_S_FRAC=0.5 XT_S_VLO=5.0 XT_S_VHI=7.2 XT_S_CLIP=0 XT_S_WREQ=0 XT_S_WTH=45 \
  XT_FORCE_LR_AFTER_LOAD=1 XT_S_MASK=0 XT_STD_KEEP=1
unset XT_STD
python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjB1c --device cuda:0 \
  --num_envs 4096 --num_steps_per_env 48 --max_iterations 70 --seed 42 \
  --resume_from "$REPO/checkpoints/33_b1a/model_958.pt" --run_name b1c --logger tensorboard --headless
```

- **Updates:** 958 to 1027; stage 35 uses @1027.
- **BC hold:** b1a @958 (`checkpoints/33_b1a/model_958.pt`), on 0 ms episodes only, lambda 50. The failure reward
  -100 is the `XT_B_FAIL` default.
- **Certainty:** exact (`b1c_go.sh` and `b1_run.sh`; the run log's start line shows the task, init, anchor,
  bcmask, lags and BC 50). The launcher-only variables `XT_B_INIT`, `XT_B_ANCHOR` and `XT_B_TASK` are not read by
  the Python code and are left out.

### 35_b1d

```bash
cd "$REPO" && export PYTHONPATH="$PWD" XT_STAGE=5
export XT_Y_ANCHOR="$REPO/checkpoints/33_b1a/model_958.pt" XT_Y_BC=100 XT_B_BCMASK=1 XT_B_BC_LAGMAX=0 \
  XT_B_LR=1e-5 XT_B_LAGS=0,2,4,6 XT_B_LAGP=0.2,0.2,0.3,0.3 \
  XT_Y_FLAT=0.4 XT_Y_ROUGH=0.0 XT_S_FRAC=0.5 XT_S_VLO=5.0 XT_S_VHI=7.2 XT_S_CLIP=0 XT_S_WREQ=0 XT_S_WTH=45 \
  XT_FORCE_LR_AFTER_LOAD=1 XT_S_MASK=0 XT_STD_KEEP=1
unset XT_STD
python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjB1c --device cuda:0 \
  --num_envs 4096 --num_steps_per_env 48 --max_iterations 50 --seed 42 \
  --resume_from "$REPO/checkpoints/34_b1c/model_1027.pt" --run_name b1d --logger tensorboard --headless
```

- **Updates:** 1027 to 1076; stage 36 uses @1076.
- **BC hold:** still b1a @958 (`checkpoints/33_b1a/model_958.pt`), now lambda 100. The run log names it; it is not
  a1e @919.
- **Certainty:** exact (`b1d_go.sh` and `b1_run.sh`; the run log's start line confirms them).

## Side run ww1 (model_5500, the base gait of the stage 63-66 teachers)

ww1 is not a stage of the chain: no stage starts from it. The teachers of stages 63-66 wrap its checkpoint 5500
(`checkpoints/teachers/inputs/model_5500_jit.pt`, a re-export of `checkpoints/ww1/model_5500_jit.pt` that gives the
same actions).

```bash
bash train/run_stage.sh ww1 smoke     # 13 updates on 256 envs
bash train/run_stage.sh ww1           # 310 updates on 4096 envs from m22 @5342
```

- **Parent:** m22 @5342 (`checkpoints/60_m22/model_5342.pt`). **Updates:** 5342 to 5651 (309); checkpoints 5400,
  5500, 5600 and 5651 were saved, **5500 is the one used**.
- **Task:** `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-WheelW` = m22's copy stage (ObjD2) with a per-env wheel top
  speed W (wheel joint damping; event `wheel_max_speed`): at reset half the draws from 34-36 rad/s and half from
  30-40, ramped from the parent's 40 rad/s over 150 updates; 30 % of the envs whose 2-6 s interval fires get a new W
  in the middle of the episode. Actor observations, actions, gains, clips and `deploy.yaml` are unchanged.
- **Algorithm and teacher:** `WheelTrackBCPPO` (`xterra_loco/mjlab/rl/wheel_bc.py`): the copy term of `TrackBCPPO`
  with m22 @5342 as start, hold target and sprint teacher; the teacher is shown the wheel speeds scaled by 40 / W
  (privileged observation `wheel_obs_scale`), so at W = 40 every label is m22 itself.
- **Stage file:** `train/stages/ww1.env` is the file the run was launched with (`logs/training/ww1/ww1_launched.env`),
  with `runs/m22_5342/` paths rewritten to `checkpoints/60_m22/`. It was made from the stage-57 file by
  `configs/ww1/code_state/tools/rebuild_m22_env.sh` and `make_stage.sh`; its slope settings (share 0.12) differ from
  `60_m22.env` (0.15), and the run's `configs/ww1/env.yaml` confirms the 0.12 share.
- **Code:** the WheelW task, `wheel_bc.py`, `wheel_max_speed` / `wheel_joint_damping` and `wheel_obs_scale` are in
  `xterra_loco/`; the exact files copied onto the training machine before the launch are in
  `configs/ww1/code_state/files/`.
- **Run:** trained in the own-fast tree on the team's "Tinkering" machine (event file host `DESKTOP-QEGSC25`), started 3 Dec 21:58 UTC
  (4 Dec 03:28 IST), ended at 5651 about 1.6 h later. Curves: `logs/training/ww1/`. No console log was kept.
- **Files:** `checkpoints/ww1/model_5500.pt` (md5 `aa0131c9b0294987f3cbb60d6ba776e2`, the same file as on the
  training machine) and `model_5500_jit.pt`; configs in `configs/ww1/`.
