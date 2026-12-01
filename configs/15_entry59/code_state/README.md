# Code state of stage 15 (entry59)

Stage 15 ran on a separate code line (Phase 7 task, 21 Nov, 06:27), not on the tree in `xterra_loco/`. Its exact code is:

1. **Base commit `9590496`** of this repository (on the repository's other branches).
2. **`tracked_changes_at_run_start.diff`**: the git diff the training runner stored when the run started (changes to
   tracked files).
3. **Files that were not tracked by git at the run start** (`files/`). The Phase 7 files come from a bundle saved later
   that day; the files the Phase 7 task imports from earlier phases (5 / 6) come from the same working tree. Save times:

| file | saved |
|---|---|
| `files/xterra_loco/mjlab/rl/entry_ppo.py` | 06:26, before the run |
| `files/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase7_rl_cfg.py` | 06:26, before the run |
| `files/xterra_loco/mjlab/tasks/velocity/config/dhav1w/entry_demo.npz` | 06:25, before the run (the recorded demonstrations) |
| `files/xterra_loco/mjlab/tasks/velocity/config/dhav1w/held_action_cycle.json` | 06:12, before the run |
| `files/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase7_env_cfg.py` | 11:11, after the run (env.yaml of the run is authoritative) |
| `files/xterra_loco/mjlab/tasks/velocity/config/dhav1w/__init__.py` | 11:11, after the run |
| `files/xterra_loco/mjlab/tasks/velocity/mdp/course_rewards.py` | 11:11, after the run |
| `files/scripts/train_phase7.sh` | 11:11, after the run |
| `files/docs/phase7_training.md` | 22 Nov |
| `files/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase5_env_cfg.py` | 20 Nov 19:31, before the run (untracked at the run start) |
| `files/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase5_rl_cfg.py` | 20 Nov 19:21, before the run (untracked at the run start) |
| `files/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase6_env_cfg.py` | 21 Nov 01:15, before the run (untracked at the run start) |
| `files/xterra_loco/mjlab/tasks/velocity/mdp/contact_terminations.py` | 20 Nov 19:20, before the run (untracked at the run start) |
| `files/xterra_loco/mjlab/tasks/velocity/mdp/stride_rewards.py` | 21 Nov 01:17, before the run (untracked at the run start) |
| `files/xterra_loco/mjlab/sensor/episode_contact.py` | 20 Nov 19:20, before the run (untracked at the run start) |
| `files/xterra_loco/mjlab/sim/rk4.py` | 20 Nov 19:20, before the run (untracked at the run start) |
| `files/xterra_loco/mjlab/tasks/velocity/config/dhav1w/held_stride.json` | 21 Nov 01:18, before the run (untracked at the run start) |

- **Exact:** the algorithm (`entry_ppo.py`: PPO plus one supervised step per update toward the recorded actions), the
  runner config and the demonstrations `entry_demo.npz` (1129 recorded six-frame observations with their 16 target
  actions: launch, hand-over and steady running) predate the run.
- **May have changed after the run:** the task config file. The resolved task config of the run itself is
  `configs/15_entry59/env.yaml` / `agent.yaml`, written by the runner at the start.
- **Start:** `checkpoints/14_p4_track2/model_5500.pt` (warm start).
- **Command:** task `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase7Entry`; the full command is in `train/LINEAGE.md`
  (section "Commands for stages 01-35", stage 15).
- **To rebuild the code:** check out commit `9590496`, apply `tracked_changes_at_run_start.diff`, copy `files/` over it.
- **Console log:** `logs/training/15_entry59/entry59.log.gz`.
