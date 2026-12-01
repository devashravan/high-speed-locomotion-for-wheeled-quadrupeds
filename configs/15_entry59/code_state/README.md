# Code state of stage 15 (entry59)

Stage 15 ran on a separate code line (Phase 7 task, 21 Nov, 06:27), not on the tree in `xterra_loco/`. Its exact code is:

1. **Base commit `9590496`** of this repository (on the repository's other branches).
2. **`tracked_changes_at_run_start.diff`**: the git diff the training runner stored when the run started (changes to
   tracked files).
3. **New files of the Phase 7 line** (`files/`), from a bundle saved later that day. Save times:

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

- **Exact:** the algorithm (`entry_ppo.py`: PPO plus one supervised step per update toward the recorded actions), the
  runner config and the demonstrations `entry_demo.npz` (1129 recorded six-frame observations with their 16 target
  actions: launch, hand-over and steady running) predate the run.
- **May have changed after the run:** the task config file. The resolved task config of the run itself is
  `configs/15_entry59/env.yaml` / `agent.yaml`, written by the runner at the start.
- **Start:** `checkpoints/14_p4_track2/model_5500.pt` (warm start).
- **Command:** `scripts/train_phase7.sh` (the `python scripts/mjlab/train.py --task ...Phase7<variant> --warm_start <donor>` line).
- **Console log:** `logs/training/15_entry59/entry59.log.gz`.
