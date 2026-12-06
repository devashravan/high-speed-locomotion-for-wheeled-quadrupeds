# Code states of stages 01–14

Stages 01–14 trained on earlier states of the code. Later work renumbered configs and reverted one change, so this
repository's `xterra_loco/` does not run them. Each folder here is an exact copy of the code of one commit from the
development history. A folder is named after the last checkpoint that code produced (the same name as in
`checkpoints/` and `configs/`); the commit id is in the table and in `TREES.txt`:

- `xterra_loco/`
- `scripts/`
- `tests/` (where the commit has them)
- `pyproject.toml`
- `requirements.txt`

Run a stage from inside its folder. The commands are in `train/LINEAGE.md`:

```bash
cd "$REPO/train/code_states/<NN_name>" && export PYTHONPATH="$PWD"
```

| folder | commit | date | code of | commit message | development branch |
|---|---|---|---|---|---|
| `02_p2_run5` | `acb50e1` | 3 Nov | stages 01–02, Phase2 | Add Phase2 task: velocity estimator, tracking-gated curricula, test tools | own-fast |
| `03_p3_s1d` | `74b304e` | 3 Nov | stage 03, Phase3 stage 1 | Add Phase3 task: energy, steps, sideways, wheel feed-forward, DR fixes | own-fast |
| `05_p3_s3` | `9e5ce5d` | 4 Nov | stages 04–05, Phase3 stages 2–3 | Phase3 Stage 3: stair stepping; TorchScript submission; obstacle course eval | own-fast |
| `06_p3_s4m` | `8de7874` | 5 Nov | stage 06, Phase3 stage 4 | Phase3 Stage 4 rework: mirror-symmetric actor, smaller yaw moment | own-fast |
| `07_p3_s5bb` | `a282371` | 6 Nov | stage 07, Phase3 stage 5b | Phase3 Stage 5b: sprint lane, sprint_speed, stance_retraction, wheel_air_time rewards | own-fast |
| `08_p3_sprint` | `274c757` | 7 Nov | stage 08, Phase3-Sprint | Phase3-Sprint task: wheel braking penalty, speed stack re-weighted (includes `9e4cafc`, the evaluator's wheel contact) | tg-teacher-wip |
| `09_p3_sprint2` | `1edbb43` | 8 Nov | stage 09, Phase3-Sprint2 | unfreeze clamped std on load, trained twist envelope, Sprint tasks pinned to stage 5 (includes `032a682`, the Sprint2 task) | tg-teacher-wip |
| `10_p3_course` | `6bf7f6b` | 8 Nov | stage 10, Phase3-Course run 2 | target cap of the tile under the robot, NaN-proof per-tile cap exam (includes `cbd0618`, the Course task) | tg-teacher-wip |
| `11_p3_turn` | `e667b04` | 8 Nov | stage 11, Phase3-Turn | Phase3-Turn task: slow-to-turn target budget, sprint-lane turns, side pushes | tg-teacher-wip |
| `13_p4_track` | `906aab4` | 13 Nov | stage 13, Phase4-Track | Phase4-Track task: one velocity tracker on the PS terrain | own-fast |
| `14_p4_track2` | `9590496` | 14 Nov | stage 14, Phase4-Track2; base of stage 15 | Phase4-Track2 task: leaving the world is a timeout, same-side wheels kept apart | own-fast |

- **Stage 12** is a weight average (`scripts/soup_checkpoints.py` in the repository root).
- **Stage 15** has its own code state, in `configs/15_entry59/code_state/`.
- **Stages 16 onward** run on this repository's `xterra_loco/`.
- **Stages 08–11:** the development line that holds their commits also holds a gait-generator teacher experiment
  that was abandoned. Its code (`xterra_loco/mjlab/tg/`, `rl/teacher.py`, `rl/distill.py`) is part of these four
  copies because it was in the tree when they trained. The shared config files of those commits (`phase3_env_cfg.py`,
  `rl_cfg.py`, `mdp/rewards.py`, `mdp/observations.py`) import it, so it is needed to load the tasks.

## Exactness

`TREES.txt` lists the git object id of every copied folder and file in its original commit. Object ids are content
hashes, so equal ids mean identical content. Check every copy with:

```bash
bash train/code_states/verify.sh
```

The check needs only this repository, not the original commits.
