# 100 m sprint test for DHAV-1W policies (MuJoCo)

Runs a policy at full stick for 100 m on flat ground and on 11 terrain types, and reports
falls, average speed, top speed, sideways drift and heading change. It can also save one
mp4 per run.

## Install

Copy every file in `scripts/` into the `scripts/` folder of the competition repo
(`high-speed-locomotion-for-wheeled-quadrupeds`). Four of them replace existing files
(`custom_eval_dhav1w.py`, `eval_policy_dhav1w.py`, `sim2sim_mujoco_dhav1w.py`,
`_course_builder.py`), so keep a copy of yours if you changed them.

Needs the repo's usual Python environment (mujoco, torch, numpy, pyyaml). Videos also need:

    pip install imageio imageio-ffmpeg pillow

## Run

You need the exported policy (`model_N_jit.pt`) and the `deploy.yaml` of the same run. If
`deploy.yaml` sits next to the policy, or in `params/` beside it, `--deploy-cfg` can be left out.

Full test, 70 runs (flat at 4 / 5 / 6 / 6.5 m/s stick; 11 terrains x 2 difficulties x 3 seeds
at 6 m/s stick):

    python scripts/sprint_eval_dhav1w.py -p <run>/model_N_jit.pt --deploy-cfg <run>/params/deploy.yaml --vmax 6.0 --out results/my_policy

Same, one seed per terrain, with a video of every run (no window opens):

    python scripts/sprint_eval_dhav1w.py -p <run>/model_N_jit.pt --deploy-cfg <run>/params/deploy.yaml --vmax 6.0 --seeds 1 --video videos/my_policy --out results/my_policy

Watch chosen runs live (on macOS use `mjpython`; close the window before the next run starts):

    mjpython scripts/sprint_eval_dhav1w.py -p <run>/model_N_jit.pt --deploy-cfg <run>/params/deploy.yaml --vmax 6.0 --viewer --only flat_v6

## Options

| Option | Meaning | Default |
|---|---|---|
| `--vmax` | stick speed on the terrain runs (m/s) | 6.0 |
| `--flat-speeds` | stick speeds for the flat runs | 4 5 6 6.5 |
| `--difficulty` | terrain difficulty, 0 to 1 (0.5 = medium, 1 = hardest training row) | 0.5 1.0 |
| `--seeds` | terrain layouts per type and difficulty | 3 |
| `--only` | run just these, e.g. `flat_v6 rubble_d1_s0 stairs_d0.5_s0` | all |
| `--video DIR` | save `<run>.mp4` for each run into DIR | off |
| `--viewer` | open the MuJoCo window, one run at a time | off |
| `--jobs` | parallel workers | 6 |
| `--max-time` | time limit per run (s) | 75 |
| `--out DIR` | where `sprints.csv` and `sprints.json` go | `analysis/sprint_eval/...` |

Run names are `flat_v<stick>` and `<terrain>_d<difficulty>_s<seed>`. Terrains: `random_rough`,
`slope`, `obstacles`, `stairs`, `waves`, `perlin` (smooth bumps), `steps`, `washboard`,
`rubble`, `side_slope`, `ridges`.

## Reading the output

Each line: status, distance, average speed (distance / time), top speed, sideways drift, heading change.

| Status | Meaning |
|---|---|
| `ok` | reached 100 m, no fall |
| `FELL` | the robot fell over |
| `TRUNK` | the body touched the ground (counts as a failure) |
| `slow` | no fall, but 100 m not reached within the time limit (stalled) |

The terrain is a 112 m x 24 m strip starting 3 m ahead of the robot. A robot that drifts more
than 12 m sideways leaves it; `on_terrain_frac` in the CSV shows how much of the run was on it.
Results on stairs and the hardest slope vary from run to run.
