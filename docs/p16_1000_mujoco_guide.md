# p16_1000 in MuJoCo: choose a command and watch the run

Everything runs on the Mac from `~/Desktop/p16_1000`:
- `model_1000_jit.pt`: the policy;
- `params/deploy.yaml`: the deploy contract;
- `eval/`: the latest evaluator (measured leg torque-speed curve).

On macOS the viewer needs `mjpython`, not `python`:

| | Interpreter |
|---|---|
| Viewer | `/opt/anaconda3/envs/dhav/bin/mjpython` |
| Headless (stats only) | `/opt/anaconda3/envs/dhav/bin/python` |

There is no keyboard or joystick control in the sim. You set the command when you start the run: one fixed command, a timeline of commands, or random commands.

## 1. Quick: `view_cmd.sh` (one run, your command)

```bash
cd ~/Desktop/p16_1000
bash view_cmd.sh VX VY WZ [SECONDS] [extra options]
```

| What you want to see | Command |
|---|---|
| 2 m/s straight, 10 s | `bash view_cmd.sh 2 0 0` |
| 1 m/s while turning at 1.5 rad/s | `bash view_cmd.sh 1 0 1.5 15` |
| Spin in place | `bash view_cmd.sh 0 0 1 8` |
| Backward 1 m/s | `bash view_cmd.sh -1 0 0 10` |
| Sideways 0.5 m/s | `bash view_cmd.sh 0 0.5 0 10` |
| Top speed (deploy.yaml max), 100 m dash | `bash view_cmd.sh max 0 0 30 --distance 100 --heading-hold line` |
| 3 m/s, 10 kg payload, 3 pushes of 250 N | `bash view_cmd.sh 3 0 0 20 --payload-kg 10 --push-force 250 --push-dur 0.1 --push-count 3 --push-side alternate` |
| 2 m/s over 10 cm blocks | `bash view_cmd.sh 2 0 0 20 --terrain blocks --terrain-height 0.10 --heading-hold line` |
| 2 m/s on ice (μ 0.3) | `bash view_cmd.sh 2 0 0 15 --friction 0.3` |
| 20 ms latency and sensor noise | `bash view_cmd.sh 3 0 0 15 --latency-ms 20 --obs-noise 1 --encoder-bias 0.015` |

**Timeline of commands** (`time:vx,vy,wz`, counted from the end of the 1 s standing start):

```bash
SCHED="0:1,0,0 4:3,0,0 8:3,0,1 12:0,0,0" bash view_cmd.sh - - - 16
```

**Recording a run**: add `--record` anywhere after the command.

```bash
bash view_cmd.sh 2 0 0 20 --terrain blocks --terrain-height 0.10 --heading-hold line --record
```

- The mp4 is saved to `~/Desktop/p16_1000/videos/<name>_<date>_<time>.mp4`, at 960×544, 50 fps, real time.
- With the window open, the video films whatever your camera shows, so orbit, zoom and the 6–9 presets all appear in it.
- Paused time is cut out of the video. Slow motion in the window doesn't slow the video down.
- `TAG=blocks_try1` sets the file name.
- `NOVIEW=1 CAMVIEW=side` records without a window, using a fixed view: `side`, `front`, `34` (default) or `top`.

**Other settings**
- `SEED=2 bash view_cmd.sh ...` picks another terrain layout or push timing.
- `NOVIEW=1 bash view_cmd.sh ...` prints the stats only, with no window.
- Results go to `/tmp/p16v_cmd/<name>/metrics.json`. The terminal also prints speed, COT, tilt, drift and contacts.

## 2. Full control: the scenario evaluator directly

```bash
cd ~/Desktop/p16_1000/eval && /opt/anaconda3/envs/dhav/bin/mjpython scripts/eval_scenario_dhav1w.py --policy ~/Desktop/p16_1000/model_1000_jit.pt --name myrun --cmd-vel 3 0 0 --duration 15 --viewer --out /tmp/p16v/myrun
```

**Command options**

| Option | Meaning |
|---|---|
| `--cmd-vel VX VY WZ` | One command, in m/s, m/s and rad/s. `max` / `min` mean the deploy.yaml limit. |
| `--cmd-schedule 0:1,0,0 5:3,0,0.8` | Command keyframes over time. |
| `--cmd-random 3 5` | A new random command every 3–5 s (needs `--duration`). |
| `--ramp-s 0.5` | Ramp each change over 0.5 s (0 = step). |
| `--settle-s 1` | Stand still for this long first. |
| `--duration S` | Run length in seconds. |
| `--distance M` | Stop at M metres down the track. |
| `--heading-hold line` / `heading` / `off` | Driver stand-in: holds the centre line or the heading. |

**Payload**

| Option | Meaning |
|---|---|
| `--payload-kg 15` | Extra mass on the base. |
| `--com-shift 0.07 0 0.14` | Shift of the robot's whole centre of mass, in metres. |

**Pushes**

| Option | Meaning |
|---|---|
| `--push-force 250 --push-dur 0.1` | Force (N) and how long it acts (s). |
| `--push-count 3` or `--push-times 2 5` | How many pushes, or at which times. |
| `--push-side left` | Direction: `left`, `right`, `front`, `back`, `alternate` or `random`. |

**Terrain**

| Option | Meaning |
|---|---|
| `--terrain uneven` | Bumps. Other types: `bars`, `blocks`, `step`, `slope`, `flat`. |
| `--terrain uneven bars blocks step` | Mixed terrain. |
| `--terrain-height 0.10` | Height of the bumps, bars, blocks or step, in metres. |
| `--slope-deg 10` | Angle of a slope. |

**Friction**

| Option | Meaning |
|---|---|
| `--friction 0.3` | One friction value everywhere. |
| `--friction-random 0.2 1.0 5` | Random patches between 0.2 and 1.0, each 5 m long. |
| `--friction-lanes 0:2:0.2` | Ice under the left wheels. |
| `--friction-strips 47.5:1000:0.2` | Ice from 47.5 m onward. |

**Sim-to-real**

| Option | Meaning |
|---|---|
| `--latency-ms 20` | Actuator latency. |
| `--obs-noise 1 --encoder-bias 0.015` | Sensor noise and encoder bias. |
| `--kp-scale 0.8`, `--kd-scale 1.2`, `--torque-scale 0.8` | Actuator gain and torque errors. |

**Output**

| Option | Meaning |
|---|---|
| `--viewer` | Watch the run live. |
| `--video` | Save an mp4 instead. |
| `--no-plot` | Skip the figures. |

To replay any run from the scenario sweep exactly, copy its line from `view_all.sh` (all 107 runs) or `view_key.sh` (the failures and hardest passes). Or run a whole group:

```bash
cd ~/Desktop/p16_1000
bash view_all.sh C        # groups: A dash, B control, C payload, D push, E terrain, F friction, G sim2real, H stacked
```

## 3. Speed and yaw battery with wheel and joint figures (`eval_policy_dhav1w.py` from Downloads)

The newer `~/Downloads/eval_policy_dhav1w.py` needs the evaluator's helper modules on `PYTHONPATH`:

```bash
cd ~/Desktop/p16_1000/eval && PYTHONPATH=$PWD/scripts /opt/anaconda3/envs/dhav/bin/mjpython ~/Downloads/eval_policy_dhav1w.py --policy ~/Desktop/p16_1000/model_1000_jit.pt --terrain flat --axes forward yaw --vx 1 3 5 --wz 1 1.5 --duration 8 --transient 2.5 --viewer --out /tmp/p16_hs
```

**Choosing what it runs**
- `--axes forward lateral yaw pose` picks which sweeps to run.
- `--vx` / `--vy` / `--wz` list the commands to try.
- `--terrain flat uneven stairs all` picks the terrains.
- `--payload-kg`, `--uneven-height` and `--stair-height` set the conditions.

**Output**
- Leave out `--viewer` to get only the figures and tables.
- `runs.csv` and `summary.csv`.
- `wheel_stats/` and `joint_stats/` figures: speed, slip, and torque against the motor envelope.

## Viewer controls (MuJoCo window)

`view_cmd.sh` runs through `~/Desktop/p16_1000/orbit_view.py`. On its own, the evaluator locks the window to the robot's fixed camera, so the mouse can't turn the view. The wrapper replaces that with a camera that follows the robot and that you can orbit all the way round. Pause and slow motion are added the same way. The evaluator code is unchanged.

| Key or mouse | Action |
|---|---|
| Left drag | Orbit 360° around the robot (it keeps following) |
| Right drag | Pan |
| Scroll | Zoom |
| Space | Pause or resume. The physics stops, and you can still orbit. |
| Enter | Step one policy tick (20 ms) while paused |
| `-` / `=` | Slow motion: 2×, 4×, 8×, 16× slower / back toward real time |
| `6` | Preset view: side, low (best for nose and tail height) |
| `7` | Preset view: front |
| `8` | Preset view: three-quarter |
| `9` | Preset view: top |
| Esc | Free camera (stops following the robot) |
| `Tab` / `Shift-Tab` | Hide or show the side panels |
| `C` | Show contact points |
| `F` | Show contact forces |
| `T` | Make the body transparent, to see the legs |
| Close the window | Ends the run |

Run any other evaluator command with the orbit camera by swapping the script:

```bash
cd ~/Desktop/p16_1000/eval && /opt/anaconda3/envs/dhav/bin/mjpython ~/Desktop/p16_1000/orbit_view.py --policy ~/Desktop/p16_1000/model_1000_jit.pt --name myrun --cmd-vel 3 0 0 --duration 15 --viewer --out /tmp/p16v/myrun
```
