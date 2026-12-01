# Phase 7 on the training machine

Use the same checkout and virtual environment that completed Phase 6. The training archive includes the original Track2 checkpoint 5500, the 70% Guided / 30% Entry warm start, the measured standing-start demonstration, the new tasks, evaluator and launcher. Training reads the 289 kB demonstration directly. The archive overlays the Phase 6 versions of the registration module and evaluator. Keep any independent edits you made to those files.

In Windows PowerShell, from this checkout:

```powershell
scp ".\analysis\phase7\phase7_training.tar.gz" user@<host>:~/
ssh user@<host>
```

On the training machine:

```bash
cd ~/train_root
tar -xzf ~/phase7_training.tar.gz
source ~/venvs/dhav/bin/activate
tmux new-session -d -s phase7_recovery 'cd ~/train_root && source ~/venvs/dhav/bin/activate && ENVS=1024 UPDATES=250 VARIANT=Recovery bash scripts/train_phase7.sh runs/phase7_blend/model_blend.pt'
tmux attach -t phase7_recovery
```

Detach with **Ctrl+B**, then **D**. Recovery uses the Entry supervised loss and adds a training reward for settling after a push. The raw donor carries the blended actor and Guided critic. Each new run starts a fresh PPO optimizer. Checkpoints and TensorBoard events go under `logs/him_rsl_rl/mjlab/dhav1w/phase7`. The launcher writes its console log and final eight-scenario evaluations under `analysis/phase7/phase7_Recovery_*`. It tests ceilings 5 and 7.5 on layouts 0, 17 and 41, with the same 92 m terrain length and per-joint motor statistics. The final export for 250 updates is `model_249_jit.pt`.

To isolate the new post-push reward, run Entry with the same blended donor, seed and budget. To reproduce the original Entry and Guided pilots, select their respective variant, use the original 5500 donor and set `ENVS=64 UPDATES=60`.

```bash
ENVS=1024 UPDATES=250 VARIANT=Entry bash scripts/train_phase7.sh runs/phase7_blend/model_blend.pt
```

The local pilot used 64 environments, 60 updates and seed 42. At 1,024 environments and 250 updates, each arm collects 6,144,000 policy transitions. Use the actual iteration times on the training machine for wall-clock planning. Two 250-update jobs plus evaluation can exceed two hours.

For TensorBoard, use an unused port. From Windows PowerShell:

```powershell
ssh -L 6017:127.0.0.1:6017 user@<host> 'cd ~/train_root && ~/venvs/dhav/bin/tensorboard --logdir logs/him_rsl_rl/mjlab/dhav1w/phase7 --host 127.0.0.1 --port 6017'
```

Open **http://127.0.0.1:6017**. In Entry, inspect `Loss/entry/demo_huber`, `Loss/entry/step_size` and `Loss/entry/live_action_rms_p95`. An accepted step has positive step size. The 0.02 upper bound on sampled action RMS applies only to the auxiliary update. Also inspect directional torque use, straight-course error, speed and contact terminations. Use evaluator results to choose a policy.

To test an intermediate export, in another the training machine shell:

```bash
cd ~/train_root
source ~/venvs/dhav/bin/activate
run=$(ls -dt logs/him_rsl_rl/mjlab/dhav1w/phase7/*_phase7_Recovery_* | head -1)
python scripts/custom_eval_dhav1w.py --policy "$run/model_50_jit.pt" \
  --vmax 5 --ref-speed 7 --seed 17 --course-length 92 --motors --jobs 2 --no-plots \
  --only dash_100m_step rough10_entry steps_fast waves_fast push_top_speed push_payload_speed payload_com_fr mixed_payload \
  --out "analysis/phase7/$(basename "$run")/model50_v5_s17"
```

Before a submission decision, evaluate a candidate across the broader in-scope suite, including turns, neutral commands, stopping, observation noise, friction and latency. Use a fresh layout such as 73 after model selection, and a second training seed before generalizing the outcome. The 100 m clock starts from standing. The safety checks include per-substep self-contact and trunk contact and continuous in-bounds completion on straight terrain. Push recovery times appear separately in the report; check settling of lateral speed, yaw rate and roll as well as forward speed after each shove.

```bash
python scripts/custom_eval_dhav1w.py --policy "$run/model_249_jit.pt" \
  --vmax 5 --ref-speed 7 --seed 73 --course-length 92 --motors --jobs 2 --suite full \
  --skip payload_15kg lateral_beyond yaw_beyond \
  --out "analysis/phase7/$(basename "$run")/scope_v5_s73"
```

The archive includes the exact raw warm start and two exports of the blended actor. To reproduce the blend's 45-case result, evaluate its IMU-wrapped export at command 5 on layout 0. Keep layout 73 for a more demanding comparison with later checkpoints.

```bash
python scripts/custom_eval_dhav1w.py --policy runs/phase7_blend/course_blend_jit.pt \
  --vmax 5 --ref-speed 7 --seed 0 --course-length 92 --motors --jobs 2 --no-plots --suite full \
  --skip payload_15kg lateral_beyond yaw_beyond --out analysis/phase7/blend_layout0
```

The IMU wrapper in `scripts/probe_imu_heading.py` diagnoses the difference between tracking body-frame velocity and completing a straight course. For checkpoint selection, confirm the result with the official reconstructed actor and deployment descriptor required by the submission procedure.

## Replay the lower-power flat teacher locally

From the Windows checkout, with the adjacent speed-limit repository and its original seed available:

```powershell
$source = '<repo>\analysis\speed_limit'
$py = '<repo>\.venv\Scripts\python.exe'
& $py "$source\hold_gait.py" run --seed "$source\handoff\trot_6p5_T0p20_no_overlap.npz" --gains ".\analysis\phase7\teacher_lower_power.json" --seconds 60 --dense
```

The controller starts from the moving seed. The recorded result is 6.914 m/s over 60 s and 6.931 m/s over the final 10 s, with zero forbidden contacts. The separate standing-start demonstration can be regenerated with `scripts/find_held_entry.py --from-result` using its saved launch states and validated entries. The training package includes the finished demonstration and the lower-power teacher parameters.
