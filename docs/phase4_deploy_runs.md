# Phase4-Deploy / Phase4-DeploySpeed: the team lead's model on both leg motor laws (Mars runbook)

Plan agreed by Claude and Codex on 23 Nov (`D:\inter iit\collab\07_claude_own_model_proposal.md`, Codex round 8 and its review `CODEX_REVIEW_OWN.md`). Two arms from Track2 `model_5500`, same donor, seed and batch; only S (fast commands) differs.

| Task | What it adds to Track2 |
|---|---|
| `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Deploy` | both leg motor laws + derating, latched any-contact (legs-trunk, six leg pairs, legs / trunk on the ground), exact 10 kg whole-robot COM cases |
| `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-DeploySpeed` | the same + standing dashes 5.5-7.5 m/s on flat independent of the speed cap + 5 % sprint probes 8.0-8.5 |

Donor: `model_5500.pt` (Track2 run `2026-11-14_04-11-35_p4_track2`), SHA-256 `f81d0494a3ddf9ce9bc31cfc2b1cdac673773a94922a51a352ac38666e938d2e`. Base commit: `soumil_old` `9590496`. Runs only AFTER the teammate-route arms have finished (one job on the GPU). Work only in `~/own_fast`.

## 1. Copy the patch and the donor (laptop, Windows cmd)

```bash
scp "D:\inter iit\own-fast\own_fast.patch" "D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\runs\p4_track2\model_5500.pt" mars@10.61.0.192:~/
```

## 2. Separate checkout on Mars

```bash
git clone --branch soumil_old --single-branch "$(git -C ~/hsl_soumil remote get-url origin)" ~/own_fast && cd ~/own_fast && git checkout -b own-fast 9590496 && git apply --check ~/own_fast.patch && git apply ~/own_fast.patch && git status --short && sha256sum ~/model_5500.pt
```

The hash must be `f81d0494...8d2e`.

## 3. Environment, gates (tests + probe on the GPU, must end with PROBE PASS)

```bash
cd ~/own_fast && source ~/venvs/dhav/bin/activate && export PYTHONPATH="$PWD" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUTF8=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && unset XTERRA_LOG_BUCKET XTERRA_RESUME_FROM XTERRA_WARM_START && python -m pytest -q -p no:warnings tests/test_measured_leg_actuator.py tests/test_episode_contact.py tests/test_track2_task.py && python scripts/mjlab/deploy_probe.py --device cuda:0 --num_envs 256 --resets 6 2>&1 | grep -E "law|range|fused|derat|case|PROBE"
```

## 4. Timing run (10 updates at 4096 envs)

```bash
python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-DeploySpeed --device cuda:0 --num_envs 4096 --max_iterations 10 --seed 42 --warm_start ~/model_5500.pt --run_name own_timing --logger tensorboard --headless 2>&1 | tee ~/own_timing.log | grep -E "Learning iteration|Iteration time|Error|Traceback|out of memory"
```

## 5. Both arms, one after the other (tmux; 150 updates each, checkpoints every 50)

```bash
ENVS=4096; tmux new -d -s own "cd ~/own_fast && source ~/venvs/dhav/bin/activate && export PYTHONPATH=\$PWD MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUTF8=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Deploy --device cuda:0 --num_envs $ENVS --max_iterations 150 --seed 42 --warm_start ~/model_5500.pt --run_name own_Deploy --logger tensorboard --headless > ~/own_Deploy.log 2>&1 && python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-DeploySpeed --device cuda:0 --num_envs $ENVS --max_iterations 150 --seed 42 --warm_start ~/model_5500.pt --run_name own_DeploySpeed --logger tensorboard --headless > ~/own_DeploySpeed.log 2>&1 && echo DONE > ~/own_done.txt || echo FAILED > ~/own_done.txt"
```

```bash
tail -n 2 ~/own_Deploy.log ~/own_DeploySpeed.log; cat ~/own_done.txt 2>/dev/null
```

Runs land in `logs/him_rsl_rl/mjlab/dhav1w/highspeed/<date>_own_Deploy` and `..._own_DeploySpeed` (`model_0 / 50 / 100 / 149` with `_jit.pt` exports).

## 6. Known open points (Codex review, accepted as risks for this first comparison)

- Pushes stay Track2's 150-250 N x 0.10-0.15 s; the exact 250 N x 0.1 s both signs is an evaluation case.
- A single calf graze on a 10-12 cm obstacle now ends the episode; compare first-contact rates on both arms.
- A dash that crosses onto rough keeps its command while its reward target drops to 4.5 m/s, in both arms.
- S changes the sampling mix (dash precedence, sprint probes ~1 % of draws); realized lane rates are logged.

## 7. Selection (same as the teammate route)

Updates 100 and 149 of each arm: >= 7.0 m/s held for 3 s from standing on BOTH leg laws, zero falls / forbidden contacts, in-lane completion on held-out layouts; the hardware ladder against `model_5500`'s own numbers (6 / 24 falls on both laws, 1-3 / 24 self-contact) and Robust3's.
