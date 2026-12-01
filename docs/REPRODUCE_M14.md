# Reproducing m14 @3289 and the 1 Dec rule teachers

The method (rule teachers + copy training) is explained in `docs/METHOD_RULE_TEACHERS.md`. All tools are in
`scripts/collab_tools/` (in the method document they are referred to as `collab\tools\`). The lineage m3 → m13 and the
rules each run copied are in `CHANGES.md` (30 Nov – 1 Dec section); m13 @2980 is in `runs/m13_2980/`.

Paths inside the scripts are those of the machines the work ran on (a Windows laptop with a local copy of the team
evaluator, and a Linux GPU machine with the training tree under `~/claude_stab`). Adjust them before running.

## 1. The m14 teacher (XV1, package label `tv6`), built on the laptop from m13 @2980

Every step is a stateless TorchScript wrapper; every one is checked with `teacher_eq.py <m13 jit> <teacher jit>`
(identical output on the spot, in reverse and at (3, 0, 0.5) where the rule is meant to be off).

1. `topmap.py <m13 final.pt> P1.pt "c0=6.0,c1=6.5,ct=7.0"`: asked 6.0–6.5 m/s is shown as 6.0–7.0.
2. `mk_vteacher.sh X9` with `VT_TURN="c=3.5:4.1,y=0.2:0.4,kh=1,ks=1,kw=1,kb=1,kp=0.3,ksy=0.2,a=3.0,cc0=7.0,cc1=5.3,w0=0.2,w1=0.45,ge=0.15,bm=1"`.
   The other stages keep the script's defaults:
   - `deltalat.py` (sideways inside the trot, donor `runs/p4_track2/model_6998_jit.pt`)
   - `bturn.py` (yaw inside the trot)
   - `gshift.py` (carried frame below 3.2 m/s)
   - `topmap.py`
3. `veto.py P1.pt X9.pt XV1.pt "q=2.0:2.6,d=0.03:0.08"`: back to P1 while the trunk shakes or the driver's yaw /
   lateral command is changing (line-hold corrections on obstacle courses).

## 2. The copy run (GPU machine)

The training code is the starter repository's mjlab tree plus the patches below, applied in this order by `d5_go.sh`:
`patch_objb1`, `patch_objb1b`, `patch_objb1c`, `patch_objb3`, `patch_objc1`, `patch_objc2`, `patch_objm1`,
`patch_objd1`, `patch_objd2` (the last adds `TrackBCPPO`, from `patch_objd2_alg.txt`).

- **Teacher package:** `ckpt/pkg_ps_tv6/model_jit.pt` = XV1, with m13's `params/`.
- **Launch:** `mars_m6.sh go tv6 m14`, which writes `RUN_ENV`, then runs `mars_m4.sh` → `slurm_payload.sh` → `d5_go.sh` → `b1_run.sh`. `RUN_ENV` holds:

```
export XT_S3_RUN=m14 XT_S3_TEACHER=tv6 XT_S3_INIT_RUN=m13 XT_S3_INIT_CK=2980 XT_S3_ANCHOR_INIT=1
export XT_S3_FLAT=0 XT_S3_PW=1 XT_S3_LAUNCH_W=-1 XT_S3_RAMP=1 XT_S3_MIRROR=0.75 XT_S3_TERM_ALL=1
export XT_S3_SHAKE_L=5 XT_S3_ITERS=310 XT_S3_PCX=-100 XT_S3_LAT=0.15 XT_S3_LAT_V=0.15,1.0
export XT_S3_VEC=0.30 XT_S3_VEC_VX=0.5,6.5 XT_S3_TOP=0.2 XT_S3_TOP_VX=5.6,7.0
```

- **Training:** copy weight 1000, LR 2e-5, 10 critic-only updates and 300 actor updates, 4096 environments, 48 steps per update, seed 42. The final checkpoint is 3289.
- **Result:** `runs/m14_3289/` (policy, deploy.yaml unchanged from m13, agent.yaml, model card with the measured numbers).

## 3. Evaluation

- **GPU machine:**
  - `mars_dsearch.sh` (36-seed dashes at 0 / 10 / 20 / 30 ms, dash posture, motor limits, obstacle group, pushes)
  - `egj.sh` (battery groups)
  - `d1_meas_lat.py`
- **Laptop:**
  - `local_dash.py` / `launch_prof.py` (dashes with full logs)
  - `dash_loss.py` / `dash_bands.py` (where time is lost)
  - `thigh_study.py` (joint use)
  - `vec_scan.py` (velocity-vector table)
  - `mu_start.py` (stance at low friction)
  - `football_dash.py` (football-pitch model)
- **Football pitch:** the model is added to the local evaluator copy by `_patch_football.py` … `_patch_football6.py`; checks in `_football_check6.py`, `_wheel_coast.py`, `_wheel_coast2.py`. Model and sources: `docs/FOOTBALL_FIELD_MODEL.md`.

## 4. Work after m14 (1 Dec, not trained into a shipped model yet)

- **Two reward runs on the launch, both null:**
  - code: `patch_objl1.py` / `patch_objl1_alg.txt` (`LaunchBCPPO`), `payload_l1.sh`, `d5_go_l1.sh`, `mars_l1.sh`;
  - record: `plans/PLAN_M15_LAUNCH.md`.
- **Sprint rule teachers under test:**
  - `wshow2.py <m14> <m14> out.pt "a=4,v=5.0:5.6"`: wheel speeds shown 4 rad/s higher above 5 m/s.
  - Then `pwrap.py` with `agrk=0.10,vg=5.0:5.6` (rear-knee stride +10 %, same speed gate). Optionally add `agfk=0.05` (front knee +5 %).
  - Built with `local_dash.py <wshow2 jit> qrk10@agrk=0.10,vg=5.0:5.6`.
- `bramp.py <in> <m14> out.pt "d=3.5,v=4.5:5.0"`: braking ramp. Above 4.5–5.0 m/s the forward command the policy sees
  never drops more than 3.5 m/s below its own speed estimate (fixes the fall on the front push while braking from
  top speed). `push_abs.py` scores the top-speed push cases.
- `wshow3.py`: as `wshow2.py`, but the wheel actions come from a second pass on the true wheel speeds, optionally with
  the wheel speed target limited to `wc` rad/s in the sprint (keeps the wheel motors off their torque limit).
