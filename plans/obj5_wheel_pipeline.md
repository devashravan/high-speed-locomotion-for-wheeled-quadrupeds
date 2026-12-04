# Objective 5 — slower wheel (actual max 33-35 rad/s): the working pipeline

Written 4 Dec 2026, ~05:30. Only the method that worked is described here; numbers come from the files named.

## 0. The change we had to absorb

Organiser, 4 Dec (Discord): the wheel's **actual** max speed (not no-load) is 33-35 rad/s, not 40. The policy must
still stride (lift its legs) when the wheels cannot give more speed.

Starting policy: **m22 @5342**, trained with the kit's 40 rad/s wheel. At W 34 alone it never gets past about
3.5 m/s: its stride trigger waits for wheel speeds of ~33-35 rad/s that a loaded 33-35 wheel never reaches
(`collab/obj5/rt_runs/id/subon_w34_*`, `launch.py`).

## 1. How the slower wheel is modelled (simulator and training)

Only the **wheel joint damping** changes:

    d(W) = (14 (1 - W/45) - 0.2) / W        free spin then settles at exactly W

| W (rad/s) | 40 (kit) | 37.5 | 35 | 34 | 33 | 30 | 27 | 26 |
|---|---|---|---|---|---|---|---|---|
| damping | 0.0339 | 0.0569 | 0.0832 | 0.0948 | 0.1071 | 0.150 | 0.200 | 0.220 |

Unchanged: stall torque 14 N·m, no-load 45 rad/s, wheel kd 0.5, the ±45 action clip, deploy.yaml (no gain changes).
There is no hard clamp: the ground can still drive a wheel above W.

- **Evaluator**: `XT_WHEEL_W=W` (patch `collab/obj5/patch_wheel_w.py` → `rith-eval-local/scripts/eval_obj4.py`
  lines 91 / 311, and `eval_obj4_sub.py`): sets the four wheel joints' damping before the run; metrics use W.
- **Training**: reset event `_w5_reset` (`phase4_arm21s_env_cfg.py`, patch `collab/obj5/patch_m24.py`): every env
  draws its own W at every reset and writes `env.sim.model.dof_damping[env, wheel dof 9/13/17/21] = d(W)`.
  Range schedule `XT_W5_SCHED="u:lo:hi,..."` (u = updates), edge share `XT_W5_EDGE`, out-of-band cohort
  `XT_W5_OUT` (m26) / `XT_W7_MIX` (m27).

## 2. Step 1 — the teacher g1: "legs fill what the wheels cannot give"

Team lead's idea: no fixed wheel-speed threshold; the robot should stride whenever the wheels are maxed out and the
command is not met, whatever the wheel's limit.

**g1 = m22 + stateless TorchScript wrapper** `collab/obj5/gsat.py` (v2), parameters `37 0.6 2.0 5 0.20 0.95`.
From the policy input only (no privileged signals):

    rho   = wheel torque request / DC limit at the observed wheel speed     (wheels maxed out?)
    acc   = wheel speed gain over the 6-frame window                         (still gaining?)
    def   = command vx - 0.086 x mean wheel speed                            (command not met?)
    swing = thigh position range over the window                             (stride already running?)
    s     = max( ramp(rho; 0.6, 0.75) x ramp(def; 2.0, 2.5) x (1 - ramp(acc; 5, 15)),
                 ramp(swing; 0.20, 0.30) x ramp(cmd; 2.5, 3.0) )
    shown wheel speed = real + s x max(37 - window-mean wheel speed, 0)

- Only the wheel speed **shown** to m22 changes. m22's wheel targets and last action pass through unchanged.
  Optional cap: wheel request ≤ 0.95 × DC limit.
- So m22 "sees" its engaged wheel speed and strides, exactly when the real wheels have plateaued.
- s = 0 gives m22 exactly (checked to 1e-6).

**g1 results** (12 seeds, `collab/obj5/zero5_g1f.json`; dash = 0 → 7 m/s, 100 m, measured leg curve, mirrored braking):

| W | peak (m/s) | 100 m 0 ms (s) | 100 m 20 ms (s) | slope 15° up | turn wz | 10 cm block failures (of 12) |
|---|---|---|---|---|---|---|
| 35 | 6.528 | 17.30 | 18.03 | 3.13 | 0.44 | 1 |
| 34 | 6.457 | 17.48 | 18.21 | 3.06 | 0.41 | 4 |
| 33 | 6.371 | 17.71 | 18.41 | 2.98 | 0.40 | 7 |

Probe (3 seeds): dash at W 40 / 37 / 35 / 34 / 33 / 31 = 6.87 / 6.69 / 6.52 / 6.45 / 6.37 / 6.21, no cliff. It strides
smoothly down to W 26 (5.77 m/s peak, `zero5_g1lo.json`).

## 3. Step 2 — copy the teacher into one network (m25, then m26)

Stage: TrackBCPPO (PPO + behaviour cloning in one loss, λ = 1000) in mjlab on Mars, `train/run_stage.sh`, 4096 envs,
48 steps per update, LR 2e-5. Run from `~/claude_stab/m16p`, stage env files in `train/stages/`.

Who labels which rows:
- **g1** labels flat, unloaded, straight rows (`XT_D2_P_JIT=g1`, `XT_D2_E_FLAT=1`, `XT_D2_P_CX=-100`, `XT_D2_P_W=1`).
- All other rows are held to the parent (`XT_D2_BAND_W=-1`).
- **f112** (m22 with ×1.12 wheel-speed input folded into the first layer, `fold.py`) labels turn rows
  (`XT_D2_TURN_JIT`, `XT_D2_TURN_PARENT=0`).

Everything else is m22's recipe: drifting delay cohort, pushes, slopes, obstacles, contact termination, posture and
gap terms.

| run | from | updates | wheel W during training | extra |
|---|---|---|---|---|
| **m25** | m22 @5342 | 310 | 36 → 33-35 by update 40 (`XT_W5_SCHED="0:36:36,40:33:35,310:33:35"`) | — |
| **m26** | m25 @5651 | 400 | 33-35 for 80 %, 31.5 or 37.5 for 20 % (`XT_W5_OUT="0.2,31.5,37.5"`) | g1 also labels climbing rows (`XT_W6_SLOPE_TEACH=1`, `XT_D2_SLOPE_BCW=1.0`) |

Setup scripts: `collab/obj5/m25_setup.sh`, `m26_setup.sh` (smoke first, then `go`). Patches: `patch_m24.py`
(per-env damping), `patch_m26.py`.

## 4. How every checkpoint is judged

- **Battery** `collab/obj5/zero5.py`: 12 seeds × W 35 / 34 / 33. Cells:
  - dash at 0 and 20 ms;
  - braking, pushes, turn, uneven ground, 10 cm blocks;
  - slopes 15° and 25° up;
  - steady commands 2 / 3 / 4 / 5.
  - Plus a dash at held-out W (40 / 37 / 32 / 31; for low-wheel checks 30 down to 26).
  - Run every saved checkpoint, then pick the best (`rank_m26.py`).
- **Motor rules** (team lead, 4 Dec): `rt_rules.py` on physics-step logs, over the whole dash.
  - Every joint at ≥ 95 % of its signed torque limit for < 35 % of the time.
  - Wheel speed above 35 rad/s as rarely as possible.
- **Launch** `launch.py`: times from the command step to 2-6 m/s, first wheel lift, all four lifted, 10 / 20 m,
  and pitch in the first 3 s.
- **Posture and safety gates**:
  - launch dip ≤ 3-4°, no nose-up, no tuck;
  - wheel gap never narrower than the parent's;
  - no new self-contacts;
  - no speed loss at W 33-35.

## 5. Results — the leg lift at the lower wheel limit is learned

12 seeds, W 35 / 34 / 33:

| | m25 @5651 | **m26 @6000 (best m26)** | g1 (teacher) |
|---|---|---|---|
| peak (m/s) | 6.52 / 6.44 / 6.35 | **6.545 / 6.470 / 6.374** | 6.53 / 6.46 / 6.37 |
| 100 m, 0 ms (s) | 17.42 / 17.75 / 18.21 | **17.27 / 17.51 / 17.80** | 17.30 / 17.48 / 17.71 |
| 100 m, 20 ms (s) | 18.18 / 18.46 / 18.86 | 17.99 / 18.18 / 18.41 | 18.03 / 18.21 / 18.41 |
| slope 15° up at W 34 (m/s) | 1.99 | 2.90 | 3.06 |
| turn wz at W 34 | 0.48 | 0.49 | 0.41 |
| failures (all cells, of 468) | — | **5** (all on 10 cm blocks: 2 self-contacts, 1 fall, 2 unfinished) | — |
| min wheel gap, dash (mm) | 248-251 | 250 | 257-262 |

m26 checkpoints:

| | 5700 | 5800 | 5900 | **6000** | 6050 |
|---|---|---|---|---|---|
| failures | 8 | 8 | 12 | **5** | 11 |

Package: `runs/m26_6000.zip` (policy, raw checkpoint, deploy.yaml unchanged, configs, README).

**Gaps still open in m26 @6000**:
1. **Slow launch**: first leg lift 1.0-1.2 s after a 0 → 7 command; 3 → 6 m/s takes about 3.2 s. Both come from
   m22's gait.
   - Codex 243: the slowest split is 5 → 6 m/s (1.5 s). The front wheels give almost no net push there, and the rear
     knees ask for torque against the measured curve's zero bound on 23 % of stance.
2. **Stride cliff below W 30**: rolling only at W 29 (peak 3.20 vs 6.08 at W 30). The teacher g1 has no cliff.
3. **Motor rule broken** (as g1 and adv90): worst wheel torque at 41-45 % of the dash, worst thigh 39-42 % at 20 ms;
   wheels above 35 rad/s for 10-28 % of the dash.

## 6. Now — m27 (launch lane + low-wheel spread), from m26 @6000

Team lead: "fix this acceleration … if the command is 7 i have to stride ASAP"; "Yes, set up m27".

Why the launch needs training rather than a teacher change:
- Teacher launch cues (`glaunch.py`, gl0 / gl10 / gl20) cut 0.2 s from the 100 m.
- But they break posture (nose dip 6-6.5°) and torque (worst joint 50-52 %), and narrow the wheel gap.
- m26 copies g1 on every row at λ 1000, so a reward alone cannot change its launch.

m27 (`collab/obj5/patch_m27.py`, `m27_setup.sh`; resume, parent and anchor = m26 @6000; teachers unchanged; 400 updates):

1. **Launch lane** `XT_M27_L="0.5,0.5,1.5,5.5,7.5,2.0"`.
   - Half of the fresh flat unloaded starts (not standing rows) stand 0.5-1.5 s at zero command.
   - Then a straight step to 5.5-7.5 m/s: the evaluator's dash.
   - Launch window = the first 2 s after the step.
2. **Launch-window terms**:
   - progress reward +1.0 × clip(vx / command, 0, 1);
   - pitch cost −1.0 × clip((|pitch| − 3°) / 2, 0, 3)²;
   - height floor −0.5 × clip((0.40 − h) / 0.05, 0, 2)².
3. **No copying in the launch window** (`XT_M27_LBCW=0`): PPO decides how the stride starts. Copying stays everywhere
   else.
4. **Wheel limit spread** `XT_W7_MIX="0.25,26.0,33.0,0.10,37.5"`: 25 % of resets at 26-33, 10 % at 37.5, 65 % at 33-35.
   This targets the cliff below W 30; g1 already strides down to 26, so it can teach that range.

Status:
- Smoke test 2 passed on Mars.
  - Launch window = 1.4 % of steps (~2,800 per update), recorded exactly.
  - Before training the lane shows m26's launch: 2.6 m/s at 1 s, 3.9 m/s at 2 s after the step; 15-18 % of
    window steps tilted beyond ±3°.
- Mars disk 3.2 GB free (old packages archived to `collab/m16/mars_runs/old_pkgs_before_27nov.tar`).
- Codex 244 review applied before launch:
  - lane rows use the straight-step kind 4, so d_track / d_lin / d_over / braking stay on;
  - the flat check uses the assigned spawn column (`terrain_types`), not the pre-reset pose;
  - launch rewards use the acting step's age, while the BC mask stays on the current clock;
  - the setup re-patches from the m26 sources on every run.
  - Protected pure-sprint flat starts may join the lane: no payload or pushes, 12 s timeout.
  - Smoke 4: launch window = 1.8 % of steps.
- **m27 launched on Mars 4 Dec 04:39** (tmux `claude_m27`, ~38 min). The evaluation chain `m27_eval.sh` (tmux
  `claude_m27eval`) then runs the full battery on every saved checkpoint, plus the dash at W 30 / 28 / 26.

**m27 gates** (paired with m26 @6000):
- time to 20 m better, and the 5 → 6 m/s split better;
- first leg lift earlier;
- peak and 100 m at W 33-35 no worse than @6000 within seed noise;
- stride kept down to W 26;
- launch dip ≤ 3-4°, no nose-up or tuck;
- wheel gap ≥ @6000's;
- no new self-contacts on the battery;
- motor rule reported.

## 7. After m27 (in order, each after the team lead's go)

1. **Motor-rule compliance.** A governor for wheel torque duty and knee / thigh, in the teacher or as a training
   cost, so that every joint spends < 35 % of the dash at ≥ 95 % of its limit. Wheel time above 35 rad/s minimised.
2. **The 5 → 6 m/s stride limit** (rear knee out of speed on the measured curve): a stride change, not a launch
   change.
3. The agreed literature steps 2-5 in `Desktop/Obj5_Gait_Plan/`.
