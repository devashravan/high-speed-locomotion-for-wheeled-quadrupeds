# Round 243 — launch / acceleration of m26 (objective 5), 4 Dec ~04:30

Team lead, verbatim: "this m26 takes TOOOOOOOOOOO much time to accelerate and take up its running stride. fix this
acceleration. it needs to switch to its striding gait it should know that if the command is 7 i have to stride ASAP".

Rules: write only in D:\inter iit\collab (your reply: 243_codex_reply.md). No git, no ssh, no source edits. Facts only:
when you state a number, say which file it comes from. Disagree with me where the data say so.

## Facts so far (mine, laptop, measured-curve evaluator, wheel limit W 34, 0 ms, command step 0 -> 7 m/s, 3 seeds)

Tool: `collab/obj5/launch.py` (times measured from the command step; the evaluator stands ~1.1 s first).
Logs: `collab/obj5/rt_runs/{g1,m26}/subon_w34_l0_s{0,1,2}/` = `sub.npz` (physics-step: t, base_v, q, dq, tau, tau_lo,
tau_hi, F, nc (contacts per wheel), axle_v, wheel_w, base_R ...) + `**/timeseries.npz` (50 Hz: vx, pitch, cmd_vx,
net_in = 360 policy input, actions, tau ...). Also `rt_runs/{g1,m26}/subon_w34_l20_s*` (20 ms delay).

| arm / seed | 2 m/s | 3 m/s | 4 m/s | 5 m/s | 6 m/s | first wheel lift | all 4 lifted | 10 m | 20 m | pitch min / max first 3 s (deg) | g1 gate > 0.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| g1 s0 | 0.60 | 1.24 | 1.94 | 2.80 | 4.54 | 0.98 | 1.10 | 3.06 | 4.80 | -1.75 / 4.45 | 0.74 |
| g1 s1 | 0.60 | 1.36 | 2.04 | 2.90 | 4.52 | 1.16 | 1.28 | 3.12 | 4.88 | -1.94 / 4.92 | 0.76 |
| g1 s2 | 0.60 | 1.38 | 2.08 | 2.94 | 4.44 | 1.10 | 1.30 | 3.14 | 4.88 | -2.07 / 5.33 | 0.80 |
| m26 s0 | 0.60 | 1.30 | 1.98 | 2.96 | 4.46 | 1.00 | 1.11 | 3.10 | 4.86 | -1.71 / 3.57 | - |
| m26 s1 | 0.62 | 1.44 | 2.26 | 3.16 | 4.66 | 1.17 | 1.30 | 3.20 | 4.98 | -1.82 / 3.54 | - |
| m26 s2 | 0.60 | 1.44 | 2.20 | 3.06 | 4.58 | 1.20 | 1.34 | 3.20 | 4.96 | -1.61 / 3.75 | - |

m26 s0 trace: wheels reach ~30 rad/s by 0.7 s (2.2 m/s), plateau 2.2-2.7 m/s until ~1.0 s, first lift 1.0 s, then
3 -> 6 m/s takes 1.3 -> 4.5 s (about 0.95 m/s^2), 6.0 -> 6.35 m/s takes another 2.5 s. 0 -> 2 m/s on wheels is 0.6 s.
So the time splits into (a) ~0.4-0.5 s of rolling at the wheel plateau before the stride starts and (b) a slow stride
acceleration 3 -> 6 m/s (~3.2 s). (b) is the bigger part. m26 copies g1 almost exactly here.

Why (a): teacher g1 = `collab/obj5/gsat.py` (m22 + stateless wrapper, g1 = w_eng 37, r0 0.6, d0 2.0, a0 5, q0 0.20, cap
0.95). The gate s_sat needs rho >= 0.6 (wheel torque request near the DC limit), a speed deficit >= 2 m/s AND the wheels to
have stopped gaining speed (acc < 5-15 rad/s^2), so it fires only after the wheels plateau. m22 itself starts its stride
when the wheel speed it sees reaches ~33-35 rad/s (old wheel 40).

Context:
- xTerra measured peak inside ~5 s (memory note xterra-list-teacher-t2), so launch time directly hits their score.
- Dash at W 35/34/33 (12 seeds): m26 peak 6.54/6.45/6.38, 100 m 17.33/17.55/17.81 s, t20m 4.74/4.83/4.93
  (`collab/obj5/zero5_m26f.json`). g1 t20m 4.71/4.76/4.82.
- New today: m26 falls to wheels-only rolling below W 30 (peak 3.20 at W 29), g1 stays smooth to W 26 (5.77)
  (`zero5_m26lo.json`, `zero5_g1lo.json`). Next training run will spread W down to ~26.
- Training env cfg: `collab/m18s/phase4_arm21s_env_cfg_m26.py` (mjlab on Mars, TrackBCPPO lambda 1000, teacher g1 on flat
  straight rows and climbing rows, turn teacher f112). The m26 run's agent/env yaml: `high-speed-locomotion-for-wheeled-
  quadrupeds/runs/m26_6050/params/`.
- Running now on the laptop: same launch logs for m22 alone (`rt_runs/id/`, W 40 and 34) and m14 (`rt_runs/m14/`,
  our 1 Dec submission) for reference; I'll send them when done.

Team rules that bind any fix: no kp/kd/actuator changes in deploy.yaml; launch nose dip <= 3-4 deg, no nose-up, no leg tuck;
wheel gap never narrower than the parent's (flat and obstacles); every joint >= 95 % of its torque limit for < 35 % of the
whole dash, wheel speed above 35 rad/s as rare as possible; no speed loss budgeted at W 33-35; no hardware.

## What I want from you
1. From the logs: where exactly is the 3 -> 6 m/s time lost? Candidates: stride frequency / amplitude ramp of the parent,
   leg torque at the measured curve (zero torque at 24.3 rad/s), rear-wheel braking at touchdown (step 1 found +1.1 m/s
   contact-point speed at 20 ms), traction / normal load, pitch. Give numbers per phase if you can.
2. Teacher-level fixes I can screen on the laptop now (stateless TorchScript wrapper around m22 / g1): e.g. a command
   gate that fires the stride at the command step when the command is high (s = 1 if cmd >= ~5 and the speed deficit is
   large, without waiting for the wheel plateau), shown-command or shown-speed tricks to make m22 accelerate harder in
   stride. For each: expected gain, posture / self-contact risk, what to measure.
3. Training-level: how to make the student itself learn "high command -> stride at once, accelerate hard" beyond copying
   a better teacher: how often do m26's training episodes start from standstill with a high command (read the command /
   reset config), and would a launch-time reward or a BC weight on the first ~2 s help or hurt.
4. A ranked plan (cheapest, most likely first) with gates. Keep it to what the data support.
