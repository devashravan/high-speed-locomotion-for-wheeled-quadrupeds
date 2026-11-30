# Plan 26 (Claude): use the legs on slopes. Facts: 25_slope_legs_facts.md

## Idea
The legs are held by two things on moving slope rows: BC to an anchor that never used them (x 0.25) and pose terms
that apply on every row. Free them only on moving slope rows, keep wheels on the ground, give no reward for leg work
itself (progress and the overspeed penalty stay the only incentives), and test which release matters with arms from
one checkpoint. Expected gain: stability and descent control first; climb speed modest (traction stays mu N, the
wheels have torque headroom, so a faster climb must be attributed with power / slip logs).

## Code (new files only; parents untouched)
1. config phase4_r8l_env_cfg.py on r8_env_cfg, task ...-Phase4-R8L, launcher scripts/rl_ownfast/r8l_train.sh
   (same as r8s_train.sh plus the new env vars).
   - XT_R8L_POSE (default 1.0): on moving slope envs (r6b._mask & cmd > 0.3) multiply joint_pos_penalty,
     a20g_fore_aft, d_calf, d_tuckx by it (wrapper around each term's func, everything else unchanged).
   - XT_R6B_BC already sets BC on moving slope rows.
2. Training logs (r2_stats, slope rows only): leg net / positive power per env-step, wheel slip per contacting wheel
   (rim speed vs wheel-centre velocity along the tangent of the contact), qualifying climb steps per episode, cap
   quantiles (25 / 50 / 75 / max), mean command on climb steps, falls by slope direction.
3. analysis/slopelegs.py (gate post-process): climb / descent split by signed travel along the local ramp (ramp x
   ranges from the track builder), per segment speed, pitch minus grade, leg net / positive power, wheel power,
   slip per contacting wheel, descent overspeed vs command.
4. Tests: config builds, wrapper scales only moving slope envs, slip / power functions on a synthetic batch.

## Runs (from r7t2 @70; switch to r8s @89 only if its full gate is not worse)
| arm | XT_R6B_BC | XT_R8L_POSE | GPU |
|---|---|---|---|
| A control | 0.25 | 1.0 | existing r8s (re-gated with the new analysis) |
| B BC only | 0.10 | 1.0 | 0 |
| C BC + pose | 0.10 | 0.2 | 3 |
| C2 seed 2 | 0.10 | 0.2 | after B / C (or GPU 2 if it stays < 30 % load) |
90 updates each, gates at 30 / 50 / 70 / 89 (early slope screen at 20 / 30 as r8s).

## Pass (vs A, at the same update)
- 25 deg climb at cmd 3 / 4 above A by more than max(0.15 m/s, 2 x |C - C2|); 20 deg not worse.
- Attribution: leg net power on the climb > 0 or slip lower than A; otherwise the gain is wheel control, say so.
- Slope training falls and gate slope completion not worse than A; 30 deg 10 kg case completes or is no worse.
- Descent: mean speed at cmd 1 / 2 on 25 deg no higher than A (overspeed explicitly gated); at cmd 3 / 4 closer to cmd.
- Flat gate: dash, mid rms, launch, pushes, lateral, stand within the r7t2 @70 noise; obstacles / payload multi-seed.

## Then
- If C passes: stage 2 from C @best with BC 0 on moving slope rows (same pass rules).
- If only B passes: pose terms were not the limit; continue with BC lowering only.
- If neither: the legs are not what limits climb speed in this setup; stop chasing climb speed and target falls /
  descent control (e.g. overspeed at low commands) with the same release.
