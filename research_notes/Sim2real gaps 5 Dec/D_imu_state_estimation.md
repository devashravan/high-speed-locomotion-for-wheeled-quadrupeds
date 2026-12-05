# D. IMU / attitude-filter realism for blind locomotion (filter latency, bias, mounting tilt)

Notes 5 Dec 2026. Already in `qdd_sim2real_literature.md` Sec. 4: BP2 10 Hz proprio / 3 Hz state low-pass; Asimov IMU
misalignment + shocks, IMU delays {0,20} / {0,20,40} ms per episode; my earlier complementary-filter recipe
(INFERENCE). Not repeated. "INFERENCE" = mine.

## Sources

### Singh & Makhabel 2026, small-biped language-guided locomotion, arXiv 2611.39991 (weak source: small servo biped)
URL: https://arxiv.org/html/2611.39991 (read 0-100k of 122k)
- Table 3 (Sec. 4.3): IMU misalignment +-6 deg, sampled at STARTUP and FIXED for the run; encoder bias +-0.015 rad,
  startup fixed. Actor sees biased obs, critic sees ground truth (asymmetric actor-critic, citing Lee et al. 2020).
- Sec. 9.1: IMU mounting "introduces systematic orientation bias" on hardware.
- Only ablation: removing all 9 DR params together cut reward 22 % (Table 8) - no isolated IMU result.

### Li et al. 2024 Cassie, arXiv 2401.16889 (Sec. VI-E, Table IV)
- Gyro rotation noise modelled as a Gaussian whose MEAN is drawn per episode in [-0.002, 0.002] rad (i.e. a small
  per-episode attitude bias); lin-vel estimation error bias [-0.04, 0.04] m/s. Estimator error grows at high running
  speed (Sec. on 100 m / 400 m).

### Sun et al. RA-L 2021 (UZH RPG), quadrotor under spinning, arXiv 2102.13406 (search snippet only; PDF did not decode)
URL: https://arxiv.org/pdf/2102.13406
- Mechanism: a standard complementary filter assumes the accelerometer measures -g; centripetal / linear acceleration
  (up to 1 g in their case) produces large roll/pitch error; their rotation-corrected filter removes it (snippet).
- INFERENCE for DHAV-Hy: during a 0 -> 6 m/s launch in ~2-5 s the mean forward acceleration is ~1.2-3 m/s^2 and
  stance impacts are far larger; an accelerometer-weighted filter tilts its gravity estimate by
  atan(a_x / g) ~ 7-17 deg for sustained 1.2-3 m/s^2 if the filter trusted the accelerometer fully. With a typical
  complementary weight (accel time constant ~0.5-2 s) the steady pitch bias during a launch is a fraction of that, and
  it appears and decays on the filter time constant. Braking reverses the sign. This is a pitch bias correlated with
  the command, which per-step white noise on projected gravity does not model. Unknown which filter DHAV-Hy uses
  (question 8 in the earlier report).

### Search-snippet-only leads (not opened)
- Quadruped-manipulator with EE IMU, arXiv 2611.22695: even after joint alignment, real vs sim IMU signals differed;
  fixed with a learned residual IMU model (snippet).
- Leishman, Macdonald, Beard (BYU), quadrotor accelerometer model: plain complementary filter attitude RMS 5.66
  (units not visible in snippet); 2-3x improvement when accelerometer modelled properly.
- Foot-mounted IMU humanoid arXiv 2504.00614: orientation filter quaternion -> projected gravity, noise 0.05, critic
  gets noiseless copy.
- Isaac Sim-to-Real quadrupeds arXiv 2607.18135: projected-gravity noise 0.05.
