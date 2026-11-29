e6 @2000 (28 Nov 2026) - Objective E lead candidate: > 6.0 m/s inside the motor limits. Trained network, no wrapper.
Same 360 -> 16 contract, params = the base's (limit 7.0), kp / kd unchanged. Evaluate model_2000_jit.pt.
How it was made: the base d2g @1528 distilled toward itself with (1) a wheel-request bound on the hold targets and the
student's wheel actions (rows commanded forward >= 2 m/s) and (2) small leg trims at sprint commands taught ONLY on
flat tiles with an unloaded robot (rear thigh +0.08, rear knee -0.10, front thigh +0.02, front knee -0.02 rad); on
rough ground and under payload the target is the unshifted base. Lineage 1528 -> e2 -> e3 -> e5 -> e6.

Measured vs the base d2g @1528 (team evaluator, measured leg curve, sensor noise on; dashes 12 seeds per delay):
  peak 0 / 30 ms delay                     6.033 / 6.105 m/s    (base 6.148 / 6.171)
  time the requested torque is >= 95 % of the limit, command 7, worst leg (physics-rate share of time, one seed):
      wheel 6.2 %   knee 30.2 %   thigh 18.8 %   hip 0 %         (base 100 / 28.2 / 14.3 / 0 %)   rule: <= 35 %
      >= 98.5 %: wheel 3.6 %, knee 29.7 %, thigh 17.2 %           (base 100 / 27.5 / 8.0 %)   NOT near "never"
  wheel speed maximum                      38.4 rad/s           (base 40.8)                  rule: <= 40
  flat wheel gap, dash, 0 / 30 ms          263.8 / 204.8 mm     (base 262.0 / 187.1)
  falls / self-contacts in 24 dashes       0 / 0
  battery /93, noise seeds 0 / 1 / 2       86 / 87 / 83         (base 87 / 85 / 85)
      obstacles /18                        17 / 18 / 14         (base 18 / 16 / 16); pushes 23 / 23 / 23; payload (PS) 7 / 7
      self-contact cases /18               1 / 0 / 3            (base 0 / 1 / 1)
  obstacle wheel gap over 54 noisy runs    min 176.6 mm, 2 below 180   (base 169.1, 2 below 180)
  fresh noise seeds 3 / 4 / 5              85 / 86 / 84         (base 87 / 86 / 85)
  six seeds together                       mean 85.2, obstacles 97 of 108, self-contact cases 10 of 108
                                           (base mean 85.8, obstacles 101 of 108, self-contact cases 3)
  speed at commands 3 / 3.5 / 4 / 4.5 / 5  2.86 / 3.03 / 3.44 / 4.20 / 4.90   (base 2.93 / 3.13 / 3.35 / 4.02 / 4.85)
  yaw reached at 1 / 2 / 4 m/s, yaw 0.5    87 / 67 / 88 %       (base 86 / 64 / 68 %)
Weaker than the base (not explained by noise):
  obstacles: about 4 fewer passes in 108 and more self-contacts, almost all on the mixed course
  yaw in a sprint turn, command 6 / 7 with yaw 0.5:   0.26 / 0.19 rad/s   (base 0.32 / 0.27)
  dash tracks front / rear                 344 / 326 mm         (base 335 / 333): rear track 7 mm narrower
  same-side fore-aft spacing median / p5   362 / 273 mm         (base 362 / 282)
  payload beyond the PS: falls with 20 kg forward and every 25 kg placement (base: 25 kg forward, sometimes 25 kg sideways)
  thigh torque RMS 27.6 N m at command 7 (base 25.3): about 19 % more copper heat, no continuous rating to check against
  one battery seed at 83 with 3 self-contact cases; a later checkpoint of the same run (2049) had a 30 ms flat gap of
  181.0 mm and one self-contact - only checkpoint 2000 is offered
Everything listed for d2g @1528 in LEFT_FOR_LATER.md still applies (yaw D.6 parked, payload C parked, ...).

VERIFICATION OF THIS PACKAGE (28 Nov, after the team lead chose it as the working base; weights frozen; fallback = d2g_1528_c70.zip)
A. The team lead's eval (evalhs/run_hs.sh, legs on the dyno curve, wheels on the deploy line), ONE run per case, no noise,
   no delay. Share of time with requested torque >= 95 % of the limit, wheel / knee / thigh, worst leg; wheel speed max:
     flat steady, command 7          6.2 / 30.2 / 18.8 %   38.4 rad/s     (base 100 / 28.2 / 14.3 %, 40.8)
     flat steady, command 6          7.6 / 22.5 / 13.2 %   38.0           (base 100 / 11.2 / 1.5 %, 40.9)
     flat launch (first 2.5 s), 7    7.2 /  9.2 /  0.0 %   38.3           (base 87.3 / 6.3 / 0 %, 40.3)
     10 kg steady, command 7        10.6 / 19.6 / 11.1 %   39.2, mean speed 5.41   (base 100 / 21.9 / 10.5 %, 42.3, 5.76)
     10 kg launch, command 7        12.7 /  1.9 /  0.0 %   37.9           (base 82.6 / 2.4 / 0 %, 40.5)
     uneven 6 cm at 2 / 3 / 4 and 10 kg on uneven at 2 / 3: 0 % on every motor, wheel max 38.7
     stairs 8 cm at 1 / 2: BOTH policies stop on the stairs (0.00 m/s in the steady window), no fall
B. Team battery (114 runs, measured leg curve, sensor noise on, noise seeds 0 / 1 / 2) with limit logging at the physics
   rate added to the evaluator (tools/patch_duty.py; logging only: the scores 86 / 87 / 83 and the base's 87 / 85 / 85
   are identical to the runs without it). Share of the WHOLE run (start and stop included), seed 0 (seeds agree to ~0.5):
                                  e6: wheel / knee / thigh   wheel time > 40 rad/s      base: wheel / knee / thigh   > 40 rad/s
     flat dash, no delay            6.7 / 26.5 / 14.1 %        0.00 %  (max 39.7)       92.7 / 23.6 /  9.9 %       22.5 %
     delay 10 ms                   10.9 / 28.5 / 25.7 %        1.1 %                    92.4 / 23.7 / 18.0 %       27.8 %
     delay 20 ms                   12.1 / 34.7 / 38.5 %        2.7 %                    92.3 / 25.3 / 25.7 %       37.0 %
     delay 30 ms                   14.3 / 36.3 / 43.5 %        8.7 %  (max 42.8)        88.3 / 24.6 / 33.0 %       41.3 %
     kp x 1.2                       8.0 / 36.8 / 35.3 %        2.0 %                    92.6 / 31.4 / 20.8 %       24.3 %
     10 kg centred                 10.8 / 16.5 /  8.1 %        0.02 %                   92.5 / 17.7 /  7.9 %       22.3 %
     10 kg 7 cm forward            11.7 / 20.3 /  2.1 %       12.7 %  (max 47.7)        92.0 / 22.4 /  1.4 %       26.4 %
     three pushes at max speed      5.8 / 22.2 /  8.1 %        0.26 %                   93.0 / 18.6 /  3.2 %       22.6 %
     mixed obstacle course         10.3 / 15.7 /  3.5 %        1.2 %                    91.0 / 12.7 /  2.2 %       12.1 %
   Rule "<= 35 % of the run at >= 95 %": e6 breaks it in 3 of the 93 scored runs on every seed, always the same three:
     delay 20 ms (thigh), delay 30 ms (thigh and knee), kp x 1.2 (knee and thigh). The base breaks it in 82-85 of 93
     (wheels), but its LEGS stay inside in those three runs.
   Rule "wheels <= 40 rad/s": holds in the plain dash; 53-54 of 93 runs have some time above 40 (median 0.7-0.9 % of the
     run); more than a moment with 10 kg forward (12.7 %), delay 30 ms (8.7 %), stacked cases (6-7 %). Base: 87 of 93
     runs, median 19 %.
   ">= 98.5 % very rarely": NOT met (worst run knee 36 %, thigh 41 %; longest bursts wheel 0.4 s, knee 0.18 s, thigh 0.24 s).
C. Cost of transport (mechanical: sum |torque x speed| / (m g distance)), paired on runs both policies passed, 94-98
   runs per seed: e6 / base = 0.99 overall; flat and uneven dash 1.00-1.01, delay / gain cases 1.03, payload 0.97,
   obstacles 0.97-0.98, command set 0.97-0.98. Flat dash 0.778 vs 0.761.
NOT verified: any real delay / noise of the robot, motor heating (no continuous ratings from xTerra), terrains outside
the battery. Replay on Mars (~/claude_stab): bash evalhs/run_hs.sh <label> <jit> 5.0 6.0 7.0   and
XT_EVAL_DUTY=1 XARGS="--obs-noise 1 --noise-seed 0 --no-timeseries" LAW=measured bash tools/deva_sweep.sh <label> <jit> 14
then tools/duty_table.py, tools/sweep93.py, tools/cot_pair.py. Deploy files = the base's (gains kp 40 / kd 1 legs, wheel
kd 0.5, unchanged). md5 of the deploy files and of the two model files follow.
b3ab10a6977730ff1d321ff582859896 *deploy.yaml
ba5259cda3c160d999e0ffbdb9ebd447 *agent.yaml
90b5578bb12735cd62ea356454a6ceeb *env.yaml
fd6b4a1750784e3a8e006795bc1c64c8 *model_2000_jit.pt
28772824fa47a89626e1e0a3f8b83ce5 *model_2000.pt
