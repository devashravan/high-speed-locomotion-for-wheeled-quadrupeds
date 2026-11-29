**Continue s3a.** The launched settings and target routing agree.

1. `pband` records the command band before filtering. The `pm = pm & …` assignment preserves that original mask in `sets`. Only straight, flat, unloaded rows with `cx > 5` receive the ramped B4 target. The other high-band rows hold p2 at weight 1, including turns and rough or loaded rows. Below the band, the original D2 weights still apply. `d2_bc_rows=1.0` means every row has positive weight. `update()` keeps `xt_flat` through both BC and the diagnostic pass. [Algorithm, line 137](tools/patch_objd2_alg.txt#L137) · [Launch settings](tools/slurm_payload.sh)

   About **67% of recorded flat-unloaded rows** and **62% of command-band rows** qualify. This fits a 0.4 dedicated sprint allocation because the metrics count transitions from every qualifying lane. At launch the B4 label equals p2 while the wheel gates are closed. The front trim fades over 5–6 m/s command and 30–36 rad/s mean wheel speed. The rear fold has its own switch at mean wheel speed ≥34 rad/s, `cx ≥ 5.5` and rear thigh speed <−2 rad/s. Wheel spin-up can open those gates early.

2. **x2 signs are correct.** Negative thigh offset adds forward-swing torque and the knee offset opposes its estimated PD torque, including the B4 fold when stacked. [Wrapper, line 223](tools/pwrap.py#L223)

3. `pband_legs` averages teacher-tracking and parent-tracking errors. `rest` uses a command category. Neither isolates obstacle drift. If available, log parent RMSE on `pband & ~xt_flat`. **Above 0.03 action units for two updates** triggers a Mars sentinel screen on paired p2 seeds for 10 cm blocks, 10 cm step and mixed. Stop early if **two previously clean cases gain self-contact and recur at the next checkpoint**. Treat the RMSE threshold as triage. Keep the scheduled screens.

4. **Second run:** double BC weight only on the two rear knees when the B4 fold is active. A legal 6.08–6.12 checkpoint warrants testing whether the student undercopies the 6.154 teacher’s phase-specific correction.
