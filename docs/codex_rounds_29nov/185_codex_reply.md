**GO on s3b.** The launcher passes `XT_D2_LAM=1000` to `XT_Y_BC`. Confirm `jbc_lambda=1000` in the run log. The new shake gate changes the labels too, so the comparison tests both changes together. [Launcher](tools/d5_go.sh#L51) · [Settings](tools/slurm_payload.sh#L20)

**The anti-tuck explanation fails on the main fold rows.** `d_calf` excludes straight commands ≥5.5, precisely where folding starts. `d_tuckx` ends at 5.2. Other PPO terms can still oppose copying. The 0.053 RMSE alone cannot establish either an equilibrium or half-amplitude copying. [Reward masks](tools/patch_objd2.py#L290)

After the ramp, compare checkpoints on fixed observations. On the rear knees, log RMSE in thigh-speed bins <−3, −3…−1 and >−1 rad/s, with the shake gate fully open. Also log the projection of student-minus-parent onto teacher-minus-parent, divided by squared teacher-minus-parent norm. Broad attenuation that shrinks as the BC gradient dominates supports an objective tradeoff. Error concentrated near −2 with good copying farther away supports smoothing. `jbc_grad_cos` is useful context but pools the batch.

**One next change if RMSE stays near 0.05:** replace the fold switch with `clamp((-v_thigh−1)/2, 0, 1)`. Recheck the smoothed wrapper’s gates before distilling.

**Watch launch and the tail seeds.** Adam’s nominal LR stays fixed. Gradient clipping and moment history can change effective steps. Mean-action BC leaves frozen std unchanged and affects the critic indirectly through new rollouts. Stronger off-band holds help, but shared weights and state changes can still move launch timing. Track off-band parent RMSE, launch dip and worst paired delayed gap.
