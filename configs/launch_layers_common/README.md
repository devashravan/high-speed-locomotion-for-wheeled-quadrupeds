# Launch layers of the copy stages (36-53), as they were on the training machine

Records, not needed to re-run: `train/stages/53_m14.env` already holds the full environment these layers produced for m14
(captured by running these exact scripts with the final python call replaced by a recorder; the settings line it
wrote is identical to the one the real m14 run wrote).
- `slurm_payload.sh`: run-level defaults, reads `RUN_ENV` (the per-run overrides, e.g. teacher, start checkpoint,
  command-row shares);
- `d5_go.sh`: applies the code patches (already part of the source in this repository), writes the run's settings
  line, calls `b1_run.sh`;
- `b1_run.sh`: fixed exports, then `scripts/mjlab/train.py`.
`<train_root>` stands for the training folder.
