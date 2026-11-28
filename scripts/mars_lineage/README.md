# Mars-side scripts of the e6 -> p1 -> p2 lineage (27 - 29 Nov 2026)

Copies of the scripts in `D:\inter iit\collab\tools` that produced and checked the final policy p2 @2160. They were run
against the Mars working tree (`~/claude_stab`), whose task file is newer than `phase4_arm21s_env_cfg.py` in this
branch; they are kept here as the record of how the result was made, not as code wired into this branch.

| File | What it is |
|---|---|
| `pwrap.py` | wrapper teacher around a TorchScript policy (offsets, pitch feedback, wheel caps, command map, knee-target limits) |
| `patch_objd2.py`, `patch_objd2_alg.txt` | the Objective D2 task and the `TrackBCPPO` algorithm (teacher labels on a command band, holds elsewhere) as patches to the Mars tree |
| `d5_go.sh`, `d5_launch.sh`, `d5_run_p1.sh`, `d5_run_p2.sh`, `d5_run_p3.sh` | launchers of the distillation runs p1, p2 (kept) and p3 (rejected) |
| `patch_brake.py` | opt-in flipped braking curve for the evaluator's actuator model (`XT_LEG_BRAKE=mirror`) |
| `patch_sub.py`, `s3_sub.py`, `s4_coll.py` | physics-step logger for the evaluator, sprint audit, first-contact forensics |
