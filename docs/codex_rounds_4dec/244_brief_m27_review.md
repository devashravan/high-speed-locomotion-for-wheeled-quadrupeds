# Round 244 — review the m27 patch before launch (objective 5, launch fix), 4 Dec ~05:10

Team lead (after your round 243 and my launch screen): "Yes, set up m27". He wants the launch fixed: "if the command is
7 i have to stride ASAP". You write only `D:\inter iit\collab\244_codex_reply.md`. No git, no ssh, no source edits.
Be fast: a focused code review, not a new plan. Facts only, cite file:line.

## What m27 is (my choice, from your 243 ranking, point 3 "make launch samples deliberate, then let PPO improve them")
Base m26 @6000 (best m26 checkpoint: 5 failures of 468 on the battery, all 10 cm blocks; 100 m 17.27 / 17.51 / 17.80 s
at W 35 / 34 / 33). Resume, parent and anchor all @6000. Teachers unchanged (g1 on flat / climbing straight rows, f112 on
turns), lambda 1000.

Files (all in `collab/obj5/`):
- `patch_m27.py` — the patch (docstring = the design). Applied on the m26 sources `collab/m18s/phase4_arm21s_env_cfg_m26.py`
  and `collab/m18s/joint_bc_m26.py` (md5-identical to what runs on Mars). Patched result: `collab/obj5/m27src/`.
- `m27_setup.sh` — the stage env (m26.env with checkpoints -> m26 @6000, XT_W5_OUT emptied, plus the m27 switches).
  The m26 stage env is `collab/obj5/m26.env.txt`.

Switches:
- `XT_M27_L="0.5,0.5,1.5,5.5,7.5,2.0"`: at a fresh episode (command_counter == 0 inside `_resample_command`, since
  `CommandTerm.reset` zeroes it before `_resample`), 50 % of plain rows on the flat tile with no payload stand at zero
  command 0.5-1.5 s, then a straight step to U(5.5, 7.5) m/s, vy = wz = 0 (overwritten after `super()._update_command()`).
  Launch window = first 2.0 s after the step.
- Launch-window terms: `m27_prog` +1.0 x clip(vx_body / vx_cmd, 0, 1); `m27_pitch` -1.0 x clip((|pitch| - 3) / 2, 0, 3)^2;
  `m27_height` -0.5 x clip((0.40 - h) / 0.05, 0, 2)^2. Existing terms stay (d_track 1.0, contact termination, tuck, gap ...).
- `XT_M27_LBCW=0`: rows recorded in the launch window get copy weight 0 (recorded like `b4_jit_mask`: extras published by
  an always-False termination, pending-row logic copied from the b4 recorder).
- `XT_W7_MIX="0.25,26.0,33.0,0.10,37.5"`: 25 % of resets W ~ U(26, 33), 10 % W = 37.5, rest 33-35 (the schedule).

## Please check
1. Correctness: the fresh-reset detection; the command override order (does anything after my block, or the base
   `XTerraVelocityCommand._update_command`, the heading / line-hold logic, `twist_target`, the stand logic of Arm20a,
   rewrite these rows' command?); `self.flat_col` vs `current_tiles()` columns; `time_left`; the recorder offset (is the
   mask aligned with the stored observation the same way `b4_jit_mask` is?); W7 cohort applied after the schedule.
2. Will the launch-window rows actually be free of BC (any other weight path that adds them back, e.g. the wheel-bound
   hinge `_e_wheel_bounds` that acts on every row, the sprint hip hold)? Is weight 0 too abrupt (the BC loss divides by
   rows with w > 0)?
3. Sample count: rough share of transitions in the launch window per update with 4096 envs, 20 s episodes (my estimate
   ~1 %). Too few for PPO at LR 2e-5 in 400 updates? If so, what to change (lane share, window, episode length for the
   lane)?
4. Reward balance: is +1.0 progress vs d_track 1.0 / s_progress 0.5 / the pitch and height costs sensible, or will PPO
   buy launch speed with a lurch / nose dip / tuck? Anything that should gate the progress term (e.g. only while
   pitch is inside the band)?
5. Anything that makes this run unsafe to launch as is. Say "launch" or "change X first".
