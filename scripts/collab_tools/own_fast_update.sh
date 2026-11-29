#!/usr/bin/env bash
# Local (29 Nov; the team lead's answers: roll back tg-teacher-wip - done - and on own-fast "Docs + final package + code").
# In the worktree D:\inter iit\own-fast (branch own-fast, tracks origin/own-fast):
#   - append the 27-29 Nov section to CHANGES.md (once)
#   - plans/: teacher_student_approaches.md, speed_gain_plan.md, braking_tracking_fix_plan.md
#   - runs/all_obj/ and runs/all_obj.zip = p2 @2160 as trained
#   - scripts/mars_lineage/: the Mars patch / launch / wrapper / audit scripts of the lineage, with a README
#   - the uncommitted training code already in own-fast (relabel_bc.py, __init__.py, joint_bc.py, phase4_arm21s / 21y)
# One commit, pushed to origin/own-fast. No old runs. Log: tools/own_fast_update.txt
T="D:/inter iit/collab/tools"; A="D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds"; W="D:/inter iit/own-fast"
LOG="$T/own_fast_update.txt"; : > "$LOG"
cd "$W" || exit 1
[ "$(git rev-parse --abbrev-ref HEAD)" = "own-fast" ] || { echo "not on own-fast"; exit 1; }
git fetch origin own-fast >> "$LOG" 2>&1
[ "$(git rev-list --count HEAD..origin/own-fast)" = "0" ] || { echo "origin/own-fast has new commits - stopping"; exit 1; }
grep -q "^## 27 - 29 Nov" CHANGES.md || cat "$T/changes_27_29nov.md" >> CHANGES.md
mkdir -p plans runs scripts/mars_lineage
cp "$A/plans/teacher_student_approaches.md" "$A/plans/speed_gain_plan.md" "$A/plans/braking_tracking_fix_plan.md" plans/
rm -rf runs/all_obj; cp -r "$A/runs/all_obj" runs/all_obj; cp "$A/runs/all_obj.zip" runs/all_obj.zip
for f in pwrap.py patch_objd2.py patch_objd2_alg.txt d5_go.sh d5_launch.sh d5_run_p1.sh d5_run_p2.sh d5_run_p3.sh patch_brake.py patch_sub.py s3_sub.py s4_coll.py; do
  [ -f "$T/$f" ] && cp "$T/$f" scripts/mars_lineage/ || echo "note: $f not found" | tee -a "$LOG"
done
cat > scripts/mars_lineage/README.md <<'EOF'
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
EOF
git add --ignore-removal CHANGES.md plans runs/all_obj runs/all_obj.zip scripts/mars_lineage \
  xterra_loco/mjlab/rl/relabel_bc.py xterra_loco/mjlab/rl/joint_bc.py \
  xterra_loco/mjlab/tasks/velocity/config/dhav1w/__init__.py \
  xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase4_arm21s_env_cfg.py \
  xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase4_arm21y_env_cfg.py >> "$LOG" 2>&1
[ "$(git diff --cached --name-only --diff-filter=D | wc -l)" = "0" ] || { echo "deletions got staged - stopping"; exit 1; }
git diff --cached --stat | tail -30 | tee -a "$LOG"
git commit -q -m "phase4: 26-29 Nov record, final package all_obj (p2 2160), plans, lineage scripts, Arm21 task code" \
  -m "CHANGES.md: the 26 Nov section and a new 27-29 Nov section (lineage to p2 @2160, wrapper teacher + distillation, command tracking attempts, flipped braking curve finding, sprint physics, known issues). plans/: teacher-student approaches, speed gain plan (parked), braking + tracking fix plan. runs/all_obj (+ zip): p2 @2160 as trained, params, README. scripts/mars_lineage/: the Mars patch, launch, wrapper and audit scripts of the lineage. Code: phase4_arm21s / arm21y task files, rl/joint_bc.py, rl/relabel_bc.py and the task registry as they stood on 26 Nov (the 27-28 Nov tasks exist as patches in scripts/mars_lineage)." \
  -m "Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>" >> "$LOG" 2>&1 || { echo "COMMIT FAILED"; tail -5 "$LOG"; exit 1; }
git push origin own-fast >> "$LOG" 2>&1 || { echo "PUSH FAILED"; tail -5 "$LOG"; exit 1; }
{ git log --oneline -3; git status -sb | head -6; } | tee -a "$LOG"
echo OWN_FAST_DONE
