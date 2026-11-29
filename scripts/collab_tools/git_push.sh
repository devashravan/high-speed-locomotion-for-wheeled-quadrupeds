#!/usr/bin/env bash
# Local (29 Nov; the team lead: "update my git repo and make an updated changes.md", then "push to git everything").
# Branch tg-teacher-wip -> origin (new remote branch, no upstream yet). About 2.1 GB of untracked files; GitHub refuses
# one push over 2 GB, so: four commits, pushed one by one. Tracked files that are deleted in the working tree (37 old
# run files) are NOT staged: they stay in the repo. Log: tools/git_push.txt
cd "D:/inter iit/collab/tools"
bash fetch_track.sh > fetch_track.txt 2>&1 || { echo "package refresh failed"; tail -3 fetch_track.txt; exit 1; }
cd "D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds"
LOG="D:/inter iit/collab/tools/git_push.txt"; : > "$LOG"
T="Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>"
commit() { git commit -q -m "$1" -m "$2" -m "$T" >> "$LOG" 2>&1 && git log --oneline -1 | tee -a "$LOG"; }
push() { git push -u origin tg-teacher-wip >> "$LOG" 2>&1 && echo "pushed: $(git log --oneline -1 | cut -c1-60)" | tee -a "$LOG" || { echo "PUSH FAILED"; tail -5 "$LOG"; exit 1; }; }

git add CHANGES.md plans scripts/eval_ys3.ps1 scripts/knee_check.py runs/p2_2160_c70 runs/p2_2160_track_c70 runs/p1_2080_c70 runs/e6_2000_c70 runs/p3_2319_c70 runs/torque_study_p2_braking
commit "docs(changes): Phase4 record to 29 Nov; p2 2160 lineage packages; command-correction submission candidate" \
"CHANGES.md: new part 'Phase4 and the current policy' (timeline, wrapper teacher + distillation method, lineage e6 2000 -> p1 2080 -> p2 2160, command tracking, flipped braking curve finding, sprint physics, packages, known issues). plans/: teacher-student approaches, speed gain plan (parked), braking + tracking fix plan agreed with GPT. runs/: p2_2160_c70 (current policy), p2_2160_track_c70 (p2 with the command correction inside the policy file), parents p1_2080_c70 and e6_2000_c70, rejected p3_2319_c70, torque-speed plots under plateau and flipped braking." || exit 1
push

git add runs/p3_s5j_full runs/p3_s5i_full runs/p3_s5g runs/p3_s5c runs/p3_s5d runs/p3_s5f runs/p3_s5i runs/soups
commit "runs: Phase3 course / turn / sprint checkpoints and soups (Nov 7-9)" "Run folders referenced by CHANGES.md (Sprint, Sprint2, Course runs 1-2, Turn run 3, checkpoint soups)." || exit 1
push

git add runs
commit "runs: Phase4 packages, Mars result logs, teammates' reference models, zips" "Everything else under runs/: track and stability runs, ys3 / w3 / d2 / e2 / b1d packages and their zips, ensembles and blends, mars_results logs, reference models of teammates (rith_robust3, arpit_8800, umang_a10)." || exit 1
push

git ls-files --others --exclude-standard -z | xargs -0 git add
commit "videos and remaining untracked files (24 Nov videos)" "videos_24nov/ and anything else that was untracked." || exit 1
push
{ echo "--- final state"; git status --short | grep -v "^ D" | head -5; echo "deleted-but-kept tracked files: $(git ls-files -d | wc -l)"; git log --oneline -5; git rev-parse --abbrev-ref @{u}; } | tee -a "$LOG"
echo GIT_PUSH_DONE
