#!/usr/bin/env bash
# Local (29 Nov; the team lead: "Yes, push it"): commit the final package runs/all_obj (+ zip) = p2 @2160 as trained, and the
# CHANGES.md correction (command correction dropped), then push tg-teacher-wip. Deleted-but-tracked files stay.
cd "D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds"
LOG="D:/inter iit/collab/tools/git_push.txt"
git add --ignore-removal CHANGES.md runs/all_obj runs/all_obj.zip 2>> "$LOG"
[ "$(git diff --cached --name-only --diff-filter=D | wc -l)" = "0" ] || { echo "deletions got staged - stopping"; exit 1; }
git diff --cached --stat | tail -12
git commit -q -m "final package all_obj: p2 2160 as trained; command correction dropped" \
  -m "runs/all_obj/ and runs/all_obj.zip: model_2160_jit.pt (policy to deploy), model_2160.pt, params/, README with measured numbers and known issues (mid-range tracking, flipped braking curve, speed ceiling). CHANGES.md: the command-correction table was built and tested but is not shipped (a hand-made table in front of the network; the rules do not say it is acceptable); packages table and known issues updated. runs/p2_2160_track_c70 stays for reference." \
  -m "Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>" >> "$LOG" 2>&1 || { echo "COMMIT FAILED"; tail -5 "$LOG"; exit 1; }
git push origin tg-teacher-wip >> "$LOG" 2>&1 || { echo "PUSH FAILED"; tail -5 "$LOG"; exit 1; }
git log --oneline -2
git status -sb | head -1
echo "untracked left: $(git ls-files --others --exclude-standard | wc -l)   deleted-but-kept: $(git ls-files -d | wc -l)"
echo GIT_PUSH3_DONE
