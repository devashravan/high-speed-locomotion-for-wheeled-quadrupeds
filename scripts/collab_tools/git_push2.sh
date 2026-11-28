#!/usr/bin/env bash
# Local (29 Nov): resume of git_push.sh after commit 1 (d54472e, pushed). I stopped the first script because a bare
# "git add runs" would also have staged the 37 deleted-but-tracked old run files; here every add uses
# --ignore-removal, so those files stay in the repo. Three more commits, each pushed on its own. Log: tools/git_push.txt
cd "D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds"
LOG="D:/inter iit/collab/tools/git_push.txt"
[ -f .git/index.lock ] && { sleep 5; rm -f .git/index.lock; echo "removed a stale index.lock" | tee -a "$LOG"; }
T="Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>"
commit() { git commit -q -m "$1" -m "$2" -m "$T" >> "$LOG" 2>&1 && git log --oneline -1 | tee -a "$LOG"; }
push() { git push -u origin tg-teacher-wip >> "$LOG" 2>&1 && echo "pushed: $(git log --oneline -1 | cut -c1-60)" | tee -a "$LOG" || { echo "PUSH FAILED"; tail -5 "$LOG"; exit 1; }; }
echo "staged deletions before starting: $(git diff --cached --name-only --diff-filter=D | wc -l)" | tee -a "$LOG"

git add --ignore-removal runs/p3_s5j_full runs/p3_s5i_full runs/p3_s5g runs/p3_s5c runs/p3_s5d runs/p3_s5f runs/p3_s5i runs/soups 2>> "$LOG"
commit "runs: Phase3 course / turn / sprint checkpoints and soups (Nov 7-9)" "Run folders referenced by CHANGES.md (Sprint, Sprint2, Course runs 1-2, Turn run 3, checkpoint soups)." || exit 1
push

git add --ignore-removal runs 2>> "$LOG"
[ "$(git diff --cached --name-only --diff-filter=D | wc -l)" = "0" ] || { echo "deletions got staged - stopping"; exit 1; }
commit "runs: Phase4 packages, Mars result logs, teammates' reference models, zips" "Everything else under runs/: track and stability runs, ys3 / w3 / d2 / e2 / b1d packages and their zips, ensembles and blends, mars_results logs, reference models of teammates (rith_robust3, arpit_8800, umang_a10)." || exit 1
push

git ls-files --others --exclude-standard -z | xargs -0 git add --ignore-removal 2>> "$LOG"
commit "videos and remaining untracked files (24 Nov videos)" "videos_24nov/ and anything else that was untracked." || exit 1
push
{ echo "--- final state"; echo "untracked left: $(git ls-files --others --exclude-standard | wc -l)"; echo "deleted-but-kept tracked files: $(git ls-files -d | wc -l)"; git log --oneline -5; git rev-parse --abbrev-ref @{u}; git status -sb | head -1; } | tee -a "$LOG"
echo GIT_PUSH_DONE
