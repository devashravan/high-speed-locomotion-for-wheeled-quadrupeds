#!/usr/bin/env bash
# Local (29 Nov; the team lead: "Yes, push those too"): the old Phase3 run folders, the rest of runs/ (Mars logs, teammates'
# models, zips) and the 24 Nov videos already exist as three commits on the local branch tg-teacher-wip
# (44c60f7, 4a2146c, 6f53a4c). Cherry-pick them onto own-fast one at a time and push after each (GitHub refuses a
# single push over 2 GB). Stops and aborts cleanly on any conflict. Log: tools/own_fast_old.txt
W="D:/inter iit/own-fast"; LOG="D:/inter iit/collab/tools/own_fast_old.txt"; : > "$LOG"
cd "$W" || exit 1
[ "$(git rev-parse --abbrev-ref HEAD)" = "own-fast" ] || { echo "not on own-fast"; exit 1; }
git fetch origin own-fast >> "$LOG" 2>&1
[ "$(git rev-list --count HEAD..origin/own-fast)" = "0" ] || { echo "origin/own-fast has new commits - stopping"; exit 1; }
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "own-fast has uncommitted tracked changes - stopping"; git status --short | head -5; exit 1; }
for c in 44c60f7 4a2146c 6f53a4c; do
  if git cherry-pick -x $c >> "$LOG" 2>&1; then
    echo "picked $c -> $(git log --oneline -1 | cut -c1-70)" | tee -a "$LOG"
  else
    echo "CONFLICT on $c:" | tee -a "$LOG"; git status --short | grep -v "^A " | head -8 | tee -a "$LOG"
    git cherry-pick --abort >> "$LOG" 2>&1; echo "aborted; own-fast is at $(git rev-parse --short HEAD)"; exit 1
  fi
  [ "$(git diff --name-only --diff-filter=D HEAD~1 HEAD | wc -l)" = "0" ] || { echo "that commit deletes files - stopping before the push"; exit 1; }
  git push origin own-fast >> "$LOG" 2>&1 && echo "pushed $(git rev-parse --short HEAD)" | tee -a "$LOG" || { echo "PUSH FAILED"; tail -5 "$LOG"; exit 1; }
done
{ git log --oneline -4; git status -sb | head -2; echo "tracked files under runs/: $(git ls-files runs | wc -l)   videos: $(git ls-files videos_24nov | wc -l)"; } | tee -a "$LOG"
echo OWN_FAST_OLD_DONE
