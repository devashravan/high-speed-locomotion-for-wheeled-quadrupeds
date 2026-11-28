#!/usr/bin/env bash
# Local: READ-ONLY look at the branches after my wrong push to tg-teacher-wip. Nothing is changed. -> tools/git_look.txt
O="D:/inter iit/collab/tools/git_look.txt"
{
  echo "=== repo A: high-speed-locomotion-for-wheeled-quadrupeds"
  cd "D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds"
  echo "worktrees:"; git worktree list
  echo "local branches:"; git branch -vv | cut -c1-150
  echo "remote branches:"; git branch -r | head -30
  echo "was tg-teacher-wip new on the remote? (from my push log):"; grep -a "new branch\|tg-teacher-wip ->" "D:/inter iit/collab/tools/git_push.txt" | head -5
  echo "commits I pushed (tg-teacher-wip not in own-fast):"; git log --oneline origin/own-fast..tg-teacher-wip 2>&1 | head -12
  echo "merge-base with origin/own-fast: $(git merge-base tg-teacher-wip origin/own-fast 2>&1 | cut -c1-12)"
  echo
  echo "=== D:/inter iit/own-fast"
  cd "D:/inter iit/own-fast" || exit 0
  echo "toplevel: $(git rev-parse --show-toplevel)   git dir: $(git rev-parse --git-common-dir)"
  git status -sb | head -25
  echo "remotes:"; git remote -v
  echo "log:"; git log --oneline -6
  echo "ahead/behind upstream: $(git rev-list --left-right --count HEAD...@{u} 2>&1)"
  echo "top level:"; ls | head -40
  echo "CHANGES.md lines: $(wc -l < CHANGES.md 2>/dev/null)   last heading: $(grep -n '^# \|^## ' CHANGES.md 2>/dev/null | tail -1)"
  echo "runs/ entries: $(ls runs 2>/dev/null | wc -l)"; ls runs 2>/dev/null | head -30
  echo "plans/: $(ls plans 2>/dev/null | tr '\n' ' ')"
} > "$O" 2>&1
wc -l "$O"
