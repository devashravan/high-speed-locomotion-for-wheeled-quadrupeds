#!/usr/bin/env bash
# Local (29 Nov; the team lead: "Yes, push it"): commit KNOWN_LIMITATIONS.md on branch own-fast (worktree D:\inter iit\own-fast)
# and push to origin/own-fast. Only that one file.
cd "D:/inter iit/own-fast" || exit 1
[ "$(git rev-parse --abbrev-ref HEAD)" = "own-fast" ] || { echo "not on own-fast"; exit 1; }
git fetch origin own-fast > /dev/null 2>&1
[ "$(git rev-list --count HEAD..origin/own-fast)" = "0" ] || { echo "origin/own-fast has new commits - stopping"; exit 1; }
git add --ignore-removal KNOWN_LIMITATIONS.md
[ "$(git diff --cached --name-only | wc -l)" = "1" ] || { echo "unexpected staged files:"; git diff --cached --name-only | head; exit 1; }
git commit -q -m "docs: known limitations of the final policy p2 2160" \
  -m "KNOWN_LIMITATIONS.md: every known limitation of runs/all_obj (p2 @2160), each tagged as measured on p2, measured on a parent only, or not measured: speed and tracking, flipped braking curve, obstacles, payload, control delay, reverse / sideways / turning, stops, motor limits, the gait, unknowns, and the fixes that were planned and not done." \
  -m "Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>" || { echo "COMMIT FAILED"; exit 1; }
git push origin own-fast 2>&1 | tail -2
git log --oneline -2
git status -sb | head -2
echo PUSH_LIMITS_DONE
