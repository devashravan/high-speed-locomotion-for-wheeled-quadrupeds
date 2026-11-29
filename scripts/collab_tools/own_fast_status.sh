#!/usr/bin/env bash
# Local, read-only: state of the own-fast worktree (nothing is changed).
cd "/d/inter iit/own-fast" || exit 1
echo "branch: $(git rev-parse --abbrev-ref HEAD)   head: $(git log -1 --format='%h %s' | cut -c1-90)"
git fetch -q origin own-fast 2>/dev/null
echo "ahead of origin/own-fast: $(git rev-list --count origin/own-fast..HEAD)   behind: $(git rev-list --count HEAD..origin/own-fast)"
echo "modified tracked files: $(git status --porcelain | grep -c '^ M\|^M ')   deleted: $(git status --porcelain | grep -c '^ D\|^D ')   untracked: $(git status --porcelain | grep -c '^??')"
echo "--- untracked (first 12):"; git status --porcelain | grep '^??' | head -12
echo "--- modified by folder:"; git status --porcelain | grep '^ M' | awk '{print $2}' | awk -F/ '{print $1"/"$2}' | sort | uniq -c | sort -rn | head -12
