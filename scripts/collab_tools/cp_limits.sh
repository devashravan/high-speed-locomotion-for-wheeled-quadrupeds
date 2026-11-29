#!/usr/bin/env bash
# Local: copy the known-limitations file into the own-fast worktree (the branch where git work lives). No commit.
cp "/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/plans/KNOWN_LIMITATIONS.md" "/d/inter iit/own-fast/KNOWN_LIMITATIONS.md" && echo "copied: $(wc -l < '/d/inter iit/own-fast/KNOWN_LIMITATIONS.md') lines"
cd "/d/inter iit/own-fast" && git status --short | head -3
