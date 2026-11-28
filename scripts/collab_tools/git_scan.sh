#!/usr/bin/env bash
# Local: before pushing everything, look for anything secret-looking in the untracked text files. -> tools/git_scan.txt
cd "D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds"
git ls-files --others --exclude-standard -z | xargs -0 grep -IlE "(passw(or)?d|secret|api[_-]?key|BEGIN (RSA|OPENSSH|EC) PRIVATE|ghp_[A-Za-z0-9]{20}|sk-[A-Za-z0-9]{20}|@gmail\.com)" > "D:/inter iit/collab/tools/git_scan.txt" 2>/dev/null
echo "files with a match: $(wc -l < "D:/inter iit/collab/tools/git_scan.txt")"
head -20 "D:/inter iit/collab/tools/git_scan.txt"
