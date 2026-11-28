#!/usr/bin/env bash
# Local: what "git add everything" would add to the repo: number and size of untracked files, by top folder, the
# largest files, anything over 95 MB (GitHub rejects files over 100 MB), LFS setup. Nothing is staged. -> tools/git_size.txt
cd "D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds"
{
  echo "branch: $(git rev-parse --abbrev-ref HEAD)   upstream: $(git rev-parse --abbrev-ref @{u} 2>&1 | head -1)"
  echo "ahead/behind origin: $(git rev-list --left-right --count HEAD...@{u} 2>&1 | head -1)"
  echo "gitattributes:"; cat .gitattributes 2>/dev/null | head -5; echo "lfs: $(git lfs version 2>&1 | head -1)"
  git ls-files --others --exclude-standard -z | xargs -0 du -k 2>/dev/null > /tmp/claude_untracked.txt
  echo "untracked files: $(wc -l < /tmp/claude_untracked.txt)   total MB: $(awk '{s+=$1} END {printf "%.0f", s/1024}' /tmp/claude_untracked.txt)"
  echo "BY FOLDER (MB)"; awk '{n=split($2,a,"/"); k=(n>2)?a[1]"/"a[2]:a[1]; s[k]+=$1} END {for (k in s) printf "%8.1f  %s\n", s[k]/1024, k}' /tmp/claude_untracked.txt | sort -rn | head -45
  echo "LARGEST FILES (MB)"; sort -rn /tmp/claude_untracked.txt | head -12 | awk '{printf "%8.1f  %s\n", $1/1024, $2}'
  echo "OVER 95 MB: $(awk '$1 > 97280' /tmp/claude_untracked.txt | wc -l)"
  echo "tracked deletions in the working tree: $(git ls-files -d | wc -l)"
} > "D:/inter iit/collab/tools/git_size.txt" 2>&1
wc -l "D:/inter iit/collab/tools/git_size.txt"
