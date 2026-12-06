#!/usr/bin/env bash
# Checks that every copy in train/code_states/ is byte-identical to the code of its original commit.
# Run from the repository root after the copies are committed: bash train/code_states/verify.sh
# Each line of TREES.txt: folder, path, the git object id of that folder or file in the original commit, the commit. Git object ids are content
# hashes, so an equal id means equal content, file for file. Needs only this repository (not the original commits).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
bad=0; n=0
while read -r c p id commit; do
  case "$c" in \#*|"") continue ;; esac
  got=$(git rev-parse "HEAD:train/code_states/$c/$p" 2>/dev/null || echo missing)
  n=$((n+1))
  if [ "$got" = "$id" ]; then echo "ok        $c/$p"; else echo "DIFFERENT $c/$p (expected $id, got $got)"; bad=1; fi
done < train/code_states/TREES.txt
echo "$n entries checked"
exit $bad
