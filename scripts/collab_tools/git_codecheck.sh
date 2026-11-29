#!/usr/bin/env bash
# Local, read-only: which code files commit 6f68300 really changed on own-fast, with added / removed line counts.
cd "D:/inter iit/own-fast"
{
  echo "code files in 6f68300 (added removed file):"
  git show --numstat --format= 6f68300 -- xterra_loco
  echo "is the D2 task in the committed tree: $(git grep -c 'arm21d2_env_cfg' 6f68300 -- xterra_loco | head -3 | tr '\n' ' ')"
  echo "TrackBCPPO: $(git grep -c 'class TrackBCPPO' 6f68300 -- xterra_loco | tr '\n' ' ')"
  echo "run folders in runs/mars_lineage:"; git ls-tree --name-only 6f68300 runs/mars_lineage/ | sed 's/^/  /'
  echo "checkpoints per run:"; for d in $(git ls-tree --name-only 6f68300 runs/mars_lineage/); do echo "  $(basename $d): $(git ls-tree --name-only 6f68300 $d/ | grep -c 'model_.*pt') model files: $(git ls-tree --name-only 6f68300 $d/ | grep -o 'model_[0-9]*\.pt' | tr '\n' ' ')"; done
} > "D:/inter iit/collab/tools/git_codecheck.txt" 2>&1
wc -l "D:/inter iit/collab/tools/git_codecheck.txt"
