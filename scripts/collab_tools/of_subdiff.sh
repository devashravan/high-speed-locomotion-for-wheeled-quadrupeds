#!/usr/bin/env bash
# Local: what changes in own-fast/submission/{deploy.yaml,agent.yaml} against HEAD (text diffs only, short).
cd "/d/inter iit/own-fast" || exit 1
echo "== deploy.yaml: changed lines vs HEAD"
git diff --unified=0 HEAD -- submission/deploy.yaml | grep -E "^[+-]" | grep -vE "^(\+\+\+|---)" | cut -c1-150 | head -30
echo "== agent.yaml: changed lines vs HEAD (count, then first 24)"
git diff --unified=0 HEAD -- submission/agent.yaml | grep -E "^[+-]" | grep -vE "^(\+\+\+|---)" | wc -l
git diff --unified=0 HEAD -- submission/agent.yaml | grep -E "^[+-]" | grep -vE "^(\+\+\+|---)" | cut -c1-130 | head -24
echo "== sizes"
ls -l submission | cut -c1-120
echo SUBDIFF_DONE
