#!/usr/bin/env bash
# Local (29 Nov; the team lead: "i want everything pushed" - the p2 checkpoints and its code must not live only on Mars).
# Into the worktree D:\inter iit\own-fast (branch own-fast), then ONE commit pushed to origin/own-fast:
#   1. the Mars training code tree (patched xterra_loco, text files) extracted OVER own-fast's xterra_loco
#   2. runs/mars_lineage/<run dir>: the Mars run folders of d2b / d2f / d2g / e6 / p1 / p2 / p3 (kept checkpoints,
#      params, tensorboard events)
#   3. runs/<package>: the evaluated lineage packages from the laptop (jit + checkpoint + params + README)
#   4. scripts/collab_tools/: every script and patch from D:\inter iit\collab\tools (*.sh, *.py, patch_*.txt, readme_*.txt)
# Log: tools/own_fast_all.txt
T="D:/inter iit/collab/tools"; A="D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds"; W="D:/inter iit/own-fast"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
LOG="$T/own_fast_all.txt"; : > "$LOG"
cd "$T"
scp -q $K mars_pack.sh mars@10.61.0.192:claude_stab/tools/pack.sh || exit 1
bash mars_cmd.sh 'bash claude_stab/tools/pack.sh' 2>&1 | tee -a "$LOG" | tail -14
grep -q PACK_DONE "$LOG" || { echo "pack failed"; exit 1; }
scp -q $K mars@10.61.0.192:/tmp/claude_code.tgz /tmp/claude_code.tgz || exit 1
scp -q $K mars@10.61.0.192:/tmp/claude_runs.tgz /tmp/claude_runs.tgz || exit 1
bash mars_cmd.sh 'rm -f /tmp/claude_code.tgz /tmp/claude_runs.tgz'
cd "$W" || exit 1
[ "$(git rev-parse --abbrev-ref HEAD)" = "own-fast" ] || { echo "not on own-fast"; exit 1; }
git fetch origin own-fast >> "$LOG" 2>&1
[ "$(git rev-list --count HEAD..origin/own-fast)" = "0" ] || { echo "origin/own-fast has new commits - stopping"; exit 1; }
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "own-fast has uncommitted tracked changes - stopping"; git status --short | head; exit 1; }
tar xzf /tmp/claude_code.tgz -C "$W"
echo "code files changed or added by the Mars tree:" | tee -a "$LOG"; git status --short xterra_loco | tee -a "$LOG" | head -40
rm -rf /tmp/claude_runsx; mkdir -p /tmp/claude_runsx runs/mars_lineage
tar xzf /tmp/claude_runs.tgz -C /tmp/claude_runsx
for d in /tmp/claude_runsx/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*; do n=$(basename "$d"); rm -rf "runs/mars_lineage/$n"; cp -r "$d" "runs/mars_lineage/$n"; done
rm -rf runs/mars_lineage/*/git
for p in b1d_1076_c70 d2b_1240_c70 d2f_1399_c70 d2g_1528_c70 e2_1687_c70 e6_2000_c70 p1_2080_c70 p1_2159_c70 p2_2160_c70 p2_2160_track_c70 p3_2319_c70 t_em3w_c70 torque_study_p2_braking; do
  [ -d "$A/runs/$p" ] && { rm -rf "runs/$p"; cp -r "$A/runs/$p" "runs/$p"; } || echo "note: no local package $p" | tee -a "$LOG"
done
mkdir -p scripts/collab_tools
cp "$T"/*.sh "$T"/*.py scripts/collab_tools/ 2>/dev/null
cp "$T"/patch_*.txt "$T"/readme_*.txt scripts/collab_tools/ 2>/dev/null
echo "sizes (MB): runs/mars_lineage $(du -sm runs/mars_lineage | cut -f1), runs $(du -sm runs | cut -f1), scripts/collab_tools $(du -sm scripts/collab_tools | cut -f1) ($(ls scripts/collab_tools | wc -l) files)" | tee -a "$LOG"
BIG=$(find runs scripts/collab_tools xterra_loco -type f -size +95M | wc -l); [ "$BIG" = "0" ] || { echo "a file over 95 MB - stopping"; exit 1; }
git ls-files --others --exclude-standard -z | xargs -0 grep -IlE "(passw(or)?d|BEGIN (RSA|OPENSSH|EC) PRIVATE|ghp_[A-Za-z0-9]{20}|@gmail\.com)" > "$T/own_fast_scan.txt" 2>/dev/null
echo "files with a secret-looking match: $(wc -l < "$T/own_fast_scan.txt")" | tee -a "$LOG"; head -5 "$T/own_fast_scan.txt"
[ "$(wc -l < "$T/own_fast_scan.txt")" = "0" ] || { echo "stopping before the commit: look at tools/own_fast_scan.txt"; exit 1; }
git add --ignore-removal xterra_loco runs scripts/collab_tools >> "$LOG" 2>&1
[ "$(git diff --cached --name-only --diff-filter=D | wc -l)" = "0" ] || { echo "deletions got staged - stopping"; exit 1; }
echo "staged: $(git diff --cached --name-only | wc -l) files" | tee -a "$LOG"
git commit -q -m "phase4: Mars training tree of the p2 lineage, lineage run folders and packages, all tool scripts" \
  -m "xterra_loco: the code tree on Mars that trained e6 / p1 / p2 (B1 / C1 / D2 tasks, TrackBCPPO with the E and P label blocks) extracted over the 26 Nov files. runs/mars_lineage: Mars run folders of d2b, d2f, d2g, e6, p1, p2, p3 with the kept checkpoints, params and tensorboard events. runs/: the evaluated packages b1d 1076, d2b 1240, d2f 1399, d2g 1528, e2 1687, e6 2000, p1 2080 / 2159, p2 2160, p2 2160 with the dropped command correction, p3 2319 (rejected), the sprint teacher, torque-speed plots. scripts/collab_tools: every script and patch used on Mars and on the laptop." \
  -m "Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>" >> "$LOG" 2>&1 || { echo "COMMIT FAILED"; tail -5 "$LOG"; exit 1; }
git push origin own-fast >> "$LOG" 2>&1 || { echo "PUSH FAILED"; tail -5 "$LOG"; exit 1; }
{ git log --oneline -2; git status -sb | head -3; } | tee -a "$LOG"
echo OWN_FAST_ALL_DONE
