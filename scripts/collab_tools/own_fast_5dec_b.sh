#!/usr/bin/env bash
# Local (5 Dec evening; the team lead: "commit all files code chkpts etc to own-fast"). ONE commit in the worktree
# D:\inter iit\own-fast (branch own-fast), no push. Content = the 5 Dec sim-to-real day:
#   runs/mars_lineage_5dec/{m37a,m38,m39,m40,m40k}/   all checkpoints (jit + weights), params, tfevents; stages/ (*.env)
#   runs/teachers_5dec/                              g04_for_m38.pt, ff04_for_m40.pt (+ deploy) - teachers only
#   runs/m38_7296/                                   final.pt (jit), final_weights.pt, deploy.yaml, agent.yaml, MODEL_CARD.md
#   runs/results_5dec/                               hw2 sweeps (jsonl + report), skills (zero5), speed sweeps, laptop skills
#   xterra_loco/...                                  env cfg, rl/joint_bc.py, actuator/measured_leg.py as on Mars now
#   scripts/collab_tools/{obj5,obj5/day1,evaluator_5dec}  tools, patches, launchers, evaluator copies
#   plans/ docs/codex_rounds_5dec/ reports/ research_notes/   sim2real plan, rounds 261-267, autopilot log, notes
#   CHANGES.md                                       section "5 Dec"
# Name replacement / path redaction / name, secret, size scans as in own_fast_5dec.sh.
# Usage: own_fast_5dec_b.sh dry | go        Log: tools/own_fast_5dec_b.txt
set -u
MODE=${1:-dry}
T="/d/inter iit/collab/tools"; C="/d/inter iit/collab"; A="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds"; W="/d/inter iit/own-fast"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"; B="$T/of5b"
LOG="$T/own_fast_5dec_b.txt"; : > "$LOG"
say() { echo "$@" | tee -a "$LOG"; }
anon() {
  sed -i -E -e 's/\bSoumil\b/the team lead/g; s/\bRith\b/teammate A/g; s/\bArpit\b/teammate B/g; s/\bUmang\b/teammate C/g; s/\bDeva\b/teammate D/g; s/\b(a teammate|a teammate)\b/a teammate/g; s/\bMittal\b/the team lead/g; s/\bAerofreak\b/the organiser/g' \
    -e 's/([^_A-Za-z0-9])[Vv]amshi([^@A-Za-z0-9_])/\1ub\2/g' "$@"
}
redact() { sed -i -E -e 's#/home2/home/[A-Za-z0-9_]+/[A-Za-z0-9_]+/#/home/USER/WORK/#g; s#/home/mars/hsl_[a-z]+#/home/USER/TEAM#g' "$@"; }
cd "$W" || exit 1
[ "$(git rev-parse --abbrev-ref HEAD)" = "own-fast" ] || { say "not on own-fast"; exit 1; }
BASE=$(git rev-parse HEAD); say "base commit $BASE  mode $MODE"
[ "$(git status --porcelain | grep -c '^ D\|^D ')" = "0" ] || { say "deleted tracked files present - stopping"; exit 1; }
# undo what an earlier dry run copied (the tree was clean before it, apart from the untracked ANONYMISE_REPORT.md)
git checkout -q -- . && git clean -fdq -- scripts/collab_tools plans docs/codex_rounds_5dec reports research_notes runs xterra_loco
say "tree reset to $BASE: $(git status --porcelain | wc -l) entries left"
# ---------------- Mars bundle ----------------
if [ ! -d "$B/of5b" ]; then
  scp -q -i "$K" "$B/mars_bundle.sh" $M:of5b_bundle.sh || exit 1
  ssh -T -i "$K" $M "sed -i 's/\r$//' of5b_bundle.sh; bash of5b_bundle.sh" 2>&1 | tee -a "$LOG"
  scp -q -i "$K" $M:of5b.tar "$B/of5b.tar" || { say "bundle copy failed"; exit 1; }
  (cd "$B" && tar xf of5b.tar && rm -f of5b.tar) || exit 1
fi
X="$B/of5b"; say "bundle files: $(find "$X" -type f | wc -l)"
NEWT=()
mkdir -p runs/mars_lineage_5dec/stages runs/teachers_5dec runs/m38_7296 runs/results_5dec scripts/collab_tools/obj5/day1 \
         scripts/collab_tools/evaluator_5dec plans docs/codex_rounds_5dec reports research_notes
for r in m37a m38 m39 m40 m40k; do rm -rf runs/mars_lineage_5dec/$r; cp -r "$X/runs/$r" runs/mars_lineage_5dec/$r; done
cp "$X"/stages/*.env runs/mars_lineage_5dec/stages/
cp "$X"/teachers/*.pt runs/teachers_5dec/; cp -r "$X"/pk/m36b_ff04 "$X"/pk/m36b_g04 runs/teachers_5dec/
# m38 package
S=runs/mars_lineage_5dec/m38
cp $S/model_7296_jit.pt runs/m38_7296/final.pt; cp $S/model_7296.pt runs/m38_7296/final_weights.pt
cp "$C/obj5/pk/m38_7296/deploy.yaml" runs/m38_7296/deploy.yaml; cp $S/params/agent.yaml runs/m38_7296/agent.yaml   # the evaluated deploy.yaml
cp "$X/stages/m38.env" runs/m38_7296/; cp "$B/card_m38.md" runs/m38_7296/MODEL_CARD.md
[ "$(md5sum < runs/m38_7296/final.pt | cut -c1-32)" = "1d07cdbfce47f8d8c1a3b5c8c966e2ed" ] || { say "m38 jit md5 mismatch"; exit 1; }
[ "$(md5sum < runs/m38_7296/deploy.yaml | cut -c1-32)" = "b3ab10a6977730ff1d321ff582859896" ] || say "note: run deploy.yaml differs from the package deploy.yaml"
say "m38 package ok (jit 1d07cdbf)"
# results
rm -rf runs/results_5dec; mkdir -p runs/results_5dec/laptop
cp -r "$X"/results/* runs/results_5dec/
cp "$C"/obj5/zero5_qsL_*.json runs/results_5dec/laptop/ 2>/dev/null
# training code
cp "$X/code/phase4_arm21s_env_cfg.py" xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase4_arm21s_env_cfg.py
cp "$X/code/joint_bc.py" xterra_loco/mjlab/rl/joint_bc.py
mkdir -p xterra_loco/mjlab/actuator; cp "$X/code/measured_leg.py" xterra_loco/mjlab/actuator/measured_leg.py
# evaluator copies + tools
cp "$X"/evaluator/* scripts/collab_tools/evaluator_5dec/; for f in scripts/collab_tools/evaluator_5dec/*; do NEWT+=("$f"); done
cp "$X"/day1/* scripts/collab_tools/obj5/day1/ 2>/dev/null
while IFS= read -r f; do cp "$f" scripts/collab_tools/obj5/day1/; done < <(find "$C/obj5/day1" -maxdepth 1 -type f -size -2M \( -name "*.py" -o -name "*.sh" -o -name "*.ps1" -o -name "*.md" -o -name "*.txt" \))
rm -f scripts/collab_tools/obj5/day1/gap_table_prev.md scripts/collab_tools/obj5/day1/tc_vocab.txt
for f in scripts/collab_tools/obj5/day1/*; do NEWT+=("$f"); done
n=0
while IFS= read -r f; do
  b=$(basename "$f")
  if git cat-file -e "$BASE:scripts/collab_tools/$b" 2>/dev/null && git show "$BASE:scripts/collab_tools/$b" | cmp -s - "$f"; then continue; fi
  cp "$f" "scripts/collab_tools/$b"; NEWT+=("scripts/collab_tools/$b"); n=$((n+1))
done < <(find "$T" -maxdepth 1 -type f -newermt "2026-12-05" \( -name "*.sh" -o -name "*.py" -o -name "*.ps1" \))
while IFS= read -r f; do
  b=$(basename "$f")
  if git cat-file -e "$BASE:scripts/collab_tools/obj5/$b" 2>/dev/null && git show "$BASE:scripts/collab_tools/obj5/$b" | cmp -s - "$f"; then continue; fi
  cp "$f" scripts/collab_tools/obj5/; NEWT+=("scripts/collab_tools/obj5/$b"); n=$((n+1))
done < <(find "$C/obj5" -maxdepth 1 -type f -size -1024k -newermt "2026-12-05" \( -name "*.py" -o -name "*.sh" -o -name "*.md" -o -name "*.txt" -o -name "*.env" -o -name "*.ps1" \))
say "tool scripts new or changed: $n (+ day1 $(ls scripts/collab_tools/obj5/day1 | wc -l), evaluator $(ls scripts/collab_tools/evaluator_5dec | wc -l))"
# plans, rounds, research
for p in sim2real_gap_plan.md steer_search_distil_paper.md derate_safe_plan.md obj4_sim2real_plan.md KNOWN_LIMITATIONS.md; do
  [ -f "$A/plans/$p" ] && cp "$A/plans/$p" plans/ || say "note: plan $p not found"
done
cp "$C"/26[1-7]_*.md "$C/AUTOPILOT_LOG.md" docs/codex_rounds_5dec/ 2>/dev/null
say "planning files: $(ls docs/codex_rounds_5dec | wc -l)"
cp "$A/reports/DHAV Hy hardware and sim2real.md" reports/
for d in "Sim2real gaps 5 Dec" "First deployment pitfalls 5 Dec"; do rm -rf "research_notes/$d"; cp -r "$A/research_notes/$d" research_notes/; done
grep -q "^## 5 Dec (sim-to-real day)" CHANGES.md || cat "$B/changes_5dec.md" >> CHANGES.md
# ---------------- name replacement + path redaction ----------------
mapfile -t TXT < <(find plans docs/codex_rounds_5dec reports research_notes runs/mars_lineage_5dec runs/teachers_5dec runs/m38_7296 runs/results_5dec -type f \( -name "*.md" -o -name "*.txt" -o -name "*.yaml" -o -name "*.py" -o -name "*.sh" -o -name "*.env" -o -name "*.json" -o -name "*.jsonl" -o -name "*.out" -o -name "*.csv" -o -name "*.log" \) -newermt "2026-12-04")
[ "${#NEWT[@]}" -gt 0 ] && anon "${NEWT[@]}"
anon "${TXT[@]}" CHANGES.md xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase4_arm21s_env_cfg.py xterra_loco/mjlab/rl/joint_bc.py xterra_loco/mjlab/actuator/measured_leg.py
redact "${TXT[@]}" "${NEWT[@]}"
# ---------------- scans ----------------
ADD=(CHANGES.md scripts/collab_tools plans docs/codex_rounds_5dec reports research_notes runs/mars_lineage_5dec runs/teachers_5dec
     runs/m38_7296 runs/results_5dec xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase4_arm21s_env_cfg.py
     xterra_loco/mjlab/rl/joint_bc.py xterra_loco/mjlab/actuator/measured_leg.py)
git add -N "${ADD[@]}" >> "$LOG" 2>&1
mapfile -t CH < <(git diff --name-only; git diff --cached --name-only)
printf '%s\n' "${CH[@]}" | sort -u | grep -v '^$' > "$T/own_fast_5dec_b_files.txt"
say "files in the commit: $(wc -l < "$T/own_fast_5dec_b_files.txt")  ($(tr '\n' '\0' < "$T/own_fast_5dec_b_files.txt" | xargs -0 du -cm 2>/dev/null | tail -1 | cut -f1) MB)"
grep -v "\.pt$\|\.zip$\|tfevents" "$T/own_fast_5dec_b_files.txt" | tr '\n' '\0' | xargs -0 grep -InE "\b(the team lead|teammate A|teammate B|teammate C|a teammate|a teammate|the team lead|ub|the organiser)\b|narmety_vamshi/|@gmail\.com|[Ii][Ii][Tt] [A-Z][a-z]+" 2>/dev/null | grep -v "Inter IIT\|inter iit\|IIT Tech" > "$T/own_fast_5dec_b_names.txt"
say "name scan hits: $(wc -l < "$T/own_fast_5dec_b_names.txt")"; head -8 "$T/own_fast_5dec_b_names.txt" | cut -c1-200
grep -v "\.pt$\|\.zip$\|tfevents" "$T/own_fast_5dec_b_files.txt" | tr '\n' '\0' | xargs -0 grep -IlE "(passw(or)?d[\"' ]*[:=]|BEGIN (RSA|OPENSSH|EC) PRIVATE|ghp_[A-Za-z0-9]{20})" 2>/dev/null > "$T/own_fast_5dec_b_secrets.txt"
say "secret-looking files: $(wc -l < "$T/own_fast_5dec_b_secrets.txt")"; head -5 "$T/own_fast_5dec_b_secrets.txt"
BIG=$(tr '\n' '\0' < "$T/own_fast_5dec_b_files.txt" | xargs -0 -I{} find {} -maxdepth 0 -size +95M 2>/dev/null | wc -l); say "files over 95 MB: $BIG"
if [ "$MODE" != go ]; then git reset -q; say "DRY RUN: nothing committed (copied files stay in the working tree)"; say OWN_FAST_5DEC_B_DRY_DONE; exit 0; fi
[ "$(wc -l < "$T/own_fast_5dec_b_names.txt")" = "0" ] || { say "names left - stopping before the commit"; git reset -q; exit 1; }
[ "$(wc -l < "$T/own_fast_5dec_b_secrets.txt")" = "0" ] || { say "secret-looking match - stopping before the commit"; git reset -q; exit 1; }
[ "$BIG" = "0" ] || { say "a file over 95 MB - stopping"; git reset -q; exit 1; }
git add --ignore-removal "${ADD[@]}" >> "$LOG" 2>&1
[ "$(git diff --cached --name-only --diff-filter=D | wc -l)" = "0" ] || { say "deletions got staged - stopping"; git reset -q; exit 1; }
say "staged: $(git diff --cached --name-only | wc -l) files"
git commit -q -m "5 Dec: sim-to-real day - m38 7296 (front-thigh SSD teacher), m37a/m39/m40/m40k, evaluator gap tests, results" \
  -m "runs/mars_lineage_5dec/: m37a, m38, m39, m40, m40k (all checkpoints, params, tfevents) + stage files. runs/teachers_5dec/: g04 (command-gated front-thigh offset) and ff04 (constant, folded) teachers. runs/m38_7296/: package + model card (fresh-seed failures 45 vs m36b 223; held 6.17 m/s at cmd 7, W35). runs/results_5dec/: hw2 sweeps, skills, speed sweeps. xterra_loco: env cfg, rl/joint_bc.py, actuator/measured_leg.py (patch_m37 switches). scripts/collab_tools/: obj5/day1 tools, evaluator copies with the sim-to-real patches. plans/, docs/codex_rounds_5dec/ (261-267, autopilot log), reports/ + research_notes/ (sim-to-real literature). CHANGES.md: section 5 Dec. submission/ unchanged (m36b 6997)." \
  -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" >> "$LOG" 2>&1 || { say "COMMIT FAILED"; tail -5 "$LOG"; exit 1; }
{ git log --oneline -2; echo "ahead of origin/own-fast: $(git rev-list --count origin/own-fast..HEAD)"; } | tee -a "$LOG"
say OWN_FAST_5DEC_B_DONE
