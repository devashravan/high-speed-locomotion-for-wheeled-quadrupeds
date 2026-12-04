#!/usr/bin/env bash
# Local (4-5 Dec; the team lead: "commit all current code and checkpoints to own-fast and update the model card too";
# m36b @6997 becomes the submission). ONE commit in the worktree D:\inter iit\own-fast (branch own-fast), no push:
#   submission/                       m36b @6997: final.pt (jit), final_weights.pt, agent.yaml, deploy.yaml, MODEL_CARD.md
#   runs/m26_6000 m26_6050 m30_6399 m35_6500 m35_6698 m36b_6997   final.pt, final_weights.pt, agent.yaml, deploy.yaml,
#                                     MODEL_CARD.md (= the run README), params/ (stage file, patches, teacher, gate data)
#   xterra_loco/...                   env cfg + joint_bc as on the training machine now (m36b / m36c switches)
#   plans/ docs/codex_rounds_4dec/    objective 5 / speed / gear-3 / real-robot plans, rounds 236-260, autopilot log
#   reports/ research_notes/          gait research report + notes (4 Dec)
#   scripts/collab_tools/             tools new or changed since the last sync; obj5/ (+ g3/ patterns), evaluator hooks
#   CHANGES.md                        section "4 - 5 Dec"
# Name replacement / path redaction / name, secret and size scans as in own_fast_4dec.sh.
# Usage: own_fast_5dec.sh dry | go        Log: tools/own_fast_5dec.txt
set -u
MODE=${1:-dry}
T="/d/inter iit/collab/tools"; C="/d/inter iit/collab"; A="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds"; W="/d/inter iit/own-fast"
EV="/d/inter iit/rith-eval-local/scripts"; K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
LOG="$T/own_fast_5dec.txt"; : > "$LOG"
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
NEWT=()
# ---------------- tool scripts ----------------
mkdir -p scripts/collab_tools/obj5/g3 scripts/collab_tools/evaluator plans docs/codex_rounds_4dec reports research_notes
n=0
for f in "$T"/*.sh "$T"/*.py "$T"/*.ps1; do
  [ -f "$f" ] || continue; b=$(basename "$f")
  if git cat-file -e "$BASE:scripts/collab_tools/$b" 2>/dev/null && git show "$BASE:scripts/collab_tools/$b" | cmp -s - "$f"; then continue; fi
  cp "$f" "scripts/collab_tools/$b"; NEWT+=("scripts/collab_tools/$b"); n=$((n+1))
done
say "tool scripts new or changed: $n"
k=0
while IFS= read -r f; do
  cp "$f" scripts/collab_tools/obj5/; NEWT+=("scripts/collab_tools/obj5/$(basename "$f")"); k=$((k+1))
done < <(find "$C/obj5" -maxdepth 1 -type f -size -1024k \( -name "*.py" -o -name "*.sh" -o -name "*.md" -o -name "*.txt" -o -name "*.json" -o -name "*.env" \))
cp "$C"/obj5/g3/*.json scripts/collab_tools/obj5/g3/ && for f in scripts/collab_tools/obj5/g3/*.json; do NEWT+=("$f"); done
say "  obj5: $k files + g3 patterns"
while IFS= read -r f; do
  cp "$f" scripts/collab_tools/obj4/; NEWT+=("scripts/collab_tools/obj4/$(basename "$f")")
done < <(find "$C/obj4" -maxdepth 1 -type f -size -1024k -newer "$C/obj4/sweep4.py" \( -name "*.py" -o -name "*.sh" -o -name "*.md" -o -name "*.txt" \))
cp "$EV/g3_takeover.py" "$EV/trot_takeover.py" scripts/collab_tools/evaluator/
cp "$C/obj5/patch_g3.py" "$C/obj5/patch_g3_mars.py" scripts/collab_tools/evaluator/
NEWT+=(scripts/collab_tools/evaluator/g3_takeover.py scripts/collab_tools/evaluator/trot_takeover.py scripts/collab_tools/evaluator/patch_g3.py scripts/collab_tools/evaluator/patch_g3_mars.py)
# ---------------- plans, rounds, research ----------------
for p in obj5_deep_analysis.md obj5_m28_plan.md obj5_wheel_limit_plan.md obj5_wheel_pipeline.md speed_final_plan.md speed_push_m36b_plan.md gear3_final_plan.md hw5_real_robot_plan.md KNOWN_LIMITATIONS.md; do
  [ -f "$A/plans/$p" ] && cp "$A/plans/$p" plans/ || say "note: plan $p not found"
done
cp "$C"/23[6-9]_*.md "$C"/24[0-9]_*.md "$C"/25[0-9]_*.md "$C"/260_*.md "$C/AUTOPILOT_LOG.md" docs/codex_rounds_4dec/ 2>/dev/null
say "planning files: $(ls docs/codex_rounds_4dec | wc -l)"
cp "$A/reports/Fast gait options for DHAV Hy.md" reports/
rm -rf "research_notes/Fast gait options for DHAV Hy"; cp -r "$A/research_notes/Fast gait options for DHAV Hy" research_notes/
# ---------------- packages ----------------
pk() {   # pk <run folder in A/runs> <iteration>
  local src="$A/runs/$1" it=$2 dst=runs/$1
  rm -rf "$dst"; mkdir -p "$dst/params"
  cp "$src/model_${it}_jit.pt" "$dst/final.pt"; cp "$src/model_${it}.pt" "$dst/final_weights.pt"
  cp "$src/deploy.yaml" "$dst/"; cp "$src/params/agent.yaml" "$dst/agent.yaml"; cp "$src/README.md" "$dst/MODEL_CARD.md"
  find "$src/params" -maxdepth 1 -type f -size -20M -exec cp {} "$dst/params/" \;
  say "package $dst: final.pt $(md5sum "$dst/final.pt" | cut -c1-12) weights $(md5sum "$dst/final_weights.pt" | cut -c1-12)"
}
for spec in "m26_6000 6000" "m26_6050 6050" "m30_6399 6399" "m35_6500 6500" "m35_6698 6698" "m36b_6997 6997"; do pk $spec || exit 1; done
# ---------------- submission = m36b @6997 ----------------
S="$A/runs/m36b_6997"
cp "$S/model_6997_jit.pt" submission/final.pt; cp "$S/model_6997.pt" submission/final_weights.pt
cp "$S/deploy.yaml" submission/deploy.yaml; cp "$S/params/agent.yaml" submission/agent.yaml
cp "$T/card_m36b_MODEL_CARD.md" submission/MODEL_CARD.md || { say "card missing"; exit 1; }
[ "$(md5sum < submission/final.pt | cut -c1-32)" = "93a950e3259a5c5dea34b78c78d58a54" ] || { say "submission jit md5 mismatch"; exit 1; }
# ---------------- training code as on the training machine ----------------
scp -q -i "$K" $M:claude_stab/m16p/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase4_arm21s_env_cfg.py xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase4_arm21s_env_cfg.py || exit 1
scp -q -i "$K" $M:claude_stab/m16p/xterra_loco/mjlab/rl/joint_bc.py xterra_loco/mjlab/rl/joint_bc.py || exit 1
grep -q "^## 4 – 5 Dec" CHANGES.md || cat "$T/changes_4_5dec.md" >> CHANGES.md
# ---------------- name replacement + path redaction ----------------
mapfile -t TXT < <(find plans docs/codex_rounds_4dec reports research_notes runs/m26_6000 runs/m26_6050 runs/m30_6399 runs/m35_6500 runs/m35_6698 runs/m36b_6997 submission -type f \( -name "*.md" -o -name "*.txt" -o -name "*.yaml" -o -name "*.py" -o -name "*.sh" -o -name "*.env" -o -name "*.json" \) -newermt "2026-12-03")
[ "${#NEWT[@]}" -gt 0 ] && anon "${NEWT[@]}"
anon "${TXT[@]}" CHANGES.md xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase4_arm21s_env_cfg.py xterra_loco/mjlab/rl/joint_bc.py
redact "${TXT[@]}" "${NEWT[@]}"
# ---------------- scans ----------------
ADD=(CHANGES.md scripts/collab_tools plans docs/codex_rounds_4dec reports research_notes submission
     runs/m26_6000 runs/m26_6050 runs/m30_6399 runs/m35_6500 runs/m35_6698 runs/m36b_6997
     xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase4_arm21s_env_cfg.py xterra_loco/mjlab/rl/joint_bc.py)
git add -N "${ADD[@]}" >> "$LOG" 2>&1
mapfile -t CH < <(git diff --name-only; git diff --cached --name-only)
printf '%s\n' "${CH[@]}" | sort -u | grep -v '^$' > "$T/own_fast_5dec_files.txt"
say "files in the commit: $(wc -l < "$T/own_fast_5dec_files.txt")  ($(tr '\n' '\0' < "$T/own_fast_5dec_files.txt" | xargs -0 du -cm 2>/dev/null | tail -1 | cut -f1) MB)"
grep -v "\.pt$\|\.zip$" "$T/own_fast_5dec_files.txt" | tr '\n' '\0' | xargs -0 grep -InE "\b(the team lead|teammate A|teammate B|teammate C|a teammate|a teammate|the team lead|ub|the organiser)\b|narmety_vamshi/|@gmail\.com|[Ii][Ii][Tt] [A-Z][a-z]+" 2>/dev/null | grep -v "Inter IIT\|inter iit\|IIT Tech" > "$T/own_fast_5dec_names.txt"
say "name scan hits: $(wc -l < "$T/own_fast_5dec_names.txt")"; head -8 "$T/own_fast_5dec_names.txt" | cut -c1-200
grep -v "\.pt$\|\.zip$" "$T/own_fast_5dec_files.txt" | tr '\n' '\0' | xargs -0 grep -IlE "(passw(or)?d[\"' ]*[:=]|BEGIN (RSA|OPENSSH|EC) PRIVATE|ghp_[A-Za-z0-9]{20})" 2>/dev/null > "$T/own_fast_5dec_secrets.txt"
say "secret-looking files: $(wc -l < "$T/own_fast_5dec_secrets.txt")"; head -5 "$T/own_fast_5dec_secrets.txt"
BIG=$(tr '\n' '\0' < "$T/own_fast_5dec_files.txt" | xargs -0 -I{} find {} -maxdepth 0 -size +95M 2>/dev/null | wc -l); say "files over 95 MB: $BIG"
if [ "$MODE" != go ]; then git reset -q; say "DRY RUN: nothing committed (copied files stay in the working tree)"; say OWN_FAST_5DEC_DRY_DONE; exit 0; fi
[ "$(wc -l < "$T/own_fast_5dec_names.txt")" = "0" ] || { say "names left - stopping before the commit"; git reset -q; exit 1; }
[ "$(wc -l < "$T/own_fast_5dec_secrets.txt")" = "0" ] || { say "secret-looking match - stopping before the commit"; git reset -q; exit 1; }
[ "$BIG" = "0" ] || { say "a file over 95 MB - stopping"; git reset -q; exit 1; }
git add --ignore-removal "${ADD[@]}" >> "$LOG" 2>&1
[ "$(git diff --cached --name-only --diff-filter=D | wc -l)" = "0" ] || { say "deletions got staged - stopping"; git reset -q; exit 1; }
say "staged: $(git diff --cached --name-only | wc -l) files"
git commit -q -m "4-5 Dec: submission = m36b 6997 (wheel limit 33-35 rad/s); packages m26-m36b; objective 5, gear-3 rig, real-robot plan" \
  -m "submission/: m36b @6997 (jit md5 93a950e3...) with a rewritten MODEL_CARD.md. runs/: m26_6000, m26_6050, m30_6399, m35_6500, m35_6698, m36b_6997 (final.pt, final_weights.pt, agent.yaml, deploy.yaml, MODEL_CARD.md, params/). xterra_loco: env cfg and rl/joint_bc.py as on the training machine (objective-5 switches m28-m36c). scripts/collab_tools/: objective-5 tools (obj5/), gear-3 takeover rig and its evaluator hooks, pycma search, command map. plans/, docs/codex_rounds_4dec/ (rounds 236-260, autopilot log), reports/ + research_notes/ (gait research). CHANGES.md: section 4-5 Dec." \
  -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" >> "$LOG" 2>&1 || { say "COMMIT FAILED"; tail -5 "$LOG"; exit 1; }
{ git log --oneline -2; echo "ahead of origin/own-fast: $(git rev-list --count origin/own-fast..HEAD)"; } | tee -a "$LOG"
say OWN_FAST_5DEC_DONE
