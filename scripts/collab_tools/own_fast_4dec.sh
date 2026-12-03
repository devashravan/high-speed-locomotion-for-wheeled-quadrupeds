#!/usr/bin/env bash
# Local (4 Dec; the team lead: "push everything till m22 on own fast").
# Into the worktree D:\inter iit\own-fast (branch own-fast), ONE commit, then one push to origin/own-fast:
#   runs/m18v_4724, runs/m20b_5033, runs/m22_5342   final.pt, final_weights.pt, agent.yaml, deploy.yaml, MODEL_CARD.md
#   xterra_loco/...                                 env cfg + joint_bc exactly as on the training machine at the m22 run
#   plans/                                          objective 2 / 3 / 4 plans, slope paper, terrain and calm-gait plans
#   docs/codex_rounds_3dec/                         planning rounds 210-235, the objective list, the autopilot log
#   scripts/collab_tools/                           tool scripts new or changed since the last sync; obj1..obj4/, m18s/,
#                                                   slopes_m17/ (scripts and small reports), mars_train/ (stage runner,
#                                                   teacher builders)
#   CHANGES.md                                      section "3 - 4 Dec"
# submission/ is NOT touched. Every copied text file gets the name replacement of the 29 Nov clean-up; a name scan, a
# secret scan and a size check must be clean or the script stops before the commit.
# Usage: own_fast_4dec.sh dry | go        Log: tools/own_fast_4dec.txt
set -u
MODE=${1:-dry}
T="/d/inter iit/collab/tools"; C="/d/inter iit/collab"; A="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds"; W="/d/inter iit/own-fast"
LOG="$T/own_fast_4dec.txt"; : > "$LOG"
say() { echo "$@" | tee -a "$LOG"; }
anon() {
  sed -i -E -e 's/\bSoumil\b/the team lead/g; s/\bRith\b/teammate A/g; s/\bArpit\b/teammate B/g; s/\bUmang\b/teammate C/g; s/\bDeva\b/teammate D/g; s/\b(a teammate|a teammate)\b/a teammate/g; s/\bMittal\b/the team lead/g; s/\bAerofreak\b/the organiser/g' \
    -e 's/([^_A-Za-z0-9])[Vv]amshi([^@A-Za-z0-9_])/\1ub\2/g' "$@"
}
redact() { sed -i -E -e 's#/home2/home/[A-Za-z0-9_]+/[A-Za-z0-9_]+/#/home/USER/WORK/#g; s#/home/mars/hsl_[a-z]+#/home/USER/TEAM#g' "$@"; }
cd "$W" || exit 1
[ "$(git rev-parse --abbrev-ref HEAD)" = "own-fast" ] || { say "not on own-fast"; exit 1; }
git fetch -q origin own-fast
[ "$(git rev-list --count HEAD..origin/own-fast)" = "0" ] || { say "origin/own-fast has new commits - stopping"; exit 1; }
BASE=$(git rev-parse HEAD); say "base commit $BASE  mode $MODE"
[ "$(git status --porcelain | grep -c '^ D\|^D ')" = "0" ] || { say "deleted tracked files present - stopping"; exit 1; }

# ---------------- tool scripts ----------------
mkdir -p scripts/collab_tools plans docs/codex_rounds_3dec
n=0; NEWT=()
for f in "$T"/*.sh "$T"/*.py "$T"/patch_*.txt "$T"/readme_*.txt "$T"/*.ps1 "$T"/*.sbatch; do
  [ -f "$f" ] || continue
  b=$(basename "$f")
  if git cat-file -e "$BASE:scripts/collab_tools/$b" 2>/dev/null && git show "$BASE:scripts/collab_tools/$b" | cmp -s - "$f"; then continue; fi
  cp "$f" "scripts/collab_tools/$b"; NEWT+=("scripts/collab_tools/$b"); n=$((n+1))
done
say "tool scripts new or changed since the last sync: $n"
for d in obj1 obj2 obj3 obj4 m18s slopes_m17; do
  [ -d "$C/$d" ] || { say "note: no $C/$d"; continue; }
  mkdir -p "scripts/collab_tools/$d"; k=0
  while IFS= read -r f; do
    cp "$f" "scripts/collab_tools/$d/"; NEWT+=("scripts/collab_tools/$d/$(basename "$f")"); k=$((k+1))
  done < <(find "$C/$d" -maxdepth 1 -type f -size -1024k \( -name "*.py" -o -name "*.sh" -o -name "*.md" -o -name "*.txt" -o -name "*.json" -o -name "*.env" \))
  say "  $d: $k files"
done
[ -f "$C/obj4/det_model.pt" ] && cp "$C/obj4/det_model.pt" scripts/collab_tools/obj4/
mkdir -p scripts/collab_tools/mars_train
cp "$T/of4/run_stage.sh" "$T/of4/calfrate.py" "$T/of4/vbias.py" scripts/collab_tools/mars_train/
NEWT+=(scripts/collab_tools/mars_train/run_stage.sh scripts/collab_tools/mars_train/calfrate.py scripts/collab_tools/mars_train/vbias.py)
# ---------------- plans and planning rounds ----------------
for p in obj2_smoothing_ssd_walkthrough.md obj3_stance_cot_plan.md obj4_sim2real_plan.md steer_search_distil_paper.md terrain_robustness_plan.md speed_calm_gait_plan.md; do
  [ -f "$A/plans/$p" ] && cp "$A/plans/$p" plans/ || say "note: plan $p not found"
done
cp "$C"/21[0-9]_*.md "$C"/22[0-9]_*.md "$C"/23[0-5]_*.md "$C/AUTOPILOT_LOG.md" docs/codex_rounds_3dec/ 2>/dev/null
say "planning files: $(ls docs/codex_rounds_3dec | wc -l)"
# ---------------- packages ----------------
pk() {   # pk <tar> <ckpt> <folder> <local package with final.pt + deploy.yaml> <card>
  local tar=$1 ck=$2 dst=runs/$3 src=$4 card=$5 x=/tmp/claude_of4_$$ r
  rm -rf $x; mkdir -p $x; tar xf "$C/m16/mars_runs/$tar" -C $x --wildcards "*/model_${ck}.pt" "*/model_${ck}_jit.pt" "*/params/agent.yaml" || { say "tar $tar failed"; return 1; }
  r=$(dirname "$(find $x -name "model_${ck}.pt" | head -1)")
  cmp -s "$r/model_${ck}_jit.pt" "$src/final.pt" || { say "MISMATCH: $tar jit vs $src/final.pt"; return 1; }
  rm -rf "$dst"; mkdir -p "$dst"
  cp "$src/final.pt" "$src/deploy.yaml" "$dst/"; cp "$r/model_${ck}.pt" "$dst/final_weights.pt"; cp "$r/params/agent.yaml" "$dst/agent.yaml"; cp "$card" "$dst/MODEL_CARD.md"
  rm -rf $x
  say "package $dst: final.pt $(md5sum "$dst/final.pt" | cut -c1-12) weights $(md5sum "$dst/final_weights.pt" | cut -c1-12)"
}
pk m18v.tar 4724 m18v_4724 "$C/sub_m18s/m18v_4724" "$T/of4/card_m18v.md" || exit 1
pk m20b.tar 5033 m20b_5033 "$C/sub_m20/m20b_5033" "$T/of4/card_m20b.md" || exit 1
pk m22.tar 5342 m22_5342 "$C/sub_m22/m22_5342" "$C/sub_m22/m22_5342/README.md" || exit 1
# ---------------- training code as at the m22 run ----------------
cp "$C/m18s/phase4_arm21s_env_cfg_m22.py" xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase4_arm21s_env_cfg.py
cp "$C/m18s/joint_bc_m22.py" xterra_loco/mjlab/rl/joint_bc.py
grep -q "^## 3 – 4 Dec" CHANGES.md || cat "$T/of4/changes_3_4dec.md" >> CHANGES.md
# ---------------- name replacement + path redaction ----------------
mapfile -t TXT < <(find plans docs/codex_rounds_3dec runs/m18v_4724 runs/m20b_5033 runs/m22_5342 -type f \( -name "*.md" -o -name "*.txt" -o -name "*.yaml" \) -newermt "2026-12-01")
[ "${#NEWT[@]}" -gt 0 ] && anon "${NEWT[@]}"
anon "${TXT[@]}" CHANGES.md xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase4_arm21s_env_cfg.py xterra_loco/mjlab/rl/joint_bc.py
redact "${TXT[@]}" "${NEWT[@]}"
git checkout -q HEAD -- scripts/collab_tools/slurm_job.sbatch   # unchanged cluster job file: keep the tracked copy
# ---------------- scans ----------------
ADD=(CHANGES.md scripts/collab_tools plans docs/codex_rounds_3dec runs/m18v_4724 runs/m20b_5033 runs/m22_5342
     xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase4_arm21s_env_cfg.py xterra_loco/mjlab/rl/joint_bc.py)
git add -N "${ADD[@]}" >> "$LOG" 2>&1
mapfile -t CH < <(git diff --name-only; git diff --cached --name-only)
printf '%s\n' "${CH[@]}" | sort -u | grep -v '^$' > "$T/own_fast_4dec_files.txt"
say "files in the commit: $(wc -l < "$T/own_fast_4dec_files.txt")  ($(tr '\n' '\0' < "$T/own_fast_4dec_files.txt" | xargs -0 du -cm 2>/dev/null | tail -1 | cut -f1) MB)"
grep -v "\.pt$\|\.zip$" "$T/own_fast_4dec_files.txt" | tr '\n' '\0' | xargs -0 grep -InE "\b(the team lead|teammate A|teammate B|teammate C|a teammate|a teammate|the team lead|ub|the organiser)\b|narmety_vamshi/|@gmail\.com|[Ii][Ii][Tt] [A-Z][a-z]+" 2>/dev/null | grep -v "Inter IIT\|inter iit\|IIT Tech" > "$T/own_fast_4dec_names.txt"
say "name scan hits: $(wc -l < "$T/own_fast_4dec_names.txt")"; head -8 "$T/own_fast_4dec_names.txt" | cut -c1-200
grep -v "\.pt$\|\.zip$" "$T/own_fast_4dec_files.txt" | tr '\n' '\0' | xargs -0 grep -IlE "(passw(or)?d[\"' ]*[:=]|BEGIN (RSA|OPENSSH|EC) PRIVATE|ghp_[A-Za-z0-9]{20})" 2>/dev/null > "$T/own_fast_4dec_secrets.txt"
say "secret-looking files: $(wc -l < "$T/own_fast_4dec_secrets.txt")"; head -5 "$T/own_fast_4dec_secrets.txt"
BIG=$(tr '\n' '\0' < "$T/own_fast_4dec_files.txt" | xargs -0 -I{} find {} -maxdepth 0 -size +95M 2>/dev/null | wc -l); say "files over 95 MB: $BIG"
if [ "$MODE" != go ]; then git reset -q; say "DRY RUN: nothing committed, nothing pushed (the copied files stay in the working tree)"; say OWN_FAST_4DEC_DRY_DONE; exit 0; fi
[ "$(wc -l < "$T/own_fast_4dec_names.txt")" = "0" ] || { say "names left - stopping before the commit"; git reset -q; exit 1; }
[ "$(wc -l < "$T/own_fast_4dec_secrets.txt")" = "0" ] || { say "secret-looking match - stopping before the commit"; git reset -q; exit 1; }
[ "$BIG" = "0" ] || { say "a file over 95 MB - stopping"; git reset -q; exit 1; }
git add --ignore-removal "${ADD[@]}" >> "$LOG" 2>&1
[ "$(git diff --cached --name-only --diff-filter=D | wc -l)" = "0" ] || { say "deletions got staged - stopping"; git reset -q; exit 1; }
say "staged: $(git diff --cached --name-only | wc -l) files"
git commit -q -m "3-4 Dec: m18v 4724 (slopes), m20b 5033 (smoother calves), m22 5342 (drifting delay); objectives 1-4 tools, plans, training code" \
  -m "runs/: packages m18v_4724, m20b_5033, m22_5342 (final.pt, final_weights.pt, agent.yaml, deploy.yaml, MODEL_CARD.md). xterra_loco: phase4_arm21s_env_cfg.py and rl/joint_bc.py as on the training machine at the m22 run (slope options, row masks, drifting-delay switches). plans/: objective 2 walkthrough, objective 3 and 4 plans, slope paper, terrain and calm-gait plans. docs/codex_rounds_3dec/: planning rounds 210-235, the objective list, the autopilot log. scripts/collab_tools/: tools of objectives 1-4, slope study, stage runner and teacher builders. CHANGES.md: section 3-4 Dec. submission/ unchanged (m17a 4415)." \
  -m "Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>" >> "$LOG" 2>&1 || { say "COMMIT FAILED"; tail -5 "$LOG"; exit 1; }
git push origin own-fast >> "$LOG" 2>&1 || { say "PUSH FAILED"; tail -5 "$LOG"; exit 1; }
git fetch -q origin own-fast
{ git log --oneline -2; echo "ahead $(git rev-list --count origin/own-fast..HEAD) behind $(git rev-list --count HEAD..origin/own-fast)"; git status --porcelain | grep -vc "ANONYMISE_REPORT"; } | tee -a "$LOG"
say OWN_FAST_4DEC_DONE
