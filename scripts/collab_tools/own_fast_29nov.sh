#!/usr/bin/env bash
# Local (29 Nov night; the team lead: "yeah push and it should have all our work till now").
# Into the worktree D:\inter iit\own-fast (branch own-fast), TWO commits, then one push to origin/own-fast:
#   commit 1: the 285 files of the name clean-up, exactly as they are in the working tree (tracked changes only)
#   commit 2: the work of 29 Nov:
#     scripts/collab_tools/  every tool script / patch that is new or changed since the last sync (unchanged files keep
#                            their cleaned copy)
#     plans/speed_final_plan.md, docs/codex_rounds_29nov/ (replies 181-190), runs/results_29nov/ (result tables)
#     runs/<package>: s3a 2240, s3b 2260, s3c 2260, s3d 2270 (+ zip), m1 2340, m1 2460, the donor tqwa 750, the
#                     hand-over teacher jit; runs/README_29nov.md; CHANGES.md section
#   every copied text file gets the same name replacement as the clean-up; then a name scan and a secret scan must be
#   empty or the script stops BEFORE commit 2.
# Usage: own_fast_29nov.sh dry   (everything except commit / push; prints what would be staged)
#        own_fast_29nov.sh go
# Log: tools/own_fast_29nov.txt
set -u
MODE=${1:-dry}
T="/d/inter iit/collab/tools"; C="/d/inter iit/collab"; A="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds"; W="/d/inter iit/own-fast"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
LOG="$T/own_fast_29nov.txt"; : > "$LOG"
say() { echo "$@" | tee -a "$LOG"; }
anon() {   # same wording as the clean-up: capitalised names in prose only; lower-case path / label identifiers stay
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

# ---------------- commit 1: the clean-up ----------------
N1=$(git status --porcelain | grep -c '^ M')
say "commit 1: $N1 modified tracked files"
if false; then   # after the dry run the tree holds both parts, so ONE commit carries the clean-up and the work of 29 Nov
  git add -u >> "$LOG" 2>&1
  [ "$(git diff --cached --name-only --diff-filter=D | wc -l)" = "0" ] || { say "deletions got staged - stopping"; exit 1; }
  git commit -q -m "names removed from comments, docs and printed labels (neutral wording)" \
    -m "Personal names in prose, comments, docstrings and run READMEs are replaced by neutral wording (the team lead, teammate A-D). Identifiers that scripts depend on (remote folders, accounts, package labels) are unchanged." \
    -m "Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>" >> "$LOG" 2>&1 || { say "COMMIT 1 FAILED"; exit 1; }
  say "commit 1 done: $(git log -1 --format=%h)"
fi

# ---------------- copy the work of 29 Nov ----------------
mkdir -p scripts/collab_tools plans docs/codex_rounds_29nov runs/results_29nov
n=0; NEWT=()
for f in "$T"/*.sh "$T"/*.py "$T"/patch_*.txt "$T"/readme_*.txt "$T"/*.ps1 "$T"/*.sbatch; do
  [ -f "$f" ] || continue
  b=$(basename "$f")
  if git cat-file -e "$BASE:scripts/collab_tools/$b" 2>/dev/null && git show "$BASE:scripts/collab_tools/$b" | cmp -s - "$f"; then continue; fi
  cp "$f" "scripts/collab_tools/$b"; NEWT+=("scripts/collab_tools/$b"); n=$((n+1))
done
say "tool scripts new or changed since the last sync: $n"
[ "$n" -gt 0 ] && anon "${NEWT[@]}"
cp "$A/plans/speed_final_plan.md" plans/speed_final_plan.md
cp "$C"/18[1-9]_codex_reply.md "$C"/190_codex_reply.md docs/codex_rounds_29nov/ 2>/dev/null
( cd "$T" && find . -maxdepth 1 -type f -newermt "2026-11-28 20:00" \( -name "s3?_screen.txt" -o -name "s3?_copy.txt" -o -name "m1_screen.txt" -o -name "m1_copy.txt" -o -name "m?_screen.txt" -o -name "old*_dash.txt" -o -name "p[0-9]*_dash.txt" -o -name "t[0-9]_dash.txt" -o -name "egj_*.txt" -o -name "night_d12_*.txt" -o -name "ps_n36*.txt" -o -name "p1_m1_*.txt" -o -name "p1_clonew40.txt" -o -name "p1_s3b_2260.txt" -o -name "s4_blk_*.txt" -o -name "s3g_*.txt" \) -size -400k -print0 | xargs -0 -I{} cp {} "$W/runs/results_29nov/" )
say "result tables copied: $(ls runs/results_29nov | wc -l)"
cp "$T/own_fast_29nov_readme.md" runs/README_29nov.md
# packages from the checkpoint tars fetched from the GPU box
pk() {   # pk <run> <ckpt> <folder>
  local run=$1 ck=$2 dst=runs/$3 tz x=/tmp/claude_pk_$$ j r
  for tz in "$C"/runs_ub/claude_${run}_*.tgz; do tar tzf "$tz" 2>/dev/null | grep -q "model_${ck}_jit.pt" && break; tz=""; done
  [ -n "$tz" ] || { say "no tar with $run $ck"; return 1; }
  rm -rf $x; mkdir -p $x; tar xzf "$tz" -C $x --wildcards "*/model_${ck}.pt" "*/model_${ck}_jit.pt" "*/params/*" || return 1
  j=$(find $x -name "model_${ck}_jit.pt" | head -1); r=$(dirname "$j")
  rm -rf "$dst"; mkdir -p "$dst/params"
  cp "$r/model_${ck}.pt" "$r/model_${ck}_jit.pt" "$dst/"; cp "$r/params/agent.yaml" "$r/params/env.yaml" "$dst/params/"
  cp runs/all_obj/params/deploy.yaml "$dst/params/deploy.yaml"; rm -rf $x
  say "package $dst: $(md5sum "$dst/model_${ck}_jit.pt" | cut -c1-12)"
}
pk s3a 2240 s3a_2240_c70; pk s3b 2260 s3b_2260_c70; pk s3c 2260 s3c_2260_c70; pk m1 2340 m1_2340_c70; pk m1 2460 m1_2460_c70
rm -rf runs/s3d_2270; cp -r "$A/runs/s3d_2270" runs/s3d_2270; cp "$A/runs/s3d_2270.zip" runs/s3d_2270.zip
# donor and teacher from Mars (small files)
rm -rf runs/tqwa_750_c70 runs/teacher_m1_handover; mkdir -p runs/tqwa_750_c70 runs/teacher_m1_handover
scp -q -r $K mars@10.61.0.192:claude_stab/ckpt/pkg_tqwa_750_c70/model_jit.pt mars@10.61.0.192:claude_stab/ckpt/pkg_tqwa_750_c70/params runs/tqwa_750_c70/ || say "note: donor package not fetched"
scp -q $K "mars@10.61.0.192:claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-11-26_17-39-17_tqwa/model_750.pt" runs/tqwa_750_c70/ || say "note: donor checkpoint not fetched"
scp -q $K mars@10.61.0.192:claude_stab/ckpt/pkg_ps_tmz1/model_jit.pt mars@10.61.0.192:claude_stab/ckpt/pkg_ps_tmz1/spec.txt runs/teacher_m1_handover/ || say "note: teacher jit not fetched"
cat "$T/own_fast_29nov_changes.md" > /tmp/claude_changes_add.md
grep -q "speed stage 3, the clone line re-screened" CHANGES.md || cat /tmp/claude_changes_add.md >> CHANGES.md
# name replacement + path redaction on every copied TEXT file outside scripts/
mapfile -t TXT < <(find plans/speed_final_plan.md docs/codex_rounds_29nov runs/results_29nov runs/README_29nov.md runs/s3a_2240_c70 runs/s3b_2260_c70 runs/s3c_2260_c70 runs/s3d_2270 runs/m1_2340_c70 runs/m1_2460_c70 runs/tqwa_750_c70 runs/teacher_m1_handover -type f \( -name "*.md" -o -name "*.txt" -o -name "*.yaml" \))
anon "${TXT[@]}" CHANGES.md; redact "${TXT[@]}"
# ---------------- scans (must be clean) ----------------
git add -N scripts/collab_tools plans docs/codex_rounds_29nov runs/results_29nov runs/README_29nov.md runs/s3a_2240_c70 runs/s3b_2260_c70 runs/s3c_2260_c70 runs/s3d_2270 runs/s3d_2270.zip runs/m1_2340_c70 runs/m1_2460_c70 runs/tqwa_750_c70 runs/teacher_m1_handover 2>/dev/null
mapfile -t CH < <(git diff --name-only; git diff --cached --name-only)
printf '%s\n' "${CH[@]}" | sort -u > "$T/own_fast_29nov_files.txt"
say "files in commit 2: $(wc -l < "$T/own_fast_29nov_files.txt")  ($(du -cm $(grep -v '^$' "$T/own_fast_29nov_files.txt" | tr '\n' ' ') 2>/dev/null | tail -1 | cut -f1) MB)"
grep -v "\.pt$\|\.zip$" "$T/own_fast_29nov_files.txt" | tr '\n' '\0' | xargs -0 grep -InE "\b(the team lead|teammate A|teammate B|teammate C|a teammate|a teammate|the team lead|ub|the organiser)\b|narmety_vamshi/|@gmail\.com|[Ii][Ii][Tt] [A-Z][a-z]+" 2>/dev/null | grep -v "Inter IIT\|inter iit\|IIT Tech\|narmety_vamshi/soumil_claude\|narmety_vamshi@" > "$T/own_fast_29nov_names.txt"   # the GPU box login and folder are functional: left, as in the clean-up
say "name scan hits in commit 2 files: $(wc -l < "$T/own_fast_29nov_names.txt")"; head -8 "$T/own_fast_29nov_names.txt" | cut -c1-200
grep -v "\.pt$\|\.zip$" "$T/own_fast_29nov_files.txt" | tr '\n' '\0' | xargs -0 grep -IlE "(passw(or)?d[\"' ]*[:=]|BEGIN (RSA|OPENSSH|EC) PRIVATE|ghp_[A-Za-z0-9]{20})" 2>/dev/null > "$T/own_fast_29nov_secrets.txt"
say "secret-looking files: $(wc -l < "$T/own_fast_29nov_secrets.txt")"; head -5 "$T/own_fast_29nov_secrets.txt"
BIG=$(grep -v '^$' "$T/own_fast_29nov_files.txt" | tr '\n' '\0' | xargs -0 -I{} find {} -maxdepth 0 -size +95M 2>/dev/null | wc -l); say "files over 95 MB: $BIG"
if [ "$MODE" != go ]; then git reset -q; say "DRY RUN: nothing committed, nothing pushed (the copied files stay in the working tree)"; say OWN_FAST_29NOV_DRY_DONE; exit 0; fi
[ "$(wc -l < "$T/own_fast_29nov_names.txt")" = "0" ] || { say "names left - stopping before commit 2"; git reset -q; exit 1; }
[ "$(wc -l < "$T/own_fast_29nov_secrets.txt")" = "0" ] || { say "secret-looking match - stopping before commit 2"; git reset -q; exit 1; }
[ "$BIG" = "0" ] || { say "a file over 95 MB - stopping"; git reset -q; exit 1; }
git add -u >> "$LOG" 2>&1
git add --ignore-removal CHANGES.md scripts/collab_tools plans docs/codex_rounds_29nov runs/results_29nov runs/README_29nov.md runs/s3a_2240_c70 runs/s3b_2260_c70 runs/s3c_2260_c70 runs/s3d_2270 runs/s3d_2270.zip runs/m1_2340_c70 runs/m1_2460_c70 runs/tqwa_750_c70 runs/teacher_m1_handover >> "$LOG" 2>&1
[ "$(git diff --cached --name-only --diff-filter=D | wc -l)" = "0" ] || { say "deletions got staged - stopping"; exit 1; }
say "staged for commit 2: $(git diff --cached --name-only | wc -l) files"
git commit -q -m "29 Nov: names removed from prose; speed stage 3 runs, the merged 6.5 m/s network m1, tools, plan and result tables" \
  -m "Names: personal names in comments, docstrings, docs and run READMEs are replaced by neutral wording (the team lead, teammate A-D) in 285 existing files and in everything added here; identifiers that scripts depend on (remote folders, the GPU box login, package labels) are unchanged." \
  -m "runs/: s3a 2240, s3b 2260, s3c 2260, s3d 2270 (+ zip), m1 2340 and m1 2460 (p2 + the 26 Nov fast sprint in one trained network, 6.56 / 6.52 m/s), the donor network tqwa 750 and the hand-over teacher jit; runs/README_29nov.md; runs/results_29nov/ (dash, obstacle, battery and posture tables). scripts/collab_tools: every tool and patch that is new or changed (stage 3 trainer block with the flat-row label mask and copy diagnostics, Slurm launch files, mixwrap / soup tools, chains). plans/speed_final_plan.md, CHANGES.md section, Codex replies 181-190." \
  -m "Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>" >> "$LOG" 2>&1 || { say "COMMIT 2 FAILED"; tail -5 "$LOG"; exit 1; }
git push origin own-fast >> "$LOG" 2>&1 || { say "PUSH FAILED"; tail -5 "$LOG"; exit 1; }
git fetch -q origin own-fast
{ git log --oneline -3; echo "ahead $(git rev-list --count origin/own-fast..HEAD) behind $(git rev-list --count HEAD..origin/own-fast)"; git status --porcelain | grep -vc "ANONYMISE_REPORT" ; } | tee -a "$LOG"
say OWN_FAST_29NOV_DONE
