#!/usr/bin/env bash
# the team lead 27 Nov: "clear space from mars and unnecessary very old chkpts from local also if they are already on git".
# Mars (only ~/claude_stab/speed): remove the raw per-run traces (timeseries.npz, policy_io.npz, per-run logs) of
#   FINISHED screens; every metrics.json and every summary .txt stays, and so do the current objective's folders
#   (d1, d1_sweep, d1_trans, d2), checkpoints, packages and videos. Traces can be regenerated from the checkpoints.
# Local repo: remove only files under the four old runs/ folders that are tracked, unmodified and present in HEAD, with
#   HEAD contained in origin (so the exact bytes are on GitHub). Untracked checkpoints are not touched.
cd "D:/inter iit/collab/tools"
{
echo "######## MARS"
XT_HOST=mars bash mars_cmd.sh 'cd claude_stab/speed || exit 1; df -h / | tail -1; for d in deva_sweep s0_sweep c2 m1 stops m2 c1s_arpit_c3 c1s_c2a_1200 y_gate m1cmd m1pre m1arp hab_b1d_1076 p1 launch_teach wnl yaw_cand yaw_trans m2rec ys3_w0 tq1 sgate_teacher_arpit_c6 sgate_ys3c70 sgate_ys3c65; do [ -d "$d" ] || continue; a=$(du -sm "$d" | cut -f1); find "$d" \( -name "timeseries.npz" -o -name "policy_io.npz" -o -name "*.log" -o -name "*.err" \) -type f -delete; b=$(du -sm "$d" | cut -f1); echo "$d: $a -> $b MB, metrics kept: $(find "$d" -name metrics.json | wc -l)"; done; df -h / | tail -1'
echo
echo "######## LOCAL (tracked + unmodified + in pushed HEAD only)"
cd "D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds" || exit 1
if [ -z "$(git branch -r --contains HEAD 2>/dev/null)" ]; then echo "HEAD is not on the remote: nothing deleted"; else
  for d in runs/p2_run5 runs/p3_s1d runs/p3_s3 runs/p3_s5b; do
    n=0; kept=0
    while IFS= read -r f; do
      [ -f "$f" ] || continue
      if git cat-file -e "HEAD:$f" 2>/dev/null && git diff --quiet HEAD -- "$f"; then rm -f -- "$f" && n=$((n+1)); else kept=$((kept+1)); fi
    done < <(git ls-files "$d")
    echo "$d: removed $n tracked files, kept $kept (modified or not in HEAD); left on disk: $(ls -A "$d" 2>/dev/null | wc -l) entries, $(du -sm "$d" 2>/dev/null | cut -f1) MB"
  done
  echo "restore any of them with: git checkout HEAD -- runs/<folder>"
fi
} > clean_do.txt 2>&1
cat clean_do.txt
