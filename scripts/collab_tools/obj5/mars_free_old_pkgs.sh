#!/usr/bin/env bash
# 4 Dec (m27 setup): Mars disk at 708 MB (< 700 MB rule margin for a 400-update run). Stream my own eval packages older
# than 7 days (263 dirs, ~2.6 GB, all ~/claude_stab/ckpt/pkg_*, made before 27 Nov) to the laptop as one tar, check
# the tar lists every directory and every file size matches, then delete them on Mars.
set -e
K=~/.ssh/mars_claude; M=mars@10.61.0.192
OUT="/d/inter iit/collab/m16/mars_runs/old_pkgs_before_27nov.tar"
ssh -i $K $M 'cd ~/claude_stab/ckpt && tar cf - -T ~/claude_stab/old_pkgs_7d.txt' > "$OUT"
ls -la "$OUT"
tar tvf "$OUT" | awk '$1 !~ /^d/ {print $3, $6}' | sort -k2 > /tmp/local_list.txt
ssh -i $K $M 'cd ~/claude_stab/ckpt && find $(cat ~/claude_stab/old_pkgs_7d.txt) -type f -printf "%s %p\n"' | sort -k2 > /tmp/remote_list.txt
if diff -q /tmp/local_list.txt /tmp/remote_list.txt > /dev/null; then
  echo "tar matches Mars: $(wc -l < /tmp/local_list.txt) files"
  ssh -i $K $M 'cd ~/claude_stab/ckpt && xargs rm -rf < ~/claude_stab/old_pkgs_7d.txt && df -Pm / | tail -1'
  echo FREED
else
  echo "MISMATCH, nothing deleted"; diff /tmp/local_list.txt /tmp/remote_list.txt | head
fi
