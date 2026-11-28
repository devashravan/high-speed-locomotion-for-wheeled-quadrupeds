#!/usr/bin/env bash
# Local (28 Nov): rebuild runs/e6_2000_c70.zip with the README that carries the verification results; the README ends
# with the md5 of the deploy files and of the two model files. Also removes my first-pass battery folders (v2_*) on Mars.
cd "D:/inter iit/collab/tools"
REPO="D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds"
cp readme_e6_2000.txt /tmp/readme_e6_2000_full.txt
( cd "$REPO/runs/d2g_1528_c70/params" && md5sum deploy.yaml agent.yaml env.yaml ) >> /tmp/readme_e6_2000_full.txt
bash pkg_e.sh e6 2000 /tmp/readme_e6_2000_full.txt
tail -5 "$REPO/runs/e6_2000_c70/README.txt"
md5sum "$REPO/runs/e6_2000_c70.zip" "$REPO/runs/d2g_1528_c70.zip" | sed 's#D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/##'
bash mars_cmd.sh 'cd claude_stab; rm -rf speed/deva_sweep/v2_e6_2000_nz0_measured speed/deva_sweep/v2_d2g_1528_nz0_measured speed/deva_sweep_v2_*.log; md5sum ckpt/pkg_e6_2000_c70/model_jit.pt | cut -c1-32; df -Pm / | awk "NR==2 {print \$4 \" MB free\"}"'
echo REPKG_DONE
