#!/usr/bin/env bash
# Local: finish runs/s3d_2270: deploy.yaml = the one the checkpoint was SCREENED with (runs/all_obj's, forward command
# limit 7.0; the run's own file says 4.25 on that one line, gains and actuator values are the same), then zip like
# runs/all_obj.zip and list both archives.
set -u
REPO="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds"; cd "$REPO/runs" || exit 1
if [ "${1:-}" = prep ]; then
  cp all_obj/params/deploy.yaml s3d_2270/params/deploy.yaml
  md5sum s3d_2270/params/deploy.yaml all_obj/params/deploy.yaml s3d_2270/model_2270_jit.pt s3d_2270/model_2270.pt
  echo "--- layout of all_obj.zip:"; unzip -l all_obj.zip | tail -9
  exit 0
fi
rm -f s3d_2270.zip
"/c/Windows/System32/tar.exe" -a -c -f s3d_2270.zip s3d_2270 || exit 1
unzip -l s3d_2270.zip | tail -9; ls -la s3d_2270.zip | cut -c24-90
unzip -p s3d_2270.zip s3d_2270/model_2270_jit.pt | md5sum
echo ZIP_DONE
