#!/usr/bin/env bash
# Local (29 Nov; the team lead: "lets abandon command correction, build new zip file"): the final package = p2 @2160 exactly as
# trained. The earlier all_obj (with the command correction) is deleted first.  -> repo runs/all_obj/, runs/all_obj.zip
R="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/runs"
S="$R/p2_2160_c70"; D="$R/all_obj"
for f in model_2160_jit.pt model_2160.pt README.txt params/deploy.yaml params/agent.yaml; do [ -f "$S/$f" ] || { echo "missing $S/$f"; exit 1; }; done
rm -rf "$D"; rm -f "$R/all_obj.zip"
mkdir -p "$D"
cp "$S/model_2160_jit.pt" "$S/model_2160.pt" "$D/"
cp -r "$S/params" "$D/params"
{
  cat "/d/inter iit/collab/tools/readme_all_obj_head.txt"
  echo
  echo "----- README of the p2 @2160 package as written on 28 Nov -----"
  cat "$S/README.txt"
} > "$D/README.txt"
cd "$R"
python -m zipfile -c all_obj.zip all_obj
python -m zipfile -l all_obj.zip
sha256sum all_obj/model_2160_jit.pt | cut -c1-16,65-
ls -la all_obj.zip
echo ALL_OBJ_DONE
