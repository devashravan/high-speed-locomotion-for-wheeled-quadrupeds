#!/usr/bin/env bash
# package.sh <model_N.pt> <cap m/s> <out_dir> : morning deliverable of one checkpoint.
# Copies model_N.pt + model_N_jit.pt + params/, then sets ONLY twist_command.lin_vel_x's upper bound in
# the copied deploy.yaml to <cap> (byte-level, line endings kept; gains / actuators untouched: the team lead's
# rule), and prints the diff (must be one line) + sha256.
set -eu
PT="$1"; CAP="$2"; OUT="$3"
D=$(dirname "$PT"); N=$(basename "$PT" .pt)
mkdir -p "$OUT"
cp "$PT" "$OUT/"; cp "$D/${N}_jit.pt" "$OUT/"; cp -r "$D/params" "$OUT/params"
echo "source: $D" > "$OUT/SOURCE.txt"
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
"$PY" - "$OUT/params/deploy.yaml" "$CAP" <<'EOF'
import re, sys
p, cap = sys.argv[1], sys.argv[2]
b = open(p, "rb").read()
m = re.search(rb"(twist_command:\r?\n  lin_vel_x:\r?\n  - [-0-9.]+\r?\n  - )([-0-9.]+)", b)
assert m, "twist_command.lin_vel_x block not found"
open(p, "wb").write(b[:m.start(2)] + cap.encode() + b[m.end(2):])
print(f"lin_vel_x upper {m.group(2).decode()} -> {cap}")
EOF
diff "$D/params/deploy.yaml" "$OUT/params/deploy.yaml" || true
sha256sum "$OUT/$N.pt" "$OUT/${N}_jit.pt" "$OUT/params/deploy.yaml"
