#!/usr/bin/env bash
# Mars: final verdict of one polish checkpoint against the STAMPED Stab2-250 baseline (Codex r37-r39 rules).
#  1. measured-law standing 100 m of THIS checkpoint (the watcher's run): finite, no fall / self-contact, <= 18.34 s;
#  2. rubric audits (step with rolling cases | 0.5 s ramp | 1.0 s ramp) next to the baseline's;
#  3. loaded sweeps on both uneven decks.
# Usage: polish_verdict.sh <run> <N>     (baseline dirs: audit_base_stab2_250[_ramp05|_ramp10], gate_base_stab2_250)
set -u
RUN="$1"; N="$2"
S="$HOME/claude_stab/speed"; T="$HOME/claude_stab/tools"; PY="$HOME/venvs/dhav/bin/python"
R=$(ls -d "$HOME/claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/"*_"$RUN" 2>/dev/null | tail -1)
echo "##### $RUN checkpoint $N ($(sha256sum "$R/model_${N}_jit.pt" | cut -c1-16)); audit stamps: $(cat "$S/audit_${RUN}_$N/STAMP" 2>/dev/null)"
"$PY" - "$S/dashM_${RUN}_$N/metrics.json" <<'EOF'
import json, math, sys
try:
    m = json.load(open(sys.argv[1]))["metrics"]
    t = m.get("run_time_s")
    ok = bool(m.get("completed")) and not m.get("fell") and not m.get("self_collision") and t is not None \
        and math.isfinite(t) and t <= 18.34
    print(f"1 measured 100 m: {t:.2f} s, fell {bool(m.get('fell'))}, self-contact {bool(m.get('self_collision'))}, "
          f"held {m.get('vx_held', float('nan')):.2f} m/s, peak {m.get('speed_peak', float('nan')):.2f} m/s"
          f" -> <= 18.34 s: {'PASS' if ok else 'FAIL'}")
except Exception as e:
    print(f"1 measured 100 m: no valid record ({e}) -> FAIL")
EOF
cd "$S" && "$PY" "$T/deploy_audit.py" audit_base_stab2_250 "audit_${RUN}_$N" audit_base_stab2_250_ramp05 \
    "audit_${RUN}_${N}_ramp05" audit_base_stab2_250_ramp10 "audit_${RUN}_${N}_ramp10"
"$PY" "$T/load_gate.py" "$S/gate_base_stab2_250" "$S/gate_${RUN}_$N"
