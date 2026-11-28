#!/usr/bin/env bash
# Mars: recompute the Stab2-250 baseline with the stamped tools (Codex r39: validate baseline provenance):
# rubric audits at step / 0.5 s / 1.0 s ramps and the loaded sweeps on both decks, into fresh dirs.
# Usage: refresh_base.sh [jobs=10]
set -u
J="${1:-10}"
S="$HOME/claude_stab/speed"; T="$HOME/claude_stab/tools"
P="$HOME/claude_stab/ckpt/pkg_stab2_250_cap6/model_250_jit.pt"
bash "$T/deploy_audit.sh" "$P" "$S/audit_base_stab2_250" measured "$J" > "$S/audit_base_stab2_250.txt" 2>&1
AUD_EXTRA="--ramp-s 0.5" bash "$T/deploy_audit.sh" "$P" "$S/audit_base_stab2_250_ramp05" measured "$J" > "$S/audit_base_stab2_250_ramp05.txt" 2>&1
AUD_EXTRA="--ramp-s 1.0" bash "$T/deploy_audit.sh" "$P" "$S/audit_base_stab2_250_ramp10" measured "$J" > "$S/audit_base_stab2_250_ramp10.txt" 2>&1
bash "$T/load_gate.sh" "$P" "$S/gate_base_stab2_250" "$J" > /dev/null 2>&1
echo "base refreshed $(date +%H:%M): $(sha256sum "$P" | cut -c1-16)" > "$S/base_refreshed.txt"
