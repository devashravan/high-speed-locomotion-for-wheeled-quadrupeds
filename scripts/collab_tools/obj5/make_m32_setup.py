"""Write m32_setup.sh from m31_setup.sh: joint_bc gets patch_m32.py after patch_m29.py, the stage is named m32, the
stage env adds XT_M32_HOLDFIX (6th argument). Also m32_eval.sh / m32_check100.sh from the m31 versions."""
import os
H = os.path.dirname(os.path.abspath(__file__))
s = open(os.path.join(H, "m31_setup.sh"), encoding="utf-8").read()
s = s.replace('$PY $C/patch_m29.py $B.m28tmp $B\n', '$PY $C/patch_m29.py $B.m28tmp $B.m29tmp\n$PY $C/patch_m32.py $B.m29tmp $B\n')
s = s.replace('rm -f $E.m28tmp $E.m30tmp $B.m28tmp', 'rm -f $E.m28tmp $E.m30tmp $B.m28tmp $B.m29tmp')
s = s.replace('MODE=${1:-smoke}; START=$2; TJ=$3; GAP=$4; ITERS=${5:-400}',
              'MODE=${1:-smoke}; START=$2; TJ=$3; GAP=$4; ITERS=${5:-400}; HF=$6')
s = s.replace('export XT_M31_GAP="$GAP"\n', 'export XT_M31_GAP="$GAP"\nexport XT_M32_HOLDFIX="$HF"\n')
s = s.replace("m31smk", "m32smk").replace("claude_m31", "claude_m32").replace("m31smoke.log", "m32smoke.log")
s = s.replace("m31.env", "m32.env").replace("m31.log", "m32.log").replace("m31_teacher.pt", "m32_teacher.pt")
s = s.replace('STAGE_RUN_NAME="m31"', 'STAGE_RUN_NAME="m32"').replace('XT_D2_RUN="m31"', 'XT_D2_RUN="m32"')
s = s.replace("train/run_stage.sh m31 ", "train/run_stage.sh m32 ")
s = s.replace("# m31 (4 Dec night, objective 5 stage 2)", "# m32 (4 Dec night, objective 5 stage 2b: m31 + held-row corrections XT_M32_HOLDFIX)")
s = s.replace('grep -a "INFO\\] m3', 'grep -a "INFO\\] m3\\|m32')
s = s.replace('"d2_rmse_pteach_wheels"; do', '"d2_rmse_pteach_wheels" "d2_frac_m32_hold" "d2_frac_m32_cap" "d2_frac_m32_trim"; do')
s = s.replace("# Usage: bash m31_setup.sh", "# Usage: bash m32_setup.sh").replace('[iters]', '[iters] "<HOLDFIX>"')
open(os.path.join(H, "m32_setup.sh"), "w", encoding="utf-8", newline="\n").write(s)
for src, dst in (("m31_eval.sh", "m32_eval.sh"), ("m31_check100.sh", "m32_check100.sh")):
    t = open(os.path.join(H, src), encoding="utf-8").read()
    t = t.replace("M31_EVAL_EXIT", "M32_EVAL_EXIT").replace("M31_C100_EXIT", "M32_C100_EXIT").replace("m31", "m32")
    open(os.path.join(H, dst), "w", encoding="utf-8", newline="\n").write(t)
print(s)
