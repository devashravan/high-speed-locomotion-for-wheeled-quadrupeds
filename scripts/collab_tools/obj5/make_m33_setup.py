"""m33_setup.sh / m33_eval.sh / m33_check100.sh / m33_progress.sh from the m32 versions; m33 adds the student wheel hinge
XT_W9_WB (7th argument) on top of m32."""
import os
H = os.path.dirname(os.path.abspath(__file__))
s = open(os.path.join(H, "m32_setup.sh"), encoding="utf-8").read()
s = s.replace("m32", "m33").replace("M32", "M33")
s = s.replace('ITERS=${5:-400}; HF=$6', 'ITERS=${5:-400}; HF=$6; WB=$7')
s = s.replace('export XT_M33_HOLDFIX="$HF"\n', 'export XT_M32_HOLDFIX="$HF"\nexport XT_W9_WB="$WB"\n')
s = s.replace("XT_M33_HOLDFIX", "XT_M32_HOLDFIX").replace("patch_m33.py", "patch_m32.py")
s = s.replace('"d2_frac_m33_hold" "d2_frac_m33_cap" "d2_frac_m33_trim"', '"d2_frac_m32_hold" "d2_frac_m32_cap" "w9_on_frac" "w9_excess" "w9_alpha"')
s = s.replace("objective 5 stage 2b: m31 + held-row corrections", "objective 5 stage 2c: m32 + student wheel hinge XT_W9_WB; m31 + held-row corrections")
open(os.path.join(H, "m33_setup.sh"), "w", encoding="utf-8", newline="\n").write(s)
for src, dst in (("m32_eval.sh", "m33_eval.sh"), ("m32_check100.sh", "m33_check100.sh"), ("m32_progress.sh", "m33_progress.sh"),
                 ("m32_rules100.sh", "m33_rules100.sh")):
    t = open(os.path.join(H, src), encoding="utf-8").read().replace("m32", "m33").replace("M32", "M33")
    t = t.replace("d2_frac_m33_cap d2_frac_m33_trim d2_rmse_m33_hold_wheels d2_rmse_m33_cap_wheels",
                  "d2_frac_m32_cap d2_frac_m32_trim w9_on_frac w9_excess w9_alpha")
    open(os.path.join(H, dst), "w", encoding="utf-8", newline="\n").write(t)
print([l for l in s.splitlines() if "patch_m" in l or "XT_W9" in l or "HOLDFIX" in l or "WB=" in l])
