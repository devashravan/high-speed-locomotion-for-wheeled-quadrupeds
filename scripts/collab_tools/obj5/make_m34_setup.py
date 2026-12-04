"""m34_setup.sh (+ eval / check100 / progress / rules100) from the m33 versions: env patch chain gets patch_m34.py after
patch_m31.py; stage env adds XT_M34_W_FEXT / XT_M34_FEXT_WIDTH / XT_M34_FEXT_ONSET (8th argument "w,width,onset")."""
import os
H = os.path.dirname(os.path.abspath(__file__))
s = open(os.path.join(H, "m33_setup.sh"), encoding="utf-8").read()
s = s.replace("m33", "m34").replace("M33", "M34")
s = s.replace('$PY $C/patch_m31.py $E.m30tmp $E\n', '$PY $C/patch_m31.py $E.m30tmp $E.m31tmp\n$PY $C/patch_m34.py $E.m31tmp $E\n')
s = s.replace('rm -f $E.m28tmp $E.m30tmp', 'rm -f $E.m28tmp $E.m30tmp $E.m31tmp')
s = s.replace('HF=$6; WB=$7', 'HF=$6; WB=$7; FX=$8')
s = s.replace('export XT_W9_WB="$WB"\n',
              'export XT_W9_WB="$WB"\nexport XT_M34_W_FEXT="$(echo $FX | cut -d, -f1)"\n'
              'export XT_M34_FEXT_WIDTH="$(echo $FX | cut -d, -f2)"\nexport XT_M34_FEXT_ONSET="$(echo $FX | cut -d, -f3)"\n')
s = s.replace("objective 5 stage 2c: m32 + student wheel hinge XT_W9_WB", "objective 5 stage 2d: m33 + front-knee extension hinge XT_M34; m32 + student wheel hinge XT_W9_WB")
s = s.replace('"w9_on_frac" "w9_excess" "w9_alpha"', '"w9_on_frac" "w9_excess" "w9_alpha" "m34_fext_over_share" "m34_fext:"')
open(os.path.join(H, "m34_setup.sh"), "w", encoding="utf-8", newline="\n").write(s)
for src, dst in (("m33_eval.sh", "m34_eval.sh"), ("m33_check100.sh", "m34_check100.sh"), ("m33_progress.sh", "m34_progress.sh"),
                 ("m33_rules100.sh", "m34_rules100.sh")):
    t = open(os.path.join(H, src), encoding="utf-8").read().replace("m33", "m34").replace("M33", "M34")
    t = t.replace("w9_on_frac w9_excess w9_alpha", "w9_on_frac w9_excess w9_alpha m34_fext_over_share m34_fext_excess")
    open(os.path.join(H, dst), "w", encoding="utf-8", newline="\n").write(t)
print([l for l in s.splitlines() if "patch_m" in l or "XT_M34" in l or "XT_W9" in l or "FX=" in l])
