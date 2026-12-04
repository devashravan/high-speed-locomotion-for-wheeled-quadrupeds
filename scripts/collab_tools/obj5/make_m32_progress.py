import os
H = os.path.dirname(os.path.abspath(__file__))
s = open(os.path.join(H, "m31_progress.sh"), encoding="utf-8").read().replace("m31", "m32")
s = s.replace('m30_flex_over_share; do', 'm30_flex_over_share d2_frac_m32_cap d2_frac_m32_trim d2_rmse_m32_hold_wheels d2_rmse_m32_cap_wheels; do')
open(os.path.join(H, "m32_progress.sh"), "w", encoding="utf-8", newline="\n").write(s)
print("ok")
