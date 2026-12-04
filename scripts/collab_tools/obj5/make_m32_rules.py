"""m32_rules100.sh from m31_rules100.sh (laptop motor-rule check of the +100 checkpoint), plus seed 9 at W34."""
import os
H = os.path.dirname(os.path.abspath(__file__))
s = open(os.path.join(H, "m31_rules100.sh"), encoding="utf-8").read().replace("m31", "m32").replace("M31R100", "M32R100")
s = s.replace("run subon m32_6100 33 0 1 & run subon m32_6100 35 0 1 & wait",
              "run subon m32_6100 33 0 1 & run subon m32_6100 35 0 1 & wait\nrun subon m32_6100 34 0 9 & wait")
s = s.replace("$R2/m32_6100/subon_w35_l0_s1\n", "$R2/m32_6100/subon_w35_l0_s1 $R2/m32_6100/subon_w34_l0_s9\n")
open(os.path.join(H, "m32_rules100.sh"), "w", encoding="utf-8", newline="\n").write(s)
print(s)
