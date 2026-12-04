"""Write m30_eval.sh from m29_eval.sh (same battery: W 35/34/33 all cells, dash at W 30/28/26, cmd 2-6 at W 28; 12
seeds), with every m29 name replaced by m30."""
import os
H = os.path.dirname(os.path.abspath(__file__))
s = open(os.path.join(H, "m29_eval.sh"), encoding="utf-8").read()
s = s.replace("M29_EVAL_EXIT", "M30_EVAL_EXIT").replace("m29", "m30")
s = s.replace("after m30 stage 1", "after m30 (X6 k3 teacher, own calf-hip termination, flexion hinge)")
open(os.path.join(H, "m30_eval.sh"), "w", encoding="utf-8", newline="\n").write(s)
print(s)
