"""m34 resumes at 6100: its +100 checkpoint is model_6200. Re-point m34_check100.sh and m34_rules100.sh."""
import os
H = os.path.dirname(os.path.abspath(__file__))
for f in ("m34_check100.sh", "m34_rules100.sh"):
    p = os.path.join(H, f)
    s = open(p, encoding="utf-8").read().replace("6100", "6200")
    open(p, "w", encoding="utf-8", newline="\n").write(s)
    print(f, [l for l in s.splitlines() if "6200" in l][:3])
