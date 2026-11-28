"""One-off: make stride_teacher.py TorchScript-safe (module constants as attributes)."""
p = r"D:\inter iit\collab\tools\stride_teacher.py"
s = open(p, encoding="utf-8").read()
s = s.replace("        self.gov, self.xcap, self.jcap = gov, xcap, jcap\n",
              "        self.gov, self.xcap, self.jcap = gov, xcap, jcap\n        self.l1, self.l2, self.lam2 = L1, L2, LAM2\n")
a, b = s.index("    def forward"), s.index("if __name__")
body = s[a:b]
body = body.replace("-L1 * s1 - L2 * s12", "-self.l1 * s1 - self.l2 * s12")
body = body.replace("-L1 * c1 - L2 * c12, -L2 * c12", "-self.l1 * c1 - self.l2 * c12, -self.l2 * c12")
body = body.replace("L1 * s1 + L2 * s12, L2 * s12", "self.l1 * s1 + self.l2 * s12, self.l2 * s12")
body = body.replace("+ LAM2", "+ self.lam2")
s = s[:a] + body + s[b:]
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("left:", [k for k in ("L1 ", "L2 ", "LAM2") if k in body])
