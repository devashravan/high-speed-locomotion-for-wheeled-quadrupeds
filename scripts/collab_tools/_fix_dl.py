p = "deltalat.py"
s = open(p, encoding="utf-8").read()
old = "        cyd = cy.clamp(-self.ycap, self.ycap)                            # the donor never sees more than YCAP sideways\n"
new = "        cyd = cy * (1.0 - g * self.hy) + g * self.hy * cy.clamp(-self.ycap, self.ycap)   # gated: the donor never sees more than YCAP sideways\n"
assert old in s
s = s.replace(old, new)
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("fixed")
