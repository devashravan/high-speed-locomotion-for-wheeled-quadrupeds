"""Append the night-4dec-results line to the memory index (fixed text)."""
p = r"C:\Users\acer\.claude\projects\D--inter-iit-high-speed-locomotion-for-wheeled-quadrupeds\memory\MEMORY.md"
line = ("- [Night 4->5 Dec results](night-4dec-results.md) — m30 fast but fails gap + motor rules; m34 @6399 meets both "
        "motor rules, gap near m26, 0.3-0.4 s slower; mechanisms (blend, front-knee overspeed, caps) and fixes")
s = open(p, encoding="utf-8").read()
if "night-4dec-results.md" not in s:
    open(p, "a", encoding="utf-8").write(line + "\n")
print("ok")
