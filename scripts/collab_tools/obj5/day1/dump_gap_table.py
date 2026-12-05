import json
src = r"C:\Users\acer\.claude\projects\D--inter-iit-high-speed-locomotion-for-wheeled-quadrupeds\ff621a70-5d03-44bd-a067-e0b7e04d9f1d.jsonl"
hits = []
for line in open(src, encoding="utf-8"):
    try:
        o = json.loads(line)
    except Exception:
        continue
    m = o.get("message") or {}
    if m.get("role") != "assistant":
        continue
    c = m.get("content")
    if isinstance(c, str):
        texts = [c]
    else:
        texts = [b.get("text", "") for b in (c or []) if isinstance(b, dict) and b.get("type") == "text"]
    for t in texts:
        if "ot looked at" in t or "Not closed" in t or "not closed" in t:
            hits.append(t)
with open(r"D:\inter iit\collab\obj5\day1\gap_table_prev.md", "w", encoding="utf-8") as f:
    f.write(("\n\n=====\n\n").join(hits[-2:]))
print(len(hits))
