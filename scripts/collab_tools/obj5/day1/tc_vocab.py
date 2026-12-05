import re, collections
rows = []
for line in open(r"C:\Users\acer\Desktop\TEST_CASES_1508.md", encoding="utf-8"):
    if line.startswith("| ") and not line.startswith("| #") and not line.startswith("| set"):
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(c) >= 7 and c[0].isdigit():
            rows.append(c)
voc = collections.Counter()
for c in rows:
    for tok in c[4].split(", "):
        voc[re.sub(r"[-+]?\d+(\.\d+)?", "#", tok)] += 1
with open(r"D:\inter iit\collab\obj5\day1\tc_vocab.txt", "w", encoding="utf-8") as f:
    f.write(f"{len(rows)} rows\n")
    for k, v in voc.most_common():
        f.write(f"{v:5d}  {k}\n")
