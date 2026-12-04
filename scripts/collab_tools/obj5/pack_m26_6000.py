import os, re, shutil
R = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\runs"
src = open(os.path.join(R, "m26_6050", "README.md"), encoding="utf-8").read()
head = """# m26 @6000 — BEST m26 checkpoint (objective 5, wheel actual max speed 33-35 rad/s)

Chosen 4 Dec ~04:40 from the full 12-seed battery (W 35 / 34 / 33, every zero5 cell) on all saved m26 checkpoints:

| ckpt | failures (of 468) | self-contacts | falls | unfinished | dash failures | blocks failures | 100 m W 35/34/33 (s) | peak W 35/34/33 | slope 15 up W 34 |
|---|---|---|---|---|---|---|---|---|---|
| 5700 | 8 | 4 | 3 | 1 | 0 | 8 | 17.28/17.52/17.79 | 6.542/6.466/6.390 | 2.98 |
| 5800 | 8 | 4 | 3 | 1 | 1 | 7 | 17.31/17.60/17.83 | 6.530/6.442/6.373 | 2.90 |
| 5900 | 12 | 4 | 3 | 5 | 0 | 12 | 17.31/17.55/17.83 | 6.526/6.450/6.362 | 2.89 |
| **6000** | **5** | **2** | **1** | 2 | **0** | **5** | **17.27/17.51/17.80** | **6.545/6.470/6.374** | 2.90 |
| 6050 (final) | 11 | 5 | 0 | 6 | 1 | 10 | 17.33/17.55/17.81 | 6.538/6.453/6.379 | 2.88 |

@6000: 20 ms dash 17.99 / 18.18 / 18.41 s, min wheel gap 250 mm, wheel above W 18 / 20 / 22 % of the dash.
Known weaknesses: stride stops below W ~30 (rolling only), slow launch (first leg lift ~1.0-1.2 s after a 0 -> 7
command, 3 -> 6 m/s takes ~3.2 s), fails the 95 % / 35 % motor rule.

"""
body = src[src.index("## Files"):src.index("## Status")]
body = body.replace("model_6050", "model_6000").replace("`alt_5900/model_5900_jit.pt` | earlier iteration, md5 `6e80c75cef7cbdb744e8336494b15a88` (evaluated next to the final) |\n| ", "")
body = re.sub(r"md5 `[0-9a-f]+` \(= `collab/obj5/pk/m26/final.pt`\)", "", body)
open(os.path.join(R, "m26_6000", "README.md"), "w", encoding="utf-8", newline="\n").write(head + body)
shutil.copy(os.path.join(R, "m26_6000", "model_6000_jit.pt"), os.path.join(R, "m26_6000", "final.pt"))
os.chdir(R)
shutil.make_archive("m26_6000", "zip", ".", "m26_6000")
print(open(os.path.join(R, "m26_6000", "README.md"), encoding="utf-8").read()[-1600:])
