"""Frame sheet of a saved evaluator video (1 Dec): N frames between T0 and T1 seconds, tiled COLS wide, written as jpg.
Usage: python frame_sheet.py <video.mp4> <out.jpg> [t0=4.0] [t1=5.0] [n=8] [cols=4] [scale=0.5] """
import sys

import imageio.v2 as imageio
import numpy as np

src, dst = sys.argv[1], sys.argv[2]
kv = dict(a.split("=", 1) for a in sys.argv[3:])
t0, t1, n, cols, sc = float(kv.get("t0", 4.0)), float(kv.get("t1", 5.0)), int(kv.get("n", 8)), int(kv.get("cols", 4)), float(kv.get("scale", 0.5))
rd = imageio.get_reader(src)
fps = rd.get_meta_data().get("fps", 50)
idx = np.linspace(t0 * fps, t1 * fps, n).round().astype(int)
frames = []
for i in idx:
    try:
        f = rd.get_data(int(i))
    except Exception:
        break
    st = max(int(round(1 / sc)), 1)
    frames.append(f[::st, ::st])
rows = []
for r in range(0, len(frames), cols):
    row = frames[r:r + cols]
    while len(row) < cols:
        row.append(np.zeros_like(frames[0]))
    rows.append(np.concatenate(row, axis=1))
imageio.imwrite(dst, np.concatenate(rows, axis=0), quality=85)
print("wrote", dst, len(frames), "frames at", [round(i / fps, 2) for i in idx[:len(frames)]])
