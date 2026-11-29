"""Observation-history semantics check (ChatGPT Round 82, P0) on the evaluator / sim2sim deployment path
(teammate A's scripts/sim2sim_mujoco_dhav1w.py: _policy_input with deploy.yaml history_layout). Synthetic frames: value of term j,
frame t, component k = 1000 j + 100 t + k. Replays the evaluator's history update (backfill on the first tick, then
newest-first shift) for 8 ticks and checks the network input against the training layout (term-major, oldest first:
for each term, its 6 frames oldest -> newest). Usage: history_semantics.py <deploy.yaml>"""
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.expanduser("~/claude_stab/rith/scripts"))
import sim2sim_mujoco_dhav1w as drv  # noqa: E402

cfg = yaml.safe_load(open(sys.argv[1]))
layout = drv.resolve_history_layout(cfg)
dims = [3, 3, 3, 16, 16, 16, 3]
n1, H = sum(dims), int(cfg["history_size"])
assert n1 == cfg["num_one_step_obs"], (n1, cfg["num_one_step_obs"])


def frame(t):
    return np.concatenate([1000 * j + 100 * t + np.arange(d) for j, d in enumerate(dims)]).astype(np.float32)


def expected(t_now):
    frames = [max(t, 0) for t in range(t_now - H + 1, t_now + 1)]   # oldest -> newest, backfilled with frame 0
    out, off = [], 0
    for j, d in enumerate(dims):
        for t in frames:
            out.append(frame(t)[off:off + d])
        off += d
    return np.concatenate(out)


hist, ok = None, True
for t in range(8):
    cur = frame(t)
    hist = np.tile(cur, H) if hist is None else np.concatenate([cur, hist[: n1 * H - n1]])
    net = drv._policy_input(hist.astype(np.float32), layout, n1, True)
    good = np.array_equal(net, expected(t))
    ok &= good
    print(f"tick {t}: layout {layout}, input matches term-major oldest-first with backfill: {good}"
          + ("" if good else f"  first mismatch at {int(np.argmax(net != expected(t)))}"))
print("HISTORY SEMANTICS", "PASS" if ok else "FAIL")
print("deploy.yaml: policy_dt", cfg["policy_dt"], "decimation", cfg["decimation"], "sim_dt", cfg["sim_dt"],
      "history_size", cfg["history_size"], "backfill", cfg["history_backfill_first_frame"],
      "raw_action_clip", cfg["raw_action_clip"], "lin_vel_x", cfg["twist_command"]["lin_vel_x"])
