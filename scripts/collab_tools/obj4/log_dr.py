open(r"D:\inter iit\collab\AUTOPILOT_LOG.md", "a", encoding="utf-8").write(
    "- 4 Dec detector rule built (obj4/detrule.py, build_dr.py): 0 mm variant identical to m22; wrapper reads the policy "
    "input in the same layout the detector was trained on (dump check: newest/oldest frames, last action exact). One "
    "laptop drift dash (seed 209): rule fired on 7/10 delay rises, min gap 183 mm vs m22 172 (anecdote, one seed). "
    "Mars dr_eval.sh started 21:36: replay (dr85 / dr95 vs m22 56/90), false-trigger sweep, 36 paired dashes 0/20 ms, "
    "blocks, uneven.\n")
print("ok")
