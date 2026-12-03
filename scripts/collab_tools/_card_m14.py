"""Rewrite own-fast/submission/MODEL_CARD.md for m14 @3289 (1 Dec)."""
import re

P = r"D:\inter iit\own-fast\submission\MODEL_CARD.md"
s = open(P, encoding="utf-8").read()


def rep(old, new):
    global s
    assert old in s, old[:80]
    s = s.replace(old, new)


head_end = s.index("## Overview")
intro = """# Model card — DHAV-Hy high-speed locomotion

A blind velocity-tracking policy for DHAV-Hy: checkpoint 3289 of run `m14`. On flat ground at
the top forward command (7 m/s) it reaches 6.48 m/s and covers 100 m from a standing start in
17.3 s, under the organiser's motor law (measured leg curve, braking = flipped motoring curve). With
10 ms of action delay the same run gives 6.53 m/s and 17.0 s. The wheels run at about their
40 rad/s limit and the legs add the rest in a trot. It tracks forward commands within 0.1 m/s
up to 5 m/s, reverse at −1 m/s, turns on the spot, steps sideways at up to ±1 m/s, and, new
with this checkpoint, follows combined commands while moving (sideways and turning inside the
trot, e.g. (3, 0.5, 0) → 3.06 / 0.50 m/s). It is a single trained network. It was made from the
previous submission (`m13`, checkpoint 2980) by one more copy stage.

"""
s = intro + s[head_end:]

rep("  `m11` 2499 → `m12` 2740 → `m13` 2980 (this policy).",
    "  `m11` 2499 → `m12` 2740 → `m13` 2980 (the previous submission) → `m14` 3289 (this policy).")
rep("""    lateral command.

  In `m11`, `m12` and `m13` the teacher labels every row.""",
    """    lateral command.
  - `m14`, from `m13` 2980, checkpoint after 310 updates: **velocity vector while moving.**
    The teacher is `m13` with three rules (`docs/REPRODUCE_M14.md`): sideways inside the trot
    (`deltalat.py`, donor the same Phase4 tracker) and yaw inside the trot (`bturn.py`); below
    3.2 m/s a carried frame (`gshift.py`); a top command map (`topmap.py`: asked 6.0–6.5 m/s is
    run as 6.0–7.0). All of it is vetoed back to the plain top-map teacher while the trunk shakes
    or the driver's yaw / lateral command is changing (`veto.py`), so line-hold corrections on
    obstacle courses stay `m13`'s. The task was given mixed (vx, vy, ωz) rows (30 % of the
    command-cohort rows, vx 0.5–6.5), sideways rows (15 %) and top-speed rows (20 %, vx 5.6–7.0).

  In `m11` to `m14` the teacher labels every row.""")
rep("- **Hardware:** stages `m3` to `m13`", "- **Hardware:** stages `m3` to `m14`")

s = re.sub(r"\| `final.pt` \|.*\n", "| `final.pt` | TorchScript policy, 360 → 16, estimator and mirror inside (run `m14`, iteration 3289) | `d579b6298804ed469aba9f2edfd17e5ebaf7d001fb313b2fe8a9335bc7d1a1aa` |\n", s)
s = re.sub(r"\| `final_weights.pt` \|.*\n", "| `final_weights.pt` | raw training checkpoint of the same iteration (actor, critic, optimizer state) | `37c7cde117d2e7013afd3bb82e9d6a0b41123f011460ea9d6c6592fb6e782175` |\n", s)
s = re.sub(r"\| `agent.yaml` \|.*\n", "| `agent.yaml` | runner config, incl. the activation function and the mirror flag | `74a7ebb452fb47b18cca99110c6e6dd41dffef38755ebbb660ab7fa2767907af` |\n", s)
rep("""repository's. Two command limits differ from the baseline file: the forward limit (7.0) and,
new with this checkpoint, the lateral limit (±1.0, it was ±0.5).""",
    """repository's. Two command limits differ from the baseline file: the forward limit (7.0) and the
lateral limit (±1.0). The file is byte-identical to the `m13` submission's.""")

a = s.index("| Command | Measured | Height (m) | Fell |")
b = s.index("## Known limitations")
evaluation = open(r"D:\inter iit\collab\tools\_card_m14_eval.md", encoding="utf-8").read()
s = s[:a] + evaluation + s[b:]

a = s.index("## Known limitations")
b = s.index("## Reproducing")
lim = open(r"D:\inter iit\collab\tools\_card_m14_lim.md", encoding="utf-8").read()
s = s[:a] + lim + s[b:]

rep("""The second command reproduces the table above. The dash, obstacle, push, slope and friction
numbers come from the team's evaluator copies, which are not part of this repository; the
tools that drive them are in `scripts/collab_tools/` (`xt_list.py`, `vy_scan.py`,
`mu_start.py`, `launch_prof.py`, `blocks_diag.py`, `obst_pair.py`).""",
    """The second command reproduces the table above. The dash, obstacle, push, slope, friction and
pitch numbers come from the team's evaluator copies, which are not part of this repository; the
tools that drive them are in `scripts/collab_tools/` (`mars_dsearch.sh`, `egj.sh`, `xt_list.py`,
`vec_scan.py`, `mu_start.py`, `launch_prof.py`, `football_dash.py`). The training of this
checkpoint is reproduced step by step in `docs/REPRODUCE_M14.md`.""")
rep("""`latblend.py`). Robot""", """`latblend.py`, `topmap.py`, `deltalat.py`, `bturn.py`, `gshift.py`, `veto.py`). Robot""")
open(P, "w", encoding="utf-8", newline="\n").write(s)
print("card written")
