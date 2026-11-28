"""Keep only rehearsal samples whose command (newest frame of the 12-frame actor vector: columns 33-35) has no yaw and
no sideways part, so the student's own "do not turn" never contradicts the teacher's turning labels.
Usage: bc_filter_rehearsal.py <data.pt> <out.pt>"""
import sys

import torch

d = torch.load(sys.argv[1], map_location="cpu")
o = d["reh_obs"].float()
vy, wz = o[:, 34], o[:, 35]
keep = (wz.abs() < 0.15) & (vy.abs() < 0.10)
print(f"rehearsal: {int(keep.sum())} of {len(keep)} kept (no yaw / sideways command); "
      f"dropped yaw {int((wz.abs() >= 0.15).sum())}, sideways {int((vy.abs() >= 0.10).sum())}")
d["reh_obs"], d["reh_act"] = d["reh_obs"][keep], d["reh_act"][keep]
t = d["teach_obs"].float()
print(f"teacher set: |wz| >= 0.3 in {100 * float((t[:, 35].abs() >= 0.3).float().mean()):.0f} %, "
      f"|vy| >= 0.3 in {100 * float((t[:, 34].abs() >= 0.3).float().mean()):.0f} %")
torch.save(d, sys.argv[2])
