"""Compare the laptop rebuild of g1 with the Mars package on a real dumped policy input. Usage: python g1_cmp.py"""
import glob
import numpy as np
import torch

a = torch.jit.load(r"D:\inter iit\collab\obj5\pk\g1\final.pt")
b = torch.jit.load(r"C:\Users\acer\AppData\Local\Temp\claude_g1_mars.pt")
X = torch.tensor(np.load(glob.glob(r"D:\inter iit\collab\obj5\gsat_runs\m22_w34_s0\**\timeseries.npz", recursive=True)[0])["net_in"])
with torch.no_grad():
    print("laptop g1 vs Mars g1: max |diff|", float((a(X) - b(X)).abs().max()), "on", len(X), "rows")
