"""Identity check of gsat.py: off setting vs the parent on a real limit-34 dash input. Usage: python gsat_check.py"""
import glob
import numpy as np
import torch
import gsat

P = r"D:/inter iit/collab/sub_m22/m22_5342/final.pt"
gsat.build(P, "pk_gs_off.pt", 37.0, 9.0, 99.0, 5.0, 9.0, 0.0)
b = torch.jit.load(P)
off = torch.jit.load("pk_gs_off.pt")
X = torch.tensor(np.load(glob.glob("gsat_runs/m22_w34_s0/**/timeseries.npz", recursive=True)[0])["net_in"])
with torch.no_grad():
    print("off vs parent:", float((off(X) - b(X)).abs().max()))
