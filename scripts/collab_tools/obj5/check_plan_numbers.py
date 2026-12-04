"""Check g1 numbers quoted in the Desktop step plans against zero5_g1f.json. Usage: python check_plan_numbers.py"""
import json
import numpy as np

R = [r for r in json.load(open(r"D:\inter iit\collab\obj5\zero5_g1f.json")) if "err" not in r]
a = [r["peak"] for r in R if r["W"] == 34 and r["cell"] == "dash20" and 6 <= r["seed"] <= 11]
print("W34 dash20 seeds 6-11 median peak", round(float(np.median(a)), 4), "(step3 says 6.064)")
b = [r for r in R if r["W"] == 34 and r["cell"] == "dash0" and r["seed"] == 0][0]
print("W34 dash0 seed 0 peak / time", round(b["peak"], 4), round(b["time"], 4), "(step2 says 6.4424 / 17.4596)")
c = [r["peak"] for r in R if r["W"] == 33 and r["cell"] == "dash20"]
d = [r["time"] for r in R if r["W"] == 33 and r["cell"] == "dash20"]
print("W33 dash20 median peak / time", round(float(np.median(c)), 4), round(float(np.median(d)), 3), "(step1 says 5.995 / 18.41)")
print("max dash20 peak any W", round(max(r["peak"] for r in R if r["cell"] == "dash20"), 3), "(step1 says never above 6.16)")
