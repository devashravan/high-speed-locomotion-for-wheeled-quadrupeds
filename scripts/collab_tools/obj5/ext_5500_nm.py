"""x5500 without the mirror-averaging of our jit export (we do not know how the team lead's run exported), and how much
mirror averaging changes each model's output."""
import os, shutil
import torch

os.chdir(os.path.dirname(os.path.abspath(__file__)))
x = torch.randn(512, 360) * 0.5
j = torch.jit.load("pk/x5500/final.pt")
with torch.no_grad():
    a = j(x)
j.has_mirror = False
with torch.no_grad():
    b = j(x)
print("x5500 mirror vs no-mirror: mean |diff|", float((a - b).abs().mean()), "max", float((a - b).abs().max()))
os.makedirs("pk/x5500nm", exist_ok=True)
torch.jit.save(j, "pk/x5500nm/final.pt")
shutil.copy("pk/x5500/deploy.yaml", "pk/x5500nm/deploy.yaml")
print("saved, has_mirror =", torch.jit.load("pk/x5500nm/final.pt").has_mirror)
m = torch.jit.load("pk/m26/final.pt")
with torch.no_grad():
    c = m(x)
m.has_mirror = False
with torch.no_grad():
    d = m(x)
print("m26 mirror vs no-mirror: mean |diff|", float((c - d).abs().mean()))
