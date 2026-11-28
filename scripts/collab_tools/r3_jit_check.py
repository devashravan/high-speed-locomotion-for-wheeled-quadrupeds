"""ChatGPT Round 99 step 2: are Robust3's weights recoverable from its TorchScript export?"""
import torch

j = torch.jit.load("ckpt/pkg_robust3/model_1000_jit.pt", map_location="cpu")
sd = j.state_dict()
print(len(sd), "tensors")
for k, v in sd.items():
    print(k, tuple(v.shape))
print(j.code[:3000])
