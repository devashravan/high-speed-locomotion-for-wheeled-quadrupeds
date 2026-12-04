"""Can model_5500 be resumed in our stage (same actor / critic shapes as m26 @6000)? Training-state facts side by side."""
import torch

a = torch.load(r"D:\inter iit\collab\obj5\ext_5500\model_5500.pt", map_location="cpu", weights_only=True)
b = torch.load(r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\runs\m26_6000\model_6000.pt", map_location="cpu", weights_only=True)
for part in ("actor_state_dict", "critic_state_dict"):
    same_keys = set(a[part]) == set(b[part])
    same_shapes = same_keys and all(a[part][k].shape == b[part][k].shape for k in a[part])
    print(part, "same keys", same_keys, "same shapes", same_shapes)
print("top-level keys 5500:", list(a.keys()))
print("top-level keys m26 :", list(b.keys()))
for k in ("iter", "infos", "xt_curriculum"):
    print(k, "| 5500:", a.get(k), "| m26:", b.get(k))
for name, c in (("5500", a), ("m26", b)):
    t = c.get("xt_terrain")
    if isinstance(t, dict):
        lv = t["terrain_levels"].float()
        ty = t["terrain_types"]
        print(name, "terrain cols", t.get("num_cols"), "mean level", float(lv.mean()), "type counts", torch.bincount(ty.long()).tolist())
    print(name, "action std", [round(float(v), 3) for v in c["actor_state_dict"]["distribution.std_param"]])
