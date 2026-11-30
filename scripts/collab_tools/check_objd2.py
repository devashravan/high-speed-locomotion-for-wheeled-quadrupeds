"""Local syntax check before a launch: the ENV block inside patch_objd2.py and the trainer block patch_objd2_alg.txt must
compile as Python (they are pasted into files on the GPU box, where a syntax error would only show in the smoke run)."""
import ast
import os

here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "patch_objd2.py"), encoding="utf-8").read()
tree = ast.parse(src)
env = None
for node in tree.body:
    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "ENV" for t in node.targets):
        env = ast.literal_eval(node.value)
assert isinstance(env, str) and "def arm21d2_env_cfg(" in env, "ENV block not found"
compile(env, "ENV", "exec")
alg = open(os.path.join(here, "patch_objd2_alg.txt"), encoding="utf-8").read()
compile(alg, "ALG", "exec")
names = [n.name for n in ast.walk(ast.parse(env)) if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
need = ["_m2_leg_law", "_M2Push", "_m2_gap", "_m2_knee", "_m2_rec", "_m2_rec_mask", "_e_flat_mask_term", "arm21d2_env_cfg"]
missing = [n for n in need if n not in names]
assert not missing, missing
print(f"ENV block ({len(env.splitlines())} lines) and ALG block ({len(alg.splitlines())} lines) compile; m2a names present")
