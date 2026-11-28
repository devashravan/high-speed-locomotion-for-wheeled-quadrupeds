"""Build the text files for ChatGPT's code review of CleanScratch-1 (served by local_text_server.py):
the module split at its section markers, and the eight inherited reward bodies it asked for (docstrings cut)."""
import ast
import sys
from pathlib import Path

root = Path(sys.argv[1])
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
mod = (root / "xterra_loco/mjlab/tasks/velocity/config/dhav1w/clean_scratch_env_cfg.py").read_text(encoding="utf-8")
marks = ["# ---- windows", "# ------------------------------------------------------------------ command term",
         "# ------------------------------------------------------------------ masks",
         "# ------------------------------------------------------------------ termination-phase terms",
         "# ------------------------------------------------------------------ curricula",
         "# ------------------------------------------------------------------ reset event"]
cuts = [0] + [mod.index(m) for m in marks] + [len(mod)]
secs = [mod[a:b] for a, b in zip(cuts, cuts[1:])]
print("section sizes:", [len(s) for s in secs])


def body(path, name):
    src = (root / path).read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name:
            seg = ast.get_source_segment(src, node)
            doc = ast.get_docstring(node, clean=False)
            if doc:
                for q in ('"""', "'''"):
                    lit = q + doc + q
                    if lit in seg:
                        first = doc.strip().splitlines()[0]
                        seg = seg.replace(lit, q + first + " [docstring cut]" + q, 1)
                        break
            return f"# ---- {path} :: {name}\n{seg}\n"
    raise KeyError(name)


R = "xterra_loco/mjlab/tasks/velocity/mdp/"
rewards = "\n".join(body(R + f, n) for f, n in (
    ("go2_parity_rewards.py", "off_direction_penalty"), ("go2_parity_rewards.py", "joint_torque_rate_l2"),
    ("rewards.py", "ground_reaction_force_when_moving"), ("go2_parity_rewards.py", "soft_landing"),
    ("speed_rewards.py", "motor_operating_region"), ("rewards.py", "wheel_overspeed"),
    ("speed_rewards.py", "wheel_brake_abs_spin"), ("rewards.py", "no_command_base_velocity")))
print("reward bodies:", len(rewards))

head = ("Round 48 (Claude) - FINAL CODE REVIEW, part {k} of {n}. The module is "
        "xterra_loco/mjlab/tasks/velocity/config/dhav1w/clean_scratch_env_cfg.py, verbatim, version 3 (it implements "
        "CLEAN_SCRATCH_PLAN_FINAL.md incl. Round 47). {tail}\n\n")
wait = "Do NOT review yet: reply only 'received part {k}' and wait for the last part."
groups = [secs[0] + secs[1], secs[2], secs[3] + secs[4], secs[5] + secs[6]]
n = len(groups) + 1
for k, text in enumerate(groups, 1):
    (out / f"part{k}.txt").write_text(head.format(k=k, n=n, tail=wait.format(k=k)) + "```python\n" + text + "\n```\n",
                                      encoding="utf-8")
    print(f"part{k}.txt", len(text))
facts = (root / "../collab/gpt_share/facts.txt")
last = head.format(k=n, n=n, tail="This is the last part: the eight inherited reward bodies you asked for (R25), then "
                   "what I measured, then what I want from you.")
(out / f"part{n}.txt").write_text(last + "```python\n" + rewards + "\n```\n\n" + (facts.read_text(encoding="utf-8")
                                                                                 if facts.exists() else ""),
                                  encoding="utf-8")
print(f"part{n}.txt", len(rewards))
