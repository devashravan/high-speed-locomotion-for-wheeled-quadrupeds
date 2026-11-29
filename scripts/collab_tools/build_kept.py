"""Build the clean 'kept changes' tree for branch own-fast (25 Nov, the team lead: only final kept changes pushed).
Source = own-fast working tree; target = a git worktree at own-fast HEAD. Copies the W2A import closure (Arm20g lineage
+ W2A), writes a trimmed phase4_arm21_env_cfg.py (W2A only), a trimmed dhav1w/__init__.py (registrations of kept
modules only) and CHANGES.md = HEAD version + the 25 Nov W2A section.
Usage: build_kept.py <src repo> <dst worktree>"""
import os
import re
import shutil
import subprocess
import sys

SRC, DST = sys.argv[1], sys.argv[2]
CFG = "xterra_loco/mjlab/tasks/velocity/config/dhav1w"
COPY = """scripts/mjlab/train.py scripts/_actuator.py
xterra_loco/mjlab/actuator/measured_leg.py xterra_loco/mjlab/rl/estimator.py xterra_loco/mjlab/rl/relabel_bc.py
xterra_loco/mjlab/sensor/axle_hip.py xterra_loco/mjlab/sensor/episode_contact.py xterra_loco/mjlab/sensor/__init__.py xterra_loco/mjlab/actuator/__init__.py
xterra_loco/mjlab/tasks/velocity/config/dhav1w/rl_cfg.py
xterra_loco/mjlab/tasks/velocity/mdp/commands.py xterra_loco/mjlab/tasks/velocity/mdp/contact_terminations.py
xterra_loco/mjlab/tasks/velocity/mdp/curriculums.py xterra_loco/mjlab/tasks/velocity/mdp/deploy_payload.py
xterra_loco/mjlab/tasks/velocity/mdp/deploy_rewards.py xterra_loco/mjlab/tasks/velocity/mdp/rewards.py
xterra_loco/mjlab/tasks/velocity/mdp/stab_rewards.py xterra_loco/mjlab/tasks/velocity/mdp/domain_randomization.py xterra_loco/mjlab/tasks/velocity/mdp/gait_rewards.py xterra_loco/mjlab/tasks/velocity/mdp/speed_rewards.py xterra_loco/mjlab/tasks/velocity/mdp/track_rewards.py""".split()
KEEP_MODS = ["phase4_deploy", "phase4_motor", "phase4_fast", "phase4_stab", "phase4_gait", "phase4_arm8", "phase4_arm9",
             "phase4_arm10", "phase4_arm11", "phase4_arm12", "phase4_arm15", "phase4_arm16b", "phase4_arm20a",
             "phase4_arm20e", "phase4_arm20g"]
COPY += [f"{CFG}/{m}_env_cfg.py" for m in KEEP_MODS]

for rel in COPY:
    os.makedirs(os.path.dirname(os.path.join(DST, rel)), exist_ok=True)
    shutil.copy2(os.path.join(SRC, rel), os.path.join(DST, rel))

# ---- trimmed phase4_arm21_env_cfg.py ----
src21 = open(os.path.join(SRC, CFG, "phase4_arm21_env_cfg.py"), encoding="utf-8").read()


def block(start, end_marker):
    i = src21.index(start)
    j = src21.index(end_marker, i + len(start))
    return src21[i:j].rstrip() + "\n"


t2 = block("T2_FRAC, T2_RANGE, T2_HOLD", "\ndef arm21t2_env_cfg")
runner = block("def arm21_runner_cfg(name):", "\nW_TB, TB_HOLD")
w2a = block("def arm21w2a_env_cfg(play=False):", "\ndef arm21t2w1c_env_cfg")
arm21 = '''"""Phase4-Arm21W2A (25 Nov): velocity tracking by command-relabelled distillation of Arm20g @395.

The task is the Arm20g env plus a held-command lane (U(2.5, 5.5) m/s held 6-10 s on flat, unloaded, straight robots).
Training is not PPO: xterra_loco.mjlab.rl.relabel_bc.RelabelBCPPO clones a frozen Arm20g teacher fed the calibrated
forward command (BC + DAgger). See CHANGES.md, section "25 Nov: velocity tracking by command-relabelled distillation"."""
import torch

from .phase4_arm20g_env_cfg import arm20g_env_cfg, arm20g_runner_cfg

ITERS = 100
TC_LANE = (2.5, 5.5)


''' + t2 + "\n\n" + runner + "\n\n" + w2a
open(os.path.join(DST, CFG, "phase4_arm21_env_cfg.py"), "w", encoding="utf-8", newline="\n").write(arm21)

# ---- trimmed dhav1w/__init__.py ----
lines = open(os.path.join(SRC, CFG, "__init__.py"), encoding="utf-8").read().split("\n")
starts = [i for i, l in enumerate(lines) if re.match(r"from \.(\w+) import", l) and "noqa: E402" in l]
cut = []
for i in starts:                                    # pull the comment lines just above an import into its chunk
    k = i
    while k > 0 and lines[k - 1].startswith("#"):
        k -= 1
    cut.append(k)
head, chunks = lines[:cut[0]], []
for n, k in enumerate(cut):
    chunks.append(lines[k:cut[n + 1]] if n + 1 < len(cut) else lines[k:])
out = list(head)
for ch in chunks:
    mod = re.search(r"from \.(\w+) import", "\n".join(ch)).group(1).replace("_env_cfg", "")
    if mod in KEEP_MODS:
        out += ch
    elif mod == "phase4_arm21":
        out += ["# Phase4-Arm21W2A (25 Nov): velocity tracking by command-relabelled distillation of Arm20g @395.",
                "from .phase4_arm21_env_cfg import arm21w2a_env_cfg, arm21w2a_runner_cfg  # noqa: E402", "",
                "register_mjlab_task(",
                '    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21W2A",',
                "    env_cfg=arm21w2a_env_cfg(),", "    play_env_cfg=arm21w2a_env_cfg(play=True),",
                "    rl_cfg=arm21w2a_runner_cfg(),", "    runner_cls=Dhav1wVelocityRunner,", ")", ""]
    else:
        print("dropped registrations of", mod)
open(os.path.join(DST, CFG, "__init__.py"), "w", encoding="utf-8", newline="\n").write("\n".join(out))

# ---- CHANGES.md = HEAD + the 25 Nov section ----
head_changes = subprocess.run(["git", "-C", SRC, "show", "HEAD:CHANGES.md"], capture_output=True, text=True,
                              encoding="utf-8").stdout
cur = open(os.path.join(SRC, "CHANGES.md"), encoding="utf-8").read()
sec = cur[cur.index("## 25 Nov: velocity tracking by command-relabelled distillation"):]
open(os.path.join(DST, "CHANGES.md"), "w", encoding="utf-8", newline="\n").write(
    head_changes.rstrip() + "\n\n---\n\n" + sec)
print("done:", len(COPY), "files copied + arm21, __init__, CHANGES.md")
